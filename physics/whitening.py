import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular, toeplitz

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from physics.detector import get_psd


def psd_array(name, freqs, f_min):
    '''
    Power spectral density of a detector on a frequency grid, finite everywhere. Below f_min,
    and outside the tabulated range, it is held constant at the nearest valid value.

    Parameters:
    - name: Detector name.
    - freqs: Frequency array (Hz).
    - f_min: Frequency below which PSD held constant (Hz).

    Returns:
    - One-sided PSD (s).
    '''
    psd = np.asarray(get_psd(name).power_spectral_density_interpolated(freqs), dtype=np.float64)
    valid = np.isfinite(psd) & (psd > 0) & (freqs >= f_min)
    if not valid.any():
        raise ValueError(f"No valid PSD values for {name} above f_min = {f_min} Hz.")

    first = np.argmax(valid)
    last = len(valid) - 1 - np.argmax(valid[::-1])
    psd[:first] = psd[first]
    psd[last + 1:] = psd[last]
    if not np.all(np.isfinite(psd) & (psd > 0)):
        raise ValueError(f"The PSD of {name} has invalid values inside its frequency range.")
    return psd


def noise_acf(psd, sample_rate, n_acf):
    '''
    Computes the autocovariance of stationary noise from its one-sided PSD.

    Parameters:
    - psd: One-sided PSD on grid np.fft.rfftfreq(n_acf, 1/sample_rate).
    - sample_rate: Sampling rate (Hz).
    - n_acf: Number of grid samples.

    Returns:
    - Autocovariance at lags 0, 1, ..., n_acf - 1 samples.
    '''
    return 0.5 * sample_rate * np.fft.irfft(psd, n=n_acf)


def cholesky_inverse(acf, seq_len):
    '''
    Inverse of the lower-triangular Cholesky factor L of the noise covariance of a segment.

    Parameters:
    - acf: Autocovariance.
    - seq_len: Number of segment samples.

    Returns:
    - L_inv: Whitened segment = L_inv · segment (shape [seq_len, seq_len]).
    '''
    L = cholesky(toeplitz(acf[:seq_len]), lower=True)
    return solve_triangular(L, np.eye(seq_len), lower=True)


class Whitener:
    def __init__(self, config, device):
        '''
        Builds once the whitening of every detector for segments of fixed length, with strain
        in units of the scale. The matrices are computed in float64 and stored in float32.
        - cholesky: whitens the data using the inverse lower triangular matrix over the data.
        - fft: frequency-domain whitening of the segment.

        Parameters:
        - config: Configuration dictionary.
        - device: torch device.
        '''
        physics = config['physics']
        white_cfg = config['whitening']
        self.method = white_cfg['method']
        sample_rate = physics['sample_rate']
        self.seq_len = int(physics['duration'] * sample_rate)
        scale = float(physics['scale'])
        f_min = white_cfg['f_min']

        if self.method == 'cholesky':
            n_acf = int(round(white_cfg['acf_duration'] * sample_rate))
            freqs = np.fft.rfftfreq(n_acf, d=1.0 / sample_rate)
            matrices = []
            for name in physics['detectors']:
                acf = noise_acf(psd_array(name, freqs, f_min) / scale**2, sample_rate, n_acf)
                matrices.append(cholesky_inverse(acf, self.seq_len))
            self.L_inv = torch.tensor(np.array(matrices), dtype=torch.float32, device=device)

        elif self.method == 'fft':
            freqs = np.fft.rfftfreq(self.seq_len, d=1.0 / sample_rate)
            weights = [np.sqrt(2.0 / sample_rate) / np.sqrt(psd_array(name, freqs, f_min) / scale**2)
                       for name in physics['detectors']]
            self.weights = torch.tensor(np.array(weights), dtype=torch.float32, device=device)

        else:
            raise ValueError(f"Unknown whitening method '{self.method}'. Use 'cholesky' or 'fft'.")

    def whiten(self, h):
        '''
        Whitens the strain of a segment, wither by cholesky or frequency-domain.

        Parameters:
        - h: Detector strain in units of the scale (shape: [batch_size, n_det, seq_len]).

        Returns:
        - Whitened strain (shape: [batch_size, n_det, seq_len]).
        '''
        if self.method == 'cholesky':
            return torch.einsum('dij,bdj->bdi', self.L_inv, h)
        return torch.fft.irfft(torch.fft.rfft(h) * self.weights, n=self.seq_len)


''' QUICK TEST '''

if __name__ == "__main__":
    import time
    from physics.noise import generate_noise

    sample_rate, f_min, acf_duration, scale = 4096, 20.0, 8.0, 1e-21
    config = {
        'physics': {'sample_rate': sample_rate, 'duration': 0.0625, 'scale': scale, 'detectors': ['H1']},
        'whitening': {'method': 'cholesky', 'f_min': f_min, 'acf_duration': acf_duration},
    }

    t0 = time.time()
    chol = Whitener(config, torch.device('cpu'))
    print(f"Cholesky whitening built in {time.time() - t0:.2f} s, L_inv shape {tuple(chol.L_inv.shape)}")
    config['whitening']['method'] = 'fft'
    fft = Whitener(config, torch.device('cpu'))

    # Coloured noise with the same PSD, cut into segments
    n_acf = int(acf_duration * sample_rate)
    psd = psd_array('H1', np.fft.rfftfreq(n_acf, d=1.0 / sample_rate), f_min) / scale**2
    rng = np.random.default_rng(0)
    seq_len = chol.seq_len
    segments = np.concatenate([generate_noise(psd, sample_rate, rng).reshape(-1, seq_len) for _ in range(40)])
    segments = torch.tensor(segments[:, None, :], dtype=torch.float32)

    # Whitened noise must have unit variance and no correlation between samples
    for name, whitener in (('cholesky', chol), ('fft', fft)):
        white = whitener.whiten(segments)[:, 0, :].numpy().astype(np.float64)
        cov = white.T @ white / len(white)
        off = cov[~np.eye(seq_len, dtype=bool)]
        print(f"{name}: {len(white)} segments, variance per sample {np.min(np.diag(cov)):.3f}-"
              f"{np.max(np.diag(cov)):.3f}, RMS off-diagonal covariance {np.sqrt(np.mean(off**2)):.3f} "
              f"(sampling noise ~{1.0 / np.sqrt(len(white)):.3f})")
