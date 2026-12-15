import sys
from pathlib import Path

import torch

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def get_gpu_noise_and_whiten(hp, hx, F_plus, F_cross, whitener):
    '''
    Projects polarisations to the detectors, whitens them and adds white Gaussian noise.
    The polarisations are evaluated at the sample times of each detector, measured from
    its start time t0 plus delay. Whitened noise is added after whitening.

    Parameters:
    - hp: plus polarisation. Tensor of shape [batch_size, n_det, seq_len].
    - hx: cross polarisation. Tensor of shape [batch_size, n_det, seq_len].
    - F_plus: plus antenna pattern. Tensor of shape [batch_size, n_det, 1].
    - F_cross: cross antenna pattern. Tensor of shape [batch_size, n_det, 1].
    - whitener: Whitener built for detectors.
    - scale: signal scaling factor.

    Returns:
    - network_input: Whitened noisy signal. Tensor of shape [batch_size, n_det, seq_len].
    - snr: Segment optimal network SNR. Tensor of shape [batch_size].
    '''
    whitened = whitener.whiten(F_plus * hp + F_cross * hx)

    snr_net = torch.sqrt(torch.sum(whitened**2, dim=(1, 2)))
    network_input = whitened + torch.randn_like(whitened)

    return network_input, snr_net


''' QUICK TEST '''

if __name__ == "__main__":
    import numpy as np
    from physics.detector import VectorisedDetectorProjector, segment_times
    from physics.waveform import qnm_frequencies, ringdown_polarisations
    from physics.whitening import Whitener

    config = {
        'physics': {'sample_rate': 4096, 'duration': 0.0625, 'scale': 1e-21, 'detectors': ['H1', 'L1']},
        'whitening': {'method': 'cholesky', 'f_min': 20.0, 'acf_duration': 8.0},
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    whitener = Whitener(config, device)
    sample_rate, seq_len = config['physics']['sample_rate'], whitener.seq_len

    # Antenna patterns and sample times of each detector for two events
    gps = np.array([1420950000.0, 1420950001.0])
    projector = VectorisedDetectorProjector(detector_names=config['physics']['detectors'])
    F_p, F_c, delays = projector.project_batch(np.array([1.5, 2.0]), np.array([-0.5, 0.0]),
                                               np.array([0.8, 1.0]), gps)
    tau = torch.tensor(segment_times(gps, delays, sample_rate, seq_len), dtype=torch.float32, device=device)
    F_plus = torch.tensor(F_p.T, dtype=torch.float32, device=device).unsqueeze(-1)
    F_cross = torch.tensor(F_c.T, dtype=torch.float32, device=device).unsqueeze(-1)

    # Same ringdown for both events, evaluated at times of each detector
    qnm_freqs = torch.tensor(np.array([qnm_frequencies(65.0, 0.7, [(2, 2, 0), (2, 2, 1)])] * 2),
                             dtype=torch.float32, device=device)
    amplitudes = torch.tensor([[1.0, 0.5, 0.8, -0.2, 0.5, 0.2, 0.4, -0.1]] * 2, device=device)
    hp, hx = ringdown_polarisations(tau, qnm_freqs, amplitudes)

    network_input, snr_net = get_gpu_noise_and_whiten(hp, hx, F_plus, F_cross, whitener)

    print("Network input shape:", network_input.shape)
    print("SNR:", snr_net.cpu().numpy())
