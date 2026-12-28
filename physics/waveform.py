import numpy as np
import qnm
import torch

# Conversion factor (G * M_sun / c^3)
M_SUN_S = 4.925491025543575e-6

def read_modes(config):
    '''
    Reads the QNMs of the ringdown model and the prior bounds of their Cartesian amplitudes.
    Only non-negative m is accepted: the mirror mode (l, -m, n) has the same frequency and damping,
    and is absorbed in the Cartesian amplitudes.

    Parameters:
    - config: Configuration dictionary.

    Returns:
    - modes: List of (l, m, n) tuples.
    - amp_bounds: Array of shape [n_modes, 2] with (amp_min, amp_max) of each mode (units of scale).
    '''
    modes, bounds = [], []
    for entry in config['ringdown']['modes']:
        l, m, n = int(entry['l']), int(entry['m']), int(entry['n'])
        if l < 2 or not 0 <= m <= l or n < 0:
            raise ValueError(f"Invalid mode ({l}, {m}, {n}). Use l >= 2, 0 <= m <= l and n >= 0.")
        if (l, m, n) in modes:
            raise ValueError(f"Mode ({l}, {m}, {n}) is listed more than once.")
        modes.append((l, m, n))
        bounds.append((float(entry['amp_min']), float(entry['amp_max'])))
    return modes, np.array(bounds)

def param_dim(modes):
    '''
    Parameters:
    - modes: List of (l, m, n) tuples.

    Returns:
    - Number of inferred parameters: Mf, af and four Cartesian amplitudes per mode.
    '''
    return 2 + 4 * len(modes)

def param_labels(modes):
    '''
    Parameters:
    - modes: List of (l, m, n) tuples.

    Returns:
    - Plot labels of the parameters, in the order of the parameter vector.
    '''
    labels = [r"$M_f$", r"$a_f$"]
    for l, m, n in modes:
        tag = f"{l}{m}{n}"
        labels += [rf"$x_{{+,{tag}}}$", rf"$y_{{+,{tag}}}$",
                   rf"$x_{{\times,{tag}}}$", rf"$y_{{\times,{tag}}}$"]
    return labels

def polar_param_labels(modes):
    '''
    Parameters:
    - modes: List of (l, m, n) tuples.

    Returns:
    - Plot labels of the parameters with the amplitudes in polar form (A, epsilon, theta, phi).
    '''
    labels = [r"$M_f$", r"$a_f$"]
    for l, m, n in modes:
        tag = f"{l}{m}{n}"
        labels += [rf"$A_{{{tag}}}$", rf"$\epsilon_{{{tag}}}$",
                   rf"$\theta_{{{tag}}}$", rf"$\phi_{{{tag}}}$"]
    return labels

def mode_frequency(l, m, n, af):
    '''
    Dimensionless angular frequency and damping rate of a Kerr QNM.

    Parameters:
    - l, m, n: Mode indices.
    - af: Dimensionless remnant spin.

    Returns:
    - omega: Angular frequency (units of 1/Mf).
    - gamma: Damping rate (units of 1/Mf).
    '''
    omega_complex, _, _ = qnm.modes_cache(s=-2, l=l, m=m, n=n)(a=af)
    return np.real(omega_complex), -np.imag(omega_complex)

def qnm_frequencies(Mf, af, modes):
    '''
    Angular frequency and damping rate of each QNM of the remnant, in physical units.

    Parameters:
    - Mf: Remnant mass (solar masses).
    - af: Dimensionless remnant spin.
    - modes: List of (l, m, n) tuples.

    Returns:
    - Array of shape [n_modes, 2] with angular frequency (rad/s) and damping rate (1/s) of each mode.
    '''
    return np.array([mode_frequency(l, m, n, af) for l, m, n in modes]) / (Mf * M_SUN_S)

def sample_ringdown_parameters(priors, amp_bounds, rng):
    '''
    Draws the remnant mass, spin and Cartesian amplitudes uniformly within the prior bounds.

    Parameters:
    - priors: Configuration block with mass_min, mass_max, spin_min, spin_max.
    - amp_bounds: Array of shape [n_modes, 2] with the amplitude bounds of each mode.
    - rng: numpy random Generator.

    Returns:
    - Mf: Remnant mass (solar masses).
    - af: Dimensionless remnant spin.
    - amplitudes: Array of shape [n_modes, 4] with (x_p, y_p, x_c, y_c) of each mode (units of scale).
    '''
    Mf = rng.uniform(priors['mass_min'], priors['mass_max'])
    af = rng.uniform(priors['spin_min'], priors['spin_max'])
    amplitudes = rng.uniform(amp_bounds[:, 0:1], amp_bounds[:, 1:2], size=(len(amp_bounds), 4))
    return Mf, af, amplitudes

def generate_ringdown(Mf, af, amplitudes, modes, sample_rate=4096, duration=0.05):
    '''
    Generates the time-domain ringdown polarisations h+ and hx as a sum of damped sinusoids,
    one per QNM, with generic Cartesian amplitudes.

    Parameters:
    - Mf: Remnant mass (solar masses).
    - af: Dimensionless remnant spin.
    - amplitudes: Array of shape [n_modes, 4] with (x_p, y_p, x_c, y_c) of each mode (strain).
    - modes: List of (l, m, n) tuples.
    - sample_rate: Sampling rate (Hz).
    - duration: Duration of the signal (s).

    Returns:
    - t: Time array (s).
    - hp, hx: Plus and cross polarisations.
    '''
    t = np.arange(int(round(duration * sample_rate))) / sample_rate

    hp = np.zeros_like(t)
    hx = np.zeros_like(t)
    for (omega, gamma), (x_p, y_p, x_c, y_c) in zip(qnm_frequencies(Mf, af, modes), amplitudes):
        decay = np.exp(-gamma * t)
        cos, sin = np.cos(omega * t), np.sin(omega * t)
        hp += decay * (x_p * cos + y_p * sin)
        hx += decay * (x_c * cos + y_c * sin)

    return t, hp, hx

def ringdown_polarisations(tau, qnm_freqs, amplitudes):
    '''
    Ringdown polarisations h+(tau) and hx(tau) evaluated at arbitrary times after the start time,
    so that the same waveform is sampled at the times of each detector.

    Parameters:
    - tau: Times after start (s) (shape: [batch_size, n_det, seq_len]).
    - qnm_freqs: Angular frequency (rad/s) and damping rate (1/s) of each mode (shape: [batch_size, n_modes, 2]).
    - amplitudes: (x_p, y_p, x_c, y_c) of each mode (shape: [batch_size, 4 * n_modes]).

    Returns:
    - hp, hx: Plus and cross polarisations (shape: [batch_size, n_det, seq_len]).
    '''
    t = tau.unsqueeze(-1)
    omega = qnm_freqs[:, None, None, :, 0]
    gamma = qnm_freqs[:, None, None, :, 1]
    amp = amplitudes.reshape(amplitudes.shape[0], 1, 1, -1, 4)

    decay = torch.exp(-gamma * t)
    cos, sin = decay * torch.cos(omega * t), decay * torch.sin(omega * t)
    hp = torch.sum(amp[..., 0] * cos + amp[..., 1] * sin, dim=-1)
    hx = torch.sum(amp[..., 2] * cos + amp[..., 3] * sin, dim=-1)
    return hp, hx

def fit_amplitudes(tau, hp, hx, qnm_freqs):
    '''
    Fits the Cartesian amplitudes of the QNMs at the start time, by linear least squares on the polarisations
    with fixed angular frequencies and damping rates.

    Parameters:
    - tau: Times after start time (s) (shape: [n_samples]).
    - hp, hx: Plus and cross polarisations at sample times (shape: [n_samples]).
    - qnm_freqs: Angular frequency (rad/s) and damping rate (1/s) of each mode (shape: [n_modes, 2]).

    Returns:
    - amplitudes: (x_p, y_p, x_c, y_c) of each mode (shape: [4 * n_modes]).
    - residual: Norm of residual relative to norm of polarisations.
    '''
    t = np.asarray(tau, dtype=np.float64)[:, None]
    omega, gamma = qnm_freqs[:, 0], qnm_freqs[:, 1]
    decay = np.exp(-gamma * t)
    basis = np.concatenate((decay * np.cos(omega * t), decay * np.sin(omega * t)), axis=1)
    data = np.column_stack((hp, hx))

    coeffs = np.linalg.lstsq(basis, data, rcond=None)[0]
    n_modes = len(qnm_freqs)
    amplitudes = np.column_stack((coeffs[:n_modes, 0], coeffs[n_modes:, 0], coeffs[:n_modes, 1], coeffs[n_modes:, 1]))
    residual = np.linalg.norm(data - basis @ coeffs) / np.linalg.norm(data)
    return amplitudes.ravel(), residual


''' QUICK TEST '''

if __name__ == "__main__":
    test_config = {'ringdown': {'modes': [
        {'l': 2, 'm': 2, 'n': 0, 'amp_min': -5.0, 'amp_max': 5.0},
        {'l': 2, 'm': 2, 'n': 1, 'amp_min': -5.0, 'amp_max': 5.0},
    ]}}
    modes, amp_bounds = read_modes(test_config)

    # Example: GW250114
    amplitudes = np.array([[1.0, 0.5, 0.8, -0.2],
                           [0.5, 0.2, 0.4, -0.1]])
    t, hp, hx = generate_ringdown(Mf=65.0, af=0.7, amplitudes=amplitudes, modes=modes)
    print(f"Modes: {modes}. Parameters: {param_dim(modes)}. Generated {len(t)} data points.")
    print(f"h_plus preview: {hp[:5]}")

    # Function evaluated on same times 
    tau = torch.tensor(t, dtype=torch.float64).reshape(1, 1, -1)
    qnm_freqs = torch.tensor(qnm_frequencies(65.0, 0.7, modes)).unsqueeze(0)
    hp_f, hx_f = ringdown_polarisations(tau, qnm_freqs, torch.tensor(amplitudes).reshape(1, -1))
    print(f"Max difference between function and arrays: "
          f"{max(np.max(np.abs(hp_f[0, 0].numpy() - hp)), np.max(np.abs(hx_f[0, 0].numpy() - hx))):.2e}")

    # Least squares on the polarisations
    fitted, residual = fit_amplitudes(t, hp, hx, qnm_frequencies(65.0, 0.7, modes))
    print(f"Max error of the fitted amplitudes: {np.max(np.abs(fitted - amplitudes.ravel())):.2e}. "
          f"Relative residual: {residual:.2e}")

    t, hp_fit, hx_fit = generate_ringdown(Mf=65.0, af=0.7, amplitudes=fitted.reshape(-1, 4), modes=modes)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.plot(t, hp, label=r'$h_{\plus}$')
    plt.plot(t, hx, label=r'$h_{\times}$')
    plt.plot(t, hp_fit, '--', label='Fit')
    plt.plot(t, hx_fit, '--')
    plt.xlabel('Time (s)')
    plt.ylabel('Strain')
    plt.title('Ringdown Waveform')
    plt.legend()
    plt.grid()
    plt.show()
