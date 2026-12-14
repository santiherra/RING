import numpy as np
import qnm

# Conversion factor (G * M_sun / c^3)
M_SUN_S = 4.925491025543575e-6


def read_modes(config):
    '''
    Reads the QNMs of the ringdown model and the prior bounds of their Cartesian amplitudes.
    Only m >= 0 is accepted.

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
    - Parameters plot labels, in order of parameter vector.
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
    - Parameter plot labels, amplitudes in polar form (A, epsilon, theta, phi).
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
    - amplitudes: Array with (x_p, y_p, x_c, y_c) of each mode (shape [n_modes, 4]).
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
    - amplitudes: Array with (x_p, y_p, x_c, y_c) of each mode (shape [n_modes, 4]).
    - modes: List of (l, m, n) tuples.
    - sample_rate: Sampling rate (Hz).
    - duration: Signal duration (s).

    Returns:
    - t: Time array (s).
    - hp, hx: Plus and cross polarisations.
    '''
    t = np.arange(int(round(duration * sample_rate))) / sample_rate
    t_dim = t / (Mf * M_SUN_S)

    hp = np.zeros_like(t)
    hx = np.zeros_like(t)
    for (l, m, n), (x_p, y_p, x_c, y_c) in zip(modes, amplitudes):
        omega, gamma = mode_frequency(l, m, n, af)
        decay = np.exp(-gamma * t_dim)
        cos, sin = np.cos(omega * t_dim), np.sin(omega * t_dim)
        hp += decay * (x_p * cos + y_p * sin)
        hx += decay * (x_c * cos + y_c * sin)

    return t, hp, hx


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

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.plot(t, hp, label='h_plus')
    plt.plot(t, hx, label='h_cross')
    plt.xlabel('Time (s)')
    plt.ylabel('Strain')
    plt.title('Ringdown Waveform')
    plt.legend()
    plt.grid()
    plt.show()
