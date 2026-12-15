import numpy as np

def generate_noise(psd, sample_rate, rng):
    """
    Generates a periodic stretch of stationary coloured Gaussian noise from its one-sided PSD.
    Its covariance is the autocovariance given by physics.whitening.noise_acf on the same grid.

    Parameters:
    - psd: One-sided PSD on grid np.fft.rfftfreq(n_samples, 1/sample_rate), with even n_samples.
    - sample_rate: Detector sampling rate (Hz).
    - rng: numpy random Generator.

    Returns:
    - noise_td: 1D Numpy array of n_samples time-domain noise samples.
    """
    n_samples = 2 * (len(psd) - 1)
    amplitude = np.sqrt(psd * sample_rate * n_samples / 4.0)
    coeffs = amplitude * (rng.standard_normal(len(psd)) + 1j * rng.standard_normal(len(psd)))
    coeffs[0] = np.sqrt(2.0) * amplitude[0] * rng.standard_normal()
    coeffs[-1] = np.sqrt(2.0) * amplitude[-1] * rng.standard_normal()
    return np.fft.irfft(coeffs, n=n_samples)


''' QUICK TEST '''

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import sys
    import os

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from physics.waveform import generate_ringdown
    from physics.detector import VectorisedDetectorProjector
    from physics.whitening import psd_array

    test_duration = 0.0625
    test_sample_rate = 4096
    rng = np.random.default_rng()

    # Noise from PSD for whitening, over long stretch, then cropped
    n_long = 8 * test_sample_rate
    psd = psd_array('H1', np.fft.rfftfreq(n_long, d=1.0 / test_sample_rate), f_min=20.0)
    noise = generate_noise(psd, test_sample_rate, rng)[:int(test_duration * test_sample_rate)]

    # Generate a physical waveform
    physical_scale = 5e-21
    amplitudes = np.array([[1.0, 0.5, 0.8, -0.2],
                           [0.5, 0.2, 0.4, -0.1]]) * physical_scale
    t, hp, hx = generate_ringdown(
        Mf=65.0, af=0.7, amplitudes=amplitudes, modes=[(2, 2, 0), (2, 2, 1)],
        duration=test_duration, sample_rate=test_sample_rate
    )

    # Projection into detector
    projector = VectorisedDetectorProjector(detector_names=["H1"])
    F_p, F_c, _ = projector.project_batch(np.array([1.5]), np.array([-0.5]), np.array([0.8]),
                                          np.array([1420950000.0]))
    h_observed = F_p[0, 0] * hp + F_c[0, 0] * hx

    # Raw detector strain
    raw_signal = h_observed + noise

    # Plot
    plt.figure(figsize=(10, 4))

    # Raw signal and physical ringdown waveform
    plt.plot(t, raw_signal * 1e21, color='lightgray', label='Raw + Noise', zorder=0)
    plt.plot(t, h_observed * 1e21, color='orange', label='Raw', zorder=5)

    plt.title('Physical data')
    plt.xlabel(r't (s)', fontsize=16)
    plt.ylabel(r'$10^{21} h$', fontsize=16)
    plt.legend(loc="upper right", fontsize=16)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.show()
