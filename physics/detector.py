import logging

import numpy as np
import bilby

logging.getLogger('bilby').setLevel(logging.WARNING)

def get_psd(name):
    '''
    Design power spectral density of a detector.

    Parameters:
    - name: Detector name.

    Returns:
    - bilby PowerSpectralDensity: AdVirgo for V1, aLIGO otherwise.
    '''
    if name == 'V1':
        return bilby.gw.detector.PowerSpectralDensity.from_advanced_virgo()
    return bilby.gw.detector.PowerSpectralDensity.from_aligo()

class VectorisedDetectorProjector:
    def __init__(self, detector_names):
        '''
        Vectorises Bilby interferometers to compute antenna patterns and time delays.

        Parameters:
        - detector_names: List of detector names.
        '''
        self.detector_names = detector_names
        self.interferometers = [bilby.gw.detector.get_empty_interferometer(name) for name in detector_names]

    def project_batch(self, ra, dec, psi, gps_time):
        '''
        Applies the antenna patterns and time delays from the geocentre for a batch.

        Parameters:
        - ra: Right ascension (rad)
        - dec: Declination angle (rad)
        - psi: Polarisation angle (rad)
        - gps_time: GPS time (s)

        Returns:
        - F_plus: Plus-polarisation antenna function (shape: [n_detectors, batch_size])
        - F_cross: Cross-polarisation antenna function (shape: [n_detectors, batch_size])
        - time_delays: Time delays from geocentre (shape: [n_detectors, batch_size])
        '''
        batch_size = len(ra)
        n_det = len(self.detector_names)

        F_plus = np.zeros((n_det, batch_size), dtype=np.float32)
        F_cross = np.zeros((n_det, batch_size), dtype=np.float32)
        time_delays = np.zeros((n_det, batch_size), dtype=np.float64)

        for i, det in enumerate(self.interferometers):
            for j in range(batch_size):
                F_plus[i, j] = det.antenna_response(ra[j], dec[j], gps_time[j], psi[j], 'plus')
                F_cross[i, j] = det.antenna_response(ra[j], dec[j], gps_time[j], psi[j], 'cross')
                time_delays[i, j] = det.time_delay_from_geocenter(ra[j], dec[j], gps_time[j])

        return F_plus, F_cross, time_delays

def segment_times(t0, time_delays, sample_rate, seq_len):
    '''
    Times of the samples of each detector, measured from its start time t0 plus delay. The samples
    lie on the GPS grid (multiples of 1/sample_rate) and the segment of each detector begins at
    the first sample at or after its start time.

    Parameters:
    - t0: Reference start time at geocentre, GPS (s) (shape: [batch_size]).
    - time_delays: Time delays from geocentre (s) (shape: [n_det, batch_size]).
    - sample_rate: Sampling rate (Hz).
    - seq_len: Segment number of samples.

    Returns:
    - tau: Times after start time of each detector (s) (shape: [batch_size, n_det, seq_len]).
    '''
    start = (np.asarray(t0, dtype=np.float64) + time_delays) * sample_rate
    tau_first = (np.ceil(start) - start).T / sample_rate
    return tau_first[:, :, None] + np.arange(seq_len) / sample_rate


''' QUICK TEST '''

if __name__ == "__main__":
    sample_rate, seq_len = 4096, 256
    gps = np.array([1420950000.0, 1420950001.0])

    detectorprojector = VectorisedDetectorProjector(detector_names=["H1", "L1"])
    F_p, F_c, delays = detectorprojector.project_batch(
        ra=np.array([1.5, 2.0]),
        dec=np.array([-0.5, 0.0]),
        psi=np.array([0.8, 1.0]),
        gps_time=gps
    )
    tau = segment_times(gps, delays, sample_rate, seq_len)
    print(f"F_plus shape: {F_p.shape}, F_cross shape: {F_c.shape}, time_delays shape: {delays.shape}, "
          f"tau shape: {tau.shape}")

    for i, name in enumerate(detectorprojector.detector_names):
        print(f"{name}: start time t0 {delays[i, 0] * 1e3:+.4f} ms, first sample "
              f"{tau[0, i, 0] * sample_rate:.3f} samples after it")
    