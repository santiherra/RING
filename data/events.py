import sys
from pathlib import Path

import h5py
import numpy as np
import torch

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from physics.detector import VectorisedDetectorProjector, segment_times
from physics.transforms import extrinsic_context
from physics.waveform import (M_SUN_S, read_modes, param_dim, qnm_frequencies, sample_ringdown_parameters,
                              ringdown_polarisations, fit_amplitudes)

FORMAT_VERSION = 1
NONE, REFERENCE, EXACT = 0, 1, 2
EXTRINSIC_KEYS = ('ra', 'dec', 'psi', 'gps', 'distance')


def file_modes(f):
    '''
    Generates the list of (l, m, n) tuples stored in a file, or None if the file does not store them.

    Parameters:
    - f: HDF5 data file.
    '''
    modes = f.attrs.get('modes')
    return None if modes is None else [tuple(int(v) for v in mode) for mode in modes]

def read_window(f):
    '''
    Reads the stored polarisations of a window file.

    Parameters:
    - f: HDF5 data file.

    Returns:
    - Dictionary with:
        - sample_rate: rate of sampling time data (Hz).
        - hp, hx: plus and cross polarisations (strain, shape: [n_events, window_len]).
        - t_first: time of first sample after reference time (s).
        - remnant: remnant mass and spin (shape: [n_events, 2]).
        - start: start time after reference time each criterion (s).
    '''
    return {
        'sample_rate': float(f.attrs['sample_rate']),
        'hp': f['hp'][:],
        'hx': f['hx'][:],
        't_first': f['t_first'][:],
        'remnant': f['remnant'][:],
        'start': {name: f['start'][name][:] for name in f['start']} if 'start' in f else {},
    }

class EventSet:
    def __init__(self, config, device, file_path=None, generator='qnm', parameters='fixed', fallback='prior',
                 reference_fit=True):
        '''
        Processes the events of a file, or a single injection if file_path is None, prepared for
        whitening. The parameters of each event have a truth label of type (NONE, REFERENCE or EXACT) 
        and an out-of-prior flag.

        Parameters:
        - file_path: Path to HDF5 file (None if absent).
        - config: Configuration dictionary.
        - device: torch device.
        - generator: Generator of the injection: 'qnm' or 'imr'.
        - parameters: Generation method of inference event parameters (random or fixed).
        - fallback: Extrinsic parameters of events for which not stored: 'prior' (extrinsic priors) 
        or 'fixed' (event block of configuration).
        - reference_fit: boolean indicating if amplitudes of window events get reference values from fit.
        '''
        physics = config['physics']
        self.config = config
        self.device = device
        self.fallback = fallback
        self.reference_fit = reference_fit
        self.rng = np.random.default_rng()
        self.sample_rate = physics['sample_rate']
        self.seq_len = int(physics['duration'] * self.sample_rate)
        self.n_det = len(physics['detectors'])
        self.projector = VectorisedDetectorProjector(detector_names=physics['detectors'])
        self.modes, self.amp_bounds = read_modes(config)
        self.extrinsic = None
        self.residual = None

        if file_path is None:
            self._set_injection(generator, parameters)
        else:
            self._read_file(file_path)

        priors = config['priors']
        low = np.concatenate(([priors['mass_min'], priors['spin_min']], np.repeat(self.amp_bounds[:, 0], 4)))
        high = np.concatenate(([priors['mass_max'], priors['spin_max']], np.repeat(self.amp_bounds[:, 1], 4)))
        with np.errstate(invalid='ignore'):
            self.out_of_prior = (self.truth_type > NONE) & ((self.truths < low) | (self.truths > high))

    def __len__(self):
        return len(self.truths)

    def _set_injection(self, generator, parameters):
        '''
        Sets a single injection.

        Parameters:
        - generator: waveform generator.
        - parameters: generation method of inference event parameters (random or fixed).
        '''
        if parameters not in ('fixed', 'random'):
            raise ValueError(f"Unknown injection parameters '{parameters}'. Use 'fixed' or 'random'.")
        if generator == 'imr':
            raise NotImplementedError("IMR injections need the FULL_IMR generator, which is not available yet.")
        if generator != 'qnm':
            raise ValueError(f"Unknown generator '{generator}'. Use 'qnm' or 'imr'.")

        self.representation = 'qnm'
        if parameters == 'random':
            Mf, af, amplitudes = sample_ringdown_parameters(self.config['priors'], self.amp_bounds, self.rng)
        else:
            event = self.config['event']
            Mf, af = float(event['fixed_Mf']), float(event['fixed_af'])
            amplitudes = np.asarray(event['fixed_amplitudes'], dtype=np.float64)
            if amplitudes.shape != (len(self.modes), 4):
                raise ValueError(f"fixed_amplitudes needs one row (x_p, y_p, x_c, y_c) per mode: "
                                 f"expected shape ({len(self.modes)}, 4), got {amplitudes.shape}.")
        self._set_qnm(np.concatenate(([Mf, af], amplitudes.ravel()))[None])

    def _read_file(self, file_path):
        '''
        Reads the events of a file.

        Parameters:
        - file_path: Path to HDF5 file.
        '''
        with h5py.File(file_path, 'r') as f:
            version = int(f.attrs.get('format_version', 0))
            if version > FORMAT_VERSION:
                raise ValueError(f"'{file_path}' has format version {version}, "
                                 f"newer than the supported version {FORMAT_VERSION}.")
            representation = f.attrs.get('representation', 'qnm')
            if 'extrinsic' in f:
                self.extrinsic = {key: f['extrinsic'][key][:].astype(np.float64) for key in EXTRINSIC_KEYS}

            if representation == 'qnm':
                stored = file_modes(f)
                if stored is not None and stored != self.modes:
                    raise ValueError(f"The modes in '{file_path}' {stored} differ "
                                     f"from the modes in the configuration {self.modes}.")
                self._set_qnm(f['params'][:].astype(np.float64), f['qnm'][:] if 'qnm' in f else None)
            elif representation == 'window':
                self._set_window(read_window(f))
            else:
                raise ValueError(f"Unknown representation '{representation}' in '{file_path}'.")

    def _set_qnm(self, truths, qnm_freqs=None):
        '''
        Sets the QNM parameters of each event.

        Parameters:
        - truths: Damped sinusoids parameters (shape: [n_events, param_dim]).
        - qnm_freqs: Angular frequency (rad/s) and damping rate (1/s) of each mode (shape: [n_events, n_modes, 2]).
        Computed from Mf, af if None.
        '''
        if qnm_freqs is None:
            qnm_freqs = np.array([qnm_frequencies(Mf, af, self.modes) for Mf, af in truths[:, :2]])

        self.representation = 'qnm'
        self.truths = truths
        self.truth_type = np.full(truths.shape, EXACT, dtype=np.int8)
        self.qnm = torch.tensor(qnm_freqs, dtype=torch.float32, device=self.device)
        self.amplitudes = torch.tensor(truths[:, 2:], dtype=torch.float32, device=self.device)

    def _set_window(self, window):
        '''
        Slices the stored polarisations of each event from the first sample at or after t0, and sets
        the truths.

        Parameters:
        - window: Dictionary of stored polarisations.
        '''
        start = self.config['window']['start']
        if start['criterion'] not in window['start']:
            raise ValueError(f"No start criterion '{start['criterion']}'. Available: {list(window['start'])}.")

        window_rate = window['sample_rate']
        step = int(round(window_rate / self.sample_rate))
        if step < 1 or abs(window_rate - step * self.sample_rate) > 1e-6:
            raise ValueError(f"The window sample rate {window_rate} Hz is not a multiple of {self.sample_rate} Hz.")

        remnant = np.asarray(window['remnant'], dtype=np.float64)
        offset = window['start'][start['criterion']] + float(start['delta']) * remnant[:, 0] * M_SUN_S
        t_first = np.asarray(window['t_first'], dtype=np.float64)
        first = np.ceil((offset - t_first) * window_rate - 1e-6).astype(int)
        index = first[:, None] + step * np.arange(self.seq_len)

        hp_all, hx_all = window['hp'], window['hx']
        if np.any(first < 0) or np.any(index[:, -1] >= hp_all.shape[1]):
            raise ValueError("The stored windows do not cover the segment from t0 for every event.")

        scale = float(self.config['physics']['scale'])
        rows = np.arange(len(first))[:, None]
        self.representation = 'window'
        self.hp = hp_all[rows, index].astype(np.float64) / scale
        self.hx = hx_all[rows, index].astype(np.float64) / scale
        self.tau = (t_first + first / window_rate - offset)[:, None] + np.arange(self.seq_len) / self.sample_rate

        n_events = len(first)
        self.truths = np.full((n_events, param_dim(self.modes)), np.nan)
        self.truth_type = np.full(self.truths.shape, NONE, dtype=np.int8)
        self.truths[:, :2] = remnant
        self.truth_type[:, :2] = EXACT

        if self.reference_fit:
            self.residual = np.zeros(n_events)
            for i in range(n_events):
                qnm_freqs = qnm_frequencies(remnant[i, 0], remnant[i, 1], self.modes)
                self.truths[i, 2:], self.residual[i] = fit_amplitudes(self.tau[i], self.hp[i], self.hx[i], qnm_freqs)
            self.truth_type[:, 2:] = REFERENCE

    def _extrinsic(self, i):
        '''
        Samples the extrinsic parameters of an event, either from the file, from the configuration, or from the priors.
        
        Parameters:
        - i: Event index.

        Returns:
        - ra, dec, psi, gps, distance of the event (shape: [1] each).
        '''
        if self.extrinsic is not None:
            return [self.extrinsic[key][i:i + 1] for key in EXTRINSIC_KEYS]
        if self.fallback == 'fixed':
            return [np.array([float(self.config['event'][f'fixed_{key}'])]) for key in EXTRINSIC_KEYS]
        priors = self.config['extrinsic_priors']
        return [self.rng.uniform(priors[f'{key}_min'], priors[f'{key}_max'], 1) for key in EXTRINSIC_KEYS]

    def event(self, i):
        '''
        Extracts the data of an event before whitening.

        Parameters:
        - i: Event index.

        Returns:
        - Dictionary with:
          - hp, hx: Polarisations at sample times of each detector (shape: [1, n_det, seq_len]).
          - F_plus, F_cross: Antenna patterns (shape: [1, n_det, 1]).
          - context: Context of network (shape: [1, 5 + n_det]).
          - delays: Detector time delays from geocentre (s) (shape: [n_det]).
          - first_sample: First sample of each detector after start time, in samples (shape: [n_det]).
          - extrinsic: ra, dec, psi, gps, distance (shape: [1] each).
        '''
        ra, dec, psi, gps, dist = self._extrinsic(i)
        F_p, F_c, delays = self.projector.project_batch(ra, dec, psi, gps)

        if self.representation == 'qnm':
            tau = segment_times(gps, delays, self.sample_rate, self.seq_len)
            tau_tensor = torch.tensor(tau, dtype=torch.float32, device=self.device)
            hp, hx = ringdown_polarisations(tau_tensor, self.qnm[i:i + 1], self.amplitudes[i:i + 1])
        else:
            tau = np.repeat(self.tau[i][None, None], self.n_det, axis=1)
            hp = torch.tensor(np.repeat(self.hp[i][None, None], self.n_det, axis=1), dtype=torch.float32, device=self.device)
            hx = torch.tensor(np.repeat(self.hx[i][None, None], self.n_det, axis=1), dtype=torch.float32, device=self.device)

        first_sample = tau[:, :, 0] * self.sample_rate
        context = extrinsic_context(ra, dec, psi, gps, dist, first_sample, self.config['extrinsic_priors'])

        return {
            'hp': hp,
            'hx': hx,
            'F_plus': torch.tensor(F_p.T, dtype=torch.float32, device=self.device).unsqueeze(-1),
            'F_cross': torch.tensor(F_c.T, dtype=torch.float32, device=self.device).unsqueeze(-1),
            'context': torch.tensor(context, dtype=torch.float32, device=self.device),
            'delays': delays[:, 0],
            'first_sample': first_sample[0],
            'extrinsic': (ra, dec, psi, gps, dist),
        }


''' QUICK TEST '''

if __name__ == "__main__":
    import os
    import tempfile
    from utils.parser import load_config

    config = load_config("configs/config.yaml")
    device = torch.device('cpu')
    sample_rate = config['physics']['sample_rate']
    scale = float(config['physics']['scale'])
    seq_len = int(config['physics']['duration'] * sample_rate)
    modes, amp_bounds = read_modes(config)

    # Damped sinusoid starting at reference time. Criteria: 'peak' at reference time and 'fixed' after it.
    rng = np.random.default_rng(0)
    Mf, af, amplitudes = sample_ringdown_parameters(config['priors'], amp_bounds, rng)
    qnm_freqs = torch.tensor(qnm_frequencies(Mf, af, modes)).unsqueeze(0)
    amps = torch.tensor(amplitudes.ravel()).unsqueeze(0)
    t_window = (0.3 + np.arange(2 * seq_len)) / sample_rate
    t_fixed = 5.6 / sample_rate
    hp_w, hx_w = ringdown_polarisations(torch.tensor(t_window).reshape(1, 1, -1), qnm_freqs, amps)

    path = os.path.join(tempfile.mkdtemp(), "window_test.hdf5")
    with h5py.File(path, 'w') as f:
        f.attrs['format_version'] = 1
        f.attrs['source'] = 'quick_test'
        f.attrs['representation'] = 'window'
        f.attrs['sample_rate'] = sample_rate
        f.create_dataset('hp', data=hp_w[0].numpy() * scale)
        f.create_dataset('hx', data=hx_w[0].numpy() * scale)
        f.create_dataset('t_first', data=[t_window[0]])
        f.create_dataset('remnant', data=[[Mf, af]])
        f.create_dataset('start/peak', data=[0.0])
        f.create_dataset('start/fixed', data=[t_fixed])

    # Start at reference time: fit recovers injected amplitudes
    config['window']['start'] = {'criterion': 'peak', 'delta': 0.0}
    events = EventSet(config, device, file_path=path, fallback='fixed')
    print(f"peak: first sample {events.event(0)['first_sample'][0]:.3f} samples after t0 (expected 0.300). "
          f"Max error of the reference amplitudes: {np.max(np.abs(events.truths[0, 2:] - amplitudes.ravel())):.2e}")

    # Slice matches waveform at sample times
    config['window']['start'] = {'criterion': 'fixed', 'delta': 0.0}
    events = EventSet(config, device, file_path=path, fallback='fixed')
    hp_true, _ = ringdown_polarisations(torch.tensor(t_fixed + events.tau[0]).reshape(1, 1, -1), qnm_freqs, amps)
    print(f"fixed: first sample {events.event(0)['first_sample'][0]:.3f} samples after t0 (expected 0.700). "
          f"Max difference with the waveform: {np.max(np.abs(events.hp[0] - hp_true[0, 0].numpy())):.2e}. "
          f"Fit residual: {events.residual[0]:.2e}")
    print(f"Truth types: {events.truth_type[0]}. Out of prior: {events.out_of_prior[0]}")
    os.remove(path)

    # Single random injection
    for parameters in ('fixed', 'random'):
        events = EventSet(config, device, parameters=parameters, fallback='fixed')
        event = events.event(0)
        print(f"QNM {parameters} injection: truths {np.round(events.truths[0], 3)}, "
              f"first samples {np.round(event['first_sample'], 3)}")
    try:
        EventSet(config, device, generator='imr', fallback='fixed')
    except NotImplementedError as error:
        print(f"IMR injection: {error}")
