import os
import sys
import time
import h5py
import numpy as np
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from physics.waveform import qnm_frequencies, read_modes, sample_ringdown_parameters, param_dim
from utils.parser import load_config
import argparse

def generate_hdf5_dataset(output_file, num_samples, config):
    '''
    Generates a clean dataset of ringdown parameters and QNM frequencies and saves to HDF5.

    Params:
    - output_file: Path to store HDF5 file.
    - num_samples: Number of samples to generate.
    - config: Configuration dictionary containing physics parameters.
    '''
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    modes, amp_bounds = read_modes(config)
    rng = np.random.default_rng()

    print(f"Creating HDF5 file at: {output_file}")
    t0 = time.time()

    params = np.zeros((num_samples, param_dim(modes)))
    qnm_freqs = np.zeros((num_samples, len(modes), 2))

    for i in range(num_samples):
        Mf, af, amplitudes = sample_ringdown_parameters(config['priors'], amp_bounds, rng)
        params[i] = np.concatenate(([Mf, af], amplitudes.ravel()))
        qnm_freqs[i] = qnm_frequencies(Mf, af, modes)

        if (i + 1) % 5000 == 0 or (i + 1) == num_samples:
            print(f"Generated [{i + 1}/{num_samples}] waveforms.")

    with h5py.File(output_file, 'w') as f:
        f.create_dataset('params', data=params.astype(np.float32))
        f.create_dataset('qnm', data=qnm_freqs)
        f.attrs['format_version'] = 1
        f.attrs['source'] = 'ring'
        f.attrs['representation'] = 'qnm'
        f.attrs['sample_rate'] = config['physics']['sample_rate']
        f.attrs['modes'] = np.array(modes)

    print(f"Dataset generated in {time.time() - t0:.2f} s.\n")


''' QUICK TEST '''

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate HDF5 datasets.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(os.path.join(project_root, args.config))

    train_file = os.path.join(project_root, cfg['data']['train_file'])
    val_file = os.path.join(project_root, cfg['data']['val_file'])
    test_file = os.path.join(project_root, cfg['data']['test_file'])

    num_train = cfg['training']['num_train_samples']
    num_val = cfg['training']['num_val_samples']
    num_test = cfg['diagnostics']['pp_plot']['num_test_events']

    generate_hdf5_dataset(train_file, num_train, cfg)
    generate_hdf5_dataset(val_file, num_val, cfg)
    generate_hdf5_dataset(test_file, num_test, cfg)
