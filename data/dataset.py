import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.parser import load_config
from physics.waveform import qnm_frequencies, read_modes, sample_ringdown_parameters

class RingdownDataset(Dataset):
    def __init__(self, num_samples, file_path=None, config=None, config_path="configs/config.yaml", dataset_type="train"):
        '''
        Reads ringdown parameters and QNM frequencies from an HDF5 file for training, validation or
        performance diagnostics, or draws a single injection for inference of an event. The modes of
        the file must match the modes of the configuration.

        Parameters:
        - num_samples: Number of samples to generate in dataset.
        - file_path: Optional path to save dataset HDF5 file. If None, will use default paths based on dataset_type.
        - config: Optional configuration dictionary. If None, will load from config_path.
        - config_path: Path to YAML configuration file (default: "configs/config.yaml")

        Returns:
        - Dataset HDF5 file or single injection object with specified parameters and configuration.
        '''

        self.num_samples = num_samples
        self.dataset_type = dataset_type
        
        # Load configuration dictionary
        if config is None:
            config = load_config(config_path)
        self.config = config
        self.modes, self.amp_bounds = read_modes(config)

        if self.dataset_type == "inference":
            self._generate_inference_data()
        else:
            if file_path is None:
                if dataset_type == "train":
                    self.file_path = os.path.join(project_root, config['data']['train_file'])
                elif dataset_type == "val":
                    self.file_path = os.path.join(project_root, config['data']['val_file'])
                else:
                    self.file_path = os.path.join(project_root, config['data']['test_file'])
            else:
                self.file_path = file_path

            self.file = None
            with h5py.File(self.file_path, 'r') as f:
                self.length = len(f['params'])
                file_modes = f.attrs.get('modes')
                if 'qnm' not in f:
                    raise ValueError(f"'{self.file_path}' has no QNM frequencies. "
                                     f"Regenerate it with data/generate_dataset.py.")

            if file_modes is not None:
                file_modes = [tuple(int(v) for v in mode) for mode in file_modes]
                if file_modes != self.modes:
                    raise ValueError(f"The modes in '{self.file_path}' {file_modes} differ "
                                     f"from the modes in the configuration {self.modes}.")

    def _generate_inference_data(self):
        '''
        Generates a single injection for event inference.
        '''
        rng = np.random.default_rng()
        Mf, af, amplitudes = sample_ringdown_parameters(self.config['priors'], self.amp_bounds, rng)

        params = np.concatenate(([Mf, af], amplitudes.ravel()))

        self.inf_qnm = torch.tensor(qnm_frequencies(Mf, af, self.modes), dtype=torch.float32)
        self.inf_params = torch.tensor(params, dtype=torch.float32)

    def __len__(self):
        '''
        Returns:
        - Training/validation/testing: number of samples in dataset.
        - Inference: number of samples to generate.
        '''
        if self.dataset_type == "inference":
            return self.num_samples
        return self.length

    def __getitem__(self, idx):
        '''
        Returns a sample of the dataset: the QNM frequencies and the intrinsic parameters of a ringdown.

        Parameters:
        - idx: Sample index.

        Returns:
        - qnm_tensor: Angular frequency (rad/s) and damping rate (1/s) of each mode (shape: [n_modes, 2])
        - params_tensor: Intrinsic parameters [Mf, af, (x_p, y_p, x_c, y_c) of each mode] (shape: [param_dim])
        '''
        if self.dataset_type == "inference":
            return self.inf_qnm, self.inf_params
        
        if self.file is None:
            self.file = h5py.File(self.file_path, 'r')

        qnm_tensor = torch.tensor(self.file['qnm'][idx], dtype=torch.float32)
        params_tensor = torch.tensor(self.file['params'][idx], dtype=torch.float32)

        return qnm_tensor, params_tensor


''' QUICK TEST '''

if __name__ == "__main__":
    dataset = RingdownDataset(num_samples=10)
    qnm_freqs, params = dataset[0]
    print(f"QNM tensor shape: {qnm_freqs.shape}")
    print(f"Parameters tensor shape: {params.shape}")
    print(f"True Remnant Mass: {params[0]:.2f} Solar Masses")
    print("Dataset successfully configured via configs/config.yaml.")
