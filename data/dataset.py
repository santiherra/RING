import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import torch
from torch.utils.data import Dataset
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.parser import load_config
from physics.waveform import read_modes

class RingdownDataset(Dataset):
    def __init__(self, num_samples, file_path=None, config=None, config_path="configs/config.yaml", dataset_type="train"):
        '''
        Reads ringdown parameters and QNM frequencies from an HDF5 file for training, validation or
        performance diagnostics. The modes of the file must match the modes of the configuration.

        Parameters:
        - num_samples: Number of samples to generate in dataset.
        - file_path: Optional path to save dataset HDF5 file. If None, will use default paths based on dataset_type.
        - config: Optional configuration dictionary. If None, will load from config_path.
        - config_path: Path to YAML configuration file (default: "configs/config.yaml")
        '''
        # Load configuration dictionary
        if config is None:
            config = load_config(config_path)
        self.config = config
        self.modes, _ = read_modes(config)

        if file_path is None:
            file_path = os.path.join(project_root, config['data'][f'{dataset_type}_file'])
        self.file_path = file_path

        self.file = None
        with h5py.File(self.file_path, 'r') as f:
            method = f.attrs.get('representation', 'qnm')
            if method != 'qnm':
                raise ValueError(f"'{self.file_path}' holds '{method}' events. "
                                 f"Training needs damped sinusoids ('qnm').")
            if 'qnm' not in f:
                raise ValueError(f"'{self.file_path}' has no QNM frequencies. "
                                 f"Regenerate it with data/generate_dataset.py.")
            self.length = min(num_samples, len(f['params']))
            file_modes = f.attrs.get('modes')

        if file_modes is not None:
            file_modes = [tuple(int(v) for v in mode) for mode in file_modes]
            if file_modes != self.modes:
                raise ValueError(f"The modes in '{self.file_path}' {file_modes} differ "
                                 f"from the modes in the configuration {self.modes}.")
            
    def __len__(self):
        '''
        Returns the number of samples in dataset.
        '''
        return self.length

    def __getitem__(self, idx):
        '''
        Returns a sample of the dataset with the QNM frequencies and the intrinsic parameters of a ringdown.

        Parameters:
        - idx: Sample index.

        Returns:
        - qnm_tensor: Angular frequency (rad/s) and damping rate (1/s) of each mode (shape: [n_modes, 2])
        - params_tensor: Intrinsic parameters [Mf, af, (x_p, y_p, x_c, y_c) of each mode] (shape: [param_dim])
        '''
        if self.file is None:
            self.file = h5py.File(self.file_path, 'r')

        qnm_tensor = torch.tensor(self.file['qnm'][idx], dtype=torch.float32)
        params_tensor = torch.tensor(self.file['params'][idx], dtype=torch.float32)

        return qnm_tensor, params_tensor


''' QUICK TEST '''

if __name__ == "__main__":
    dataset = RingdownDataset(num_samples=10)
    qnm_freqs, params = dataset[0]
    print(f"Samples: {len(dataset)}")
    print(f"QNM tensor shape: {qnm_freqs.shape}")
    print(f"Parameters tensor shape: {params.shape}")
    print(f"True Remnant Mass: {params[0]:.2f} Solar Masses")
    print("Dataset successfully configured via configs/config.yaml.")
