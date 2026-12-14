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
from physics.waveform import generate_ringdown, read_modes, sample_ringdown_parameters

class RingdownDataset(Dataset):
    def __init__(self, num_samples, file_path=None, config=None, config_path="configs/config.yaml", dataset_type="train"):
        '''
        Reads clean ringdown waveforms from an HDF5 file for training, validation or performance
        diagnostics, or generates a single injection for inference of an event. The modes of the
        file must match the modes of the configuration.

        Parameters:
        - num_samples: Number of samples to generate in dataset.
        - file_path: Optional path to save HDF5 file dataset . If None, will use default paths based on dataset_type.
        - config: Optional configuration dictionary. If None, will load from config_path.
        - config_path: Path to YAML configuration file (default: "configs/config.yaml")

        Returns:
        - Saves dataset HDF5 file or single injection object with specified parameters and configuration.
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

            if file_modes is not None:
                file_modes = [tuple(int(v) for v in mode) for mode in file_modes]
                if file_modes != self.modes:
                    raise ValueError(f"The modes in '{self.file_path}' {file_modes} differ "
                                     f"from the modes in the configuration {self.modes}.")

    def _generate_inference_data(self):
        '''
        Generates a single injection for event inference.
        '''
        scale = float(self.config['physics']['scale'])
        rng = np.random.default_rng()
        Mf, af, amplitudes = sample_ringdown_parameters(self.config['priors'], self.amp_bounds, rng)

        _, hp, hx = generate_ringdown(
            Mf=Mf, af=af, amplitudes=amplitudes * scale, modes=self.modes,
            sample_rate=self.config['physics']['sample_rate'], duration=self.config['physics']['duration']
        )

        params = np.concatenate(([Mf, af], amplitudes.ravel()))

        self.inf_hp = torch.tensor(hp, dtype=torch.float32)
        self.inf_hx = torch.tensor(hx, dtype=torch.float32)
        self.inf_params = torch.tensor(params, dtype=torch.float32)

    def __len__(self):
        '''
        Returns:
        - Training/validation/testing: number of samples in the dataset.
        - Inference: number of samples to generate.
        '''
        if self.dataset_type == "inference":
            return self.num_samples
        return self.length

    def __getitem__(self, idx):
        '''
        Generates a sample of the dataset, consisting of a noisy ringdown waveform
        and its corresponding intrinsic parameters.

        Parameters:
        - idx: Index of sample to generate.

        Returns:
        - Training/validation/testing:
          - signal_tensor: PyTorch tensor of noisy ringdown signal (shape: [1, num_samples])
          - params_tensor: PyTorch tensor of intrinsic parameters
                           (shape: [param_dim], containing [Mf, af, (x_p, y_p, x_c, y_c) of each mode])
        - Inference:
            - inf_hp: plus polarisation waveform tensor (shape: [num_samples])
            - inf_hx: cross polarisation waveform tensor (shape: [num_samples])
            - inf_params: intrinsic parameters tensor (shape: [param_dim])
        '''
        if self.dataset_type == "inference":
            return self.inf_hp, self.inf_hx, self.inf_params
        
        if self.file is None:
            self.file = h5py.File(self.file_path, 'r')

        hp = self.file['hp'][idx]
        hx = self.file['hx'][idx]
        params = self.file['params'][idx]

        hp_tensor = torch.tensor(hp, dtype=torch.float32)
        hx_tensor = torch.tensor(hx, dtype=torch.float32)
        params_tensor = torch.tensor(params, dtype=torch.float32)

        return hp_tensor, hx_tensor, params_tensor


''' QUICK TEST '''

if __name__ == "__main__":
    dataset = RingdownDataset(num_samples=10)
    hp, hx, params = dataset[0]
    print(f"hp tensor shape: {hp.shape}")
    print(f"hx tensor shape: {hx.shape}")
    print(f"Parameters tensor shape: {params.shape}")
    print(f"True Remnant Mass: {params[0]:.2f} Solar Masses")
    print("Dataset successfully configured via configs/config.yaml.")
