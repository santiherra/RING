import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import corner 
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.flow import RingdownPosterior
from data.dataset import RingdownDataset
from physics.detector import VectorisedDetectorProjector, segment_times
from physics.transforms import get_gpu_noise_and_whiten
from physics.waveform import read_modes, param_dim, param_labels, polar_param_labels, ringdown_polarisations
from physics.whitening import Whitener
from utils.parser import load_config
import argparse
import time

def cart_to_polar(x_p, y_p, x_c, y_c):
    '''
    Converts the Cartesian amplitudes of a mode into amplitude, ellipticity and angles.

    Parameters:
    - x_p, y_p, x_c, y_c: Cartesian amplitudes.

    Returns:
    - Polar parameters: A, eps, theta, phi.
    '''
    term1 = np.sqrt((x_p + y_c)**2 + (x_c - y_p)**2)
    term2 = np.sqrt((x_p - y_c)**2 + (x_c + y_p)**2)
    A = 0.5 * (term1 + term2)
    denom = term1 + term2
    eps = np.where(denom > 0, (term1 - term2) / denom, 0.0)
    theta = -0.5 * (np.arctan2(-x_c + y_p, y_c + x_p) + np.arctan2(-x_c - y_p, -y_c + x_p))
    phi = 0.5 * (np.arctan2(-x_c + y_p, y_c + x_p) - np.arctan2(-x_c - y_p, -y_c + x_p))
    return A, eps, theta, phi


def run_inference():
    '''
    Loads a trained RingdownPosterior model and performs inference on a single test waveform.
    Generates posterior samples and plots the results against the true parameters.
    '''

    # Load configuration
    parser = argparse.ArgumentParser(description="Run inference on a generated waveform.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", 
                        help="Path to the configuration file relative to project root.")
    args = parser.parse_args()

    config_path = os.path.join(project_root, args.config)
    print(f"Loading configuration from: {config_path}")
    config = load_config(config_path)
    
    save_path = os.path.join(project_root, config['training']['save_dir'])
    print(f"Looking for model at:  {save_path}")

    # Device configuration. Search for CUDA, then MPS, else CPU.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    print(f"Loading model on {device} from {save_path}...")

    # Load the trained network using the architecture settings from config
    sample_rate = config['physics']['sample_rate']
    seq_len = int(config['physics']['duration'] * config['physics']['sample_rate'])

    detector_names = config['physics']['detectors']
    config['model']['embedding_net']['in_channels'] = len(detector_names)
    config['model']['extrinsic_mlp']['in_features'] = 5 + len(detector_names)
    modes, _ = read_modes(config)
    config['model']['param_dim'] = param_dim(modes)

    model = RingdownPosterior(
        sequence_length=seq_len,
        model_config=config['model']
    ).float().to(device)

    try:
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    except FileNotFoundError:
        print(f"Error: '{save_path}' not found.")
        return
        
    model.eval()

    # Generate a single test waveform
    print("Generating a test waveform...")
    t0_data = time.time()
    dataset = RingdownDataset(num_samples=1, config=config, dataset_type='inference')
    
    qnm_tensor, params_tensor = dataset[0]

    qnm_tensor = qnm_tensor.unsqueeze(0).to(device)
    params_tensor = params_tensor.unsqueeze(0).to(device)
    true_params = params_tensor[0].cpu().numpy()

    # Load projector and target event parameters
    projector = VectorisedDetectorProjector(detector_names=detector_names)
    whitener = Whitener(config, device)

    ra = np.array([config['event']['fixed_ra']])
    dec = np.array([config['event']['fixed_dec']])
    psi = np.array([config['event']['fixed_psi']])
    gps = np.array([config['event']['fixed_gps']])
    dist = np.array([config['event']['fixed_distance']])

    F_p, F_c, delays = projector.project_batch(ra, dec, psi, gps)
    tau = segment_times(gps, delays, sample_rate, seq_len)

    F_plus = torch.tensor(F_p.T, dtype=torch.float32, device=device).unsqueeze(-1)
    F_cross = torch.tensor(F_c.T, dtype=torch.float32, device=device).unsqueeze(-1)

    for i, name in enumerate(detector_names):
        print(f"{name}: start time t0 {delays[i, 0] * 1e3:+.4f} ms, first sample "
              f"{tau[0, i, 0] * sample_rate:.3f} samples after it")
    
    # Normalise extrinsic parameters to [0, 1].
    ext_priors = config['extrinsic_priors']
    ra_norm = (ra - ext_priors['ra_min']) / (ext_priors['ra_max'] - ext_priors['ra_min'] + 1e-8)
    dec_norm = (dec - ext_priors['dec_min']) / (ext_priors['dec_max'] - ext_priors['dec_min'] + 1e-8)
    psi_norm = (psi - ext_priors['psi_min']) / (ext_priors['psi_max'] - ext_priors['psi_min'] + 1e-8)
    gps_norm = (gps - ext_priors['gps_min']) / (ext_priors['gps_max'] - ext_priors['gps_min'] + 1e-8)
    dist_norm = (dist - ext_priors['distance_min']) / (ext_priors['distance_max'] - ext_priors['distance_min'] + 1e-8)
    
    extrinsic_params = torch.tensor(np.column_stack((ra_norm, dec_norm, psi_norm, gps_norm, dist_norm, tau[:, :, 0] * sample_rate)), dtype=torch.float32, device=device)

    # Polarisations evaluated at sample times of each detector
    tau = torch.tensor(tau, dtype=torch.float32, device=device)
    hp_tensor, hx_tensor = ringdown_polarisations(tau, qnm_tensor, params_tensor[:, 2:])

    signal_tensor, snr = get_gpu_noise_and_whiten(hp_tensor, hx_tensor, F_plus, F_cross, whitener)

    print(f"Test waveform generated in {time.time() - t0_data:.2f} s. True optimal SNR: {snr.item():.2f}")

    # Generate posterior samples
    print("Running statistical inference...")
    num_samples = config.get('inference', {}).get('num_samples', 2000)

    t0_inf = time.time()
    with torch.no_grad():
        samples = model.sample(signal_tensor, extrinsic_params, num_samples=num_samples)
    print(f"Generated {num_samples} posterior samples in {time.time() - t0_inf:.2f} s.")

    samples = samples.squeeze(0).cpu().numpy()

    # Cartesian corner plot
    ext_str = rf"$\alpha$: {ra[0]:.2f}, $\delta$: {dec[0]:.2f}, $\psi$: {psi[0]:.2f}, $d_L$: {dist[0]:.0f} Mpc"

    labels_cart = param_labels(modes)

    fig_cart = corner.corner(
        samples, 
        truths=true_params,
        labels=labels_cart,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 11},
        color='royalblue',
        truth_color='red'
    )
    fig_cart.suptitle(f"Corner plot, cartesian parameters (Injected SNR: {snr.item():.1f})\n{ext_str}", fontsize=16)
    plt.show()

    # Polar corner plot, mode by mode
    samples_polar = samples.copy()
    true_polar = true_params.copy()
    for k in range(len(modes)):
        cols = slice(2 + 4 * k, 6 + 4 * k)
        samples_polar[:, cols] = np.column_stack(cart_to_polar(*samples[:, cols].T))
        true_polar[cols] = cart_to_polar(*true_params[cols])

    labels_polar = polar_param_labels(modes)

    fig_polar = corner.corner(
        samples_polar,
        truths=true_polar,
        labels=labels_polar,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 11},
        color='seagreen',
        truth_color='red'
    )
    fig_polar.suptitle(f"Corner plot, polar parameters (Injected SNR: {snr.item():.1f})\n{ext_str}", fontsize=16)
    plt.show()


''' QUICK TEST '''

if __name__ == "__main__":
    run_inference()
    