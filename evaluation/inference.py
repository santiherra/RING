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
from data.events import EventSet, NONE, REFERENCE, EXACT
from physics.transforms import get_gpu_noise_and_whiten
from physics.waveform import read_modes, param_dim, param_labels, polar_param_labels
from physics.whitening import Whitener
from utils.parser import load_config
import argparse
import time

TYPE_NAMES = {NONE: 'none', REFERENCE: 'reference', EXACT: 'exact'}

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

def overplot_truths(fig, truths, truth_type, out_of_prior):
    '''
    Draws the "true" values of the parameters on a corner plot: exact in red.

    Parameters:
    - fig: Corner figure.
    - truths: Truth labels each parameter.
    - truth_type: Type each truth label (NONE, REFERENCE or EXACT).
    - out_of_prior: boolean indicating if truth label lies outside prior.
    '''
    for color, mask in (('red', (truth_type == EXACT) & ~out_of_prior),
                        ('purple', (truth_type == REFERENCE) & ~out_of_prior),
                        ('black', (truth_type > NONE) & out_of_prior)):
        if mask.any():
            corner.overplot_lines(fig, [value if keep else None for value, keep in zip(truths, mask)], color=color)

def run_inference():
    '''
    Loads a trained RingdownPosterior model and performs inference on a single event, injection or file.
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

    # Load trained network using architecture settings from config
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

    # Single event. Extrinsic parameters from the event block if not stored in file
    t0_data = time.time()
    inference_cfg = config['inference']
    source = inference_cfg.get('source', 'injection')
    reference_fit = inference_cfg.get('reference_fit', True)
    if source == 'injection':
        generator = inference_cfg.get('generator', 'qnm')
        parameters = inference_cfg.get('parameters', 'fixed')
        print(f"Generating a {generator.upper()} injection with {parameters} parameters...")
        index = 0
        events = EventSet(config, device, generator=generator, parameters=parameters,
                          fallback='fixed', reference_fit=reference_fit)
    elif source == 'file':
        index = inference_cfg.get('index', 0)
        inference_file = os.path.join(project_root, inference_cfg['file'])
        print(f"Loading event {index} from '{inference_file}'...")
        events = EventSet(config, device, file_path=inference_file, fallback='fixed', reference_fit=reference_fit)
    else:
        raise ValueError(f"Unknown inference source '{source}'. Use 'injection' or 'file'.")

    event = events.event(index)
    truths = events.truths[index]
    truth_type = events.truth_type[index]
    out_of_prior = events.out_of_prior[index]
    ra, dec, psi, gps, dist = event['extrinsic']

    for i, name in enumerate(detector_names):
        print(f"{name}: start time t0 {event['delays'][i] * 1e3:+.4f} ms, first sample "
              f"{event['first_sample'][i]:.3f} samples after it")

    whitener = Whitener(config, device)
    signal_tensor, snr = get_gpu_noise_and_whiten(event['hp'], event['hx'], event['F_plus'], event['F_cross'], whitener)

    print(f"Test waveform generated in {time.time() - t0_data:.2f} s. True optimal SNR: {snr.item():.2f}")

    labels_cart = param_labels(modes)
    print("Truths:")
    for name, value, kind, outside in zip(labels_cart, truths, truth_type, out_of_prior):
        print(f"  {name.strip('$')}: {value:.4f} ({TYPE_NAMES[kind]}{', out of prior' if outside else ''})")
    if events.residual is not None:
        print(f"Reference fit: relative residual {events.residual[index]:.2e}")

    # Generate posterior samples
    print("Running statistical inference...")
    num_samples = config.get('inference', {}).get('num_samples', 2000)

    t0_inf = time.time()
    with torch.no_grad():
        samples = model.sample(signal_tensor, event['context'], num_samples=num_samples)
    print(f"Generated {num_samples} posterior samples in {time.time() - t0_inf:.2f} s.")

    samples = samples.squeeze(0).cpu().numpy()

    # Cartesian corner plot
    ext_str = rf"$\alpha$: {ra[0]:.2f}, $\delta$: {dec[0]:.2f}, $\psi$: {psi[0]:.2f}, $d_L$: {dist[0]:.0f} Mpc"

    fig_cart = corner.corner(
        samples,
        labels=labels_cart,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 11},
        color='royalblue',
    )
    overplot_truths(fig_cart, truths, truth_type, out_of_prior)
    fig_cart.suptitle(f"Corner plot, cartesian parameters (Injected SNR: {snr.item():.1f})\n{ext_str}", fontsize=16)
    plt.show()

    # Polar corner plot
    samples_polar = samples.copy()
    truths_polar = truths.copy()
    type_polar = truth_type.copy()
    out_polar = out_of_prior.copy()
    for k in range(len(modes)):
        cols = slice(2 + 4 * k, 6 + 4 * k)
        samples_polar[:, cols] = np.column_stack(cart_to_polar(*samples[:, cols].T))
        if np.all(truth_type[cols] > NONE):
            truths_polar[cols] = cart_to_polar(*truths[cols])
            type_polar[cols] = truth_type[cols].min()
            out_polar[cols] = out_of_prior[cols].any()
        else:
            type_polar[cols] = NONE

    labels_polar = polar_param_labels(modes)

    fig_polar = corner.corner(
        samples_polar,
        labels=labels_polar,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 11},
        color='seagreen',
    )
    overplot_truths(fig_polar, truths_polar, type_polar, out_polar)
    fig_polar.suptitle(f"Corner plot, polar parameters (Injected SNR: {snr.item():.1f})\n{ext_str}", fontsize=16)
    plt.show()


''' QUICK TEST '''

if __name__ == "__main__":
    run_inference()
    