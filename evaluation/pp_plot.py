import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, ks_1samp, uniform
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)

if project_root not in sys.path:
    sys.path.insert(0, project_root)    

from models.flow import RingdownPosterior
from data.dataset import RingdownDataset
from physics.transforms import get_gpu_noise_and_whiten
from physics.detector import VectorisedDetectorProjector, segment_times
from physics.waveform import read_modes, param_dim, param_labels, ringdown_polarisations
from physics.whitening import Whitener
from utils.parser import load_config
import argparse
import time

def run_pp_analysis():
    '''
    Run P-P plot analysis for the RingdownPosterior model over a set of test events.
    '''
    # Load configuration
    parser = argparse.ArgumentParser(description="Run P-P Plot Calibration.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", 
                        help="Path to the configuration file relative to project root.")
    args = parser.parse_args()

    config_path = os.path.join(project_root, args.config)
    print(f"Loading configuration from: {config_path}")
    config = load_config(config_path)

    pp_config = config.get('diagnostics', {}).get('pp_plot', {})
    num_test_events = pp_config.get('num_test_events', 1000)
    num_samples_per_event = pp_config.get('num_samples_per_event', 10000)
    ext_priors = config['extrinsic_priors']
    
    save_path = os.path.join(project_root, config['training']['save_dir'])
    diagnostics_dir = os.path.join(project_root, "diagnostics")
    os.makedirs(diagnostics_dir, exist_ok=True)

    # Device configuration. Search for CUDA, then MPS, else CPU.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    print(f"Running P-P plot analysis on {device}\n")

    # Load model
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
        print(f"Error: '{save_path}' not found. Please run train.py first.")
        return
        
    model.eval()

    # Test dataset
    print(f"Loading test dataset: {num_test_events} waveforms...")
    t0_data = time.time()
    test_dataset = RingdownDataset(num_samples=num_test_events, config=config, dataset_type='test')
    print(f"Test waveforms loaded in {time.time() - t0_data:.2f} s.")

    projector = VectorisedDetectorProjector(detector_names=detector_names)
    whitener = Whitener(config, device)
    
    # Target parameter names
    param_names = param_labels(modes)
    num_params = len(param_names)
    
    # Matrix of percentile ranks: shape [num_test_events, num_params]
    checkpoint_path = os.path.join(diagnostics_dir, "pp_checkpoint.npz")
    percentiles = np.zeros((num_test_events, num_params))
    start_event = 0

    if os.path.exists(checkpoint_path):
        print(f"Found checkpoint. Resuming P-P plot...")
        chkpt = np.load(checkpoint_path)
        percentiles = chkpt['percentiles']
        start_event = chkpt['last_event'] + 1
        print(f"Resuming from event [{start_event + 1}/{num_test_events}]...")

    max_runtime = pp_config.get('max_runtime_minutes', float('inf')) * 60
    global_start_time = time.time()
    batch_start_time = time.time()

    # Loop over all test events
    print("Evaluating posteriors...\n")
    try:
        for i in range(start_event, num_test_events):
            qnm_tensor, params_tensor = test_dataset[i]

            qnm_tensor = qnm_tensor.unsqueeze(0).to(device)
            true_params = params_tensor.numpy()
            params_tensor = params_tensor.unsqueeze(0).to(device)

            # Randomise sky location and distance
            ra = np.random.uniform(ext_priors['ra_min'], ext_priors['ra_max'], 1)
            dec = np.random.uniform(ext_priors['dec_min'], ext_priors['dec_max'], 1)
            psi = np.random.uniform(ext_priors['psi_min'], ext_priors['psi_max'], 1)
            gps = np.random.uniform(ext_priors['gps_min'], ext_priors['gps_max'], 1)
            dist = np.random.uniform(ext_priors['distance_min'], ext_priors['distance_max'], 1)

            F_p, F_c, delays = projector.project_batch(ra, dec, psi, gps)
            tau = segment_times(gps, delays, sample_rate, seq_len)
            
            F_plus = torch.tensor(F_p.T, dtype=torch.float32, device=device).unsqueeze(-1)
            F_cross = torch.tensor(F_c.T, dtype=torch.float32, device=device).unsqueeze(-1)
            
            # Normalise extrinsic parameters to [0, 1].
            ra_norm = (ra - ext_priors['ra_min']) / (ext_priors['ra_max'] - ext_priors['ra_min'] + 1e-8)
            dec_norm = (dec - ext_priors['dec_min']) / (ext_priors['dec_max'] - ext_priors['dec_min'] + 1e-8)
            psi_norm = (psi - ext_priors['psi_min']) / (ext_priors['psi_max'] - ext_priors['psi_min'] + 1e-8)
            gps_norm = (gps - ext_priors['gps_min']) / (ext_priors['gps_max'] - ext_priors['gps_min'] + 1e-8)
            dist_norm = (dist - ext_priors['distance_min']) / (ext_priors['distance_max'] - ext_priors['distance_min'] + 1e-8)
            
            extrinsic_params = torch.tensor(np.column_stack((ra_norm, dec_norm, psi_norm, gps_norm, dist_norm, tau[:, :, 0] * sample_rate)), dtype=torch.float32, device=device)

            # Polarisations evaluated at the sample times of each detector
            tau = torch.tensor(tau, dtype=torch.float32, device=device)
            hp_tensor, hx_tensor = ringdown_polarisations(tau, qnm_tensor, params_tensor[:, 2:])

            signal_tensor, _ = get_gpu_noise_and_whiten(hp_tensor, hx_tensor, F_plus, F_cross, whitener)
    
            with torch.no_grad():
                samples = model.sample(signal_tensor, extrinsic_params, num_samples=num_samples_per_event)
                samples = samples.squeeze(0).cpu().numpy()
    
            for j in range(num_params):
                rank = np.sum(samples[:, j] <= true_params[j]) / num_samples_per_event
                percentiles[i, j] = rank
            
            np.savez(checkpoint_path, percentiles=percentiles, last_event=i)
    
            if (i + 1) % 20 == 0 or (i + 1) == num_test_events:
                elapsed_batch = time.time() - batch_start_time
                elapsed_total = time.time() - global_start_time
                events_in_batch = 20 if (i + 1) % 20 == 0 else (i + 1) % 20
                print(f"Events [{i + 1}/{num_test_events}].  Last {events_in_batch} events: {elapsed_batch:.1f} s.  Total: {elapsed_total:.1f} s")
                batch_start_time = time.time() 
                
            if time.time() - global_start_time > max_runtime:
                print(f"\nWARNING: Time limit of {max_runtime/60:.1f} minutes reached. Exiting.")
                sys.exit(0)

    except KeyboardInterrupt:
        print("\nWARNING: P-P plot evaluation interrupted. Progress saved to checkpoint.")
        sys.exit(0)

    print("\nGenerating P-P plot...")
    plt.figure(figsize=(8, 8))
    
    # Theoretical cumulative values
    theoretical_cdf = np.linspace(0, 1, num_test_events)

    # Confidence intervals for 1-sigma, 2-sigma, and 3-sigma
    for ci, alpha, color in zip([0.68, 0.95, 0.997], [0.3, 0.2, 0.1], ['gray', 'lightgray', 'whitesmoke']):
        lower = binom.ppf((1 - ci) / 2, num_test_events, theoretical_cdf) / num_test_events
        upper = binom.ppf(1 - (1 - ci) / 2, num_test_events, theoretical_cdf) / num_test_events
        plt.fill_between(theoretical_cdf, lower, upper, color=color, alpha=alpha)

    plt.plot([0, 1], [0, 1], color='black', linestyle='--', linewidth=1.5)  # Diagonal line

    # Parameter empirical CDFs
    colors = plt.cm.tab20(np.arange(num_params) % 20)
    for j in range(num_params):
        sorted_percentiles = np.sort(percentiles[:, j])
        
        # Kolmogorov-Smirnov against a Uniform(0,1) distribution
        ks_stat = ks_1samp(percentiles[:, j], uniform(0, 1).cdf)
        p_val = ks_stat.pvalue
        
        label_with_pval = f"{param_names[j]} (p={p_val:.3f})"
        
        plt.plot(theoretical_cdf, sorted_percentiles, label=label_with_pval, color=colors[j], linewidth=1.8)

    plt.xlabel('p')
    plt.ylabel('CDF(p)')
    plt.title(f'P-P Calibration Plot ($N={num_test_events}$ Test Events)')
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.legend(loc='upper left', fontsize=9)
    
    pp_path = os.path.join(diagnostics_dir, "pp_plot.png")
    plt.savefig(pp_path, dpi=300, bbox_inches='tight')
    print(f"P-P Plot successfully saved to: '{pp_path}'")
    plt.show()


''' QUICK TEST '''

if __name__ == "__main__":
    run_pp_analysis()
    