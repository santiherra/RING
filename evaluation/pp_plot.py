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
from data.events import EventSet, NONE, REFERENCE, EXACT
from physics.transforms import get_gpu_noise_and_whiten
from physics.waveform import read_modes, param_dim, param_labels
from physics.whitening import Whitener
from utils.parser import load_config
import argparse
import time

def plot_pp(percentiles, valid, param_names, columns, title, path):
    '''
    Generates a P-P plot of a set of parameters, each one over the events with a valid truth.

    Parameters:
    - percentiles: Percentile of truth label in posterior of each event (shape: [num_events, num_params]).
    - valid: Events with valid truth label for each parameter (shape: [num_events, num_params]).
    - param_names: Plot labels of parameters.
    - columns: Indices of parameters to plot.
    - title: Plot title.
    - path: Path to saved figure.
    '''
    n_min = int(min(valid[:, j].sum() for j in columns))
    plt.figure(figsize=(8, 8))

    # Confidence intervals for 1-sigma, 2-sigma, and 3-sigma, for smallest number of events
    theoretical_cdf = np.linspace(0, 1, n_min)
    for ci, alpha, color in zip([0.68, 0.95, 0.997], [0.3, 0.2, 0.1], ['gray', 'lightgray', 'whitesmoke']):
        lower = binom.ppf((1 - ci) / 2, n_min, theoretical_cdf) / n_min
        upper = binom.ppf(1 - (1 - ci) / 2, n_min, theoretical_cdf) / n_min
        plt.fill_between(theoretical_cdf, lower, upper, color=color, alpha=alpha)

    # Calibration line
    plt.plot([0, 1], [0, 1], color='black', linestyle='--', linewidth=1.5)

    # Parameter empirical CDFs, with Kolmogorov-Smirnov against Uniform(0,1) distribution
    colors = plt.cm.tab20(np.arange(len(param_names)) % 20)
    for j in columns:
        sorted_percentiles = np.sort(percentiles[valid[:, j], j])
        p_val = ks_1samp(sorted_percentiles, uniform(0, 1).cdf).pvalue
        plt.plot(np.linspace(0, 1, len(sorted_percentiles)), sorted_percentiles,
                 label=f"{param_names[j]} (p={p_val:.3f})", color=colors[j], linewidth=1.8)

    plt.xlabel('p')
    plt.ylabel('CDF(p)')
    plt.title(rf'{title} ($N \geq {n_min}$ Test Events)')
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.legend(loc='upper left', fontsize=9)

    plt.savefig(path, dpi=300, bbox_inches='tight')
    print(f"P-P Plot successfully saved to: '{path}'")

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
    num_samples_per_event = pp_config.get('num_samples_per_event', 10000)
    min_events = pp_config.get('min_events', 750)
    test_file = os.path.join(project_root, pp_config['file'])
    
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
    print(f"Loading test dataset: {test_file} waveforms...")
    t0_data = time.time()
    events = EventSet(config, device, file_path=test_file, fallback='prior',
                      reference_fit=pp_config.get('reference_fit', True))
    num_test_events = min(pp_config.get('num_test_events', 1000), len(events))
    print(f"{num_test_events} test events ('{events.representation}') loaded in {time.time() - t0_data:.2f} s.")

    whitener = Whitener(config, device)
    
    # Target parameter names
    param_names = param_labels(modes)
    num_params = len(param_names)
    
    # Matrix of percentile ranks: shape [num_test_events, num_params]
    checkpoint_path = os.path.join(diagnostics_dir, "pp_checkpoint.npz")
    percentiles = np.zeros((num_test_events, num_params))
    start_event = 0

    if os.path.exists(checkpoint_path):
        checkpoint = np.load(checkpoint_path)
        if 'file' in checkpoint and str(checkpoint['file']) == test_file and checkpoint['percentiles'].shape == percentiles.shape:
            print(f"Found checkpoint. Resuming P-P plot...")
            percentiles = checkpoint['percentiles']
            start_event = checkpoint['last_event'] + 1
            print(f"Resuming from event [{start_event + 1}/{num_test_events}]...")
        else:
            print("Found a checkpoint of another test file. Starting from the first event...")

    max_runtime = pp_config.get('max_runtime_minutes', float('inf')) * 60
    global_start_time = time.time()
    batch_start_time = time.time()

    # Loop over all test events
    print("Evaluating posteriors...\n")
    try:
        for i in range(start_event, num_test_events):
            event = events.event(i)
            signal_tensor, _ = get_gpu_noise_and_whiten(event['hp'], event['hx'], event['F_plus'], event['F_cross'], whitener)
    
            with torch.no_grad():
                samples = model.sample(signal_tensor, event['context'], num_samples=num_samples_per_event)
                samples = samples.squeeze(0).cpu().numpy()
    
            percentiles[i] = np.mean(samples <= events.truths[i], axis=0)

            np.savez(checkpoint_path, percentiles=percentiles, last_event=i, file=test_file)
    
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

    # Valid truths: exact or reference, within prior
    truth_type = events.truth_type[:num_test_events]
    out_of_prior = events.out_of_prior[:num_test_events]
    valid = (truth_type > NONE) & ~out_of_prior
    exact = valid & (truth_type == EXACT)
    reference = valid & (truth_type == REFERENCE)

    print("\nTruths per parameter: exact , reference , none , out of prior")
    for j, name in enumerate(param_names):
        print(f"  {name.strip('$')}: {exact[:, j].sum()} / {reference[:, j].sum()} / "
              f"{(truth_type[:, j] == NONE).sum()} / {out_of_prior[:, j].sum()}")
    if events.residual is not None:
        print(f"Reference fit: median relative residual {np.median(events.residual[:num_test_events]):.2e}")

    plotted = [j for j in range(num_params) if valid[:, j].sum() >= min_events]
    skipped = [param_names[j].strip('$') for j in range(num_params) if j not in plotted]
    if skipped:
        print(f"Not plotted, fewer than {min_events} valid events: {', '.join(skipped)}")
    if not plotted:
        return

    # Separate figures if some parameters have exact-only truths and others reference-only truths
    print("\nGenerating P-P plot...")
    exact_only = [j for j in plotted if not reference[:, j].any()]
    reference_only = [j for j in plotted if not exact[:, j].any()]
    if exact_only and reference_only:
        with_exact = [j for j in plotted if j not in reference_only]
        plot_pp(percentiles, valid, param_names, with_exact, 'P-P Plot, Exact Values',
                os.path.join(diagnostics_dir, "pp_plot_exact.png"))
        plot_pp(percentiles, valid, param_names, reference_only, 'P-P Plot, Reference Values',
                os.path.join(diagnostics_dir, "pp_plot_reference.png"))
    else:
        plot_pp(percentiles, valid, param_names, plotted, 'P-P Calibration Plot',
                os.path.join(diagnostics_dir, "pp_plot.png"))
    plt.show()


''' QUICK TEST '''

if __name__ == "__main__":
    run_pp_analysis()
    