"""Visualize uniformity results for 4×4 board with fleet [2, 1, 1]."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from uniform_sampler import SamplerController, ExhaustiveEnumerator

def visualize_uniformity(width, height, fleet, n_samples, seed=42):
    """Generate and visualize uniformity results."""
    
    print("="*70)
    print(f"UNIFORMITY VISUALIZATION: {width}×{height} board, fleet {fleet}")
    print("="*70)
    print(f"Generating {n_samples:,} samples...")
    print()
    
    # Step 1: Exhaustive enumeration
    print("Step 1: Enumerating all valid boards...")
    enumerator = ExhaustiveEnumerator(width, height, fleet)
    all_boards = enumerator.enumerate_all()
    B = len(all_boards)
    expected_prob = 1.0 / B
    
    print(f"  Found {B} unique valid boards")
    print(f"  Expected probability per board: {expected_prob:.6f}")
    print()
    
    # Step 2: Generate samples
    print("Step 2: Generating SIS samples...")
    controller = SamplerController(width, height, fleet, seed=seed)
    raw_samples, normalized_probs = controller.generate_samples(n_samples)
    print(f"  Generated {len(raw_samples):,} samples")
    print()
    
    # Step 3: Aggregate frequencies
    print("Step 3: Aggregating weighted frequencies...")
    board_frequencies = defaultdict(float)
    
    for (board, log_weight), prob in zip(raw_samples, normalized_probs):
        canonical = board.get_canonical_representation()
        board_frequencies[canonical] += prob
    
    # Normalize
    total_prob = sum(board_frequencies.values())
    board_frequencies = {b: p / total_prob for b, p in board_frequencies.items()}
    
    # Fill missing boards with 0
    for board in all_boards:
        if board not in board_frequencies:
            board_frequencies[board] = 0.0
    
    print(f"  Found {len([b for b in board_frequencies if board_frequencies[b] > 0])} unique boards in samples")
    print()
    
    # Step 4: Prepare data for visualization
    sorted_boards = sorted(all_boards, key=lambda b: sorted(b))
    observed_probs = [board_frequencies[b] for b in sorted_boards]
    expected_probs = [expected_prob] * B
    
    # Calculate statistics
    deviations = [abs(obs - exp) for obs, exp in zip(observed_probs, expected_probs)]
    rel_deviations = [(dev / exp * 100) if exp > 0 else 0.0 
                     for dev, exp in zip(deviations, expected_probs)]
    
    max_abs_dev = max(deviations)
    max_rel_dev = max(rel_deviations)
    mean_abs_dev = sum(deviations) / B
    
    print("Step 4: Statistics...")
    print(f"  Max absolute deviation: {max_abs_dev:.6f}")
    print(f"  Max relative deviation: {max_rel_dev:.2f}%")
    print(f"  Mean absolute deviation: {mean_abs_dev:.6f}")
    print()
    
    # Step 5: Create visualizations
    print("Step 5: Creating visualizations...")
    
    fig = plt.figure(figsize=(16, 10))
    
    # Plot 1: Frequency distribution (bar chart)
    ax1 = plt.subplot(2, 2, 1)
    board_indices = np.arange(B)
    width_bar = 0.35
    
    bars1 = ax1.bar(board_indices - width_bar/2, expected_probs, width_bar, 
                    label='Expected', alpha=0.7, color='blue')
    bars2 = ax1.bar(board_indices + width_bar/2, observed_probs, width_bar,
                    label='Observed', alpha=0.7, color='red')
    
    ax1.set_xlabel('Board Index (sorted)')
    ax1.set_ylabel('Probability')
    ax1.set_title(f'Frequency Distribution\n({B} unique boards)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Deviation from expected
    ax2 = plt.subplot(2, 2, 2)
    colors = ['green' if abs(dev) <= expected_prob * 0.05 else 'orange' 
              for dev in deviations]
    ax2.bar(board_indices, deviations, color=colors, alpha=0.7)
    ax2.axhline(y=expected_prob * 0.05, color='red', linestyle='--', 
                label='5% threshold')
    ax2.set_xlabel('Board Index (sorted)')
    ax2.set_ylabel('Absolute Deviation')
    ax2.set_title('Deviation from Expected Probability')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Relative deviation percentage
    ax3 = plt.subplot(2, 2, 3)
    colors_rel = ['green' if rel <= 5.0 else 'orange' for rel in rel_deviations]
    ax3.bar(board_indices, rel_deviations, color=colors_rel, alpha=0.7)
    ax3.axhline(y=5.0, color='red', linestyle='--', label='5% threshold')
    ax3.set_xlabel('Board Index (sorted)')
    ax3.set_ylabel('Relative Deviation (%)')
    ax3.set_title('Relative Deviation from Expected')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Histogram of observed probabilities
    ax4 = plt.subplot(2, 2, 4)
    ax4.hist(observed_probs, bins=50, alpha=0.7, color='purple', edgecolor='black')
    ax4.axvline(x=expected_prob, color='red', linestyle='--', linewidth=2,
                label=f'Expected: {expected_prob:.6f}')
    ax4.set_xlabel('Observed Probability')
    ax4.set_ylabel('Frequency (number of boards)')
    ax4.set_title('Distribution of Observed Probabilities')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    filename = f'uniformity_4x4_{n_samples//1000000}M_samples.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"  Saved visualization to: {filename}")
    print()
    
    # Print summary table (first 20 and last 5 boards)
    print("Step 6: Sample frequency table (first 20 and last 5 boards):")
    print("-"*80)
    header = f"{'Board Index':<12} {'Expected':<12} {'Observed':<12} {'Abs Dev':<12} {'Rel Dev':<12}"
    print(header)
    print("-"*80)
    
    for i in range(min(20, B)):
        board = sorted_boards[i]
        obs = observed_probs[i]
        exp = expected_probs[i]
        abs_dev = deviations[i]
        rel_dev = rel_deviations[i]
        board_str = str(sorted(board))[:10] + "..."
        print(f"{i:<12} {exp:>11.6f} {obs:>11.6f} {abs_dev:>11.6f} {rel_dev:>11.2f}%")
    
    if B > 25:
        print("...")
        for i in range(max(20, B-5), B):
            board = sorted_boards[i]
            obs = observed_probs[i]
            exp = expected_probs[i]
            abs_dev = deviations[i]
            rel_dev = rel_deviations[i]
            board_str = str(sorted(board))[:10] + "..."
            print(f"{i:<12} {exp:>11.6f} {obs:>11.6f} {abs_dev:>11.6f} {rel_dev:>11.2f}%")
    
    print("-"*80)
    print()
    
    # Final assessment
    print("="*70)
    print("UNIFORMITY ASSESSMENT")
    print("="*70)
    passes = max_rel_dev <= 5.0
    status = "✓ PASS" if passes else "✗ FAIL"
    print(f"Status: {status}")
    print(f"  Max relative deviation: {max_rel_dev:.2f}% (threshold: 5%)")
    print(f"  Boards within 5% threshold: {sum(1 for r in rel_deviations if r <= 5.0)}/{B}")
    print(f"  Mean absolute deviation: {mean_abs_dev:.6f}")
    print("="*70)
    
    return fig, {
        'num_boards': B,
        'expected_prob': expected_prob,
        'observed_probs': observed_probs,
        'deviations': deviations,
        'rel_deviations': rel_deviations,
        'max_rel_dev': max_rel_dev,
        'max_abs_dev': max_abs_dev,
        'mean_abs_dev': mean_abs_dev
    }


if __name__ == "__main__":
    # 4×4 board with fleet [2, 1, 1]
    width, height = 4, 4
    fleet = [2, 1, 1]
    n_samples = 10_000_000
    
    fig, stats = visualize_uniformity(width, height, fleet, n_samples, seed=42)
    
    print("\nVisualization complete! Check the generated PNG file.")
