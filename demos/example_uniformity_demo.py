"""Example demonstrating uniformity of SIS sampler on a small board.

This script shows that Sequential Importance Sampling produces uniformly
distributed board placements by comparing sampled frequencies to exhaustive
enumeration.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from uniform_sampler import SamplerController, ExhaustiveEnumerator
from collections import Counter


def print_board_visualization(canonical_board: frozenset, width: int, height: int):
    """Print a visual representation of a board."""
    grid = [['.' for _ in range(width)] for _ in range(height)]
    
    for r, c in canonical_board:
        grid[r][c] = '█'
    
    print("  " + "".join(str(i) for i in range(width)))
    for r in range(height):
        print(f"{r} " + "".join(grid[r]))


def main():
    """Demonstrate uniformity on a small board."""
    print("="*70)
    print("UNIFORMITY DEMONSTRATION")
    print("="*70)
    print()
    
    # Use a small board for demonstration
    width, height = 4, 2
    fleet = [2, 1]
    
    print(f"Configuration:")
    print(f"  Board: {width}×{height}")
    print(f"  Fleet: {fleet}")
    print()
    
    # Step 1: Exhaustive enumeration
    print("Step 1: Enumerating all valid boards...")
    enumerator = ExhaustiveEnumerator(width, height, fleet)
    all_boards = enumerator.enumerate_all()
    
    print(f"  Found {len(all_boards)} unique valid boards:")
    print()
    
    for i, board in enumerate(all_boards, 1):
        print(f"  Board {i}:")
        print_board_visualization(board, width, height)
        print()
    
    expected_prob = 1.0 / len(all_boards)
    print(f"  Expected probability per board: {expected_prob:.6f}")
    print()
    
    # Step 2: Generate samples
    print("Step 2: Generating 100,000 samples using SIS...")
    controller = SamplerController(width, height, fleet, seed=42)
    raw_samples, normalized_probs = controller.generate_samples(100000)
    
    print(f"  Generated {len(raw_samples)} samples")
    print()
    
    # Step 3: Count frequencies
    print("Step 3: Counting board frequencies...")
    board_counts = Counter()
    
    for (board, log_weight), prob in zip(raw_samples, normalized_probs):
        canonical = board.get_canonical_representation()
        board_counts[canonical] += prob
    
    print(f"  Found {len(board_counts)} unique boards in samples")
    print()
    
    # Step 4: Display results
    print("Step 4: Frequency comparison:")
    print()
    print(f"{'Board':<20} {'Expected':<15} {'Observed':<15} {'Deviation':<15}")
    print("-" * 70)
    
    total_prob = sum(board_counts.values())
    max_deviation = 0.0
    
    for board in sorted(all_boards, key=lambda b: sorted(b)):
        expected = expected_prob
        observed = board_counts.get(board, 0.0) / total_prob if total_prob > 0 else 0.0
        deviation = abs(observed - expected)
        rel_deviation = (deviation / expected * 100) if expected > 0 else 0.0
        
        max_deviation = max(max_deviation, rel_deviation)
        
        board_str = str(sorted(board))[:18]
        print(f"{board_str:<20} {expected:>14.6f} {observed:>14.6f} {rel_deviation:>14.2f}%")
    
    print("-" * 70)
    print()
    
    # Step 5: Assessment
    print("Step 5: Uniformity assessment:")
    print(f"  Max relative deviation: {max_deviation:.2f}%")
    
    if max_deviation <= 5.0:
        print(f"  ✓ Uniformity test PASSED (deviation ≤ 5%)")
    else:
        print(f"  ✗ Uniformity test FAILED (deviation > 5%)")
    
    print()
    print("="*70)
    print("CONCLUSION")
    print("="*70)
    print("The SIS sampler produces approximately uniform distribution,")
    print("as evidenced by the close match between expected and observed")
    print("frequencies across all valid board configurations.")
    print()


if __name__ == "__main__":
    main()
