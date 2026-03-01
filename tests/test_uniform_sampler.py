"""Uniformity validation tests for uniform_sampler.

Tests that Sequential Importance Sampling generates uniformly distributed
board placements using exhaustive enumeration and statistical tests.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import math
from collections import defaultdict
from typing import Dict, List, Tuple

from uniform_sampler import (
    Board,
    ImportanceSampler,
    SamplerController,
    ExhaustiveEnumerator
)


def chi_squared_test(
    observed_probs: Dict[object, float],
    expected_prob: float,
    total_samples: int
) -> Tuple[float, float]:
    """Perform chi-squared test for uniformity.
    
    Args:
        observed_probs: Dictionary mapping board (canonical rep) to observed probability.
        expected_prob: Expected probability per board (1/B where B = number of boards).
        total_samples: Total number of samples (for degrees of freedom).
        
    Returns:
        Tuple of (chi_squared_statistic, p_value).
    """
    B = len(observed_probs)
    if B == 0:
        return 0.0, 1.0
    
    df = B - 1
    expected_count = expected_prob * total_samples
    
    chi_squared = 0.0
    for board, obs_prob in observed_probs.items():
        obs_count = obs_prob * total_samples
        if expected_count > 0:
            chi_squared += (obs_count - expected_count) ** 2 / expected_count
    
    # Calculate p-value using chi-squared distribution
    # For simplicity, we'll use a threshold-based approach
    # In practice, you'd use scipy.stats.chi2.sf(chi_squared, df)
    # For now, we'll return the statistic and let the caller decide
    
    return chi_squared, df


def validate_uniformity(
    width: int,
    height: int,
    fleet: List[int],
    n_samples: int = 100000,
    max_deviation: float = 0.05,
    seed: int = 42
) -> Tuple[bool, Dict]:
    """Validate that SIS sampler produces uniform distribution.
    
    Args:
        width: Board width.
        height: Board height.
        fleet: List of ship lengths.
        n_samples: Number of samples to generate.
        max_deviation: Maximum allowed relative deviation from uniform (default 5%).
        seed: Random seed for reproducibility.
        
    Returns:
        Tuple of (is_uniform, stats_dict):
        - is_uniform: True if uniformity test passes
        - stats_dict: Dictionary with test statistics
    """
    print(f"\n{'='*70}")
    print(f"UNIFORMITY VALIDATION")
    print(f"{'='*70}")
    print(f"Board: {width}×{height}")
    print(f"Fleet: {fleet}")
    print(f"Samples: {n_samples:,}")
    print()
    
    # Step 1: Exhaustive enumeration
    print("Step 1: Enumerating all valid boards...")
    enumerator = ExhaustiveEnumerator(width, height, fleet)
    all_boards = enumerator.enumerate_all()
    B = len(all_boards)
    print(f"  Found {B} unique valid boards")
    
    if B == 0:
        raise ValueError("No valid boards found!")
    
    expected_prob = 1.0 / B
    print(f"  Expected probability per board: {expected_prob:.6f}")
    print()
    
    # Step 2: Generate SIS samples
    print("Step 2: Generating SIS samples...")
    controller = SamplerController(width, height, fleet, seed=seed)
    raw_samples, normalized_probs = controller.generate_samples(n_samples)
    print(f"  Generated {len(raw_samples)} samples")
    print()
    
    # Step 3: Aggregate weighted frequencies
    print("Step 3: Aggregating weighted frequencies...")
    board_frequencies: Dict[frozenset, float] = defaultdict(float)
    
    for (board, log_weight), prob in zip(raw_samples, normalized_probs):
        canonical = board.get_canonical_representation()
        board_frequencies[canonical] += prob
    
    print(f"  Found {len(board_frequencies)} unique boards in samples")
    print()
    
    # Step 4: Check coverage
    print("Step 4: Checking coverage...")
    missing_boards = set(all_boards) - set(board_frequencies.keys())
    extra_boards = set(board_frequencies.keys()) - set(all_boards)
    
    if missing_boards:
        print(f"  WARNING: {len(missing_boards)} boards from enumeration not found in samples")
    if extra_boards:
        print(f"  WARNING: {len(extra_boards)} boards in samples not in enumeration")
    
    if not missing_boards and not extra_boards:
        print(f"  ✓ All boards covered correctly")
    print()
    
    # Step 5: Statistical tests
    print("Step 5: Statistical tests...")
    
    # Calculate observed probabilities (normalize to sum to 1)
    total_prob = sum(board_frequencies.values())
    observed_probs = {
        board: prob / total_prob if total_prob > 0 else 0.0
        for board, prob in board_frequencies.items()
    }
    
    # Fill in missing boards with 0 probability
    for board in all_boards:
        if board not in observed_probs:
            observed_probs[board] = 0.0
    
    # Calculate deviations
    max_abs_deviation = 0.0
    max_rel_deviation = 0.0
    
    for board in all_boards:
        obs_prob = observed_probs.get(board, 0.0)
        abs_dev = abs(obs_prob - expected_prob)
        rel_dev = abs_dev / expected_prob if expected_prob > 0 else float('inf')
        
        max_abs_deviation = max(max_abs_deviation, abs_dev)
        max_rel_deviation = max(max_rel_deviation, rel_dev)
    
    print(f"  Max absolute deviation: {max_abs_deviation:.6f}")
    print(f"  Max relative deviation: {max_rel_deviation:.6f} ({max_rel_deviation*100:.2f}%)")
    
    # Chi-squared test
    chi_sq, df = chi_squared_test(observed_probs, expected_prob, n_samples)
    print(f"  Chi-squared statistic: {chi_sq:.4f} (df={df})")
    
    # Approximate p-value threshold (conservative)
    # For df > 30, chi-squared ~ normal with mean=df, variance=2*df
    # We'll use a simple threshold: chi_sq < df + 3*sqrt(2*df) for p > 0.01
    if df > 0:
        threshold = df + 3 * math.sqrt(2 * df)
        p_value_approx = "> 0.01" if chi_sq < threshold else "< 0.01"
        print(f"  Approximate p-value: {p_value_approx}")
    print()
    
    # Step 6: Pass/fail determination
    print("Step 6: Uniformity assessment...")
    
    passes_max_deviation = max_rel_deviation <= max_deviation
    passes_chi_squared = df == 0 or chi_sq < df + 3 * math.sqrt(2 * df)
    
    is_uniform = passes_max_deviation and passes_chi_squared
    
    if is_uniform:
        print(f"  ✓ UNIFORMITY TEST PASSED")
    else:
        print(f"  ✗ UNIFORMITY TEST FAILED")
        if not passes_max_deviation:
            print(f"    - Max relative deviation {max_rel_deviation*100:.2f}% > {max_deviation*100:.0f}%")
        if not passes_chi_squared:
            print(f"    - Chi-squared statistic {chi_sq:.4f} exceeds threshold")
    print()
    
    stats_dict = {
        'num_unique_boards': B,
        'num_samples': n_samples,
        'expected_prob': expected_prob,
        'max_abs_deviation': max_abs_deviation,
        'max_rel_deviation': max_rel_deviation,
        'chi_squared': chi_sq,
        'degrees_of_freedom': df,
        'passes_max_deviation': passes_max_deviation,
        'passes_chi_squared': passes_chi_squared,
        'is_uniform': is_uniform,
        'missing_boards': len(missing_boards),
        'extra_boards': len(extra_boards)
    }
    
    return is_uniform, stats_dict


def test_4x2_fleet_2_1():
    """Test case: 4×2 board with fleet [2, 1]."""
    print("\n" + "="*70)
    print("TEST CASE 1: 4×2 board, fleet [2, 1]")
    print("="*70)
    
    is_uniform, stats = validate_uniformity(
        width=4,
        height=2,
        fleet=[2, 1],
        n_samples=100000,
        seed=42
    )
    
    assert is_uniform, f"Uniformity test failed: max_rel_dev={stats['max_rel_deviation']*100:.2f}%"
    print("✓ Test passed!")
    return stats


def test_3x3_fleet_2():
    """Test case: 3×3 board with fleet [2]."""
    print("\n" + "="*70)
    print("TEST CASE 2: 3×3 board, fleet [2]")
    print("="*70)
    
    is_uniform, stats = validate_uniformity(
        width=3,
        height=3,
        fleet=[2],
        n_samples=100000,
        seed=42
    )
    
    assert is_uniform, f"Uniformity test failed: max_rel_dev={stats['max_rel_deviation']*100:.2f}%"
    print("✓ Test passed!")
    return stats


def test_4x4_fleet_2_1():
    """Test case: 4×4 board with fleet [2, 1]."""
    print("\n" + "="*70)
    print("TEST CASE 3: 4×4 board, fleet [2, 1]")
    print("="*70)
    
    is_uniform, stats = validate_uniformity(
        width=4,
        height=4,
        fleet=[2, 1],
        n_samples=100000,
        seed=42
    )
    
    assert is_uniform, f"Uniformity test failed: max_rel_dev={stats['max_rel_deviation']*100:.2f}%"
    print("✓ Test passed!")
    return stats


def test_5x5_fleet_3_1():
    """Test case: 5×5 board with fleet [3, 1]."""
    print("\n" + "="*70)
    print("TEST CASE 4: 5×5 board, fleet [3, 1]")
    print("="*70)
    
    is_uniform, stats = validate_uniformity(
        width=5,
        height=5,
        fleet=[3, 1],
        n_samples=100000,
        seed=42
    )
    
    assert is_uniform, f"Uniformity test failed: max_rel_dev={stats['max_rel_deviation']*100:.2f}%"
    print("✓ Test passed!")
    return stats


def main():
    """Run all uniformity validation tests."""
    print("="*70)
    print("UNIFORMITY VALIDATION TEST SUITE")
    print("="*70)
    
    results = []
    
    try:
        results.append(("4×2, [2,1]", test_4x2_fleet_2_1()))
    except Exception as e:
        print(f"✗ Test failed: {e}")
        results.append(("4×2, [2,1]", None))
    
    try:
        results.append(("3×3, [2]", test_3x3_fleet_2()))
    except Exception as e:
        print(f"✗ Test failed: {e}")
        results.append(("3×3, [2]", None))
    
    try:
        results.append(("4×4, [2,1]", test_4x4_fleet_2_1()))
    except Exception as e:
        print(f"✗ Test failed: {e}")
        results.append(("4×4, [2,1]", None))
    
    try:
        results.append(("5×5, [3,1]", test_5x5_fleet_3_1()))
    except Exception as e:
        print(f"✗ Test failed: {e}")
        results.append(("5×5, [3,1]", None))
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for name, stats in results:
        if stats is None:
            print(f"{name}: FAILED")
        elif stats['is_uniform']:
            print(f"{name}: PASSED (max_dev={stats['max_rel_deviation']*100:.2f}%, "
                  f"chi²={stats['chi_squared']:.2f})")
        else:
            print(f"{name}: FAILED (max_dev={stats['max_rel_deviation']*100:.2f}%, "
                  f"chi²={stats['chi_squared']:.2f})")
    
    all_passed = all(stats is not None and stats['is_uniform'] for _, stats in results)
    
    print("\n" + "="*70)
    if all_passed:
        print("ALL TESTS PASSED ✓")
    else:
        print("SOME TESTS FAILED ✗")
    print("="*70)


if __name__ == "__main__":
    main()
