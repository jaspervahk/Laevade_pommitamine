"""Test finding 100 valid placements with optimized sampler."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "analysis"))

import time
from battleship_bot import GameConfig
from optimized_sampler import sample_placement_optimized

def test_100_placements():
    """Find 100 valid placements and measure time."""
    config = GameConfig(
        grid_width=10,
        grid_height=10,
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    print("=" * 70)
    print("FINDING 100 VALID PLACEMENTS (Optimized Sampler)")
    print("=" * 70)
    print(f"Board: {config.grid_width}x{config.grid_height}")
    print(f"Ships: {config.ship_sizes}")
    print(f"Total ship cells: {sum(config.ship_sizes)}")
    print()
    
    start_time = time.time()
    placements = []
    attempts_per_placement = []
    total_attempts = 0
    
    print("Progress:")
    for i in range(100):
        attempts = 0
        while True:
            attempts += 1
            total_attempts += 1
            placement = sample_placement_optimized(config, max_attempts=1)
            if placement:
                placements.append(placement)
                attempts_per_placement.append(attempts)
                if (i + 1) % 10 == 0:
                    elapsed = time.time() - start_time
                    avg_time = elapsed / (i + 1)
                    remaining = (100 - i - 1) * avg_time
                    print(f"  {i+1}/100 placements found (avg {attempts:,.0f} attempts each, "
                          f"ETA: {remaining/60:.1f} min)")
                break
            
            if attempts % 50000 == 0:
                print(f"    Placement #{i+1}: still trying (attempt {attempts:,})")
    
    elapsed_time = time.time() - start_time
    
    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Total placements found: {len(placements)}")
    print(f"Total time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    print(f"Total attempts: {total_attempts:,}")
    print()
    
    if attempts_per_placement:
        import numpy as np
        print("Attempts per placement:")
        print(f"  Mean: {np.mean(attempts_per_placement):,.1f}")
        print(f"  Median: {np.median(attempts_per_placement):,.1f}")
        print(f"  Min: {min(attempts_per_placement):,}")
        print(f"  Max: {max(attempts_per_placement):,}")
        print(f"  Std dev: {np.std(attempts_per_placement):,.1f}")
        print()
        
        print("Time statistics:")
        print(f"  Average time per placement: {elapsed_time/len(placements):.2f} seconds")
        print(f"  Average attempts per second: {total_attempts/elapsed_time:,.0f}")
        print(f"  Success rate: {len(placements)/total_attempts*100:.6f}%")
        print(f"  (1 in {total_attempts//len(placements):,} attempts)")

if __name__ == "__main__":
    test_100_placements()

