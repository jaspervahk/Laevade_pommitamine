"""Test the efficiency of random square sampling on a 10x10 board."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import random
from typing import List, Set, Tuple
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

from battleship_bot import GameConfig, Ship


def random_square_sampling(config: GameConfig, max_attempts: int = 100000) -> List[Ship]:
    """Generate a board using random square sampling.
    
    Randomly selects N squares where N = total ship cells, then validates
    if they can form valid ships.
    """
    total_needed = sum(config.ship_sizes)
    all_cells = [(r, c) for r in range(config.grid_height) for c in range(config.grid_width)]
    
    for _ in range(max_attempts):
        # Randomly select cells
        selected_cells = set(random.sample(all_cells, total_needed))
        
        # Try to form valid ships from these cells
        placement = _try_form_ships_from_cells(selected_cells, config.ship_sizes.copy(), config)
        if placement:
            return placement
    
    return None


def _try_form_ships_from_cells(
    ship_cells: Set[Tuple[int, int]], 
    ship_sizes: List[int],
    config: GameConfig
) -> List[Ship]:
    """Try to form valid ships from a set of cells (backtracking)."""
    sorted_sizes = sorted(ship_sizes, reverse=True)
    
    def backtrack_form_ships(
        remaining_cells: Set[Tuple[int, int]],
        remaining_sizes: List[int],
        formed_ships: List[Ship]
    ) -> List[Ship]:
        if not remaining_sizes:
            if not remaining_cells:
                return formed_ships
            return None
        
        if not remaining_cells:
            return None
        
        size = remaining_sizes[0]
        rest_sizes = remaining_sizes[1:]
        
        # Try each remaining cell as potential ship start
        for start_cell in list(remaining_cells):
            r, c = start_cell
            
            # Try horizontal and vertical orientations
            for horizontal in [True, False]:
                ship_cells_set = _get_line_cells(r, c, size, horizontal, config)
                
                if ship_cells_set and ship_cells_set.issubset(remaining_cells):
                    # Check if this ship placement is valid (doesn't touch other formed ships)
                    if _is_ship_valid(ship_cells_set, formed_ships, config):
                        ship = Ship(cells=frozenset(ship_cells_set), size=size)
                        new_remaining = remaining_cells - ship_cells_set
                        new_formed = formed_ships + [ship]
                        
                        result = backtrack_form_ships(new_remaining, rest_sizes, new_formed)
                        if result is not None:
                            return result
        
        return None
    
    return backtrack_form_ships(ship_cells.copy(), sorted_sizes, [])


def _get_line_cells(
    start_row: int, 
    start_col: int, 
    size: int, 
    horizontal: bool,
    config: GameConfig
) -> Set[Tuple[int, int]]:
    """Get cells for a line starting at given position."""
    cells = set()
    for i in range(size):
        if horizontal:
            r, c = start_row, start_col + i
        else:
            r, c = start_row + i, start_col
        
        if not (0 <= r < config.grid_height and 0 <= c < config.grid_width):
            return set()
        cells.add((r, c))
    
    return cells


def _is_ship_valid(
    ship_cells: Set[Tuple[int, int]], 
    other_ships: List[Ship],
    config: GameConfig
) -> bool:
    """Check if a ship placement is valid given other ships."""
    forbidden = set()
    for ship in other_ships:
        forbidden.update(ship.cells)
        forbidden.update(ship.get_adjacent_cells())
    
    return not ship_cells.intersection(forbidden)


def test_sampling_efficiency():
    """Test how many attempts it takes to get valid placements."""
    config = GameConfig(
        grid_width=10,
        grid_height=10,
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    print("=" * 70)
    print("TESTING RANDOM SQUARE SAMPLING EFFICIENCY")
    print("=" * 70)
    print(f"Board: {config.grid_width}x{config.grid_height}")
    print(f"Ships: {config.ship_sizes}")
    print(f"Total ship cells: {sum(config.ship_sizes)}")
    print(f"Total board cells: {config.grid_width * config.grid_height}")
    print(f"Ship density: {sum(config.ship_sizes) / (config.grid_width * config.grid_height) * 100:.1f}%")
    print()
    
    target_valid = 10
    attempts_per_valid = []
    total_attempts = 0
    valid_count = 0
    
    print(f"Sampling until we get {target_valid} valid placements...")
    print()
    
    while valid_count < target_valid:
        attempts = 0
        
        while True:
            attempts += 1
            total_attempts += 1
            
            placement = random_square_sampling(config, max_attempts=1)
            if placement:
                valid_count += 1
                attempts_per_valid.append(attempts)
                print(f"  Valid placement #{valid_count}: Found after {attempts:,} attempts")
                break
            
            if attempts % 50000 == 0:
                print(f"    ... still trying (attempt {attempts:,})")
    
    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Total valid placements found: {valid_count}")
    print(f"Total attempts made: {total_attempts:,}")
    print()
    
    if attempts_per_valid:
        print("Attempts per valid placement:")
        print("-" * 70)
        for i, attempts in enumerate(attempts_per_valid, 1):
            print(f"  Placement #{i}: {attempts:,} attempts")
        print("-" * 70)
        print()
        
        print("Statistics:")
        print(f"  Mean attempts per valid: {np.mean(attempts_per_valid):,.1f}")
        print(f"  Median attempts per valid: {np.median(attempts_per_valid):,.1f}")
        print(f"  Min attempts: {min(attempts_per_valid):,}")
        print(f"  Max attempts: {max(attempts_per_valid):,}")
        print(f"  Std deviation: {np.std(attempts_per_valid):,.1f}")
        print()
        
        success_rate = valid_count / total_attempts * 100
        print(f"Overall success rate: {success_rate:.6f}%")
        print(f"  (1 in {total_attempts // valid_count:,} attempts)")
        print()
        print(f"Average attempts per valid placement: {np.mean(attempts_per_valid):,.1f}")
        print()
        
        # Estimate total possible placements
        # This is a rough estimate - the actual number could be much larger
        print("Note: The success rate is very low because:")
        print("  - Randomly selecting cells rarely forms valid contiguous ships")
        print("  - Ships must not touch each other (including diagonally)")
        print("  - Ships must be horizontal or vertical lines")
        print()
        
        # Visualize
        print("Generating visualization...")
        visualize_results(attempts_per_valid)
    
    return {
        'valid_count': valid_count,
        'total_attempts': total_attempts,
        'attempts_per_valid': attempts_per_valid,
        'success_rate': valid_count / total_attempts * 100 if total_attempts > 0 else 0
    }


def visualize_results(attempts_per_valid: List[int]):
    """Create visualization of the sampling efficiency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Bar chart of attempts per valid
    x_pos = range(1, len(attempts_per_valid) + 1)
    bars = ax1.bar(x_pos, attempts_per_valid, alpha=0.7, color='steelblue', edgecolor='black')
    ax1.axhline(np.mean(attempts_per_valid), color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {np.mean(attempts_per_valid):,.0f}')
    ax1.set_xlabel('Valid Placement Number', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Attempts Required', fontsize=11, fontweight='bold')
    ax1.set_title('Attempts Required for Each Valid Placement', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Cumulative attempts
    cumulative = np.cumsum(attempts_per_valid)
    ax2.plot(x_pos, cumulative, marker='o', linewidth=2, markersize=8, color='green')
    ax2.fill_between(x_pos, cumulative, alpha=0.3, color='green')
    ax2.set_xlabel('Valid Placement Number', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Cumulative Attempts', fontsize=11, fontweight='bold')
    ax2.set_title('Cumulative Attempts Over Time', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sampling_efficiency.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Visualization saved to: sampling_efficiency.png")


if __name__ == "__main__":
    results = test_sampling_efficiency()
    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)

