"""Optimized version of random square sampling with early rejection."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import random
from typing import List, Set, Tuple
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import numpy as np

from battleship_bot import GameConfig, Ship


def random_square_sampling_optimized(config: GameConfig, max_attempts: int = 100000) -> List[Ship]:
    """Optimized version with early rejection checks."""
    total_needed = sum(config.ship_sizes)
    all_cells = [(r, c) for r in range(config.grid_height) for c in range(config.grid_width)]
    
    for _ in range(max_attempts):
        # Randomly select cells
        selected_cells = set(random.sample(all_cells, total_needed))
        
        # OPTIMIZATION 1: Early rejection - check if cells can form required lines
        if not _can_form_required_lines(selected_cells, config.ship_sizes, config):
            continue
        
        # Try to form valid ships from these cells
        placement = _try_form_ships_from_cells_optimized(selected_cells, config.ship_sizes.copy(), config)
        if placement:
            return placement
    
    return None


def _can_form_required_lines(
    cells: Set[Tuple[int, int]], 
    ship_sizes: List[int],
    config: GameConfig
) -> bool:
    """Quick check: can these cells form lines of the required sizes?
    
    This is a fast pre-check before expensive backtracking.
    """
    # Build adjacency graph
    adj_graph = defaultdict(set)
    for r, c in cells:
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (r + dr, c + dc)
            if neighbor in cells:
                adj_graph[(r, c)].add(neighbor)
    
    # Find all contiguous segments
    visited = set()
    segments = []
    
    for cell in cells:
        if cell in visited:
            continue
        
        # BFS to find connected component
        segment = set()
        queue = [cell]
        visited.add(cell)
        
        while queue:
            current = queue.pop(0)
            segment.add(current)
            
            for neighbor in adj_graph.get(current, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        segments.append(segment)
    
    # Check if we can form required ship sizes from these segments
    # This is a simplified check - we just verify we have enough cells
    # in segments that could potentially form the required sizes
    sorted_sizes = sorted(ship_sizes, reverse=True)
    
    # Try to match segments to ship sizes (greedy)
    remaining_segments = segments.copy()
    
    for size in sorted_sizes:
        # Find a segment that has at least 'size' cells in a line
        found = False
        for seg in remaining_segments:
            if len(seg) >= size:
                # Check if this segment can form a line of this size
                if _segment_can_form_line(seg, size, config):
                    found = True
                    # Remove used cells (simplified - just mark as used)
                    remaining_segments.remove(seg)
                    break
        
        if not found:
            return False
    
    return True


def _segment_can_form_line(segment: Set[Tuple[int, int]], size: int, config: GameConfig) -> bool:
    """Check if a segment can form a line of given size."""
    # Try to find a line of 'size' cells in the segment
    for start_cell in segment:
        r, c = start_cell
        # Try horizontal
        line = set()
        for i in range(size):
            cell = (r, c + i)
            if cell in segment:
                line.add(cell)
            else:
                break
        if len(line) == size:
            return True
        
        # Try vertical
        line = set()
        for i in range(size):
            cell = (r + i, c)
            if cell in segment:
                line.add(cell)
            else:
                break
        if len(line) == size:
            return True
    
    return False


def _try_form_ships_from_cells_optimized(
    ship_cells: Set[Tuple[int, int]], 
    ship_sizes: List[int],
    config: GameConfig
) -> List[Ship]:
    """Optimized version with better backtracking order."""
    sorted_sizes = sorted(ship_sizes, reverse=True)
    
    # OPTIMIZATION 2: Pre-compute cell adjacency for faster checks
    adj_graph = defaultdict(set)
    for r, c in ship_cells:
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (r + dr, c + dc)
            if neighbor in ship_cells:
                adj_graph[(r, c)].add(neighbor)
    
    # OPTIMIZATION 3: Sort cells by number of neighbors (prioritize cells with more connections)
    def get_neighbor_count(cell):
        return len(adj_graph.get(cell, set()))
    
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
        
        # OPTIMIZATION 4: Try cells with more neighbors first (more likely to work)
        cells_to_try = sorted(remaining_cells, key=get_neighbor_count, reverse=True)
        
        for start_cell in cells_to_try:
            r, c = start_cell
            
            # Try orientations (horizontal first for larger ships, as they're more common)
            orientations = [True, False] if size > 1 else [True]
            
            for horizontal in orientations:
                ship_cells_set = _get_line_cells(r, c, size, horizontal, config)
                
                if ship_cells_set and ship_cells_set.issubset(remaining_cells):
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


def test_optimized_vs_original():
    """Compare optimized vs original implementation."""
    config = GameConfig(
        grid_width=10,
        grid_height=10,
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    print("=" * 70)
    print("COMPARING OPTIMIZED vs ORIGINAL SAMPLING")
    print("=" * 70)
    print(f"Board: {config.grid_width}x{config.grid_height}")
    print(f"Ships: {config.ship_sizes}")
    print()
    
    target_valid = 10
    
    # Test original
    print("Testing ORIGINAL implementation...")
    from test_sampling_efficiency import random_square_sampling
    
    original_attempts = []
    for i in range(target_valid):
        attempts = 0
        while True:
            attempts += 1
            placement = random_square_sampling(config, max_attempts=1)
            if placement:
                original_attempts.append(attempts)
                print(f"  Valid #{i+1}: {attempts:,} attempts")
                break
            if attempts % 50000 == 0:
                print(f"    ... attempt {attempts:,}")
    
    # Test optimized
    print("\nTesting OPTIMIZED implementation...")
    optimized_attempts = []
    for i in range(target_valid):
        attempts = 0
        while True:
            attempts += 1
            placement = random_square_sampling_optimized(config, max_attempts=1)
            if placement:
                optimized_attempts.append(attempts)
                print(f"  Valid #{i+1}: {attempts:,} attempts")
                break
            if attempts % 50000 == 0:
                print(f"    ... attempt {attempts:,}")
    
    # Compare
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    print(f"Original - Mean: {np.mean(original_attempts):,.1f}, Total: {sum(original_attempts):,}")
    print(f"Optimized - Mean: {np.mean(optimized_attempts):,.1f}, Total: {sum(optimized_attempts):,}")
    
    speedup = np.mean(original_attempts) / np.mean(optimized_attempts) if np.mean(optimized_attempts) > 0 else 0
    print(f"\nSpeedup: {speedup:.2f}x")
    print(f"Improvement: {(1 - np.mean(optimized_attempts) / np.mean(original_attempts)) * 100:.1f}%")
    
    # Visualize comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(original_attempts))
    width = 0.35
    
    ax.bar(x - width/2, original_attempts, width, label='Original', alpha=0.7, color='steelblue')
    ax.bar(x + width/2, optimized_attempts, width, label='Optimized', alpha=0.7, color='orange')
    
    ax.set_xlabel('Valid Placement Number', fontsize=11, fontweight='bold')
    ax.set_ylabel('Attempts Required', fontsize=11, fontweight='bold')
    ax.set_title('Original vs Optimized Sampling Efficiency', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('sampling_optimization_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\nVisualization saved to: sampling_optimization_comparison.png")


if __name__ == "__main__":
    test_optimized_vs_original()

