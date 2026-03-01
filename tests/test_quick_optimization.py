"""Quick test of key optimizations."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import random
from typing import List, Set, Tuple
from collections import defaultdict
import time

from battleship_bot import GameConfig, Ship


def _get_line_cells(start_row: int, start_col: int, size: int, horizontal: bool, config: GameConfig) -> Set[Tuple[int, int]]:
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


def _is_ship_valid(ship_cells: Set[Tuple[int, int]], other_ships: List[Ship], config: GameConfig) -> bool:
    """Check if a ship placement is valid given other ships."""
    forbidden = set()
    for ship in other_ships:
        forbidden.update(ship.cells)
        forbidden.update(ship.get_adjacent_cells())
    return not ship_cells.intersection(forbidden)


def _try_form_ships_original(ship_cells: Set[Tuple[int, int]], ship_sizes: List[int], config: GameConfig) -> List[Ship]:
    """Original backtracking."""
    sorted_sizes = sorted(ship_sizes, reverse=True)
    
    def backtrack(remaining_cells, remaining_sizes, formed_ships):
        if not remaining_sizes:
            return formed_ships if not remaining_cells else None
        if not remaining_cells:
            return None
        
        size = remaining_sizes[0]
        for start_cell in list(remaining_cells):
            r, c = start_cell
            for horizontal in [True, False]:
                ship_cells_set = _get_line_cells(r, c, size, horizontal, config)
                if ship_cells_set and ship_cells_set.issubset(remaining_cells):
                    if _is_ship_valid(ship_cells_set, formed_ships, config):
                        ship = Ship(cells=frozenset(ship_cells_set), size=size)
                        result = backtrack(remaining_cells - ship_cells_set, remaining_sizes[1:], formed_ships + [ship])
                        if result:
                            return result
        return None
    
    return backtrack(ship_cells.copy(), sorted_sizes, [])


def _try_form_ships_optimized(ship_cells: Set[Tuple[int, int]], ship_sizes: List[int], config: GameConfig) -> List[Ship]:
    """Optimized: pre-compute adjacency and try cells with more neighbors first."""
    sorted_sizes = sorted(ship_sizes, reverse=True)
    
    # Pre-compute adjacency
    adj_graph = defaultdict(int)
    for r, c in ship_cells:
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            if (r + dr, c + dc) in ship_cells:
                adj_graph[(r, c)] += 1
    
    def backtrack(remaining_cells, remaining_sizes, formed_ships):
        if not remaining_sizes:
            return formed_ships if not remaining_cells else None
        if not remaining_cells:
            return None
        
        size = remaining_sizes[0]
        # Sort by neighbor count (cells with more neighbors are more likely to work)
        cells_sorted = sorted(remaining_cells, key=lambda c: adj_graph.get(c, 0), reverse=True)
        
        for start_cell in cells_sorted:
            r, c = start_cell
            # Try horizontal first for larger ships (more common)
            orientations = [True, False] if size > 1 else [True]
            for horizontal in orientations:
                ship_cells_set = _get_line_cells(r, c, size, horizontal, config)
                if ship_cells_set and ship_cells_set.issubset(remaining_cells):
                    if _is_ship_valid(ship_cells_set, formed_ships, config):
                        ship = Ship(cells=frozenset(ship_cells_set), size=size)
                        result = backtrack(remaining_cells - ship_cells_set, remaining_sizes[1:], formed_ships + [ship])
                        if result:
                            return result
        return None
    
    return backtrack(ship_cells.copy(), sorted_sizes, [])


def test_optimization():
    """Test the optimization impact."""
    config = GameConfig(grid_width=10, grid_height=10, ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1])
    total_needed = sum(config.ship_sizes)
    all_cells = [(r, c) for r in range(config.grid_height) for c in range(config.grid_width)]
    
    print("Testing optimization: Pre-compute adjacency + smart cell ordering")
    print("=" * 70)
    
    # Generate some test cases
    test_cases = []
    for _ in range(100):
        selected_cells = set(random.sample(all_cells, total_needed))
        test_cases.append(selected_cells)
    
    # Test original
    print("\nOriginal implementation:")
    original_times = []
    original_success = 0
    start = time.time()
    for cells in test_cases:
        t0 = time.time()
        result = _try_form_ships_original(cells, config.ship_sizes.copy(), config)
        t1 = time.time()
        if result:
            original_success += 1
            original_times.append(t1 - t0)
    original_total = time.time() - start
    print(f"  Success rate: {original_success}/100")
    if original_times:
        print(f"  Avg time per success: {sum(original_times)/len(original_times)*1000:.2f}ms")
    print(f"  Total time: {original_total:.2f}s")
    
    # Test optimized
    print("\nOptimized implementation:")
    optimized_times = []
    optimized_success = 0
    start = time.time()
    for cells in test_cases:
        t0 = time.time()
        result = _try_form_ships_optimized(cells, config.ship_sizes.copy(), config)
        t1 = time.time()
        if result:
            optimized_success += 1
            optimized_times.append(t1 - t0)
    optimized_total = time.time() - start
    print(f"  Success rate: {optimized_success}/100")
    if optimized_times:
        print(f"  Avg time per success: {sum(optimized_times)/len(optimized_times)*1000:.2f}ms")
    print(f"  Total time: {optimized_total:.2f}s")
    
    if original_times and optimized_times:
        speedup = sum(original_times) / sum(optimized_times)
        print(f"\nSpeedup: {speedup:.2f}x faster")
        print(f"Time improvement: {(1 - sum(optimized_times)/sum(original_times))*100:.1f}%")


if __name__ == "__main__":
    test_optimization()

