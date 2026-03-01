"""Optimized sampler with early rejection and smarter backtracking.

Key optimizations:
1. Fast connectivity check - reject if cells can't form contiguous segments
2. Pre-compute adjacency graph once
3. Smart cell ordering in backtracking (try cells with more neighbors first)
4. Early termination when largest ship can't be formed
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Set, Tuple, Optional
from collections import defaultdict
import random

from battleship_bot import GameConfig, Ship


def can_form_ships_fast(cells: Set[Tuple[int, int]], ship_sizes: List[int], config: GameConfig) -> bool:
    """Fast pre-check: can these cells form the required ships?
    
    Returns False quickly if cells are clearly invalid, avoiding expensive backtracking.
    """
    if len(cells) != sum(ship_sizes):
        return False
    
    # Quick connectivity check: find connected components
    adj = defaultdict(set)
    for r, c in cells:
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (r + dr, c + dc)
            if neighbor in cells:
                adj[(r, c)].add(neighbor)
    
    # Find all connected components
    visited = set()
    components = []
    for cell in cells:
        if cell in visited:
            continue
        component = set()
        stack = [cell]
        visited.add(cell)
        while stack:
            current = stack.pop()
            component.add(current)
            for neighbor in adj.get(current, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    
    # If we have more components than ships, impossible
    if len(components) > len(ship_sizes):
        return False
    
    # Quick check: largest component must be at least as large as largest ship
    if components:
        max_component_size = max(len(c) for c in components)
        max_ship_size = max(ship_sizes)
        if max_component_size < max_ship_size:
            return False
    
    return True


def try_form_ships_optimized(
    ship_cells: Set[Tuple[int, int]], 
    ship_sizes: List[int],
    config: GameConfig
) -> Optional[List[Ship]]:
    """Optimized ship formation with smart backtracking."""
    sorted_sizes = sorted(ship_sizes, reverse=True)
    
    # Pre-compute adjacency counts (used for ordering)
    adj_counts = defaultdict(int)
    for r, c in ship_cells:
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            if (r + dr, c + dc) in ship_cells:
                adj_counts[(r, c)] += 1
    
    def backtrack(remaining_cells: Set[Tuple[int, int]], remaining_sizes: List[int], formed_ships: List[Ship]) -> Optional[List[Ship]]:
        if not remaining_sizes:
            return formed_ships if not remaining_cells else None
        if not remaining_cells:
            return None
        
        size = remaining_sizes[0]
        
        # Sort cells by adjacency count (cells with more neighbors are better candidates)
        cells_to_try = sorted(remaining_cells, key=lambda c: adj_counts.get(c, 0), reverse=True)
        
        for start_cell in cells_to_try:
            r, c = start_cell
            
            # Try horizontal first (more common for larger ships)
            for horizontal in [True, False]:
                ship_cells_set = _get_line_cells(r, c, size, horizontal, config)
                
                if ship_cells_set and ship_cells_set.issubset(remaining_cells):
                    if _is_ship_valid(ship_cells_set, formed_ships, config):
                        ship = Ship(cells=frozenset(ship_cells_set), size=size)
                        result = backtrack(
                            remaining_cells - ship_cells_set,
                            remaining_sizes[1:],
                            formed_ships + [ship]
                        )
                        if result is not None:
                            return result
        
        return None
    
    return backtrack(ship_cells.copy(), sorted_sizes, [])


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


# Example usage and integration point
def sample_placement_optimized(config: GameConfig, max_attempts: int = 100000) -> Optional[List[Ship]]:
    """Sample a valid placement with optimizations."""
    total_needed = sum(config.ship_sizes)
    all_cells = [(r, c) for r in range(config.grid_height) for c in range(config.grid_width)]
    
    for _ in range(max_attempts):
        selected_cells = set(random.sample(all_cells, total_needed))
        
        # Fast early rejection
        if not can_form_ships_fast(selected_cells, config.ship_sizes, config):
            continue
        
        # Try to form ships (now with optimized backtracking)
        placement = try_form_ships_optimized(selected_cells, config.ship_sizes.copy(), config)
        if placement:
            return placement
    
    return None

