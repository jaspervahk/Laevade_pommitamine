"""Calculate exact expected value for 5x5 board with ships [2,1,1].

Strategy: Always shoot the square most likely to contain a ship.
Ties broken by position (left to right, top to bottom).

This uses ALL valid placements (no sampling) for exact calculation.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Set, Tuple, Dict, Optional
from collections import defaultdict
from dataclasses import dataclass, field
from battleship_bot import GameConfig, Ship, Board


def enumerate_all_placements(config: GameConfig) -> List[List[Ship]]:
    """Enumerate ALL valid ship placements (optimized)."""
    
    def place_ships_recursive(
        occupied: Set[Tuple[int, int]],
        forbidden: Set[Tuple[int, int]],  # Cells that can't have ships (adjacent to placed ships)
        remaining_sizes: List[int],
        current_placement: List[Ship],
        all_placements: List[List[Ship]]
    ):
        if not remaining_sizes:
            all_placements.append([Ship(cells=s.cells, size=s.size) for s in current_placement])
            return
        
        size = remaining_sizes[0]
        rest = remaining_sizes[1:]
        
        # Pre-compute available cells (not occupied or forbidden)
        available = set()
        for r in range(config.grid_height):
            for c in range(config.grid_width):
                cell = (r, c)
                if cell not in occupied and cell not in forbidden:
                    available.add(cell)
        
        # Try each available cell as potential start
        for start_cell in available:
            r, c = start_cell
            
            # Try horizontal and vertical orientations
            for horizontal in [True, False]:
                # Generate ship cells
                ship_cells = set()
                valid = True
                for i in range(size):
                    if horizontal:
                        nr, nc = r, c + i
                    else:
                        nr, nc = r + i, c
                    
                    if not (0 <= nr < config.grid_height and 0 <= nc < config.grid_width):
                        valid = False
                        break
                    if (nr, nc) in occupied or (nr, nc) in forbidden:
                        valid = False
                        break
                    ship_cells.add((nr, nc))
                
                if not valid or len(ship_cells) != size:
                    continue
                
                # Calculate new forbidden cells (adjacent to this ship)
                new_forbidden = set()
                for sr, sc in ship_cells:
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = sr + dr, sc + dc
                            if 0 <= nr < config.grid_height and 0 <= nc < config.grid_width:
                                if (nr, nc) not in ship_cells and (nr, nc) not in occupied:
                                    new_forbidden.add((nr, nc))
                
                # Recurse
                ship = Ship(cells=frozenset(ship_cells), size=size)
                current_placement.append(ship)
                new_occupied = occupied | ship_cells
                new_forbidden_combined = forbidden | new_forbidden
                
                place_ships_recursive(
                    new_occupied,
                    new_forbidden_combined,
                    rest,
                    current_placement,
                    all_placements
                )
                current_placement.pop()
    
    # Sort sizes descending for efficiency
    sorted_sizes = sorted(config.ship_sizes, reverse=True)
    all_placements = []
    place_ships_recursive(set(), set(), sorted_sizes, [], all_placements)
    
    return all_placements


def placement_to_cells(placement: List[Ship]) -> Set[Tuple[int, int]]:
    """Convert placement to set of occupied cells."""
    cells = set()
    for ship in placement:
        cells.update(ship.cells)
    return cells


def get_ship_at_cell(placement: List[Ship], cell: Tuple[int, int]) -> Optional[Ship]:
    """Get the ship at a given cell, if any."""
    for ship in placement:
        if cell in ship.cells:
            return ship
    return None


@dataclass
class ExactGameState:
    """Track game state for exact calculation."""
    config: GameConfig
    shots: Set[Tuple[int, int]] = field(default_factory=set)
    hits: Set[Tuple[int, int]] = field(default_factory=set)
    sunk_ships: List[Ship] = field(default_factory=list)
    sunk_cells: Set[Tuple[int, int]] = field(default_factory=set)
    remaining_sizes: List[int] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.remaining_sizes:
            self.remaining_sizes = self.config.ship_sizes.copy()
    
    @property
    def unsunk_hits(self) -> Set[Tuple[int, int]]:
        return self.hits - self.sunk_cells
    
    def get_forbidden_cells(self) -> Set[Tuple[int, int]]:
        """Cells that cannot contain ships."""
        forbidden = self.shots.copy()
        
        # Diagonal cells around unsunk hits
        for r, c in self.unsunk_hits:
            for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.config.grid_height and 0 <= nc < self.config.grid_width:
                    forbidden.add((nr, nc))
        
        # All cells adjacent to sunk ships
        for ship in self.sunk_ships:
            for r, c in ship.cells:
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.config.grid_height and 0 <= nc < self.config.grid_width:
                            forbidden.add((nr, nc))
        
        return forbidden


def filter_consistent_placements(
    all_placements: List[List[Ship]], 
    state: ExactGameState
) -> List[List[Ship]]:
    """Filter placements consistent with current game state (optimized)."""
    consistent = []
    forbidden = state.get_forbidden_cells()
    misses = state.shots - state.hits
    
    # Pre-compute sunk ship cells set for faster checking
    sunk_cells_set = state.sunk_cells
    
    for placement in all_placements:
        cells = placement_to_cells(placement)
        
        # Fast checks first
        # Check: all hits must be in ship cells
        if not state.hits.issubset(cells):
            continue
        
        # Check: no ship cells in misses
        if cells.intersection(misses):
            continue
        
        # Check: no ship cells in forbidden (except hits)
        ship_cells_non_hit = cells - state.hits
        if ship_cells_non_hit.intersection(forbidden):
            continue
        
        # Check: sunk ships match
        sunk_cells_in_placement = set()
        for ship in placement:
            if ship.cells.issubset(state.hits):
                sunk_cells_in_placement.update(ship.cells)
        
        if sunk_cells_in_placement != sunk_cells_set:
            continue
        
        # Check: remaining ship sizes match
        remaining_in_placement = []
        for ship in placement:
            if not ship.cells.issubset(sunk_cells_set):
                remaining_in_placement.append(ship.size)
        
        if sorted(remaining_in_placement) != sorted(state.remaining_sizes):
            continue
        
        consistent.append(placement)
    
    return consistent


def count_cell_frequencies(
    placements: List[List[Ship]], 
    config: GameConfig,
    exclude_cells: Set[Tuple[int, int]]
) -> Dict[Tuple[int, int], int]:
    """Count how often each cell has a ship across all placements."""
    frequencies = defaultdict(int)
    
    for placement in placements:
        cells = placement_to_cells(placement)
        for cell in cells:
            if cell not in exclude_cells:
                frequencies[cell] += 1
    
    return frequencies


def choose_shot(
    placements: List[List[Ship]], 
    state: ExactGameState
) -> Tuple[int, int]:
    """Choose shot: highest frequency, ties broken by position (top-to-bottom, left-to-right)."""
    frequencies = count_cell_frequencies(placements, state.config, state.shots)
    
    if not frequencies:
        # Should not happen in a valid game
        raise ValueError("No valid shots remaining")
    
    best_cell = None
    best_count = -1
    
    # Iterate in position order (top-to-bottom, left-to-right)
    for r in range(state.config.grid_height):
        for c in range(state.config.grid_width):
            cell = (r, c)
            if cell in state.shots:
                continue
            count = frequencies.get(cell, 0)
            if count > best_count:
                best_count = count
                best_cell = cell
    
    return best_cell


def simulate_game(
    target_placement: List[Ship], 
    all_placements: List[List[Ship]], 
    config: GameConfig,
    cache: Optional[Dict] = None
) -> int:
    """Simulate a game against a specific placement, return number of shots."""
    if cache is None:
        cache = {}
    
    state = ExactGameState(config)
    target_cells = placement_to_cells(target_placement)
    
    shot_count = 0
    
    while state.remaining_sizes:
        # Create cache key from state
        cache_key = (
            frozenset(state.shots),
            frozenset(state.hits),
            frozenset(state.sunk_cells),
            tuple(sorted(state.remaining_sizes))
        )
        
        # Check cache
        if cache_key in cache:
            consistent = cache[cache_key]
        else:
            consistent = filter_consistent_placements(all_placements, state)
            cache[cache_key] = consistent
        
        if not consistent:
            raise ValueError(f"No consistent placements found at shot {shot_count}")
        
        # Choose shot
        shot = choose_shot(consistent, state)
        shot_count += 1
        state.shots.add(shot)
        
        # Process result
        if shot in target_cells:
            state.hits.add(shot)
            
            # Check if any ship is now sunk
            for ship in target_placement:
                if ship.cells.issubset(state.hits) and ship not in state.sunk_ships:
                    state.sunk_ships.append(ship)
                    state.sunk_cells.update(ship.cells)
                    state.remaining_sizes.remove(ship.size)
    
    return shot_count


def calculate_exact_expected_value(config: GameConfig):
    """Calculate exact expected value for given board configuration."""
    
    print("=" * 70)
    print("EXACT EXPECTED VALUE CALCULATION")
    print("=" * 70)
    print(f"Board: {config.grid_width}x{config.grid_height}")
    print(f"Ships: {config.ship_sizes}")
    print()
    
    # Step 1: Enumerate all placements
    print("Step 1: Enumerating all valid placements...")
    all_placements = enumerate_all_placements(config)
    print(f"  Found {len(all_placements)} valid placements")
    print()
    
    # Step 2: Simulate game for each placement
    print("Step 2: Simulating game for each placement...")
    shots_needed = []
    cache = {}  # Cache consistent placements for efficiency
    
    for i, placement in enumerate(all_placements):
        if (i + 1) % 100 == 0 or (i + 1) % 10 == 0 and len(all_placements) <= 100:
            print(f"  Progress: {i+1}/{len(all_placements)}")
        
        shots = simulate_game(placement, all_placements, config, cache)
        shots_needed.append(shots)
    
    print(f"  Completed all {len(all_placements)} simulations")
    print()
    
    # Step 3: Calculate statistics
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    total_shots = sum(shots_needed)
    expected_value = total_shots / len(shots_needed)
    
    print(f"Total placements: {len(all_placements)}")
    print(f"Total shots across all games: {total_shots}")
    print()
    print(f"EXACT EXPECTED VALUE: {expected_value:.6f} shots")
    print()
    
    # Distribution
    from collections import Counter
    distribution = Counter(shots_needed)
    
    print("Distribution of shots needed:")
    print("-" * 50)
    for shots in sorted(distribution.keys()):
        count = distribution[shots]
        pct = count / len(all_placements) * 100
        bar = "█" * int(pct * 2)
        print(f"  {shots:2d} shots: {count:4d} placements ({pct:5.2f}%) {bar}")
    print("-" * 50)
    
    print()
    print(f"Minimum shots: {min(shots_needed)}")
    print(f"Maximum shots: {max(shots_needed)}")
    
    import numpy as np
    print(f"Median shots: {np.median(shots_needed):.1f}")
    print(f"Std deviation: {np.std(shots_needed):.4f}")
    
    return expected_value, shots_needed, all_placements


if __name__ == "__main__":
    import sys
    
    # Test on smaller board first
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        print("Testing on 4x2 board with ships [2,1]...")
        config = GameConfig(grid_width=2, grid_height=4, ship_sizes=[2, 1])
        expected_value, shots_needed, placements = calculate_exact_expected_value(config)
        print("\n" + "=" * 70)
        print(f"TEST RESULT: Expected value = {expected_value:.6f} shots")
        print("=" * 70)
    else:
        print("Calculating for 5x5 board with ships [2,1,1]...")
        config = GameConfig(grid_width=5, grid_height=5, ship_sizes=[2, 1, 1])
        expected_value, shots_needed, placements = calculate_exact_expected_value(config)
        print("\n" + "=" * 70)
        print(f"FINAL ANSWER: Expected value = {expected_value:.6f} shots")
        print("=" * 70)

