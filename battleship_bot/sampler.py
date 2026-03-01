"""Placement sampler for generating valid ship configurations consistent with game state."""

import random
from typing import List, Set, Tuple, Optional
from collections import defaultdict

from .config import GameConfig
from .game_state import GameState
from .board import Board, Ship


class PlacementSampler:
    """Samples valid ship placements consistent with current game state.
    
    Uses rejection sampling: randomly select cells, then validate if they
    can form valid ship placements for the remaining fleet.
    """
    
    def __init__(self, config: GameConfig):
        self.config = config
    
    def sample_placements(
        self, 
        state: GameState, 
        num_samples: int,
        max_attempts_per_sample: int = 1000
    ) -> List[List[Ship]]:
        """Generate valid placements consistent with current game state.
        
        Args:
            state: Current game state with shots and results.
            num_samples: Number of valid placements to generate.
            max_attempts_per_sample: Max rejection sampling attempts per sample.
            
        Returns:
            List of valid ship placements (each placement is a list of Ships).
        """
        valid_placements = []
        total_attempts = 0
        max_total_attempts = num_samples * max_attempts_per_sample
        
        while len(valid_placements) < num_samples and total_attempts < max_total_attempts:
            total_attempts += 1
            placement = self._try_sample_placement(state)
            if placement is not None:
                valid_placements.append(placement)
        
        return valid_placements
    
    def _try_sample_placement(self, state: GameState) -> Optional[List[Ship]]:
        """Try to generate a single valid placement.
        
        Strategy:
        1. Start with cells that MUST have ships (unsunk hits)
        2. Determine how many more ship cells we need
        3. Sample random cells from eligible pool
        4. Check if combined cells can form valid fleet
        """
        remaining_sizes = state.remaining_ship_sizes.copy()
        if not remaining_sizes:
            return []
        
        # Cells that must be part of ships
        must_have_ships = state.unsunk_hits.copy()
        
        # Total cells needed for remaining ships
        total_needed = sum(remaining_sizes)
        additional_needed = total_needed - len(must_have_ships)
        
        if additional_needed < 0:
            # More hits than ship cells needed - something's wrong
            return None
        
        # Eligible cells for random selection (unknown, not forbidden)
        eligible = state.get_eligible_cells() - must_have_ships
        
        if len(eligible) < additional_needed:
            # Not enough eligible cells
            return None
        
        # Randomly select additional cells
        if additional_needed > 0:
            additional_cells = set(random.sample(list(eligible), additional_needed))
        else:
            additional_cells = set()
        
        # All cells that should have ships
        ship_cells = must_have_ships | additional_cells
        
        # Try to form valid ships from these cells
        return self._try_form_ships(ship_cells, remaining_sizes, state)
    
    def _try_form_ships(
        self, 
        ship_cells: Set[Tuple[int, int]], 
        ship_sizes: List[int],
        state: GameState
    ) -> Optional[List[Ship]]:
        """Try to form valid ships from a set of cells.
        
        This checks if the given cells can be partitioned into ships
        of the required sizes, where each ship is a contiguous
        horizontal or vertical line.
        """
        # Sort sizes descending (place larger ships first)
        sorted_sizes = sorted(ship_sizes, reverse=True)
        
        # Try to assign cells to ships using backtracking
        return self._backtrack_form_ships(
            ship_cells.copy(), 
            sorted_sizes, 
            [], 
            state
        )
    
    def _backtrack_form_ships(
        self,
        remaining_cells: Set[Tuple[int, int]],
        remaining_sizes: List[int],
        formed_ships: List[Ship],
        state: GameState
    ) -> Optional[List[Ship]]:
        """Backtracking algorithm to form ships from cells."""
        if not remaining_sizes:
            # All ships formed, check if all cells used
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
                ship_cells = self._get_line_cells(r, c, size, horizontal)
                
                # Check if all ship cells are available
                if ship_cells and ship_cells.issubset(remaining_cells):
                    # Check if this ship placement is valid (doesn't touch other formed ships)
                    if self._is_ship_valid(ship_cells, formed_ships, state):
                        # Create ship and recurse
                        ship = Ship(cells=frozenset(ship_cells), size=size)
                        new_remaining = remaining_cells - ship_cells
                        new_formed = formed_ships + [ship]
                        
                        result = self._backtrack_form_ships(
                            new_remaining, rest_sizes, new_formed, state
                        )
                        if result is not None:
                            return result
        
        return None
    
    def _get_line_cells(
        self, 
        start_row: int, 
        start_col: int, 
        size: int, 
        horizontal: bool
    ) -> Optional[Set[Tuple[int, int]]]:
        """Get cells for a line starting at given position."""
        cells = set()
        for i in range(size):
            if horizontal:
                r, c = start_row, start_col + i
            else:
                r, c = start_row + i, start_col
            
            # Check bounds
            if not (0 <= r < self.config.grid_height and 0 <= c < self.config.grid_width):
                return None
            cells.add((r, c))
        
        return cells
    
    def _is_ship_valid(
        self, 
        ship_cells: Set[Tuple[int, int]], 
        other_ships: List[Ship],
        state: GameState
    ) -> bool:
        """Check if a ship placement is valid given other ships."""
        # Get all cells occupied or adjacent to other ships
        forbidden = set()
        for ship in other_ships:
            forbidden.update(ship.cells)
            forbidden.update(ship.get_adjacent_cells())
        
        # Also add cells adjacent to already sunk ships
        for sunk in state.sunk_ships:
            forbidden.update(sunk.cells)
            for r, c in sunk.cells:
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        forbidden.add((r + dr, c + dc))
        
        # Ship cells cannot overlap with forbidden
        return not ship_cells.intersection(forbidden)
    
    def count_cell_frequencies(
        self, 
        placements: List[List[Ship]]
    ) -> defaultdict:
        """Count how often each cell appears in the sampled placements.
        
        Returns:
            Dict mapping (row, col) to count of placements containing a ship there.
        """
        frequencies = defaultdict(int)
        for placement in placements:
            for ship in placement:
                for cell in ship.cells:
                    frequencies[cell] += 1
        return frequencies

