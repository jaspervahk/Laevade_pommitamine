"""Battleship bot decision engine."""

from typing import Tuple, Optional, List
from collections import defaultdict
import random

from .config import GameConfig
from .game_state import GameState
from .sampler import PlacementSampler
from .board import Ship


class BattleshipBot:
    """Bot that plays Battleship using sampling-based strategy.
    
    Each turn, the bot:
    1. Samples valid placements consistent with current state
    2. Counts ship presence frequency for each cell
    3. Shoots the cell with highest frequency
    """
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.sampler = PlacementSampler(config)
    
    def choose_shot(
        self, 
        state: GameState,
        num_samples: Optional[int] = None
    ) -> Tuple[int, int]:
        """Choose the best cell to shoot.
        
        Args:
            state: Current game state.
            num_samples: Number of placements to sample (default: config.num_samples).
            
        Returns:
            (row, col) of the cell to shoot.
        """
        if num_samples is None:
            num_samples = self.config.num_samples
        
        # Get unknown cells (valid targets)
        unknown = state.unknown_cells
        if not unknown:
            raise ValueError("No valid targets remaining")
        
        # If game is over, shouldn't be called
        if state.is_game_over:
            raise ValueError("Game is already over")
        
        # Sample valid placements
        placements = self.sampler.sample_placements(state, num_samples)
        
        if not placements:
            # Fallback: if no valid placements found, shoot randomly
            # This shouldn't happen in a valid game state
            return self._random_shot(unknown)
        
        # Count frequencies
        frequencies = self.sampler.count_cell_frequencies(placements)
        
        # Find cell with maximum frequency among unknown cells
        best_cell = None
        best_count = -1
        
        # Shuffle unknown cells to randomize ties
        unknown_list = list(unknown)
        random.shuffle(unknown_list)
        
        for cell in unknown_list:
            count = frequencies.get(cell, 0)
            if count > best_count:
                best_count = count
                best_cell = cell
        
        if best_cell is None or best_count == 0:
            # No sampled placement has ships in unknown cells
            # This could happen if all remaining ships must be in known hit positions
            # Fall back to random among unknown
            return self._random_shot(unknown)
        
        return best_cell
    
    def _random_shot(self, unknown: set) -> Tuple[int, int]:
        """Choose a random unknown cell."""
        return random.choice(list(unknown))
    
    def get_cell_probabilities(
        self,
        state: GameState,
        num_samples: Optional[int] = None
    ) -> defaultdict:
        """Get probability estimate for each cell containing a ship.
        
        Useful for visualization and debugging.
        
        Returns:
            Dict mapping (row, col) to probability (0.0 to 1.0).
        """
        if num_samples is None:
            num_samples = self.config.num_samples
        
        placements = self.sampler.sample_placements(state, num_samples)
        
        if not placements:
            return defaultdict(float)
        
        frequencies = self.sampler.count_cell_frequencies(placements)
        
        probabilities = defaultdict(float)
        for cell, count in frequencies.items():
            probabilities[cell] = count / len(placements)
        
        return probabilities

