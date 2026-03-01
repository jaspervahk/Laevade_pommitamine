"""Uniform Monte-Carlo board generator for Estonian Battleship variant.

Implements Sequential Importance Sampling (SIS) with exact weight tracking
to generate uniformly sampled valid board placements.
"""

import math
import random
from dataclasses import dataclass
from typing import List, Set, Tuple, Optional, FrozenSet
from collections import defaultdict


@dataclass(frozen=True)
class ShipPosition:
    """A candidate ship placement position.
    
    Attributes:
        length: Length of the ship.
        orientation: True for horizontal, False for vertical.
        anchor: (x, y) coordinate of the ship's starting position.
    """
    length: int
    orientation: bool  # True = horizontal, False = vertical
    anchor: Tuple[int, int]  # (x, y) = (row, col)
    
    def get_occupied_cells(self, width: int, height: int) -> Optional[Set[Tuple[int, int]]]:
        """Get the cells occupied by this ship placement.
        
        Returns None if the placement is out of bounds.
        """
        r, c = self.anchor
        cells = set()
        
        for i in range(self.length):
            if self.orientation:
                cell = (r, c + i)
            else:
                cell = (r + i, c)
            
            # Check bounds
            if not (0 <= cell[0] < height and 0 <= cell[1] < width):
                return None
            
            cells.add(cell)
        
        return cells
    
    def get_blocked_cells(self, width: int, height: int) -> Set[Tuple[int, int]]:
        """Get all cells that would be blocked by this ship (8-neighbors).
        
        Returns only adjacent cells (not the ship's own cells).
        """
        occupied = self.get_occupied_cells(width, height)
        if occupied is None:
            return set()
        
        blocked = set()
        
        # Add all 8-neighbors (excluding the ship's own cells)
        for r, c in occupied:
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < height and 0 <= nc < width:
                        cell = (nr, nc)
                        # Only add if it's not part of the ship itself
                        if cell not in occupied:
                            blocked.add(cell)
        
        return blocked


class Board:
    """Board representation with occupied and blocked squares.
    
    A square is legal iff it is:
    - not occupied
    - not blocked (adjacent to any occupied square)
    """
    
    def __init__(self, width: int, height: int):
        """Initialize an empty board.
        
        Args:
            width: Board width (columns).
            height: Board height (rows).
        """
        self.width = width
        self.height = height
        self._occupied: Set[Tuple[int, int]] = set()
        self._blocked: Set[Tuple[int, int]] = set()
    
    def clone(self) -> "Board":
        """Create a deep copy of this board."""
        new_board = Board(self.width, self.height)
        new_board._occupied = self._occupied.copy()
        new_board._blocked = self._blocked.copy()
        return new_board
    
    def can_place(self, position: ShipPosition) -> bool:
        """Check if a ship position can be legally placed.
        
        Args:
            position: The ship position to check.
            
        Returns:
            True if the position is legal (not occupied, not blocked).
        """
        occupied = position.get_occupied_cells(self.width, self.height)
        if occupied is None:
            return False
        
        # Check if any cell is already occupied or blocked
        for cell in occupied:
            if cell in self._occupied or cell in self._blocked:
                return False
        
        return True
    
    def place(self, position: ShipPosition) -> None:
        """Place a ship on the board.
        
        Updates occupied and blocked sets.
        
        Args:
            position: The ship position to place.
            
        Raises:
            ValueError: If the position is not legal.
        """
        if not self.can_place(position):
            raise ValueError(f"Cannot place ship at {position.anchor}")
        
        occupied = position.get_occupied_cells(self.width, self.height)
        blocked = position.get_blocked_cells(self.width, self.height)
        
        self._occupied.update(occupied)
        self._blocked.update(blocked)
    
    def is_valid_final(self, fleet: List[int]) -> bool:
        """Check if the board is a valid final state for the given fleet.
        
        Args:
            fleet: List of ship lengths that should be placed.
            
        Returns:
            True if the board has exactly the right number of occupied cells
            and matches the fleet requirements.
        """
        expected_cells = sum(fleet)
        return len(self._occupied) == expected_cells
    
    def get_canonical_representation(self) -> FrozenSet[Tuple[int, int]]:
        """Get canonical representation of this board.
        
        Returns:
            Frozenset of all occupied cell coordinates.
        """
        return frozenset(self._occupied)
    
    def get_occupied_cells(self) -> Set[Tuple[int, int]]:
        """Get all occupied cells."""
        return self._occupied.copy()
    
    def get_blocked_cells(self) -> Set[Tuple[int, int]]:
        """Get all blocked cells."""
        return self._blocked.copy()


class PlacementEnumerator:
    """Enumerates all legal placements for a ship on a given board."""
    
    def enumerate(self, board: Board, ship_length: int) -> List[ShipPosition]:
        """Enumerate all legal placements for a ship of given length.
        
        Args:
            board: Current board state.
            ship_length: Length of the ship to place.
            
        Returns:
            List of all legal ShipPosition objects.
        """
        placements = []
        
        # Try all possible positions and orientations
        for r in range(board.height):
            for c in range(board.width):
                for horizontal in [True, False]:
                    position = ShipPosition(
                        length=ship_length,
                        orientation=horizontal,
                        anchor=(r, c)
                    )
                    
                    if board.can_place(position):
                        placements.append(position)
        
        return placements


class ImportanceSampler:
    """Implements Sequential Importance Sampling (SIS) with exact weight tracking.
    
    Places ships in descending order of length, tracking log-weights
    for each placement decision.
    """
    
    def __init__(self, width: int, height: int, fleet: List[int], seed: Optional[int] = None):
        """Initialize the sampler.
        
        Args:
            width: Board width.
            height: Board height.
            fleet: List of ship lengths (will be sorted descending).
            seed: Random seed for reproducibility.
        """
        self.width = width
        self.height = height
        # Sort fleet in descending order, preserving multiplicity
        self.fleet = sorted(fleet, reverse=True)
        self.enumerator = PlacementEnumerator()
        
        if seed is not None:
            random.seed(seed)
    
    def sample(self) -> Tuple[Optional[Board], float]:
        """Generate a single sample using SIS.
        
        Returns:
            Tuple of (board, log_weight):
            - board: Completed board or None if sampling failed
            - log_weight: Log of importance weight (or -inf if failed)
        """
        board = Board(self.width, self.height)
        log_weight = 0.0
        
        for ship_length in self.fleet:
            # Enumerate all legal placements
            placements = self.enumerator.enumerate(board, ship_length)
            k = len(placements)
            
            if k == 0:
                # Cannot place this ship - reject sample
                return None, float('-inf')
            
            # Choose uniformly at random
            chosen = random.choice(placements)
            
            # Update weight: w(P) = ∏ k_i, so log(w) = Σ log(k_i)
            log_weight += math.log(k)
            
            # Place the ship
            board.place(chosen)
        
        return board, log_weight


class SamplerController:
    """Controls repeated sampling and weight normalization."""
    
    def __init__(self, width: int, height: int, fleet: List[int], seed: Optional[int] = None):
        """Initialize the controller.
        
        Args:
            width: Board width.
            height: Board height.
            fleet: List of ship lengths.
            seed: Random seed for reproducibility.
        """
        self.sampler = ImportanceSampler(width, height, fleet, seed)
    
    def generate_samples(self, n_samples: int) -> Tuple[List[Tuple[Board, float]], List[float]]:
        """Generate multiple samples with weight normalization.
        
        Args:
            n_samples: Number of samples to generate.
            
        Returns:
            Tuple of:
            - raw_samples: List of (board, log_weight) tuples
            - normalized_probs: List of normalized probabilities
        """
        raw_samples = []
        
        # Generate samples (silently retry on rejection)
        attempts = 0
        max_attempts = n_samples * 1000  # Safety limit
        
        while len(raw_samples) < n_samples and attempts < max_attempts:
            attempts += 1
            board, log_weight = self.sampler.sample()
            
            if board is not None:
                raw_samples.append((board, log_weight))
        
        if len(raw_samples) < n_samples:
            raise RuntimeError(
                f"Failed to generate {n_samples} samples after {attempts} attempts. "
                f"Only got {len(raw_samples)} valid samples."
            )
        
        # Normalize weights using log-sum-exp
        log_weights = [log_w for _, log_w in raw_samples]
        log_sum_exp = self._log_sum_exp(log_weights)
        
        normalized_probs = [
            math.exp(log_w - log_sum_exp) for log_w in log_weights
        ]
        
        return raw_samples, normalized_probs
    
    @staticmethod
    def _log_sum_exp(log_values: List[float]) -> float:
        """Compute log(sum(exp(values))) numerically stably.
        
        Uses the identity: log(sum(exp(x_i))) = max(x_i) + log(sum(exp(x_i - max(x_i))))
        """
        if not log_values:
            return float('-inf')
        
        max_log = max(log_values)
        if max_log == float('-inf'):
            return float('-inf')
        
        # Compute sum of exp(log_value - max_log)
        sum_exp = sum(math.exp(log_val - max_log) for log_val in log_values)
        
        return max_log + math.log(sum_exp)


class ExhaustiveEnumerator:
    """Exhaustive enumeration for small boards (validation mode).
    
    Only used for boards with ≤ 10 total ship squares.
    """
    
    def __init__(self, width: int, height: int, fleet: List[int]):
        """Initialize the enumerator.
        
        Args:
            width: Board width.
            height: Board height.
            fleet: List of ship lengths.
        """
        self.width = width
        self.height = height
        self.fleet = sorted(fleet, reverse=True)  # Sort descending
        self.enumerator = PlacementEnumerator()
    
    def enumerate_all(self) -> List[FrozenSet[Tuple[int, int]]]:
        """Enumerate all valid final boards.
        
        Returns:
            List of canonical board representations (frozensets of occupied cells).
            Duplicates are removed.
        """
        if sum(self.fleet) > 10:
            raise ValueError(
                f"Exhaustive enumeration only for small boards (≤10 ship cells). "
                f"This board has {sum(self.fleet)} ship cells."
            )
        
        all_boards = []
        self._enumerate_recursive(Board(self.width, self.height), self.fleet, all_boards)
        
        # Return canonical representations and deduplicate
        canonical_boards = set(board.get_canonical_representation() for board in all_boards)
        return list(canonical_boards)
    
    def _enumerate_recursive(
        self,
        board: Board,
        remaining_fleet: List[int],
        results: List[Board]
    ) -> None:
        """Recursive backtracking to enumerate all valid placements."""
        if not remaining_fleet:
            # All ships placed - check validity
            if board.is_valid_final(self.fleet):
                results.append(board.clone())
            return
        
        ship_length = remaining_fleet[0]
        rest_fleet = remaining_fleet[1:]
        
        # Enumerate all legal placements for this ship
        placements = self.enumerator.enumerate(board, ship_length)
        
        # Try each placement
        for position in placements:
            new_board = board.clone()
            new_board.place(position)
            self._enumerate_recursive(new_board, rest_fleet, results)
