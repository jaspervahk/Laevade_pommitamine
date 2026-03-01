"""Board representation and ship placement logic."""

from dataclasses import dataclass
from typing import List, Set, Tuple, Optional
import random

from .config import GameConfig


@dataclass(frozen=True)
class Ship:
    """A ship on the board.
    
    Attributes:
        cells: Frozenset of (row, col) coordinates occupied by the ship.
        size: Size of the ship.
    """
    cells: frozenset
    size: int
    
    @classmethod
    def from_position(cls, row: int, col: int, size: int, horizontal: bool) -> "Ship":
        """Create a ship from starting position and orientation."""
        if horizontal:
            cells = frozenset((row, col + i) for i in range(size))
        else:
            cells = frozenset((row + i, col) for i in range(size))
        return cls(cells=cells, size=size)
    
    def get_adjacent_cells(self) -> Set[Tuple[int, int]]:
        """Get all cells adjacent to this ship (including diagonals)."""
        adjacent = set()
        for r, c in self.cells:
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    adjacent.add((r + dr, c + dc))
        return adjacent - self.cells


class Board:
    """Game board with ship placements."""
    
    def __init__(self, config: GameConfig):
        """Initialize an empty board."""
        self.config = config
        self.ships: List[Ship] = []
        self._occupied: Set[Tuple[int, int]] = set()
        self._forbidden: Set[Tuple[int, int]] = set()  # Cells that cannot have ships (adjacent to placed ships)
    
    @property
    def width(self) -> int:
        return self.config.grid_width
    
    @property
    def height(self) -> int:
        return self.config.grid_height
    
    def is_valid_cell(self, row: int, col: int) -> bool:
        """Check if a cell is within board bounds."""
        return 0 <= row < self.height and 0 <= col < self.width
    
    def get_all_cells(self) -> Set[Tuple[int, int]]:
        """Get all cells on the board."""
        return {(r, c) for r in range(self.height) for c in range(self.width)}
    
    def can_place_ship(self, ship: Ship) -> bool:
        """Check if a ship can be placed without conflicts."""
        for r, c in ship.cells:
            if not self.is_valid_cell(r, c):
                return False
            if (r, c) in self._occupied or (r, c) in self._forbidden:
                return False
        return True
    
    def place_ship(self, ship: Ship) -> bool:
        """Place a ship on the board. Returns True if successful."""
        if not self.can_place_ship(ship):
            return False
        self.ships.append(ship)
        self._occupied.update(ship.cells)
        # Mark adjacent cells as forbidden for future ships
        adjacent = ship.get_adjacent_cells()
        for r, c in adjacent:
            if self.is_valid_cell(r, c):
                self._forbidden.add((r, c))
        return True
    
    def get_ship_at(self, row: int, col: int) -> Optional[Ship]:
        """Get the ship at a given cell, if any."""
        for ship in self.ships:
            if (row, col) in ship.cells:
                return ship
        return None
    
    def has_ship_at(self, row: int, col: int) -> bool:
        """Check if there's a ship at the given cell."""
        return (row, col) in self._occupied
    
    def get_occupied_cells(self) -> Set[Tuple[int, int]]:
        """Get all cells occupied by ships."""
        return self._occupied.copy()
    
    @classmethod
    def generate_random(cls, config: GameConfig, max_attempts: int = 10000) -> "Board":
        """Generate a board with randomly placed ships.
        
        Ships are placed in order of decreasing size for better success rate.
        """
        sorted_sizes = sorted(config.ship_sizes, reverse=True)
        
        for _ in range(max_attempts):
            board = cls(config)
            success = True
            
            for size in sorted_sizes:
                placed = False
                # Try random positions
                positions = []
                for r in range(config.grid_height):
                    for c in range(config.grid_width):
                        for horizontal in [True, False]:
                            ship = Ship.from_position(r, c, size, horizontal)
                            if board.can_place_ship(ship):
                                positions.append(ship)
                
                if positions:
                    ship = random.choice(positions)
                    board.place_ship(ship)
                    placed = True
                
                if not placed:
                    success = False
                    break
            
            if success and len(board.ships) == len(config.ship_sizes):
                return board
        
        raise RuntimeError(f"Failed to generate valid board after {max_attempts} attempts")
    
    def copy(self) -> "Board":
        """Create a copy of this board."""
        new_board = Board(self.config)
        new_board.ships = self.ships.copy()
        new_board._occupied = self._occupied.copy()
        new_board._forbidden = self._forbidden.copy()
        return new_board


def get_all_valid_placements(config: GameConfig) -> List[List[Ship]]:
    """Enumerate all valid ship placements for a given configuration.
    
    Returns a list of ship lists, where each ship list is a valid placement.
    Useful for small boards; may be slow for large boards.
    """
    def place_ships_recursive(
        board: Board, 
        remaining_sizes: List[int], 
        current_placement: List[Ship]
    ) -> List[List[Ship]]:
        if not remaining_sizes:
            return [current_placement.copy()]
        
        size = remaining_sizes[0]
        rest = remaining_sizes[1:]
        results = []
        
        for r in range(config.grid_height):
            for c in range(config.grid_width):
                for horizontal in [True, False]:
                    ship = Ship.from_position(r, c, size, horizontal)
                    if board.can_place_ship(ship):
                        new_board = board.copy()
                        new_board.place_ship(ship)
                        current_placement.append(ship)
                        results.extend(place_ships_recursive(new_board, rest, current_placement))
                        current_placement.pop()
        
        return results
    
    # Sort by size descending for efficiency
    sorted_sizes = sorted(config.ship_sizes, reverse=True)
    board = Board(config)
    return place_ships_recursive(board, sorted_sizes, [])

