"""Game state tracking for Battleship."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Set, Tuple, Optional

from .config import GameConfig
from .board import Board, Ship


class ShotResult(Enum):
    """Result of a shot."""
    MISS = "miss"
    HIT = "hit"
    SINK = "sink"


@dataclass
class SunkShipInfo:
    """Information about a sunk ship."""
    cells: frozenset
    size: int


@dataclass
class GameState:
    """Tracks the state of a Battleship game from the shooter's perspective.
    
    This tracks what the bot knows: shots fired, results, and deduced information.
    """
    config: GameConfig
    shots: Dict[Tuple[int, int], ShotResult] = field(default_factory=dict)
    sunk_ships: List[SunkShipInfo] = field(default_factory=list)
    remaining_ship_sizes: List[int] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.remaining_ship_sizes:
            self.remaining_ship_sizes = self.config.ship_sizes.copy()
    
    @property
    def hits(self) -> Set[Tuple[int, int]]:
        """Get all hit cells (including sunk)."""
        return {pos for pos, result in self.shots.items() if result in (ShotResult.HIT, ShotResult.SINK)}
    
    @property
    def unsunk_hits(self) -> Set[Tuple[int, int]]:
        """Get hit cells that are not yet part of a sunk ship."""
        sunk_cells = set()
        for ship_info in self.sunk_ships:
            sunk_cells.update(ship_info.cells)
        return self.hits - sunk_cells
    
    @property
    def misses(self) -> Set[Tuple[int, int]]:
        """Get all miss cells."""
        return {pos for pos, result in self.shots.items() if result == ShotResult.MISS}
    
    @property
    def unknown_cells(self) -> Set[Tuple[int, int]]:
        """Get cells that haven't been shot yet."""
        all_cells = {(r, c) for r in range(self.config.grid_height) for c in range(self.config.grid_width)}
        return all_cells - set(self.shots.keys())
    
    @property
    def remaining_ship_cells(self) -> int:
        """Number of ship cells still to be found."""
        return sum(self.remaining_ship_sizes)
    
    @property
    def is_game_over(self) -> bool:
        """Check if all ships have been sunk."""
        return len(self.remaining_ship_sizes) == 0
    
    def get_forbidden_cells(self) -> Set[Tuple[int, int]]:
        """Get cells that cannot contain ships based on current knowledge.
        
        This includes:
        - All shot cells (miss or hit)
        - Cells diagonally adjacent to unsunk hits
        - All cells adjacent to sunk ships
        """
        forbidden = set(self.shots.keys())
        
        # Diagonal cells around unsunk hits cannot have OTHER ship parts
        # (but the hit itself is part of a ship)
        for r, c in self.unsunk_hits:
            for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.config.grid_height and 0 <= nc < self.config.grid_width:
                    forbidden.add((nr, nc))
        
        # All cells adjacent to sunk ships
        for ship_info in self.sunk_ships:
            for r, c in ship_info.cells:
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.config.grid_height and 0 <= nc < self.config.grid_width:
                            forbidden.add((nr, nc))
        
        return forbidden
    
    def get_eligible_cells(self) -> Set[Tuple[int, int]]:
        """Get cells that could potentially contain ships."""
        all_cells = {(r, c) for r in range(self.config.grid_height) for c in range(self.config.grid_width)}
        return all_cells - self.get_forbidden_cells()
    
    def record_shot(self, pos: Tuple[int, int], result: ShotResult, 
                    sunk_ship: Optional[SunkShipInfo] = None):
        """Record a shot and its result."""
        self.shots[pos] = result
        
        if result == ShotResult.SINK and sunk_ship:
            self.sunk_ships.append(sunk_ship)
            # Remove the sunk ship's size from remaining
            if sunk_ship.size in self.remaining_ship_sizes:
                self.remaining_ship_sizes.remove(sunk_ship.size)
    
    def deduce_sunk_ship(self, sink_pos: Tuple[int, int]) -> SunkShipInfo:
        """Deduce which ship sank based on the sink position and connected hits.
        
        When we get a SINK result, we know:
        1. The sink position is part of the ship
        2. All orthogonally connected unsunk hits are part of the same ship
        3. Ships cannot touch, so we can find the full extent
        """
        # Find all connected unsunk hits (including the sink position)
        ship_cells = set()
        to_visit = [sink_pos]
        
        # Include the sink position in our search
        all_hits = self.unsunk_hits | {sink_pos}
        
        while to_visit:
            current = to_visit.pop()
            if current in ship_cells:
                continue
            ship_cells.add(current)
            
            r, c = current
            # Check orthogonal neighbors
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                neighbor = (nr, nc)
                if neighbor in all_hits and neighbor not in ship_cells:
                    to_visit.append(neighbor)
        
        return SunkShipInfo(cells=frozenset(ship_cells), size=len(ship_cells))
    
    def copy(self) -> "GameState":
        """Create a copy of this game state."""
        new_state = GameState(self.config)
        new_state.shots = self.shots.copy()
        new_state.sunk_ships = self.sunk_ships.copy()
        new_state.remaining_ship_sizes = self.remaining_ship_sizes.copy()
        return new_state

