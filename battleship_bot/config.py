"""Game configuration for Battleship."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class GameConfig:
    """Configuration for a Battleship game.
    
    Attributes:
        grid_width: Width of the game board.
        grid_height: Height of the game board.
        ship_sizes: List of ship sizes (e.g., [2, 1, 1] for one 2-cell and two 1-cell ships).
        num_samples: Number of valid placements to sample per turn for decision making.
    """
    grid_width: int = 5
    grid_height: int = 5
    ship_sizes: List[int] = field(default_factory=lambda: [2, 1, 1])
    num_samples: int = 200
    
    @property
    def total_ship_cells(self) -> int:
        """Total number of cells occupied by ships."""
        return sum(self.ship_sizes)
    
    @property
    def num_ships(self) -> int:
        """Number of ships in the fleet."""
        return len(self.ship_sizes)
    
    def __post_init__(self):
        """Validate configuration."""
        if self.grid_width < 1 or self.grid_height < 1:
            raise ValueError("Grid dimensions must be positive")
        if not self.ship_sizes:
            raise ValueError("Must have at least one ship")
        if any(s < 1 for s in self.ship_sizes):
            raise ValueError("Ship sizes must be positive")
        # Check if ships can fit on the board
        max_ship = max(self.ship_sizes)
        if max_ship > max(self.grid_width, self.grid_height):
            raise ValueError(f"Ship of size {max_ship} cannot fit on {self.grid_width}x{self.grid_height} board")
        if self.total_ship_cells > self.grid_width * self.grid_height:
            raise ValueError("Total ship cells exceed board size")
        if self.num_samples < 1:
            raise ValueError("Number of samples must be positive")

