"""Game visualization for Battleship."""

from typing import Optional, List
from collections import defaultdict

from .config import GameConfig
from .board import Board
from .game_state import GameState, ShotResult
from .game import GameRecord, GameTurn


class GameVisualizer:
    """ASCII visualization for Battleship games."""
    
    # Display characters
    UNKNOWN = "·"
    MISS = "○"
    HIT = "●"
    SUNK = "✕"
    SHIP = "█"
    WATER = "~"
    
    def __init__(self, config: GameConfig):
        self.config = config
    
    def render_board_state(
        self, 
        state: GameState,
        show_probabilities: bool = False,
        probabilities: Optional[defaultdict] = None
    ) -> str:
        """Render the current game state as ASCII.
        
        Args:
            state: Current game state.
            show_probabilities: If True, show probability heatmap instead of symbols.
            probabilities: Cell probabilities (required if show_probabilities is True).
        """
        lines = []
        
        # Column headers
        header = "   " + " ".join(str(c) for c in range(self.config.grid_width))
        lines.append(header)
        lines.append("  +" + "-" * (self.config.grid_width * 2 - 1) + "+")
        
        sunk_cells = set()
        for ship_info in state.sunk_ships:
            sunk_cells.update(ship_info.cells)
        
        for r in range(self.config.grid_height):
            row_chars = []
            for c in range(self.config.grid_width):
                pos = (r, c)
                
                if show_probabilities and probabilities:
                    prob = probabilities.get(pos, 0)
                    # Use digits 0-9 for probability levels
                    if pos in state.shots:
                        if state.shots[pos] == ShotResult.MISS:
                            row_chars.append(self.MISS)
                        elif pos in sunk_cells:
                            row_chars.append(self.SUNK)
                        else:
                            row_chars.append(self.HIT)
                    else:
                        level = min(9, int(prob * 10))
                        row_chars.append(str(level) if level > 0 else self.UNKNOWN)
                else:
                    if pos not in state.shots:
                        row_chars.append(self.UNKNOWN)
                    elif state.shots[pos] == ShotResult.MISS:
                        row_chars.append(self.MISS)
                    elif pos in sunk_cells:
                        row_chars.append(self.SUNK)
                    else:
                        row_chars.append(self.HIT)
            
            row_str = f"{r:2}|" + " ".join(row_chars) + "|"
            lines.append(row_str)
        
        lines.append("  +" + "-" * (self.config.grid_width * 2 - 1) + "+")
        
        return "\n".join(lines)
    
    def render_board_with_ships(self, board: Board) -> str:
        """Render a board showing ship positions (for debugging/review)."""
        lines = []
        
        header = "   " + " ".join(str(c) for c in range(self.config.grid_width))
        lines.append(header)
        lines.append("  +" + "-" * (self.config.grid_width * 2 - 1) + "+")
        
        occupied = board.get_occupied_cells()
        
        for r in range(self.config.grid_height):
            row_chars = []
            for c in range(self.config.grid_width):
                if (r, c) in occupied:
                    row_chars.append(self.SHIP)
                else:
                    row_chars.append(self.WATER)
            
            row_str = f"{r:2}|" + " ".join(row_chars) + "|"
            lines.append(row_str)
        
        lines.append("  +" + "-" * (self.config.grid_width * 2 - 1) + "+")
        
        return "\n".join(lines)
    
    def render_game_summary(self, record: GameRecord) -> str:
        """Render a summary of a completed game."""
        lines = []
        
        lines.append("=" * 40)
        lines.append("GAME SUMMARY")
        lines.append("=" * 40)
        lines.append(f"Board: {self.config.grid_width}x{self.config.grid_height}")
        lines.append(f"Ships: {self.config.ship_sizes}")
        lines.append(f"Total shots: {record.num_shots}")
        lines.append(f"Hits: {record.num_hits}")
        lines.append(f"Misses: {record.num_misses}")
        lines.append(f"Hit rate: {record.num_hits / record.num_shots * 100:.1f}%")
        lines.append(f"Result: {'WON' if record.is_won else 'INCOMPLETE'}")
        lines.append("")
        lines.append("Target board:")
        lines.append(self.render_board_with_ships(record.board))
        
        return "\n".join(lines)
    
    def render_game_replay(
        self, 
        record: GameRecord,
        show_probabilities: bool = False
    ) -> List[str]:
        """Generate turn-by-turn replay frames.
        
        Args:
            record: Game record to replay.
            show_probabilities: If True, show probability heatmap.
            
        Returns:
            List of strings, one per turn (including initial state).
        """
        frames = []
        state = GameState(self.config)
        
        # Initial frame
        frame_lines = []
        frame_lines.append("Turn 0 (Initial)")
        frame_lines.append(self.render_board_state(state))
        frame_lines.append("")
        frame_lines.append("Target board (hidden from bot):")
        frame_lines.append(self.render_board_with_ships(record.board))
        frames.append("\n".join(frame_lines))
        
        # Each turn
        for turn in record.turns:
            state.record_shot(turn.shot, turn.result, turn.sunk_ship)
            
            frame_lines = []
            r, c = turn.shot
            result_str = turn.result.value.upper()
            
            frame_lines.append(f"Turn {turn.turn_number}: Shot ({r}, {c}) -> {result_str}")
            if turn.sunk_ship:
                frame_lines.append(f"  Sunk ship of size {turn.sunk_ship.size}!")
            
            frame_lines.append("")
            frame_lines.append(self.render_board_state(state))
            
            # Show remaining ships
            frame_lines.append(f"\nRemaining ships: {state.remaining_ship_sizes}")
            
            frames.append("\n".join(frame_lines))
        
        return frames
    
    def print_game_replay(
        self, 
        record: GameRecord,
        pause: bool = True
    ):
        """Print a turn-by-turn replay to console.
        
        Args:
            record: Game record to replay.
            pause: If True, wait for Enter between turns.
        """
        frames = self.render_game_replay(record)
        
        for i, frame in enumerate(frames):
            print("\033[2J\033[H")  # Clear screen
            print(frame)
            
            if pause and i < len(frames) - 1:
                input("\nPress Enter for next turn...")
        
        print("\n" + self.render_game_summary(record))


def print_game_quick(record: GameRecord):
    """Quick print of a game without replay."""
    viz = GameVisualizer(record.config)
    print(viz.render_game_summary(record))
    print("\nShot sequence:")
    for turn in record.turns:
        r, c = turn.shot
        print(f"  {turn.turn_number}: ({r},{c}) -> {turn.result.value}", end="")
        if turn.sunk_ship:
            print(f" [SUNK size {turn.sunk_ship.size}]", end="")
        print()

