"""Game orchestration for Battleship."""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from .config import GameConfig
from .board import Board, Ship
from .game_state import GameState, ShotResult, SunkShipInfo
from .bot import BattleshipBot


@dataclass
class GameTurn:
    """Record of a single turn."""
    turn_number: int
    shot: Tuple[int, int]
    result: ShotResult
    sunk_ship: Optional[SunkShipInfo] = None


@dataclass 
class GameRecord:
    """Complete record of a game."""
    config: GameConfig
    board: Board  # The target board (opponent's ships)
    turns: List[GameTurn] = field(default_factory=list)
    
    @property
    def num_shots(self) -> int:
        """Total shots fired."""
        return len(self.turns)
    
    @property
    def num_hits(self) -> int:
        """Total hits (including sinks)."""
        return sum(1 for t in self.turns if t.result in (ShotResult.HIT, ShotResult.SINK))
    
    @property
    def num_misses(self) -> int:
        """Total misses."""
        return sum(1 for t in self.turns if t.result == ShotResult.MISS)
    
    @property
    def is_won(self) -> bool:
        """Whether all ships were sunk."""
        sunk_cells = set()
        for turn in self.turns:
            if turn.sunk_ship:
                sunk_cells.update(turn.sunk_ship.cells)
        return sunk_cells == self.board.get_occupied_cells()


class Game:
    """Orchestrates a game between the bot and a random board."""
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.bot = BattleshipBot(config)
    
    def play(self, board: Optional[Board] = None) -> GameRecord:
        """Play a complete game.
        
        Args:
            board: Target board. If None, generates a random board.
            
        Returns:
            GameRecord with complete game history.
        """
        if board is None:
            board = Board.generate_random(self.config)
        
        state = GameState(self.config)
        record = GameRecord(config=self.config, board=board)
        turn_number = 0
        
        while not state.is_game_over:
            turn_number += 1
            
            # Bot chooses shot
            shot = self.bot.choose_shot(state)
            
            # Process shot
            result, sunk_ship = self._process_shot(shot, board, state)
            
            # Record turn
            turn = GameTurn(
                turn_number=turn_number,
                shot=shot,
                result=result,
                sunk_ship=sunk_ship
            )
            record.turns.append(turn)
            
            # Update state
            state.record_shot(shot, result, sunk_ship)
        
        return record
    
    def _process_shot(
        self, 
        shot: Tuple[int, int], 
        board: Board,
        state: GameState
    ) -> Tuple[ShotResult, Optional[SunkShipInfo]]:
        """Process a shot and return the result."""
        row, col = shot
        ship = board.get_ship_at(row, col)
        
        if ship is None:
            return ShotResult.MISS, None
        
        # Check if this shot sinks the ship
        ship_cells = ship.cells
        already_hit = state.hits
        hits_on_ship = ship_cells & already_hit
        
        # If all other cells of this ship are hit, this shot sinks it
        if hits_on_ship == ship_cells - {shot}:
            sunk_info = SunkShipInfo(cells=ship_cells, size=ship.size)
            return ShotResult.SINK, sunk_info
        else:
            return ShotResult.HIT, None
    
    def play_multiple(self, num_games: int) -> List[GameRecord]:
        """Play multiple games against random boards.
        
        Args:
            num_games: Number of games to play.
            
        Returns:
            List of GameRecords.
        """
        records = []
        for _ in range(num_games):
            record = self.play()
            records.append(record)
        return records

