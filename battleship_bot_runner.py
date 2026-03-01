"""
Battleship Bot Runner

A bot that plays Battleship by:
1. Generating 2000 placements consistent with current information
2. Shooting the cell with the highest probability
3. Repeating until all ships are sunk

This module provides:
- BattleshipBot: The bot logic
- GameSimulator: Simulates games against known boards
- Timing and performance analysis
"""

import time
import random
from typing import List, Tuple, Set, Dict, Optional
from collections import Counter, defaultdict
from dataclasses import dataclass

from battleship_bot.config import GameConfig
from midgame_mcmc_sampler import MidgameMCMCSampler, MCMCConstraints, BoardState


@dataclass
class ShipOnBoard:
    """A ship placed on the board."""
    cells: Set[Tuple[int, int]]
    size: int
    is_sunk: bool = False


class GameBoard:
    """Represents a complete game board with ship placements."""
    
    def __init__(self, width: int, height: int, ships: List[ShipOnBoard]):
        self.width = width
        self.height = height
        self.ships = ships
        self.occupied: Set[Tuple[int, int]] = set()
        self.cell_to_ship: Dict[Tuple[int, int], int] = {}
        
        for i, ship in enumerate(ships):
            self.occupied.update(ship.cells)
            for cell in ship.cells:
                self.cell_to_ship[cell] = i
    
    def shoot(self, cell: Tuple[int, int]) -> str:
        """Shoot a cell and return 'miss', 'hit', or 'sink'."""
        if cell not in self.occupied:
            return 'miss'
        
        ship_idx = self.cell_to_ship[cell]
        ship = self.ships[ship_idx]
        
        # Mark this cell as hit (we'll track hits externally)
        # Check if all cells of this ship are now hit
        return 'hit'  # Actual sink detection done by caller
    
    def is_cell_occupied(self, cell: Tuple[int, int]) -> bool:
        return cell in self.occupied
    
    def get_ship_at(self, cell: Tuple[int, int]) -> Optional[ShipOnBoard]:
        if cell not in self.cell_to_ship:
            return None
        return self.ships[self.cell_to_ship[cell]]
    
    @classmethod
    def generate_random(cls, width: int, height: int, ship_sizes: List[int], rng: random.Random) -> 'GameBoard':
        """Generate a random valid board using the SIS sampler."""
        from uniform_sampler import ImportanceSampler
        
        sampler = ImportanceSampler(width, height, ship_sizes, seed=rng.randint(0, 2**31))
        
        for _ in range(1000):
            board, _ = sampler.sample()
            if board is not None:
                # Extract ships from the sampled board
                occupied = board.get_occupied_cells()
                ships = cls._extract_ships(occupied, width, height)
                return cls(width, height, ships)
        
        raise RuntimeError("Failed to generate a valid random board")
    
    @staticmethod
    def _extract_ships(occupied: Set[Tuple[int, int]], width: int, height: int) -> List[ShipOnBoard]:
        """Extract ship objects from occupied cells."""
        visited = set()
        ships = []
        
        for cell in occupied:
            if cell in visited:
                continue
            
            # BFS to find connected component
            component = set()
            stack = [cell]
            while stack:
                cur = stack.pop()
                if cur in visited or cur not in occupied:
                    continue
                visited.add(cur)
                component.add(cur)
                r, c = cur
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    neighbor = (r + dr, c + dc)
                    if neighbor in occupied and neighbor not in visited:
                        stack.append(neighbor)
            
            ships.append(ShipOnBoard(cells=component, size=len(component)))
        
        return ships


class BattleshipBot:
    """A bot that plays Battleship using MCMC sampling."""
    
    def __init__(self, config: GameConfig, target_samples: int = 2000, spacing: int = 10,
                 seed: Optional[int] = None, verbose: bool = True):
        self.config = config
        self.target_samples = target_samples
        self.spacing = spacing
        self.verbose = verbose
        
        # Game state
        self.shots: Dict[Tuple[int, int], str] = {}  # cell -> 'miss', 'hit', 'sink'
        self.sunk_sizes: List[int] = []
        self.remaining_sizes: List[int] = config.ship_sizes.copy()
        
        # MCMC sampler
        self._mcmc: Optional[MidgameMCMCSampler] = None
        self._samples: List[BoardState] = []
        self._rng = random.Random(seed)
        self._mcmc_failed: bool = False  # Track if MCMC init failed
        
        # Stats tracking
        self.fallback_moves: int = 0  # Count of moves using fallback strategy
        self.total_moves: int = 0  # Total moves made
    
    def reset(self) -> None:
        """Reset the bot for a new game."""
        self.shots = {}
        self.sunk_sizes = []
        self.remaining_sizes = self.config.ship_sizes.copy()
        self._mcmc = None
        self._samples = []
        self._mcmc_failed = False
        self.fallback_moves = 0
        self.total_moves = 0
    
    def _constraints(self) -> MCMCConstraints:
        """Build constraints from current game state."""
        hits = {cell for cell, result in self.shots.items() if result in ('hit', 'sink')}
        sunk_cells = {cell for cell, result in self.shots.items() if result == 'sink'}
        misses = {cell for cell, result in self.shots.items() if result == 'miss'}
        return MCMCConstraints(
            hits=hits,
            misses=misses,
            sunk_sizes=self.sunk_sizes,
            remaining_sizes=self.remaining_sizes,
            sunk_cells=sunk_cells,
        )
    
    def _log(self, msg: str, end: str = "\n", flush: bool = False) -> None:
        """Print a message if verbose mode is enabled."""
        if self.verbose:
            print(msg, end=end, flush=flush)
    
    def _ensure_samples(self) -> None:
        """Generate samples up to target count."""
        constraints = self._constraints()
        
        # For initial state (no shots), use SIS directly - much faster
        if not self.shots:
            import time
            from uniform_sampler import ImportanceSampler
            sampler = ImportanceSampler(
                self.config.grid_width,
                self.config.grid_height,
                self.config.ship_sizes,
                seed=self._rng.randint(0, 10000000)
            )
            attempts = 0
            start_time = time.time()
            max_time = 60.0  # Max 60 seconds for initial sample generation
            
            while len(self._samples) < self.target_samples:
                # Timeout check
                if time.time() - start_time > max_time:
                    self._log(f"\n  Initial sample generation timeout after {len(self._samples)} samples")
                    break
                
                attempts += 1
                board, _ = sampler.sample()
                if board is not None:
                    # Convert to BoardState
                    occupied = board.get_occupied_cells()
                    state = self._board_state_from_occupied(occupied)
                    if state is not None:
                        self._samples.append(state)
                # Progress indicator every 1000 attempts
                if attempts % 1000 == 0:
                    self._log(f"  Generating initial samples: {len(self._samples)}/{self.target_samples}...", end="\r", flush=True)
            self._log("")  # New line after progress
            return
        
        # Initialize or update MCMC for mid-game
        if self._mcmc is None:
            self._log("  Initializing MCMC...", end="", flush=True)
            self._mcmc = MidgameMCMCSampler(
                self.config.grid_width,
                self.config.grid_height,
                constraints,
                seed=self._rng.randint(0, 10000000),
                verbose=self.verbose
            )
            try:
                self._mcmc.initialize_with_sis(max_attempts=20000)
                self._mcmc.burn_in(500)
                self._log(" Done!")
            except RuntimeError as e:
                self._log(f" Failed: {e}")
                # Try with more attempts
                self._log("  Retrying with more attempts...", end="", flush=True)
                try:
                    self._mcmc.initialize_with_sis(max_attempts=50000)
                    self._mcmc.burn_in(500)
                    self._log(" Done!")
                except RuntimeError as e2:
                    self._log(f" Failed again: {e2}")
                    self._log("  Using fallback strategy (hunt mode)")
                    self._mcmc_failed = True
                    return  # Exit early, will use fallback in choose_shot
        else:
            # Update constraints and filter existing samples
            self._mcmc.constraints = constraints
            filtered = [s for s in self._samples if self._mcmc.is_state_valid(s)]
            self._samples = filtered
            self._log(f"  Filtered samples: {len(self._samples)} consistent")
            
            # Check if MCMC state is still valid
            if self._mcmc.state is None or not self._mcmc.is_state_valid(self._mcmc.state):
                self._log("  Re-initializing MCMC...", end="", flush=True)
                try:
                    self._mcmc.initialize_with_sis(max_attempts=20000)
                    self._mcmc.burn_in(500)
                    self._log(" Done!")
                except RuntimeError as e:
                    self._log(f" Failed: {e}")
                    self._log("  Retrying with more attempts...", end="", flush=True)
                    try:
                        self._mcmc.initialize_with_sis(max_attempts=50000)
                        self._mcmc.burn_in(500)
                        self._log(" Done!")
                    except RuntimeError as e2:
                        # Fallback: use existing samples or continue without new samples
                        self._log(f" Failed again: {e2}")
                        self._log("  Using fallback strategy (existing samples or hunt mode)")
                        self._mcmc_failed = True
                        return  # Exit early, will use fallback in choose_shot
        
        # Generate samples up to target with timeout protection
        import time
        sample_start = time.time()
        max_sample_time = 30.0  # Max 30 seconds for sample generation per state
        
        self._log(f"  Generating samples: {len(self._samples)}/{self.target_samples}...", end="", flush=True)
        while len(self._samples) < self.target_samples:
            # Check timeout
            if time.time() - sample_start > max_sample_time:
                self._log(f"\r  Sample generation timeout after {len(self._samples)} samples")
                break
            
            for _ in range(self.spacing):
                self._mcmc.step()
            self._samples.append(self._mcmc.state.copy())
            if len(self._samples) % 100 == 0:
                self._log(f"\r  Generating samples: {len(self._samples)}/{self.target_samples}...", end="", flush=True)
        
        if len(self._samples) >= self.target_samples:
            self._log(f"\r  Generating samples: {len(self._samples)}/{self.target_samples}... Done!")
        else:
            self._log(f"  Using {len(self._samples)} samples (partial)")
    
    def _board_state_from_occupied(self, occupied: Set[Tuple[int, int]]) -> Optional[BoardState]:
        """Convert occupied cells to a BoardState."""
        from midgame_mcmc_sampler import ShipPlacement
        
        # Find connected components
        visited = set()
        ships = {}
        ship_id = 0
        
        for cell in occupied:
            if cell in visited:
                continue
            
            # BFS to find component
            component = set()
            stack = [cell]
            while stack:
                cur = stack.pop()
                if cur in visited or cur not in occupied:
                    continue
                visited.add(cur)
                component.add(cur)
                r, c = cur
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    neighbor = (r + dr, c + dc)
                    if neighbor in occupied and neighbor not in visited:
                        stack.append(neighbor)
            
            placement = ShipPlacement.from_cells(ship_id, component)
            if placement is None:
                return None
            ships[ship_id] = placement
            ship_id += 1
        
        return BoardState(self.config.grid_width, self.config.grid_height, ships)
    
    def _calculate_probabilities(self) -> Dict[Tuple[int, int], float]:
        """Calculate probability of each cell being a ship."""
        if not self._samples:
            return {}
        
        counts: Dict[Tuple[int, int], int] = defaultdict(int)
        for state in self._samples:
            for cell in state.occupied:
                if cell not in self.shots:
                    counts[cell] += 1
        
        total = len(self._samples)
        return {cell: cnt / total for cell, cnt in counts.items()}
    
    def _get_hunt_targets(self) -> List[Tuple[int, int]]:
        """Get cells adjacent to unsunk hits (hunt mode targets)."""
        unsunk_hits = {cell for cell, result in self.shots.items() if result == 'hit'}
        targets = []
        
        for r, c in unsunk_hits:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.config.grid_height and 0 <= nc < self.config.grid_width:
                    if (nr, nc) not in self.shots:
                        targets.append((nr, nc))
        
        return targets
    
    def choose_shot(self) -> Tuple[int, int]:
        """Choose the best cell to shoot based on probabilities."""
        self.total_moves += 1
        self._ensure_samples()
        
        # If MCMC failed or no samples, use fallback hunt strategy
        if self._mcmc_failed or not self._samples:
            self.fallback_moves += 1
            # First priority: hunt adjacent to unsunk hits
            hunt_targets = self._get_hunt_targets()
            if hunt_targets:
                return self._rng.choice(hunt_targets)
            
            # Second priority: random unshot cell
            unshot = [
                (r, c) 
                for r in range(self.config.grid_height) 
                for c in range(self.config.grid_width)
                if (r, c) not in self.shots
            ]
            if unshot:
                return self._rng.choice(unshot)
        
        probs = self._calculate_probabilities()
        
        if not probs:
            self.fallback_moves += 1
            # No probabilities - shoot randomly among unshot cells
            unshot = [
                (r, c) 
                for r in range(self.config.grid_height) 
                for c in range(self.config.grid_width)
                if (r, c) not in self.shots
            ]
            return self._rng.choice(unshot)
        
        # Find max probability
        max_prob = max(probs.values())
        best_cells = [cell for cell, prob in probs.items() if prob == max_prob]
        
        # Choose randomly among ties
        return self._rng.choice(best_cells)
    
    def record_result(self, cell: Tuple[int, int], result: str, sunk_size: Optional[int] = None,
                       sunk_cells: Optional[Set[Tuple[int, int]]] = None) -> None:
        """Record the result of a shot.
        
        Args:
            cell: The cell that was shot
            result: 'miss', 'hit', or 'sink'
            sunk_size: Size of sunk ship (required if result is 'sink')
            sunk_cells: All cells of the sunk ship (required if result is 'sink')
        """
        # Reset MCMC failure flag - constraints changed, might work now
        self._mcmc_failed = False
        
        if result == 'sink' and sunk_cells is not None:
            # Mark ALL cells of the sunk ship as 'sink'
            for sunk_cell in sunk_cells:
                self.shots[sunk_cell] = 'sink'
            if sunk_size is not None:
                self.sunk_sizes.append(sunk_size)
                self.remaining_sizes.remove(sunk_size)
        else:
            self.shots[cell] = result
    
    def is_game_over(self) -> bool:
        """Check if all ships are sunk."""
        return len(self.remaining_sizes) == 0


class GameSimulator:
    """Simulates games between the bot and a known board."""
    
    def __init__(self, config: GameConfig, target_samples: int = 2000):
        self.config = config
        self.target_samples = target_samples
    
    def play_game(self, board: GameBoard, seed: Optional[int] = None) -> Tuple[int, float]:
        """
        Play a single game against the given board.
        
        Returns:
            (num_moves, elapsed_time)
        """
        bot = BattleshipBot(self.config, target_samples=self.target_samples)
        if seed is not None:
            bot._rng = random.Random(seed)
        
        # Track which ships are sunk
        hits_per_ship: Dict[int, Set[Tuple[int, int]]] = defaultdict(set)
        
        start_time = time.time()
        num_moves = 0
        
        while not bot.is_game_over():
            # Choose and make a shot
            cell = bot.choose_shot()
            num_moves += 1
            
            # Determine result
            if not board.is_cell_occupied(cell):
                result = 'miss'
                sunk_size = None
                sunk_cells = None
            else:
                ship = board.get_ship_at(cell)
                ship_idx = board.cell_to_ship[cell]
                hits_per_ship[ship_idx].add(cell)
                
                # Check if ship is now sunk
                if hits_per_ship[ship_idx] == ship.cells:
                    result = 'sink'
                    sunk_size = ship.size
                    sunk_cells = ship.cells
                else:
                    result = 'hit'
                    sunk_size = None
                    sunk_cells = None
            
            # Record result
            bot.record_result(cell, result, sunk_size, sunk_cells)
        
        elapsed_time = time.time() - start_time
        return num_moves, elapsed_time


def run_timing_test(num_games: int = 3) -> None:
    """Run a timing test to measure how long one game takes."""
    config = GameConfig(
        grid_width=10,
        grid_height=10,
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    simulator = GameSimulator(config, target_samples=2000)
    
    print("=" * 60)
    print("BATTLESHIP BOT TIMING TEST")
    print("=" * 60)
    print(f"Board: {config.grid_width}x{config.grid_height}")
    print(f"Fleet: {config.ship_sizes}")
    print(f"Target samples per move: 2000")
    print(f"Running {num_games} test games...")
    print()
    
    times = []
    moves = []
    
    for i in range(num_games):
        print(f"Game {i+1}/{num_games}...", end=" ", flush=True)
        
        # Generate a random board
        rng = random.Random(42 + i)
        board = GameBoard.generate_random(
            config.grid_width, 
            config.grid_height, 
            config.ship_sizes, 
            rng
        )
        
        # Play the game
        num_moves, elapsed = simulator.play_game(board, seed=100 + i)
        times.append(elapsed)
        moves.append(num_moves)
        
        print(f"Done! Moves: {num_moves}, Time: {elapsed:.2f}s")
    
    print()
    print("-" * 60)
    print("RESULTS")
    print("-" * 60)
    print(f"Average time per game: {sum(times) / len(times):.2f}s")
    print(f"Min time: {min(times):.2f}s")
    print(f"Max time: {max(times):.2f}s")
    print(f"Average moves per game: {sum(moves) / len(moves):.1f}")
    print(f"Min moves: {min(moves)}")
    print(f"Max moves: {max(moves)}")
    print()
    
    estimated_total = (sum(times) / len(times)) * 1000
    print(f"Estimated time for 1000 games: {estimated_total / 60:.1f} minutes")


if __name__ == "__main__":
    run_timing_test(num_games=3)
