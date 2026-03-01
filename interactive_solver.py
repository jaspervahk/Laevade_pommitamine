"""Interactive Battleship Solver for 7x7 board with ships {3,2,2,1,1,1}.

This script:
1. Enumerates all valid initial placements
2. Provides an interactive map where you can shoot squares
3. Enter shot results (hit/miss/sunk)
4. Undo moves
5. Always displays probabilities of each square containing a ship
"""

from typing import List, Set, Tuple, Optional, Dict
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
import pickle
import os
import hashlib

from battleship_bot import GameConfig, Ship, Board


class ShotResult(Enum):
    """Result of a shot."""
    MISS = "miss"
    HIT = "hit"
    SINK = "sink"


@dataclass
class GameState:
    """Track game state for interactive solver."""
    config: GameConfig
    shots: Dict[Tuple[int, int], ShotResult] = field(default_factory=dict)
    sunk_ships: List[Ship] = field(default_factory=list)
    sunk_cells: Set[Tuple[int, int]] = field(default_factory=set)
    remaining_sizes: List[int] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.remaining_sizes:
            self.remaining_sizes = self.config.ship_sizes.copy()
    
    @property
    def hits(self) -> Set[Tuple[int, int]]:
        """Get all hit cells (including sunk)."""
        return {pos for pos, result in self.shots.items() if result in (ShotResult.HIT, ShotResult.SINK)}
    
    @property
    def unsunk_hits(self) -> Set[Tuple[int, int]]:
        """Get hit cells that are not yet part of a sunk ship."""
        return self.hits - self.sunk_cells
    
    @property
    def misses(self) -> Set[Tuple[int, int]]:
        """Get all miss cells."""
        return {pos for pos, result in self.shots.items() if result == ShotResult.MISS}
    
    def get_forbidden_cells(self) -> Set[Tuple[int, int]]:
        """Cells that cannot contain ships."""
        forbidden = self.misses.copy()
        
        # Diagonal cells around unsunk hits (ships can't touch diagonally)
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
    
    def record_shot(self, pos: Tuple[int, int], result: ShotResult, sunk_ship: Optional[Ship] = None):
        """Record a shot and its result."""
        self.shots[pos] = result
        
        if result == ShotResult.SINK and sunk_ship:
            self.sunk_ships.append(sunk_ship)
            self.sunk_cells.update(sunk_ship.cells)
            if sunk_ship.size in self.remaining_sizes:
                self.remaining_sizes.remove(sunk_ship.size)
    
    def undo_last_shot(self) -> Optional[Tuple[Tuple[int, int], ShotResult]]:
        """Undo the last shot. Returns (position, result) if successful."""
        if not self.shots:
            return None
        
        # Find last shot (maintain order by tracking history separately)
        # For simplicity, we'll track history in the InteractiveSolver
        return None  # Handled by solver


def get_cache_filename(config: GameConfig) -> str:
    """Generate cache filename based on config."""
    # Create a hash of the config to use as filename
    config_str = f"{config.grid_width}x{config.grid_height}_{sorted(config.ship_sizes)}"
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
    cache_dir = "placement_cache"
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"placements_{config_hash}.pkl")


def load_cached_placements(config: GameConfig) -> Optional[List[List[Ship]]]:
    """Load cached placements if they exist."""
    import gzip
    
    cache_file = get_cache_filename(config)
    if os.path.exists(cache_file):
        try:
            print(f"Loading cached placements from {cache_file}...", flush=True)
            
            # Try gzip first, fall back to uncompressed
            try:
                with gzip.open(cache_file, 'rb') as f:
                    cached_config, compact_placements = pickle.load(f)
            except gzip.BadGzipFile:
                # Fall back to uncompressed (old format)
                with open(cache_file, 'rb') as f:
                    cached_config, compact_placements = pickle.load(f)
            
            # Verify config matches
            if (cached_config.grid_width == config.grid_width and
                cached_config.grid_height == config.grid_height and
                cached_config.ship_sizes == config.ship_sizes):
                
                # Convert from compact format back to Ship objects
                placements = []
                for compact in compact_placements:
                    if isinstance(compact, list) and len(compact) > 0 and isinstance(compact[0], Ship):
                        # Already Ship objects (old format)
                        placements.append(compact)
                    else:
                        # Compact format: tuple of (size, cells) pairs
                        ships = [Ship(cells=frozenset(cells), size=size) for size, cells in compact]
                        placements.append(ships)
                
                print(f"Found {len(placements):,} cached placements", flush=True)
                return placements
            else:
                print("Cache file config mismatch, regenerating...")
        except Exception as e:
            print(f"Error loading cache: {e}, regenerating...")
    return None


def save_cached_placements(config: GameConfig, placements: List[List[Ship]]):
    """Save placements to cache efficiently.
    
    Uses compact representation (tuples of cell coordinates) and compression.
    """
    import gzip
    
    cache_file = get_cache_filename(config)
    
    try:
        print(f"Saving {len(placements):,} placements to cache: {cache_file}", flush=True)
        
        # Convert to compact format: list of tuples of frozensets
        # Each placement is a tuple of (size, cells) pairs
        compact_placements = []
        for placement in placements:
            compact = tuple((ship.size, tuple(sorted(ship.cells))) for ship in placement)
            compact_placements.append(compact)
        
        # Save with compression and protocol 5 (fastest)
        with gzip.open(cache_file, 'wb', compresslevel=1) as f:  # Low compression for speed
            pickle.dump((config, compact_placements), f, protocol=5)
        
        file_size = os.path.getsize(cache_file) / (1024 * 1024)
        print(f"Cache saved successfully ({file_size:.1f} MB)", flush=True)
    except Exception as e:
        print(f"Error saving cache: {e}", flush=True)


def enumerate_all_placements(config: GameConfig, use_cache: bool = True, load_into_memory: bool = True) -> List[List[Ship]]:
    """Enumerate ALL valid ship placements (optimized, streams to disk to avoid OOM).
    
    Args:
        config: Game configuration
        use_cache: If True, try to load from cache first and save after enumeration
        load_into_memory: If False, only save to cache and return empty list (for counting only)
    
    Simple approach:
    1. Try to load from cache
    2. If not cached, enumerate from scratch (streaming to disk)
    3. Save at the end with compression
    4. Optionally load back into memory (can be disabled for very large enumerations)
    """
    
    # Try to load from cache first
    if use_cache:
        cached = load_cached_placements(config)
        if cached is not None:
            return cached
    
    # Remove old checkpoint file if it exists
    checkpoint_file = get_cache_filename(config) + ".checkpoint"
    if os.path.exists(checkpoint_file):
        try:
            os.remove(checkpoint_file)
            print(f"Removed old checkpoint file: {checkpoint_file}")
        except:
            pass
    
    sorted_sizes = sorted(config.ship_sizes, reverse=True)
    print(f"Enumerating {config.grid_width}x{config.grid_height} with ships {sorted_sizes}...", flush=True)
    
    # Stream to disk to avoid memory issues
    import gzip
    import tempfile
    
    temp_file = tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.pkl.gz')
    temp_filename = temp_file.name
    temp_file.close()
    
    progress_counter = [0]
    file_handle = None
    
    def place_ships_recursive(
        occupied: Set[Tuple[int, int]],
        forbidden: Set[Tuple[int, int]],
        remaining_sizes: List[int],
        current_placement: List[Ship],
        min_cell_for_size: Dict[int, Tuple[int, int]]
    ):
        nonlocal file_handle
        
        if not remaining_sizes:
            # Convert to compact format and write to disk immediately
            compact = tuple((ship.size, tuple(sorted(ship.cells))) for ship in current_placement)
            pickle.dump(compact, file_handle, protocol=5)
            
            progress_counter[0] += 1
            if progress_counter[0] % 100000 == 0:
                print(f"  Progress: {progress_counter[0]:,} placements found...", flush=True)
            return
        
        size = remaining_sizes[0]
        rest = remaining_sizes[1:]
        
        # Enforce ordering for same-sized ships to avoid permutations
        min_cell = min_cell_for_size.get(size, (0, 0))
        
        # Try each cell as potential start
        for r in range(config.grid_height):
            for c in range(config.grid_width):
                # Skip cells before min_cell for same-sized ships
                if (r, c) < min_cell:
                    continue
                
                # Skip occupied or forbidden cells
                if (r, c) in occupied or (r, c) in forbidden:
                    continue
                
                # For size-1 ships, only try horizontal (vertical is identical)
                orientations = [True] if size == 1 else [True, False]
                
                for horizontal in orientations:
                    ship_cells = set()
                    valid = True
                    
                    # Build ship cells
                    for i in range(size):
                        if horizontal:
                            nr, nc = r, c + i
                        else:
                            nr, nc = r + i, c
                        
                        # Check bounds
                        if not (0 <= nr < config.grid_height and 0 <= nc < config.grid_width):
                            valid = False
                            break
                        
                        # Check if cell is available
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
                                    neighbor = (nr, nc)
                                    if neighbor not in ship_cells and neighbor not in occupied:
                                        new_forbidden.add(neighbor)
                    
                    # Create ship and recurse
                    ship = Ship(cells=frozenset(ship_cells), size=size)
                    current_placement.append(ship)
                    
                    # Update min_cell for next same-sized ship
                    new_min_cell_for_size = min_cell_for_size.copy()
                    if rest and rest[0] == size:
                        new_min_cell_for_size[size] = (r, c)
                    else:
                        new_min_cell_for_size[size] = (0, 0)
                    
                    place_ships_recursive(
                        occupied | ship_cells,
                        forbidden | new_forbidden,
                        rest,
                        current_placement,
                        new_min_cell_for_size
                    )
                    current_placement.pop()
    
    # Open file for streaming
    file_handle = gzip.open(temp_filename, 'wb', compresslevel=1)
    
    try:
        place_ships_recursive(set(), set(), sorted_sizes, [], {})
    finally:
        file_handle.close()
    
    total_count = progress_counter[0]
    print(f"Enumeration complete! Found {total_count:,} placements. Finalizing cache...", flush=True)
    
    # Read back from temp file and save to final cache
    all_placements = []
    if use_cache:
        if load_into_memory and total_count < 10_000_000:  # Only load if reasonable size
            print("Reading placements from temporary file...", flush=True)
            with gzip.open(temp_filename, 'rb') as f:
                try:
                    while True:
                        compact = pickle.load(f)
                        # Convert back to Ship objects
                        ships = [Ship(cells=frozenset(cells), size=size) for size, cells in compact]
                        all_placements.append(ships)
                except EOFError:
                    pass
            
            print(f"Loaded {len(all_placements):,} placements into memory. Saving final cache...", flush=True)
            save_cached_placements(config, all_placements)
        else:
            # For very large enumerations, read in chunks and save properly
            print(f"Enumeration large ({total_count:,} placements) - saving in chunks...", flush=True)
            compact_placements = []
            chunk_size = 1_000_000
            with gzip.open(temp_filename, 'rb') as f:
                try:
                    while True:
                        compact = pickle.load(f)
                        compact_placements.append(compact)
                        if len(compact_placements) >= chunk_size:
                            # Save chunk and clear
                            print(f"  Processed {len(compact_placements):,} placements...", flush=True)
                            # For now, just accumulate (we'll save at end)
                            # TODO: Could implement incremental saving here
                except EOFError:
                    pass
            
            # Save final cache
            cache_file = get_cache_filename(config)
            print(f"Saving {len(compact_placements):,} placements to cache...", flush=True)
            with gzip.open(cache_file, 'wb', compresslevel=1) as f:
                pickle.dump((config, compact_placements), f, protocol=5)
            
            file_size = os.path.getsize(cache_file) / (1024 * 1024)
            print(f"Cache saved successfully ({file_size:.1f} MB)", flush=True)
            
            # If load_into_memory was requested, warn that we didn't load
            if load_into_memory:
                print(f"Warning: Too many placements to load into memory. Cache saved to {cache_file}", flush=True)
                print(f"Use load_cached_placements() to load when needed.", flush=True)
        
        # Clean up temp file
        try:
            os.remove(temp_filename)
        except:
            pass
        # Remove checkpoint file if it exists (we have the final cache now)
        checkpoint_file = get_cache_filename(config) + ".checkpoint"
        if os.path.exists(checkpoint_file):
            try:
                os.remove(checkpoint_file)
                print("Removed checkpoint file (final cache saved)", flush=True)
            except Exception as e:
                print(f"Warning: Could not remove checkpoint file: {e}", flush=True)
    
    print(f"Done! Returning {len(all_placements):,} placements.", flush=True)
    return all_placements


def placement_to_cells(placement: List[Ship]) -> Set[Tuple[int, int]]:
    """Convert placement to set of occupied cells."""
    cells = set()
    for ship in placement:
        cells.update(ship.cells)
    return cells


def filter_consistent_placements(
    all_placements: List[List[Ship]], 
    state: GameState
) -> List[List[Ship]]:
    """Filter placements consistent with current game state."""
    consistent = []
    forbidden = state.get_forbidden_cells()
    misses = state.misses
    
    for placement in all_placements:
        cells = placement_to_cells(placement)
        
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
        
        if sunk_cells_in_placement != state.sunk_cells:
            continue
        
        # Check: remaining ship sizes match
        remaining_in_placement = []
        for ship in placement:
            if not ship.cells.issubset(state.sunk_cells):
                remaining_in_placement.append(ship.size)
        
        if sorted(remaining_in_placement) != sorted(state.remaining_sizes):
            continue
        
        consistent.append(placement)
    
    return consistent


def calculate_probabilities(
    placements: List[List[Ship]], 
    config: GameConfig,
    exclude_cells: Set[Tuple[int, int]]
) -> Dict[Tuple[int, int], float]:
    """Calculate probability of each cell containing a ship."""
    frequencies = defaultdict(int)
    
    for placement in placements:
        cells = placement_to_cells(placement)
        for cell in cells:
            if cell not in exclude_cells:
                frequencies[cell] += 1
    
    total = len(placements)
    if total == 0:
        return {}
    
    probabilities = {cell: count / total for cell, count in frequencies.items()}
    return probabilities


def find_sunk_ship_from_hit(
    hit_pos: Tuple[int, int],
    state: GameState,
    consistent_placements: List[List[Ship]]
) -> Optional[Ship]:
    """Find which ship was sunk based on the hit position and connected hits.
    
    When we get a SINK result, we need to find the ship that contains this hit
    and all orthogonally connected unsunk hits.
    """
    # Find all connected unsunk hits (including the new sink position)
    ship_cells = set()
    to_visit = [hit_pos]
    all_hits = state.unsunk_hits | {hit_pos}
    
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
    
    # Find a ship in consistent placements that matches these cells exactly
    for placement in consistent_placements:
        for ship in placement:
            if hit_pos in ship.cells:
                # Check if all cells of this ship are in our connected component
                if ship.cells.issubset(ship_cells) and len(ship.cells) == len(ship_cells):
                    return ship
    
    # If exact match not found, try to find ship by size matching remaining sizes
    # This handles cases where we might have incomplete information
    if ship_cells:
        ship_size = len(ship_cells)
        if ship_size in state.remaining_sizes:
            # Find a ship of this size that contains the hit position
            for placement in consistent_placements:
                for ship in placement:
                    if ship.size == ship_size and hit_pos in ship.cells:
                        # Check if all connected hits are part of this ship
                        if ship_cells.issubset(ship.cells):
                            return ship
            
            # Last resort: create ship from cells
            return Ship(cells=frozenset(ship_cells), size=ship_size)
    
    return None


class InteractiveSolver:
    """Interactive battleship solver."""
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.state = GameState(config)
        self.all_placements = []
        self.consistent_placements = []
        self.shot_history = []  # Track history for undo
        
    def initialize(self):
        """Enumerate all valid placements."""
        print("Enumerating all valid placements...")
        self.all_placements = enumerate_all_placements(self.config, use_cache=True)
        print(f"Found {len(self.all_placements)} valid placements")
        self.consistent_placements = self.all_placements.copy()
        self._update_consistent()
    
    def _update_consistent(self):
        """Update consistent placements based on current state."""
        self.consistent_placements = filter_consistent_placements(
            self.all_placements, self.state
        )
    
    def display_board(self):
        """Display the board with probabilities and shot results."""
        try:
            from rich.console import Console
            from rich.table import Table
            from rich import box
            console = Console()
        except ImportError:
            # Fallback to simple text output
            self._display_board_simple()
            return
        
        probabilities = calculate_probabilities(
            self.consistent_placements,
            self.config,
            self.state.shots.keys()
        )
        
        # Create table
        title = f"Battleship Solver - {self.config.grid_width}x{self.config.grid_height} Board"
        table = Table(title=title, box=box.ROUNDED)
        table.add_column("", style="dim", width=3)
        for c in range(self.config.grid_width):
            table.add_column(chr(65 + c), justify="center", width=8)
        
        for r in range(self.config.grid_height):
            row_data = [str(r + 1)]
            for c in range(self.config.grid_width):
                cell = (r, c)
                prob = probabilities.get(cell, 0.0)
                
                if cell in self.state.shots:
                    result = self.state.shots[cell]
                    if result == ShotResult.MISS:
                        display = "[dim]M[/dim]"
                    elif result == ShotResult.HIT:
                        display = "[red]H[/red]"
                    elif result == ShotResult.SINK:
                        display = "[bold red]S[/bold red]"
                else:
                    if prob > 0:
                        # Color code by probability
                        if prob >= 0.5:
                            color = "bright_red"
                        elif prob >= 0.3:
                            color = "yellow"
                        elif prob >= 0.1:
                            color = "bright_blue"
                        else:
                            color = "blue"
                        display = f"[{color}]{prob:.2f}[/{color}]"
                    else:
                        display = "[dim]0.00[/dim]"
                
                row_data.append(display)
            table.add_row(*row_data)
        
        console.print(table)
        
        # Display statistics
        console.print(f"\n[bold]Consistent placements:[/bold] {len(self.consistent_placements)}")
        console.print(f"[bold]Remaining ships:[/bold] {self.state.remaining_sizes}")
        if self.state.unsunk_hits:
            console.print(f"[bold]Unsunk hits:[/bold] {len(self.state.unsunk_hits)}")
        if self.state.sunk_ships:
            console.print(f"[bold]Sunk ships:[/bold] {len(self.state.sunk_ships)}")
        
        # Show top 3 best shots
        best = self.get_best_shots(3)
        if best:
            console.print("\n[bold]Top shots:[/bold]")
            for (r, c), prob in best:
                console.print(f"  {r+1}{chr(65+c)}: {prob:.4f} ({prob*100:.2f}%)")
    
    def _display_board_simple(self):
        """Simple text display fallback."""
        probabilities = calculate_probabilities(
            self.consistent_placements,
            self.config,
            self.state.shots.keys()
        )
        
        print("\n" + "=" * 60)
        print(f"Battleship Solver - {self.config.grid_width}x{self.config.grid_height} Board")
        print("=" * 60)
        print("   ", end="")
        for c in range(self.config.grid_width):
            print(f"  {chr(65 + c)}  ", end="")
        print()
        
        for r in range(self.config.grid_height):
            print(f"{r+1:2} ", end="")
            for c in range(self.config.grid_width):
                cell = (r, c)
                prob = probabilities.get(cell, 0.0)
                
                if cell in self.state.shots:
                    result = self.state.shots[cell]
                    if result == ShotResult.MISS:
                        print(" M  ", end="")
                    elif result == ShotResult.HIT:
                        print(" H  ", end="")
                    elif result == ShotResult.SINK:
                        print(" S  ", end="")
                else:
                    print(f"{prob:.2f} ", end="")
            print()
        
        print("\nStatistics:")
        print(f"  Consistent placements: {len(self.consistent_placements)}")
        print(f"  Remaining ships: {self.state.remaining_sizes}")
        if self.state.unsunk_hits:
            print(f"  Unsunk hits: {len(self.state.unsunk_hits)}")
        if self.state.sunk_ships:
            print(f"  Sunk ships: {len(self.state.sunk_ships)}")
        
        # Show top 3 best shots
        best = self.get_best_shots(3)
        if best:
            print("\nTop shots:")
            for (r, c), prob in best:
                print(f"  {r+1}{chr(65+c)}: {prob:.4f} ({prob*100:.2f}%)")
        print()
    
    def shoot(self, row: int, col: int, result: ShotResult):
        """Record a shot."""
        cell = (row, col)
        
        if cell in self.state.shots:
            print(f"Cell ({row+1}, {chr(65+col)}) already shot!")
            return False
        
        # Handle SINK result - need to find the sunk ship
        sunk_ship = None
        if result == ShotResult.SINK:
            # Temporarily add hit to state to find connected ship
            temp_state = GameState(self.config)
            for shot_cell, shot_result, _ in self.shot_history:
                temp_state.record_shot(shot_cell, shot_result)
            temp_state.shots[cell] = ShotResult.HIT
            temp_consistent = filter_consistent_placements(self.all_placements, temp_state)
            sunk_ship = find_sunk_ship_from_hit(cell, temp_state, temp_consistent)
            
            if sunk_ship is None:
                print(f"Warning: Could not determine sunk ship at {row+1}{chr(65+col)}")
                print("Please ensure all connected hits are recorded.")
        
        # Record shot
        self.state.record_shot(cell, result, sunk_ship)
        self.shot_history.append((cell, result, sunk_ship))
        self._update_consistent()
        
        return True
    
    def undo(self):
        """Undo the last shot."""
        if not self.shot_history:
            print("No shots to undo!")
            return False
        
        # Restore state by rebuilding from scratch
        last_shot = self.shot_history.pop()
        
        # Rebuild state
        self.state = GameState(self.config)
        for shot_info in self.shot_history:
            cell, result, sunk_ship = shot_info
            self.state.record_shot(cell, result, sunk_ship)
        
        self._update_consistent()
        return True
    
    def get_best_shots(self, n: int = 5) -> List[Tuple[Tuple[int, int], float]]:
        """Get the top N best shots by probability."""
        probabilities = calculate_probabilities(
            self.consistent_placements,
            self.config,
            self.state.shots.keys()
        )
        
        # Sort by probability descending
        sorted_shots = sorted(
            probabilities.items(),
            key=lambda x: (x[1], x[0]),  # Sort by prob, then by position
            reverse=True
        )
        
        return sorted_shots[:n]
    
    def run(self):
        """Run the interactive solver."""
        self.initialize()
        
        print("\n" + "=" * 60)
        print("Interactive Battleship Solver")
        print("=" * 60)
        print("\nCommands:")
        print("  shoot <row> <col> <result>  - Record a shot (result: miss/hit/sink)")
        print("  undo                        - Undo last shot")
        print("  best                        - Show best shots")
        print("  quit                        - Exit")
        print("\nRow: 1-7, Col: A-G, Result: miss/hit/sink")
        print("=" * 60 + "\n")
        
        while True:
            self.display_board()
            
            try:
                command = input("\n> ").strip().lower()
                
                if command == "quit" or command == "q":
                    break
                elif command == "undo" or command == "u":
                    if self.undo():
                        print("Undone!")
                    else:
                        print("Nothing to undo.")
                elif command == "best" or command == "b":
                    best = self.get_best_shots(5)
                    print("\nTop 5 best shots:")
                    for (r, c), prob in best:
                        print(f"  {r+1}{chr(65+c)}: {prob:.4f} ({prob*100:.2f}%)")
                elif command.startswith("shoot") or command.startswith("s"):
                    parts = command.split()
                    if len(parts) < 4:
                        print("Usage: shoot <row> <col> <result>")
                        print("Example: shoot 3 C hit")
                        continue
                    
                    try:
                        row = int(parts[1]) - 1
                        col_str = parts[2].upper()
                        col = ord(col_str) - ord('A')
                        result_str = parts[3].lower()
                        
                        if result_str == "miss":
                            result = ShotResult.MISS
                        elif result_str == "hit":
                            result = ShotResult.HIT
                        elif result_str == "sink":
                            result = ShotResult.SINK
                        else:
                            print("Result must be: miss, hit, or sink")
                            continue
                        
                        if not (0 <= row < self.config.grid_height):
                            print(f"Row must be 1-{self.config.grid_height}")
                            continue
                        if not (0 <= col < self.config.grid_width):
                            print(f"Col must be A-{chr(65+self.config.grid_width-1)}")
                            continue
                        
                        if self.shoot(row, col, result):
                            print(f"Recorded: {row+1}{chr(65+col)} = {result.value}")
                        else:
                            print("Failed to record shot")
                    
                    except (ValueError, IndexError) as e:
                        print(f"Invalid input: {e}")
                        print("Usage: shoot <row> <col> <result>")
                        print("Example: shoot 3 C hit")
                else:
                    print("Unknown command. Type 'quit' to exit.")
            
            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except EOFError:
                break
        
        print("\nGoodbye!")


if __name__ == "__main__":
    import sys
    
    # Default to 5x5 for testing, can override with command line args
    if len(sys.argv) > 1 and sys.argv[1] == "7x7":
        config = GameConfig(
            grid_width=7,
            grid_height=7,
            ship_sizes=[3, 2, 2, 1, 1, 1]
        )
        print("Using 7x7 board configuration")
    else:
        config = GameConfig(
            grid_width=5,
            grid_height=5,
            ship_sizes=[2, 1, 1]
        )
        print("Using 5x5 board configuration (default)")
        print("Run with 'python3 interactive_solver.py 7x7' for 7x7 board")
    
    solver = InteractiveSolver(config)
    solver.run()
