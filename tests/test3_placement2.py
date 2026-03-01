import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

"""
Test 3: Placement 2 analysis.

Placement visual:
     0   1   2   3   4   5   6   7   8   9
   +---+---+---+---+---+---+---+---+---+---+
 0 | 3 | 3 |   |   | 2 | 2 |   | 1 | 1 | 1 |
   +---+---+---+---+---+---+---+---+---+---+
 1 |   |   |   |   |   |   |   |   |   |   |
   +---+---+---+---+---+---+---+---+---+---+
 2 |   |   |   |   |   |   |   |   |   |   |
   +---+---+---+---+---+---+---+---+---+---+
 3 |   |   |   |   | 9 |   |   |   |   |   |
   +---+---+---+---+---+---+---+---+---+---+
 4 |   |   | 6 |   |   |   |   |   |   |   |
   +---+---+---+---+---+---+---+---+---+---+
 5 |   |   |   |   |   | 8 |   |   |   |   |
   +---+---+---+---+---+---+---+---+---+---+
 6 |   |   |   | 7 |   |   |   |   |   | 0 |
   +---+---+---+---+---+---+---+---+---+---+
 7 |   |   |   |   |   |   |   |   |   | 0 |
   +---+---+---+---+---+---+---+---+---+---+
 8 |   |   |   |   |   |   |   |   |   | 0 |
   +---+---+---+---+---+---+---+---+---+---+
 9 | 4 | 4 | 4 |   | 5 | 5 |   |   |   | 0 |
   +---+---+---+---+---+---+---+---+---+---+

Uses the exact MCMC algorithm from the web page bot.

Usage:
    python test3_placement2.py
"""

import random
import time
import multiprocessing as mp
from typing import List, Tuple, Set, Dict
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

from battleship_bot.config import GameConfig
from battleship_bot_runner import GameBoard, BattleshipBot, ShipOnBoard


# ============================================================
# PLACEMENT 2
# ============================================================
# Ship 0 (4 cells): (6,9), (7,9), (8,9), (9,9) - vertical
# Ship 1 (3 cells): (0,7), (0,8), (0,9) - horizontal
# Ship 2 (2 cells): (0,4), (0,5) - horizontal
# Ship 3 (2 cells): (0,0), (0,1) - horizontal
# Ship 4 (3 cells): (9,0), (9,1), (9,2) - horizontal
# Ship 5 (2 cells): (9,4), (9,5) - horizontal
# Ship 6 (1 cell): (4,2)
# Ship 7 (1 cell): (6,3)
# Ship 8 (1 cell): (5,5)
# Ship 9 (1 cell): (3,4)

CUSTOM_PLACEMENT = {
    (6, 9), (7, 9), (8, 9), (9, 9),  # Ship 0: 4-cell vertical
    (0, 7), (0, 8), (0, 9),           # Ship 1: 3-cell horizontal
    (0, 4), (0, 5),                   # Ship 2: 2-cell horizontal
    (0, 0), (0, 1),                   # Ship 3: 2-cell horizontal
    (9, 0), (9, 1), (9, 2),           # Ship 4: 3-cell horizontal
    (9, 4), (9, 5),                   # Ship 5: 2-cell horizontal
    (4, 2),                           # Ship 6: 1-cell
    (6, 3),                           # Ship 7: 1-cell
    (5, 5),                           # Ship 8: 1-cell
    (3, 4),                           # Ship 9: 1-cell
}

CONFIG = GameConfig(
    grid_width=10,
    grid_height=10,
    ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
)


@dataclass
class GameResult:
    """Result of a single game."""
    game_id: int
    moves: int
    time_seconds: float
    fallback_moves: int


def create_placement_from_cells(occupied_cells: Set[Tuple[int, int]]) -> List[ShipOnBoard]:
    """Create ShipOnBoard list from occupied cells."""
    visited = set()
    ships = []
    
    for cell in occupied_cells:
        if cell in visited:
            continue
        
        # BFS to find connected component
        component = set()
        stack = [cell]
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in occupied_cells:
                continue
            visited.add(cur)
            component.add(cur)
            r, c = cur
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = (r + dr, c + dc)
                if neighbor in occupied_cells and neighbor not in visited:
                    stack.append(neighbor)
        
        ships.append(ShipOnBoard(cells=component, size=len(component), is_sunk=False))
    
    return ships


def run_single_game(args) -> GameResult:
    """Run a single game against a given placement."""
    game_id, occupied_cells, target_samples, game_seed = args
    
    # Build ships from occupied cells
    ships = create_placement_from_cells(occupied_cells)
    board = GameBoard(CONFIG.grid_width, CONFIG.grid_height, ships)
    
    bot = BattleshipBot(CONFIG, target_samples=target_samples, spacing=10, seed=game_seed, verbose=False)
    
    hits_per_ship: Dict[int, Set[Tuple[int, int]]] = defaultdict(set)
    move_num = 0
    
    start_time = time.time()
    
    while not bot.is_game_over():
        move_num += 1
        cell = bot.choose_shot()
        
        if not board.is_cell_occupied(cell):
            result = 'miss'
            sunk_size = None
            sunk_cells = None
        else:
            ship = board.get_ship_at(cell)
            ship_idx = board.cell_to_ship[cell]
            hits_per_ship[ship_idx].add(cell)
            
            if hits_per_ship[ship_idx] == ship.cells:
                result = 'sink'
                sunk_size = ship.size
                sunk_cells = ship.cells
                ship.is_sunk = True
            else:
                result = 'hit'
                sunk_size = None
                sunk_cells = None
        
        bot.record_result(cell, result, sunk_size, sunk_cells)
    
    elapsed = time.time() - start_time
    
    return GameResult(
        game_id=game_id,
        moves=move_num,
        time_seconds=elapsed,
        fallback_moves=bot.fallback_moves
    )


def main():
    """Run Test: Placement 2 analysis."""
    num_games = 500
    target_samples = 2000
    num_workers = 8
    seed = 42
    
    print("=" * 70)
    print("TEST: PLACEMENT 2 ANALYSIS")
    print("=" * 70)
    print(f"Grid: {CONFIG.grid_width}x{CONFIG.grid_height}")
    print(f"Fleet: {CONFIG.ship_sizes}")
    print(f"Games: {num_games}")
    print(f"Samples per state: {target_samples}")
    print(f"Workers: {num_workers}")
    print(f"Custom placement cells: {len(CUSTOM_PLACEMENT)}")
    
    # Verify custom placement
    ships = create_placement_from_cells(CUSTOM_PLACEMENT)
    ship_sizes = sorted([s.size for s in ships], reverse=True)
    expected_sizes = sorted(CONFIG.ship_sizes, reverse=True)
    print(f"\nShip sizes found: {ship_sizes}")
    print(f"Expected sizes:   {expected_sizes}")
    if ship_sizes == expected_sizes:
        print("Placement is valid!")
    else:
        print("ERROR: Placement does not match expected fleet!")
        return
    print("=" * 70)
    
    # Prepare game arguments
    rng = random.Random(seed)
    game_args = []
    for game_id in range(num_games):
        game_seed = rng.randint(0, 10000000)
        game_args.append((game_id, CUSTOM_PLACEMENT, target_samples, game_seed))
    
    print(f"\nRunning {num_games} games against placement 2...")
    
    start_time = time.time()
    results = []
    
    with mp.Pool(num_workers) as pool:
        for i, result in enumerate(pool.imap_unordered(run_single_game, game_args)):
            results.append(result)
            completed = i + 1
            if completed % 10 == 0 or completed == num_games:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (num_games - completed) / rate if rate > 0 else 0
                print(f"\r  Progress: {completed}/{num_games} ({100*completed/num_games:.1f}%) | "
                      f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", end="", flush=True)
    
    total_time = time.time() - start_time
    print(f"\n\nCompleted in {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    # Compute statistics
    moves = [r.moves for r in results]
    fallbacks = [r.fallback_moves for r in results]
    
    avg = np.mean(moves)
    std = np.std(moves)
    median = np.median(moves)
    min_m = min(moves)
    max_m = max(moves)
    total_moves = sum(moves)
    total_fb = sum(fallbacks)
    fb_pct = 100 * total_fb / total_moves if total_moves > 0 else 0
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Average shots:   {avg:.2f}")
    print(f"Std deviation:   {std:.2f}")
    print(f"Median:          {median:.1f}")
    print(f"Min:             {min_m}")
    print(f"Max:             {max_m}")
    print(f"Fallback moves:  {total_fb} / {total_moves} ({fb_pct:.2f}%)")
    print("=" * 70)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
