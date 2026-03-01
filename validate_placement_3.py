"""
Quick validation: Test placement 3 with 40 games using the Python algorithm.
Compare results with web algorithm test.
"""

import random
import time
from typing import Set, Tuple
from dataclasses import dataclass
from collections import defaultdict
import multiprocessing as mp
import numpy as np

from battleship_bot.config import GameConfig
from battleship_bot_runner import GameBoard, BattleshipBot, ShipOnBoard


@dataclass
class GameResult:
    """Result of a single game."""
    game_id: int
    moves: int
    time_seconds: float


def create_placement_from_cells(occupied_cells: Set[Tuple[int, int]]) -> list:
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


def run_single_game(args):
    """Run a single game for multiprocessing."""
    occupied_cells, game_id, target_samples, game_seed = args
    
    config = GameConfig(
        grid_width=10, 
        grid_height=10, 
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    # Build ships from occupied cells
    ships = create_placement_from_cells(occupied_cells)
    board = GameBoard(config.grid_width, config.grid_height, ships)
    
    bot = BattleshipBot(config, target_samples=target_samples, spacing=10, seed=game_seed, verbose=False)
    
    hits_per_ship = defaultdict(set)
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
        time_seconds=elapsed
    )


def main():
    # Placement 3: Ships on Edges
    placement_3 = {(0, 1), (0, 7), (4, 9), (9, 2), (7, 9), (9, 5), (0, 2), (8, 9), (9, 0), (0, 0), (9, 6), (0, 3), (2, 0), (0, 9), (3, 0), (0, 6), (2, 9), (3, 9), (6, 0), (9, 7)}
    
    # Configuration
    games_count = 40
    target_samples = 2000
    num_workers = 6
    seed = 42
    
    print("=" * 70)
    print("PLACEMENT 3 VALIDATION (Python Algorithm)")
    print("=" * 70)
    print(f"Placement: Ships on Edges")
    print(f"Games: {games_count}")
    print(f"Samples per state: {target_samples}")
    print(f"Workers: {num_workers}")
    print("=" * 70)
    
    # Prepare game arguments
    rng = random.Random(seed)
    game_args = []
    for game_id in range(games_count):
        game_seed = rng.randint(0, 10000000)
        game_args.append((placement_3, game_id, target_samples, game_seed))
    
    print(f"\nStarting {games_count} games with {num_workers} workers...")
    
    start_time = time.time()
    
    with mp.Pool(num_workers) as pool:
        results = []
        for i, result in enumerate(pool.imap_unordered(run_single_game, game_args)):
            results.append(result)
            if (i + 1) % 5 == 0 or (i + 1) == games_count:
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (games_count - (i + 1)) / rate if rate > 0 else 0
                print(f"\r  Progress: {i+1}/{games_count} ({100*(i+1)/games_count:.1f}%) "
                      f"| Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", end="", flush=True)
    
    total_time = time.time() - start_time
    print(f"\n\nCompleted in {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    # Analyze results
    all_moves = [r.moves for r in results]
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Average moves: {np.mean(all_moves):.2f} (±{np.std(all_moves):.2f})")
    print(f"Min: {min(all_moves)}, Max: {max(all_moves)}, Median: {np.median(all_moves):.1f}")
    print(f"\nExpected from web algorithm test (100 games): 60.60 ± 8.66")
    print(f"This test (40 games): {np.mean(all_moves):.2f} ± {np.std(all_moves):.2f}")
    print("=" * 70)
    
    # Print individual results for comparison
    print("\nIndividual game results:")
    for r in sorted(results, key=lambda x: x.game_id):
        print(f"  Game {r.game_id:2d}: {r.moves:2d} moves")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
