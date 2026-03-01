import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

"""
Test web algorithm: Runs 100 games for each placement and reports average shots.
Uses the same MCMC sampling algorithm as the web solver.
"""

import random
import sys
import time
import multiprocessing as mp
from typing import List, Tuple, Set, Dict, Optional
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

from battleship_bot.config import GameConfig
from battleship_bot_runner import GameBoard, BattleshipBot, ShipOnBoard


@dataclass
class GameResult:
    """Result of a single game."""
    placement_id: int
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
    """Run a single game."""
    placement_id, occupied_cells, game_id, target_samples, game_seed = args
    
    config = GameConfig(
        grid_width=10, 
        grid_height=10, 
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    # Build ships from occupied cells
    ships = create_placement_from_cells(occupied_cells)
    board = GameBoard(config.grid_width, config.grid_height, ships)
    
    bot = BattleshipBot(config, target_samples=target_samples, spacing=10, seed=game_seed, verbose=False)
    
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
        placement_id=placement_id,
        game_id=game_id,
        moves=move_num,
        time_seconds=elapsed,
        fallback_moves=bot.fallback_moves
    )


def main():
    """Run the test."""
    # ============================================================
    # THE 4 CUSTOM PLACEMENTS
    # ============================================================
    # Placement 1: Ships in Middle (No Edges)
    placement_1 = {(3, 1), (3, 7), (5, 4), (5, 1), (5, 7), (1, 6), (1, 3), (3, 3), (3, 6), (1, 2), (1, 8), (7, 6), (3, 2), (3, 5), (5, 2), (5, 5), (5, 8), (1, 1), (1, 4), (7, 2)}
    
    # Placement 2: 1-Ships at B1, J2, I10, A9 + Rest in Middle
    placement_2 = {(4, 3), (4, 6), (8, 0), (9, 8), (2, 2), (2, 5), (1, 9), (6, 2), (6, 5), (6, 8), (4, 2), (4, 5), (0, 1), (2, 4), (6, 1), (6, 4), (6, 7), (4, 1), (4, 7), (2, 3)}
    
    # Placement 3: Ships on Edges
    placement_3 = {(0, 1), (0, 7), (4, 9), (9, 2), (7, 9), (9, 5), (0, 2), (8, 9), (9, 0), (0, 0), (9, 6), (0, 3), (2, 0), (0, 9), (3, 0), (0, 6), (2, 9), (3, 9), (6, 0), (9, 7)}
    
    # Placement 4: Maximum Spacing with Full Coverage
    placement_4 = {(8, 8), (1, 2), (4, 0), (1, 5), (4, 6), (7, 3), (1, 0), (1, 6), (4, 1), (1, 3), (1, 9), (7, 1), (8, 1), (1, 1), (4, 2), (1, 7), (4, 8), (7, 5), (8, 5), (7, 8)}
    
    placements = [placement_1, placement_2, placement_3, placement_4]
    placement_names = [
        "Ships in Middle",
        "1-Ships at Corners",
        "Ships on Edges",
        "Max Spacing"
    ]
    
    # Configuration
    games_per_placement = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    target_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    num_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    
    print("=" * 70)
    print("WEB ALGORITHM TEST - CUSTOM PLACEMENTS")
    print("=" * 70)
    print(f"Games per placement: {games_per_placement}")
    print(f"Total games: {len(placements) * games_per_placement}")
    print(f"Samples per state: {target_samples}")
    print(f"Workers: {num_workers}")
    print(f"Seed: {seed}")
    print("=" * 70)
    
    # Prepare game arguments
    rng = random.Random(seed + 1000)
    game_args = []
    for placement_id, occupied_cells in enumerate(placements):
        for game_id in range(games_per_placement):
            game_seed = rng.randint(0, 10000000)
            game_args.append((placement_id, occupied_cells, game_id, target_samples, game_seed))
    
    total_games = len(game_args)
    print(f"\nRunning {total_games} games...")
    
    start_time = time.time()
    results = []
    
    with mp.Pool(num_workers) as pool:
        for i, result in enumerate(pool.imap_unordered(run_single_game, game_args)):
            results.append(result)
            completed = i + 1
            if completed % 10 == 0 or completed == total_games:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (total_games - completed) / rate if rate > 0 else 0
                print(f"\r  Progress: {completed}/{total_games} ({100*completed/total_games:.1f}%) | "
                      f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", end="", flush=True)
    
    total_time = time.time() - start_time
    print(f"\n\nCompleted in {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    # Compute statistics
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    placement_results: Dict[int, List[int]] = defaultdict(list)
    placement_fallbacks: Dict[int, List[int]] = defaultdict(list)
    
    for r in results:
        placement_results[r.placement_id].append(r.moves)
        placement_fallbacks[r.placement_id].append(r.fallback_moves)
    
    print(f"\n{'Placement':<25} {'Avg Shots':<12} {'Std Dev':<10} {'Min':<6} {'Max':<6} {'Fallback %':<12}")
    print("-" * 70)
    
    all_moves = []
    all_fallbacks = []
    
    for pid in range(len(placements)):
        moves = placement_results[pid]
        fallbacks = placement_fallbacks[pid]
        all_moves.extend(moves)
        all_fallbacks.extend(fallbacks)
        
        avg = np.mean(moves)
        std = np.std(moves)
        min_m = min(moves)
        max_m = max(moves)
        total_moves = sum(moves)
        total_fb = sum(fallbacks)
        fb_pct = 100 * total_fb / total_moves if total_moves > 0 else 0
        
        print(f"{placement_names[pid]:<25} {avg:<12.2f} {std:<10.2f} {min_m:<6} {max_m:<6} {fb_pct:<12.1f}%")
    
    print("-" * 70)
    
    overall_avg = np.mean(all_moves)
    overall_std = np.std(all_moves)
    overall_min = min(all_moves)
    overall_max = max(all_moves)
    total_all_moves = sum(all_moves)
    total_all_fb = sum(all_fallbacks)
    overall_fb_pct = 100 * total_all_fb / total_all_moves if total_all_moves > 0 else 0
    
    print(f"{'OVERALL':<25} {overall_avg:<12.2f} {overall_std:<10.2f} {overall_min:<6} {overall_max:<6} {overall_fb_pct:<12.1f}%")
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Overall average: {overall_avg:.2f} shots (±{overall_std:.2f})")
    print(f"Median: {np.median(all_moves):.1f} shots")
    print(f"Range: {overall_min} - {overall_max} shots")
    print(f"Fallback moves: {total_all_fb} / {total_all_moves} ({overall_fb_pct:.2f}%)")
    print("=" * 70)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
