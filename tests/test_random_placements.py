import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

"""
Test random placements.

Usage:
    python3 test_random_placements.py [num_games] [target_samples] [num_workers] [seed]
    
Example:
    python3 test_random_placements.py 250 2000 8 42
"""

import random
import sys
import time
import multiprocessing as mp
from typing import List, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

from battleship_bot.config import GameConfig
from battleship_bot_runner import GameBoard, BattleshipBot, ShipOnBoard
from uniform_sampler import ImportanceSampler


@dataclass
class GameResult:
    """Result of a single game."""
    game_id: int
    moves: int
    time_seconds: float
    fallback_moves: int
    timed_out: bool = False


def generate_random_ships(config: GameConfig, rng: random.Random) -> List[ShipOnBoard]:
    """Generate random valid ships using importance sampling."""
    sampler = ImportanceSampler(
        config.grid_width, 
        config.grid_height, 
        config.ship_sizes,
        seed=rng.randint(0, 10000000)
    )
    
    for _ in range(1000):
        board, _ = sampler.sample()
        if board is not None:
            occupied = board.get_occupied_cells()
            ships = extract_ships_from_occupied(occupied)
            if ships and len(ships) == len(config.ship_sizes):
                return ships
    
    raise RuntimeError("Failed to generate valid placement")


def extract_ships_from_occupied(occupied_cells: Set[Tuple[int, int]]) -> List[ShipOnBoard]:
    """Extract ships from occupied cells using connected components."""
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
    """Run a single game with random placement - matches run_custom_placements.py logic exactly."""
    game_id, target_samples, game_seed = args
    
    config = GameConfig(
        grid_width=10, 
        grid_height=10, 
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    rng = random.Random(game_seed)
    
    start_time = time.time()
    
    # Generate random ships
    ships = generate_random_ships(config, rng)
    board = GameBoard(config.grid_width, config.grid_height, ships)
    
    # Create bot with same parameters as run_custom_placements.py
    bot = BattleshipBot(config, target_samples=target_samples, spacing=10, seed=game_seed, verbose=False)
    
    hits_per_ship = defaultdict(set)
    move_num = 0
    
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
        
        if move_num > 200:  # Safety limit
            break
    
    elapsed = time.time() - start_time
    
    return GameResult(
        game_id=game_id,
        moves=move_num,
        time_seconds=elapsed,
        fallback_moves=bot.fallback_moves,
        timed_out=False
    )


def run_analysis(num_games: int, target_samples: int, num_workers: int, seed: int, timeout_per_game: int = 300):
    """Run analysis on random placements."""
    random.seed(seed)
    
    print("="*70)
    print("RANDOM PLACEMENT ANALYSIS (same algorithm as run_custom_placements.py)")
    print("="*70)
    print(f"Games: {num_games}")
    print(f"Samples per state: {target_samples}")
    print(f"Workers: {num_workers}")
    print(f"Seed: {seed}")
    print(f"Timeout per game: {timeout_per_game}s")
    print("="*70)
    
    # Prepare game arguments
    rng = random.Random(seed + 1000)
    game_args = []
    for game_id in range(num_games):
        game_seed = rng.randint(0, 10000000)
        game_args.append((game_id, target_samples, game_seed))
    
    print(f"\nPrepared {num_games} games for execution.")
    print(f"\nStarting parallel execution with {num_workers} workers...")
    
    start_time = time.time()
    results = []
    timed_out = 0
    
    with mp.Pool(num_workers) as pool:
        async_results = [pool.apply_async(run_single_game, (args,)) for args in game_args]
        
        for i, async_result in enumerate(async_results):
            try:
                result = async_result.get(timeout=timeout_per_game)
                results.append(result)
            except mp.TimeoutError:
                timed_out += 1
                print(f"\n  WARNING: Game {i+1} timed out after {timeout_per_game}s!")
                results.append(GameResult(
                    game_id=i,
                    moves=0,
                    time_seconds=timeout_per_game,
                    fallback_moves=0,
                    timed_out=True
                ))
            
            completed = i + 1
            if completed % 10 == 0 or completed == num_games:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (num_games - completed) / rate if rate > 0 else 0
                print(f"\r  Progress: {completed}/{num_games} games "
                      f"({100*completed/num_games:.1f}%) "
                      f"| Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", end="", flush=True)
    
    total_time = time.time() - start_time
    print(f"\n\nCompleted {num_games} games in {total_time:.1f} seconds.")
    if timed_out > 0:
        print(f"WARNING: {timed_out} games timed out!")
    print(f"Average: {total_time/num_games:.2f} seconds per game.")
    
    return results, total_time


def print_results(results):
    """Print analysis results."""
    valid_results = [r for r in results if not r.timed_out]
    timed_out_count = len(results) - len(valid_results)
    
    if not valid_results:
        print("No valid results to analyze!")
        return
    
    all_moves = [r.moves for r in valid_results]
    all_fallbacks = [r.fallback_moves for r in valid_results]
    all_times = [r.time_seconds for r in valid_results]
    
    total_moves = sum(all_moves)
    total_fallbacks = sum(all_fallbacks)
    fallback_pct = 100 * total_fallbacks / total_moves if total_moves > 0 else 0
    
    games_no_fallback = sum(1 for f in all_fallbacks if f == 0)
    games_with_fallback = len(all_fallbacks) - games_no_fallback
    max_fallback = max(all_fallbacks) if all_fallbacks else 0
    
    print("\n" + "="*70)
    print("ANALYSIS SUMMARY")
    print("="*70)
    print(f"Total games: {len(results)} ({len(valid_results)} completed, {timed_out_count} timed out)")
    print(f"Overall average moves: {np.mean(all_moves):.2f} (±{np.std(all_moves):.2f})")
    print(f"Min moves: {min(all_moves)}")
    print(f"Max moves: {max(all_moves)}")
    print(f"Median moves: {np.median(all_moves):.1f}")
    print(f"Average time per game: {np.mean(all_times):.2f}s")
    print("="*70)
    
    print("\n" + "="*70)
    print("FALLBACK STATISTICS (MCMC failed → hunt/random)")
    print("="*70)
    print(f"Total moves across all games: {total_moves}")
    print(f"Total fallback moves: {total_fallbacks} ({fallback_pct:.2f}%)")
    print(f"Games with zero fallbacks: {games_no_fallback} ({100*games_no_fallback/len(valid_results):.1f}%)")
    print(f"Games with fallbacks: {games_with_fallback} ({100*games_with_fallback/len(valid_results):.1f}%)")
    print(f"Avg fallback moves per game: {np.mean(all_fallbacks):.2f}")
    print(f"Max fallback moves in a game: {max_fallback}")
    print("="*70)


def main():
    # Parse arguments
    num_games = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    target_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    num_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    
    results, total_time = run_analysis(num_games, target_samples, num_workers, seed)
    print_results(results)
    
    print(f"\nTotal wall-clock time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")


if __name__ == "__main__":
    main()
