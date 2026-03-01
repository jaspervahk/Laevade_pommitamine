import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

"""
Test 2: Bot vs Bot - Winner's shots analysis (400 games -> 200 pairs)

Run 400 games with random placements. For each pair of consecutive games,
take the minimum (simulating the winner's shots). Report average of 200 values.

Uses the exact MCMC algorithm from the web page bot.

Usage:
    python tests/test2_bot_vs_bot.py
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


def run_game_random_placement(args) -> GameResult:
    """Run a single game with a random placement."""
    game_id, target_samples, game_seed = args
    
    # Generate random placement
    rng = random.Random(game_seed)
    board = GameBoard.generate_random(
        CONFIG.grid_width,
        CONFIG.grid_height,
        CONFIG.ship_sizes,
        rng
    )
    
    # Use different seed for bot
    bot_seed = game_seed + 1000000
    bot = BattleshipBot(CONFIG, target_samples=target_samples, spacing=10, seed=bot_seed, verbose=False)
    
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
    """Run Test 2: Bot vs Bot analysis."""
    num_games = 400
    target_samples = 2000
    num_workers = 8
    seed = 42
    
    print("=" * 70)
    print("TEST 2: BOT VS BOT (WINNER'S SHOTS)")
    print("=" * 70)
    print(f"Grid: {CONFIG.grid_width}x{CONFIG.grid_height}")
    print(f"Fleet: {CONFIG.ship_sizes}")
    print(f"Total games: {num_games}")
    print(f"Pairs (simulated matches): {num_games // 2}")
    print(f"Samples per state: {target_samples}")
    print(f"Workers: {num_workers}")
    print("=" * 70)
    
    # Prepare game arguments
    rng = random.Random(seed)
    game_args = []
    for game_id in range(num_games):
        game_seed = rng.randint(0, 10000000)
        game_args.append((game_id, target_samples, game_seed))
    
    print(f"\nRunning {num_games} games with random placements...")
    
    start_time = time.time()
    results = []
    
    with mp.Pool(num_workers) as pool:
        for i, result in enumerate(pool.imap_unordered(run_game_random_placement, game_args)):
            results.append(result)
            completed = i + 1
            if completed % 20 == 0 or completed == num_games:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (num_games - completed) / rate if rate > 0 else 0
                print(f"\r  Progress: {completed}/{num_games} ({100*completed/num_games:.1f}%) | "
                      f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", end="", flush=True)
    
    total_time = time.time() - start_time
    print(f"\n\nCompleted in {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    # Sort results by game_id to ensure proper pairing
    results.sort(key=lambda r: r.game_id)
    
    # Pair consecutive games and take the minimum
    winner_shots = []
    for i in range(0, num_games, 2):
        game1_moves = results[i].moves
        game2_moves = results[i + 1].moves
        winner_shots.append(min(game1_moves, game2_moves))
    
    # Also collect all individual game stats
    all_moves = [r.moves for r in results]
    all_fallbacks = [r.fallback_moves for r in results]
    
    # Statistics for winner shots
    avg_winner = np.mean(winner_shots)
    std_winner = np.std(winner_shots)
    median_winner = np.median(winner_shots)
    min_winner = min(winner_shots)
    max_winner = max(winner_shots)
    
    # Statistics for all games
    avg_all = np.mean(all_moves)
    std_all = np.std(all_moves)
    total_all_moves = sum(all_moves)
    total_all_fb = sum(all_fallbacks)
    fb_pct = 100 * total_all_fb / total_all_moves if total_all_moves > 0 else 0
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print("\nAll games (random placements):")
    print(f"  Average shots:   {avg_all:.2f} (±{std_all:.2f})")
    print(f"  Range:           {min(all_moves)} - {max(all_moves)}")
    print(f"  Fallback moves:  {total_all_fb} / {total_all_moves} ({fb_pct:.2f}%)")
    print("\nWinner's shots (min of each pair):")
    print(f"  Average:         {avg_winner:.2f}")
    print(f"  Std deviation:   {std_winner:.2f}")
    print(f"  Median:          {median_winner:.1f}")
    print(f"  Min:             {min_winner}")
    print(f"  Max:             {max_winner}")
    print("=" * 70)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
