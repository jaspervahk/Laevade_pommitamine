import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

"""
Test 100x50: Generates comprehensive statistics and visualizations.
- Main graph: Overall average + averages for each of 100 placements
- Distribution histogram
- Box plot
- CSV export with detailed stats

Usage:
    python test_100x50.py
"""

import random
import time
import multiprocessing as mp
from typing import List, Tuple, Set, Dict
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import csv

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
    placement_id: int
    game_id: int
    moves: int
    time_seconds: float
    fallback_moves: int


def run_single_game(args) -> GameResult:
    """Run a single game against a given placement."""
    placement_id, game_id, board, target_samples, game_seed = args
    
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
        placement_id=placement_id,
        game_id=game_id,
        moves=move_num,
        time_seconds=elapsed,
        fallback_moves=bot.fallback_moves
    )


def generate_placement(placement_id: int, seed: int) -> GameBoard:
    """Generate a random board placement."""
    rng = random.Random(seed + placement_id * 10000)
    return GameBoard.generate_random(
        CONFIG.grid_width,
        CONFIG.grid_height,
        CONFIG.ship_sizes,
        rng
    )


def main():
    """Run 100x50 test."""
    num_placements = 100
    games_per_placement = 50
    total_games = num_placements * games_per_placement
    target_samples = 2000
    num_workers = 8
    seed = 42
    
    # Generate placements
    placements = []
    rng = random.Random(seed)
    for placement_id in range(num_placements):
        placement_seed = rng.randint(0, 10000000)
        board = generate_placement(placement_id, placement_seed)
        placements.append(board)
    
    # Prepare game arguments
    game_args = []
    rng = random.Random(seed + 5000)
    for placement_id in range(num_placements):
        board = placements[placement_id]
        for game_id in range(games_per_placement):
            game_seed = rng.randint(0, 10000000)
            game_args.append((placement_id, game_id, board, target_samples, game_seed))
    
    # Run games
    start_time = time.time()
    results = []
    
    with mp.Pool(num_workers) as pool:
        for i, result in enumerate(pool.imap_unordered(run_single_game, game_args)):
            results.append(result)
            completed = i + 1
            if completed % 50 == 0 or completed == total_games:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (total_games - completed) / rate if rate > 0 else 0
                print(f"\r  Progress: {completed}/{total_games} ({100*completed/total_games:.1f}%) | "
                      f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s | Rate: {rate:.1f} games/s", end="", flush=True)
    
    total_time = time.time() - start_time
    print(f"\nCompleted in {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    # Organize results by placement
    placement_results: Dict[int, List[int]] = defaultdict(list)
    all_moves = []
    
    for result in results:
        placement_results[result.placement_id].append(result.moves)
        all_moves.append(result.moves)
    
    # Calculate statistics per placement
    placement_stats = []
    for placement_id in range(num_placements):
        moves = placement_results[placement_id]
        if moves:
            placement_stats.append({
                'placement_id': placement_id + 1,  # 1-indexed for display
                'avg_shots': np.mean(moves),
                'std_dev': np.std(moves),
                'min_shots': min(moves),
                'max_shots': max(moves),
                'median_shots': np.median(moves),
                'all_moves': moves
            })
    
    # Overall statistics
    overall_avg = np.mean(all_moves)
    overall_std = np.std(all_moves)
    overall_median = np.median(all_moves)
    overall_min = min(all_moves)
    overall_max = max(all_moves)
    percentiles = np.percentile(all_moves, [25, 75, 90, 95])
    
    # Placement averages
    placement_averages = [stat['avg_shots'] for stat in placement_stats]
    
    # Save CSV
    csv_filename = "placement_results.csv"
    with open(csv_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['placement_id', 'avg_shots', 'std_dev', 'min_shots', 'max_shots', 'median_shots'])
        for stat in sorted(placement_stats, key=lambda x: x['placement_id']):
            writer.writerow([
                stat['placement_id'],
                f"{stat['avg_shots']:.2f}",
                f"{stat['std_dev']:.2f}",
                stat['min_shots'],
                stat['max_shots'],
                f"{stat['median_shots']:.1f}"
            ])
    
    # Create visualizations
    # 1. Main graph: Placement averages with overall average line (bar chart)
    plt.figure(figsize=(14, 8))
    placement_ids = [stat['placement_id'] for stat in sorted(placement_stats, key=lambda x: x['placement_id'])]
    avgs = [stat['avg_shots'] for stat in sorted(placement_stats, key=lambda x: x['placement_id'])]
    
    plt.bar(placement_ids, avgs, alpha=0.7, width=0.8, label='Placement Average')
    plt.axhline(y=overall_avg, color='r', linestyle='--', linewidth=2, label=f'Overall Average ({overall_avg:.2f})')
    plt.xlabel('Placement Number', fontsize=12)
    plt.ylabel('Average Shots', fontsize=12)
    plt.title(f'Average Shots per Placement ({games_per_placement} games each)\nOverall Average: {overall_avg:.2f} shots', fontsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('placement_averages.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Distribution histogram
    plt.figure(figsize=(12, 7))
    plt.hist(all_moves, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=overall_avg, color='r', linestyle='--', linewidth=2, label=f'Mean ({overall_avg:.2f})')
    plt.axvline(x=overall_median, color='g', linestyle='--', linewidth=2, label=f'Median ({overall_median:.1f})')
    plt.xlabel('Shots Taken', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'Distribution of Shots Taken Across All {total_games} Games', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('shots_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Box plot of placement averages
    plt.figure(figsize=(10, 7))
    plt.boxplot(placement_averages, vert=True)
    plt.axhline(y=overall_avg, color='r', linestyle='--', linewidth=2, label=f'Overall Average ({overall_avg:.2f})')
    plt.ylabel('Average Shots', fontsize=12)
    plt.title(f'Distribution of Placement Averages ({num_placements} placements)', fontsize=14)
    plt.xticks([1], ['Placements'])
    plt.grid(True, alpha=0.3, axis='y')
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('placement_boxplot.png', dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
