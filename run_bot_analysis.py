"""
Parallelized Battleship Bot Analysis

Runs the bot against 100 different initial placements, 10 games each (1000 total).
Uses 2000 samples per game state for probability estimation.
Outputs a graph showing average moves per placement and overall average.
"""

import random
import time
import multiprocessing as mp
from typing import List, Tuple, Dict, Set, Optional
from dataclasses import dataclass
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

from battleship_bot.config import GameConfig
from battleship_bot_runner import GameBoard, BattleshipBot, ShipOnBoard
from uniform_sampler import ImportanceSampler


@dataclass
class GameResult:
    """Result of a single game."""
    placement_id: int
    game_id: int
    moves: int
    time_seconds: float
    fallback_moves: int  # Moves using fallback strategy (not MCMC)


def generate_initial_boards(config: GameConfig, num_boards: int, seed: int):
    """Generate distinct random valid boards."""
    rng = random.Random(seed)
    boards = []
    seen_boards = set()
    
    print(f"Generating {num_boards} distinct initial boards...")
    
    while len(boards) < num_boards:
        sampler = ImportanceSampler(
            config.grid_width, 
            config.grid_height, 
            config.ship_sizes, 
            seed=rng.randint(0, 10000000)
        )
        board, _ = sampler.sample()
        
        if board is None:
            continue
        
        # Extract occupied cells from the Board object
        occupied = board.get_occupied_cells()
        board_key = frozenset(occupied)
        if board_key not in seen_boards:
            seen_boards.add(board_key)
            boards.append((len(boards), occupied))
            if len(boards) % 10 == 0:
                print(f"  Generated {len(boards)}/{num_boards} boards")
    
    print(f"Generated {len(boards)} distinct boards.")
    return boards


def run_single_game(args):
    """Run a single game for multiprocessing."""
    placement_id, occupied_cells, game_id, target_samples, game_seed = args
    
    config = GameConfig(
        grid_width=10, 
        grid_height=10, 
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    # Build ships from occupied cells
    visited = set()
    ships = []
    ship_id = 0
    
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
        
        # Create ShipOnBoard
        ships.append(ShipOnBoard(cells=component, size=len(component), is_sunk=False))
        ship_id += 1
    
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
        placement_id=placement_id,
        game_id=game_id,
        moves=move_num,
        time_seconds=elapsed,
        fallback_moves=bot.fallback_moves
    )


def run_analysis(num_placements=100, games_per_placement=10, target_samples=2000,
                 num_workers=None, seed=42):
    """Run the full bot analysis."""
    config = GameConfig(
        grid_width=10, 
        grid_height=10, 
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    
    print("="*70)
    print("BATTLESHIP BOT ANALYSIS")
    print("="*70)
    print(f"Placements: {num_placements}")
    print(f"Games per placement: {games_per_placement}")
    print(f"Total games: {num_placements * games_per_placement}")
    print(f"Samples per state: {target_samples}")
    print(f"Workers: {num_workers}")
    print(f"Seed: {seed}")
    print("="*70)
    
    boards = generate_initial_boards(config, num_placements, seed)
    
    rng = random.Random(seed + 1000)
    game_args = []
    for placement_id, occupied_cells in boards:
        for game_id in range(games_per_placement):
            game_seed = rng.randint(0, 10000000)
            game_args.append((placement_id, occupied_cells, game_id, target_samples, game_seed))
    
    total_games = len(game_args)
    print(f"\nPrepared {total_games} games for execution.")
    print(f"\nStarting parallel execution with {num_workers} workers...")
    
    start_time = time.time()
    results = []
    
    with mp.Pool(num_workers) as pool:
        for i, result in enumerate(pool.imap_unordered(run_single_game, game_args)):
            results.append(result)
            if (i + 1) % 10 == 0 or (i + 1) == total_games:
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed
                eta = (total_games - (i + 1)) / rate if rate > 0 else 0
                print(f"\r  Progress: {i+1}/{total_games} games "
                      f"({100*(i+1)/total_games:.1f}%) "
                      f"| Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", end="", flush=True)
    
    total_time = time.time() - start_time
    print(f"\n\nCompleted {total_games} games in {total_time:.1f} seconds.")
    print(f"Average: {total_time/total_games:.2f} seconds per game.")
    
    return results, total_time


def create_analysis_plot(results, output_path="bot_analysis.png", games_per_placement=10):
    """Create visualization of the analysis results."""
    placement_results = defaultdict(list)
    placement_fallbacks = defaultdict(list)
    for r in results:
        placement_results[r.placement_id].append(r.moves)
        placement_fallbacks[r.placement_id].append(r.fallback_moves)
    
    placement_ids = sorted(placement_results.keys())
    averages = [np.mean(placement_results[pid]) for pid in placement_ids]
    std_devs = [np.std(placement_results[pid]) for pid in placement_ids]
    avg_fallbacks = [np.mean(placement_fallbacks[pid]) for pid in placement_ids]
    
    all_moves = [r.moves for r in results]
    all_fallbacks = [r.fallback_moves for r in results]
    overall_avg = np.mean(all_moves)
    overall_std = np.std(all_moves)
    overall_min = min(all_moves)
    overall_max = max(all_moves)
    
    total_moves_all = sum(all_moves)
    total_fallbacks_all = sum(all_fallbacks)
    fallback_pct = 100 * total_fallbacks_all / total_moves_all if total_moves_all > 0 else 0
    
    # Games with zero fallbacks
    games_no_fallback = sum(1 for f in all_fallbacks if f == 0)
    games_with_fallback = len(all_fallbacks) - games_no_fallback
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), 
                              gridspec_kw={'height_ratios': [3, 1, 1]})
    ax1, ax2, ax3 = axes
    
    x = np.array(placement_ids) + 1
    ax1.bar(x, averages, yerr=std_devs, capsize=2, alpha=0.7, 
            color='steelblue', edgecolor='navy', linewidth=0.5)
    ax1.axhline(overall_avg, color='red', linestyle='--', linewidth=2, 
                label=f'Overall Average: {overall_avg:.2f}')
    ax1.fill_between([0, len(x) + 1], 
                     overall_avg - overall_std, overall_avg + overall_std,
                     color='red', alpha=0.1, label=f'±1 Std Dev: {overall_std:.2f}')
    
    ax1.set_xlabel('Placement ID', fontsize=12)
    ax1.set_ylabel('Average Moves to Win', fontsize=12)
    ax1.set_title('Battleship Bot Performance Analysis\n'
                  f'({games_per_placement} games per placement, 2000 samples per state)', fontsize=14)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.set_xlim(0, len(x) + 1)
    ax1.set_ylim(0, max(averages) * 1.2)
    ax1.grid(axis='y', alpha=0.3)
    
    ax2.hist(all_moves, bins=range(min(all_moves), max(all_moves) + 2), 
             alpha=0.7, color='steelblue', edgecolor='navy', linewidth=0.5)
    ax2.axvline(overall_avg, color='red', linestyle='--', linewidth=2)
    ax2.set_xlabel('Moves to Win', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title(f'Distribution of Moves (n={len(all_moves)}, '
                  f'min={overall_min}, max={overall_max})', fontsize=12)
    ax2.grid(axis='y', alpha=0.3)
    
    # Fallback moves per placement
    ax3.bar(x, avg_fallbacks, alpha=0.7, color='orange', edgecolor='darkorange', linewidth=0.5)
    ax3.axhline(np.mean(all_fallbacks), color='red', linestyle='--', linewidth=2,
                label=f'Avg Fallback: {np.mean(all_fallbacks):.2f} ({fallback_pct:.1f}% of moves)')
    ax3.set_xlabel('Placement ID', fontsize=12)
    ax3.set_ylabel('Avg Fallback Moves', fontsize=12)
    ax3.set_title(f'Fallback Moves per Game (MCMC failed → hunt/random)', fontsize=12)
    ax3.legend(loc='upper right', fontsize=10)
    ax3.set_xlim(0, len(x) + 1)
    ax3.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualization saved to: {output_path}")
    
    print("\n" + "="*70)
    print("ANALYSIS SUMMARY")
    print("="*70)
    print(f"Total games: {len(results)}")
    print(f"Overall average moves: {overall_avg:.2f} (±{overall_std:.2f})")
    print(f"Min moves: {overall_min}")
    print(f"Max moves: {overall_max}")
    print(f"Median moves: {np.median(all_moves):.1f}")
    print("="*70)
    
    print("\n" + "="*70)
    print("FALLBACK STATISTICS (MCMC failed → hunt/random)")
    print("="*70)
    print(f"Total moves across all games: {total_moves_all}")
    print(f"Total fallback moves: {total_fallbacks_all} ({fallback_pct:.2f}%)")
    print(f"Games with zero fallbacks: {games_no_fallback} ({100*games_no_fallback/len(results):.1f}%)")
    print(f"Games with fallbacks: {games_with_fallback} ({100*games_with_fallback/len(results):.1f}%)")
    print(f"Avg fallback moves per game: {np.mean(all_fallbacks):.2f}")
    print(f"Max fallback moves in a game: {max(all_fallbacks)}")
    print("="*70)
    
    sorted_placements = sorted(zip(placement_ids, averages), key=lambda x: x[1])
    
    print("\nTop 5 Easiest Placements (fewest average moves):")
    for pid, avg in sorted_placements[:5]:
        print(f"  Placement {pid+1}: {avg:.2f} moves")
    
    print("\nTop 5 Hardest Placements (most average moves):")
    for pid, avg in sorted_placements[-5:]:
        print(f"  Placement {pid+1}: {avg:.2f} moves")


def main():
    """Run the full analysis."""
    import sys
    
    num_placements = 100
    games_per_placement = 10
    target_samples = 2000
    num_workers = None
    seed = 42
    
    if len(sys.argv) > 1:
        try:
            num_placements = int(sys.argv[1])
        except ValueError:
            pass
    
    if len(sys.argv) > 2:
        try:
            games_per_placement = int(sys.argv[2])
        except ValueError:
            pass
    
    if len(sys.argv) > 3:
        try:
            target_samples = int(sys.argv[3])
        except ValueError:
            pass
    
    if len(sys.argv) > 4:
        try:
            num_workers = int(sys.argv[4])
        except ValueError:
            pass
    
    if len(sys.argv) > 5:
        try:
            seed = int(sys.argv[5])
        except ValueError:
            pass
    
    results, total_time = run_analysis(
        num_placements=num_placements,
        games_per_placement=games_per_placement,
        target_samples=target_samples,
        num_workers=num_workers,
        seed=seed
    )
    
    output_file = f"bot_analysis_{num_placements}x{games_per_placement}.png"
    create_analysis_plot(results, output_file, games_per_placement)
    
    print(f"\nTotal wall-clock time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
