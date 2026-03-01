"""
Run bot analysis on specific custom placements.

Usage:
    python3 run_custom_placements.py
    
This script allows you to specify 3 custom placements and run 100 games each.
Placements are specified as lists of occupied cell coordinates (row, col).
"""

import random
import sys
import time
import multiprocessing as mp
from typing import List, Tuple, Set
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
    timed_out: bool = False  # True if this game timed out


def validate_placement(occupied_cells: Set[Tuple[int, int]], 
                       ship_sizes: List[int]) -> bool:
    """Validate that occupied cells form valid ships matching fleet."""
    from midgame_mcmc_sampler import ShipPlacement
    
    # Find connected components
    visited = set()
    ships_found = []
    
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
        
        # Check if component forms a valid ship
        placement = ShipPlacement.from_cells(0, component)
        if placement is None:
            return False
        ships_found.append(len(component))
    
    # Check if ships match fleet
    if sorted(ships_found) != sorted(ship_sizes):
        return False
    
    return True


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


def run_single_game(args):
    """Run a single game for multiprocessing."""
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


def run_custom_analysis(placements: List[Set[Tuple[int, int]]], 
                        games_per_placement: int = 100,
                        target_samples: int = 2000,
                        num_workers: int = 6,
                        seed: int = 42,
                        timeout_per_game: int = 600):  # 10 minute timeout per game
    """Run analysis on custom placements.
    
    Args:
        placements: List of sets of occupied cells (one per placement)
        games_per_placement: Number of games per placement
        target_samples: Samples per game state
        num_workers: Number of parallel workers
        seed: Random seed for game variations
        timeout_per_game: Timeout per game in seconds (default 10 minutes)
    """
    config = GameConfig(
        grid_width=10, 
        grid_height=10, 
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    # Validate placements
    print("Validating placements...")
    for i, occupied in enumerate(placements):
        if not validate_placement(occupied, config.ship_sizes):
            raise ValueError(f"Placement {i+1} is invalid! Occupied cells: {occupied}")
        print(f"  Placement {i+1}: Valid ({len(occupied)} cells)")
    
    print("="*70)
    print("CUSTOM PLACEMENT ANALYSIS")
    print("="*70)
    print(f"Placements: {len(placements)}")
    print(f"Games per placement: {games_per_placement}")
    print(f"Total games: {len(placements) * games_per_placement}")
    print(f"Samples per state: {target_samples}")
    print(f"Workers: {num_workers}")
    print(f"Seed: {seed}")
    print(f"Timeout per game: {timeout_per_game}s")
    print("="*70)
    
    # Prepare game arguments
    rng = random.Random(seed + 1000)
    game_args = []
    for placement_id, occupied_cells in enumerate(placements):
        for game_id in range(games_per_placement):
            game_seed = rng.randint(0, 10000000)
            game_args.append((placement_id, occupied_cells, game_id, target_samples, game_seed))
    
    total_games = len(game_args)
    print(f"\nPrepared {total_games} games for execution.")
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
                # Create a placeholder result marked as timed out
                placement_id, _, game_id, _, _ = game_args[i]
                results.append(GameResult(
                    placement_id=placement_id,
                    game_id=game_id,
                    moves=0,  # Will be excluded from stats
                    time_seconds=timeout_per_game,
                    fallback_moves=0,
                    timed_out=True
                ))
            
            completed = i + 1
            if completed % 5 == 0 or completed == total_games:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (total_games - completed) / rate if rate > 0 else 0
                print(f"\r  Progress: {completed}/{total_games} games "
                      f"({100*completed/total_games:.1f}%) "
                      f"| Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", end="", flush=True)
    
    total_time = time.time() - start_time
    print(f"\n\nCompleted {total_games} games in {total_time:.1f} seconds.")
    if timed_out > 0:
        print(f"WARNING: {timed_out} games timed out!")
    print(f"Average: {total_time/total_games:.2f} seconds per game.")
    
    return results, total_time


def create_analysis_plot(results, placements, output_path="custom_analysis.png", games_per_placement=100):
    """Create visualization of the analysis results."""
    # Exclude timed out games from statistics
    valid_results = [r for r in results if not r.timed_out]
    timed_out_count = len(results) - len(valid_results)
    
    if timed_out_count > 0:
        print(f"\nNote: {timed_out_count} timed-out games excluded from statistics.")
    
    placement_results = defaultdict(list)
    placement_fallbacks = defaultdict(list)
    for r in valid_results:
        placement_results[r.placement_id].append(r.moves)
        placement_fallbacks[r.placement_id].append(r.fallback_moves)
    
    placement_ids = sorted(placement_results.keys())
    averages = [np.mean(placement_results[pid]) for pid in placement_ids]
    std_devs = [np.std(placement_results[pid]) for pid in placement_ids]
    avg_fallbacks = [np.mean(placement_fallbacks[pid]) for pid in placement_ids]
    
    all_moves = [r.moves for r in valid_results]
    all_fallbacks = [r.fallback_moves for r in valid_results]
    overall_avg = np.mean(all_moves)
    overall_std = np.std(all_moves)
    overall_min = min(all_moves)
    overall_max = max(all_moves)
    
    total_moves_all = sum(all_moves)
    total_fallbacks_all = sum(all_fallbacks)
    fallback_pct = 100 * total_fallbacks_all / total_moves_all if total_moves_all > 0 else 0
    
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
    ax1.set_title('Custom Placement Analysis\n'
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
    print(f"Total games: {len(results)} ({len(valid_results)} completed, {timed_out_count} timed out)")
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
    
    print("\nPer-Placement Results:")
    for pid in placement_ids:
        avg = averages[pid]
        std = std_devs[pid]
        avg_fb = avg_fallbacks[pid]
        print(f"  Placement {pid+1}: {avg:.2f} ± {std:.2f} moves, {avg_fb:.2f} avg fallback moves")


def main():
    """Run analysis on custom placements."""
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
    
    print("Using 4 custom placements:")
    for i, p in enumerate(placements, 1):
        print(f"  Placement {i}: {len(p)} cells")
    
    # ============================================================
    # CONFIGURATION
    # ============================================================
    games_per_placement = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    target_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    num_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    
    # Run analysis
    results, total_time = run_custom_analysis(
        placements=placements,
        games_per_placement=games_per_placement,
        target_samples=target_samples,
        num_workers=num_workers,
        seed=seed
    )
    
    output_file = f"custom_analysis_{len(placements)}x{games_per_placement}.png"
    create_analysis_plot(results, placements, output_file, games_per_placement)
    
    print(f"\nTotal wall-clock time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    # Print placement details for reference
    print("\n" + "="*70)
    print("PLACEMENT DETAILS")
    print("="*70)
    for i, occupied in enumerate(placements):
        print(f"\nPlacement {i+1}:")
        print(f"  Occupied cells ({len(occupied)}): {sorted(occupied)}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
