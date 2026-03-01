import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

"""
Test bot performance: Runs multiple games and reports:
- Success rate (no timeouts)
- Average time per game
- Fallback move statistics
- Sample generation performance
"""

import time
import random
from typing import List, Tuple
from collections import defaultdict

from battleship_bot.config import GameConfig
from battleship_bot_runner import BattleshipBot, GameBoard, GameSimulator


def run_performance_test(num_games: int = 10, target_samples: int = 2000, 
                         timeout_per_game: float = 600.0) -> None:
    """Run performance test with detailed statistics."""
    config = GameConfig(
        grid_width=10,
        grid_height=10,
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    print("=" * 70)
    print("BATTLESHIP BOT PERFORMANCE TEST")
    print("=" * 70)
    print(f"Board: {config.grid_width}x{config.grid_height}")
    print(f"Fleet: {config.ship_sizes}")
    print(f"Target samples per state: {target_samples}")
    print(f"Timeout per game: {timeout_per_game}s")
    print(f"Running {num_games} test games...")
    print()
    
    results = []
    timed_out = 0
    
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
        
        # Create bot
        bot = BattleshipBot(config, target_samples=target_samples, verbose=False)
        bot._rng = random.Random(100 + i)
        
        # Track game state
        hits_per_ship = defaultdict(set)
        start_time = time.time()
        num_moves = 0
        game_timed_out = False
        
        try:
            while not bot.is_game_over():
                # Check timeout
                if time.time() - start_time > timeout_per_game:
                    game_timed_out = True
                    timed_out += 1
                    print(f"TIMEOUT after {num_moves} moves")
                    break
                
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
            
            if not game_timed_out:
                results.append({
                    'moves': num_moves,
                    'time': elapsed_time,
                    'fallback_moves': bot.fallback_moves,
                    'fallback_rate': bot.fallback_moves / num_moves if num_moves > 0 else 0,
                    'completed': True
                })
                print(f"Done! Moves: {num_moves}, Time: {elapsed_time:.2f}s, "
                      f"Fallbacks: {bot.fallback_moves} ({100*bot.fallback_moves/num_moves:.1f}%)")
            else:
                results.append({
                    'moves': num_moves,
                    'time': timeout_per_game,
                    'fallback_moves': bot.fallback_moves,
                    'fallback_rate': bot.fallback_moves / num_moves if num_moves > 0 else 0,
                    'completed': False
                })
        
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                'moves': num_moves,
                'time': time.time() - start_time,
                'fallback_moves': bot.fallback_moves if 'bot' in locals() else 0,
                'fallback_rate': 0,
                'completed': False
            })
    
    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    completed = [r for r in results if r['completed']]
    success_rate = len(completed) / len(results) * 100
    
    print(f"Success rate: {len(completed)}/{len(results)} ({success_rate:.1f}%)")
    print(f"Timeouts: {timed_out}")
    print()
    
    if completed:
        avg_time = sum(r['time'] for r in completed) / len(completed)
        avg_moves = sum(r['moves'] for r in completed) / len(completed)
        avg_fallback = sum(r['fallback_moves'] for r in completed) / len(completed)
        avg_fallback_rate = sum(r['fallback_rate'] for r in completed) / len(completed)
        
        print("Completed Games Statistics:")
        print(f"  Average time per game: {avg_time:.2f}s")
        print(f"  Min time: {min(r['time'] for r in completed):.2f}s")
        print(f"  Max time: {max(r['time'] for r in completed):.2f}s")
        print()
        print(f"  Average moves per game: {avg_moves:.1f}")
        print(f"  Min moves: {min(r['moves'] for r in completed)}")
        print(f"  Max moves: {max(r['moves'] for r in completed)}")
        print()
        print(f"  Average fallback moves: {avg_fallback:.2f}")
        print(f"  Average fallback rate: {avg_fallback_rate*100:.2f}%")
        print(f"  Max fallback moves: {max(r['fallback_moves'] for r in completed)}")
        print()
        
        # Check for timeout issues
        if timed_out > 0:
            print("⚠️  WARNING: Some games timed out!")
            print("   This suggests timeout protection may need adjustment.")
        elif max(r['time'] for r in completed) > timeout_per_game * 0.8:
            print("⚠️  WARNING: Some games took >80% of timeout limit!")
            print("   Consider investigating slow game states.")
        else:
            print("✅ No timeout issues detected!")
        
        # Check fallback rate
        if avg_fallback_rate > 0.1:
            print(f"⚠️  WARNING: High fallback rate ({avg_fallback_rate*100:.1f}%)")
            print("   MCMC may be struggling with some game states.")
        else:
            print("✅ Fallback rate is low - MCMC working well!")
    
    print()
    print("=" * 70)


if __name__ == "__main__":
    import sys
    
    num_games = 10
    if len(sys.argv) > 1:
        num_games = int(sys.argv[1])
    
    run_performance_test(num_games=num_games, target_samples=2000, timeout_per_game=600.0)
