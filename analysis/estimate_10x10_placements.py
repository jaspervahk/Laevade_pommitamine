#!/usr/bin/env python3
"""Estimate 10x10 placements using random square sampling.

Strategy:
1. Randomly pick 20 squares from 10x10 grid
2. Check if they form a valid placement for ships {4,3,3,2,2,2,1,1,1,1}
3. Collect ~1000 valid placements
4. Calculate total possible samples (C(100, 20))
5. Estimate total placements from sampling ratio
6. Run in parallel with 7x7 generation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
"""

import random
import math
import time
from typing import List, Set, Tuple, Optional
from collections import defaultdict
from multiprocessing import Process, Queue, Value, Lock
import sys

from battleship_bot import GameConfig, Ship
from interactive_solver import enumerate_all_placements


def _try_form_ships_from_cells(
    ship_cells: Set[Tuple[int, int]], 
    ship_sizes: List[int],
    config: GameConfig
) -> Optional[List[Ship]]:
    """Try to form valid ships from a set of cells (backtracking)."""
    sorted_sizes = sorted(ship_sizes, reverse=True)
    
    def backtrack_form_ships(
        remaining_cells: Set[Tuple[int, int]],
        remaining_sizes: List[int],
        formed_ships: List[Ship]
    ) -> Optional[List[Ship]]:
        if not remaining_sizes:
            if not remaining_cells:
                return formed_ships
            return None
        
        if not remaining_cells:
            return None
        
        size = remaining_sizes[0]
        rest_sizes = remaining_sizes[1:]
        
        # Try each remaining cell as potential ship start
        for start_cell in list(remaining_cells):
            r, c = start_cell
            
            # Try horizontal and vertical orientations
            for horizontal in [True, False]:
                ship_cells_set = _get_line_cells(r, c, size, horizontal, config)
                
                if ship_cells_set and ship_cells_set.issubset(remaining_cells):
                    # Check if this ship placement is valid (doesn't touch other formed ships)
                    if _is_ship_valid(ship_cells_set, formed_ships, config):
                        ship = Ship(cells=frozenset(ship_cells_set), size=size)
                        new_remaining = remaining_cells - ship_cells_set
                        new_formed = formed_ships + [ship]
                        
                        result = backtrack_form_ships(new_remaining, rest_sizes, new_formed)
                        if result is not None:
                            return result
        
        return None
    
    return backtrack_form_ships(ship_cells.copy(), sorted_sizes, [])


def _get_line_cells(
    start_row: int, 
    start_col: int, 
    size: int, 
    horizontal: bool,
    config: GameConfig
) -> Set[Tuple[int, int]]:
    """Get cells for a line starting at given position."""
    cells = set()
    for i in range(size):
        if horizontal:
            r, c = start_row, start_col + i
        else:
            r, c = start_row + i, start_col
        
        if not (0 <= r < config.grid_height and 0 <= c < config.grid_width):
            return set()
        cells.add((r, c))
    
    return cells


def _is_ship_valid(
    ship_cells: Set[Tuple[int, int]], 
    other_ships: List[Ship],
    config: GameConfig
) -> bool:
    """Check if a ship placement is valid given other ships."""
    forbidden = set()
    for ship in other_ships:
        forbidden.update(ship.cells)
        forbidden.update(ship.get_adjacent_cells())
    
    return not ship_cells.intersection(forbidden)


def sample_10x10_placements(
    config: GameConfig,
    target_valid: int,
    progress_queue: Queue,
    result_queue: Queue,
    stop_flag: Value
):
    """Sample 10x10 placements using random square selection."""
    total_needed = sum(config.ship_sizes)  # Should be 20
    all_cells = [(r, c) for r in range(config.grid_height) for c in range(config.grid_width)]
    
    valid_placements = []
    total_attempts = 0
    start_time = time.time()
    last_update_time = start_time
    
    # Use a set to track unique placements (by frozenset of ship cells)
    seen_placements = set()
    
    while len(valid_placements) < target_valid and not stop_flag.value:
        total_attempts += 1
        
        # Randomly select 20 cells
        selected_cells = set(random.sample(all_cells, total_needed))
        
        # Try to form valid ships from these cells
        placement = _try_form_ships_from_cells(selected_cells, config.ship_sizes.copy(), config)
        
        if placement:
            # Check if we've seen this placement before (by checking ship cells)
            placement_signature = frozenset(
                frozenset(ship.cells) for ship in placement
            )
            
            if placement_signature not in seen_placements:
                seen_placements.add(placement_signature)
                valid_placements.append(placement)
                
                # Send progress update
                current_time = time.time()
                elapsed = current_time - start_time
                rate = len(valid_placements) / elapsed if elapsed > 0 else 0
                attempts_per_valid = total_attempts / len(valid_placements) if valid_placements else 0
                
                success_rate = len(valid_placements) / total_attempts if total_attempts > 0 else 0
                progress_queue.put({
                    'type': 'progress',
                    'valid_count': len(valid_placements),
                    'total_attempts': total_attempts,
                    'elapsed': elapsed,
                    'rate': rate,
                    'attempts_per_valid': attempts_per_valid,
                    'success_rate': success_rate
                })
        
        # Periodic status update
        if total_attempts % 100000 == 0:
            current_time = time.time()
            if current_time - last_update_time >= 1.0:  # Update at most once per second
                elapsed = current_time - start_time
                rate = len(valid_placements) / elapsed if elapsed > 0 else 0
                attempts_per_valid = total_attempts / len(valid_placements) if valid_placements else 0
                
                success_rate = len(valid_placements) / total_attempts if total_attempts > 0 else 0
                progress_queue.put({
                    'type': 'status',
                    'valid_count': len(valid_placements),
                    'total_attempts': total_attempts,
                    'elapsed': elapsed,
                    'rate': rate,
                    'attempts_per_valid': attempts_per_valid,
                    'success_rate': success_rate
                })
                last_update_time = current_time
    
    # Send final results
    elapsed = time.time() - start_time
    success_rate = len(valid_placements) / total_attempts if total_attempts > 0 else 0
    
    result_queue.put({
        'valid_count': len(valid_placements),
        'total_attempts': total_attempts,
        'elapsed': elapsed,
        'success_rate': success_rate,
        'unique_placements': len(seen_placements)
    })


def enumerate_7x7_placements(
    progress_queue: Queue,
    result_queue: Queue,
    stop_flag: Value
):
    """Enumerate 7x7 placements."""
    config = GameConfig(
        grid_width=7,
        grid_height=7,
        ship_sizes=[3, 2, 2, 1, 1, 1]
    )
    
    start_time = time.time()
    
    try:
        print(f"[7x7] Starting enumeration...")
        placements = enumerate_all_placements(config, use_cache=True)
        elapsed = time.time() - start_time
        
        result_queue.put({
            'type': '7x7',
            'count': len(placements),
            'elapsed': elapsed
        })
    except KeyboardInterrupt:
        stop_flag.value = 1
        result_queue.put({
            'type': '7x7',
            'count': None,
            'elapsed': time.time() - start_time,
            'interrupted': True
        })


def print_progress_update(data: dict, target: int, total_possible_samples: float = None):
    """Print a formatted progress update."""
    if data['type'] == 'progress':
        print(f"\n[10x10] ✅ Found valid placement #{data['valid_count']:,}")
        print(f"         Attempts: {data['total_attempts']:,} | "
              f"Rate: {data['rate']:.2f} placements/sec | "
              f"Avg attempts/valid: {data['attempts_per_valid']:,.0f}")
        
        if total_possible_samples and data.get('success_rate', 0) > 0:
            estimated = total_possible_samples * data['success_rate']
            print(f"         Current estimate: {estimated:.2e} total placements")
        sys.stdout.flush()
    elif data['type'] == 'status':
        status_line = f"[10x10] Status: {data['valid_count']:,}/{target:,} valid | " \
                      f"{data['total_attempts']:,} attempts | " \
                      f"{data['rate']:.2f} placements/sec"
        if total_possible_samples and data.get('success_rate', 0) > 0:
            estimated = total_possible_samples * data['success_rate']
            status_line += f" | Est: {estimated:.2e}"
        print(status_line, end='\r')
        sys.stdout.flush()


def calculate_combinations(n: int, k: int) -> float:
    """Calculate C(n, k) = n! / (k! * (n-k)!) using logarithms for large numbers."""
    if k > n or k < 0:
        return 0.0
    if k == 0 or k == n:
        return 1.0
    
    # Use logarithms to avoid overflow
    log_result = 0.0
    for i in range(k):
        log_result += math.log(n - i) - math.log(i + 1)
    
    return math.exp(log_result)


def main():
    global target_valid
    target_valid = 1000
    
    # Check if we should run 7x7 enumeration (default: skip if already running)
    run_7x7 = '--with-7x7' in sys.argv or '-w' in sys.argv
    
    print("=" * 80)
    print("ESTIMATING 10x10 PLACEMENTS USING RANDOM SQUARE SAMPLING")
    print("=" * 80)
    print(f"\n10x10 Configuration:")
    print(f"  Board: 10x10")
    print(f"  Ships: {{4,3,3,2,2,2,1,1,1,1}}")
    print(f"  Total ship cells: 20")
    print(f"  Target valid placements: {target_valid:,}")
    if run_7x7:
        print(f"\n7x7 Configuration:")
        print(f"  Board: 7x7")
        print(f"  Ships: {{3,2,2,1,1,1}}")
        print(f"  Running enumeration in parallel...")
    else:
        print(f"\n7x7 enumeration: Skipped (use --with-7x7 to enable)")
    print("=" * 80)
    print()
    
    # Create queues and shared state
    progress_queue = Queue()
    result_queue = Queue()
    stop_flag = Value('i', 0)
    
    # Create config for 10x10
    config_10x10 = GameConfig(
        grid_width=10,
        grid_height=10,
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    # Calculate total possible samples
    total_cells = 10 * 10
    cells_to_select = 20
    total_possible_samples = calculate_combinations(total_cells, cells_to_select)
    print(f"Total possible samples (C({total_cells}, {cells_to_select})): {total_possible_samples:.2e}")
    print()
    
    # Start 10x10 sampling process
    p1 = Process(target=sample_10x10_placements, 
                  args=(config_10x10, target_valid, progress_queue, result_queue, stop_flag))
    p1.start()
    
    # Optionally start 7x7 enumeration
    p2 = None
    if run_7x7:
        p2 = Process(target=enumerate_7x7_placements,
                     args=(progress_queue, result_queue, stop_flag))
        p2.start()
    
    # Monitor progress
    results_10x10 = None
    results_7x7 = None
    
    try:
        processes_alive = [p1.is_alive()]
        if p2:
            processes_alive.append(p2.is_alive())
        
        while any(processes_alive) or not progress_queue.empty() or not result_queue.empty():
            processes_alive = [p1.is_alive()]
            if p2:
                processes_alive.append(p2.is_alive())
            # Check for progress updates
            while not progress_queue.empty():
                try:
                    data = progress_queue.get_nowait()
                    print_progress_update(data, target_valid, total_possible_samples)
                except:
                    pass
            
            # Check for results
            while not result_queue.empty():
                try:
                    data = result_queue.get_nowait()
                    if 'type' in data and data['type'] == '7x7':
                        results_7x7 = data
                        print(f"\n[7x7] ✅ Complete: {data['count']:,} placements found in {data['elapsed']:.2f}s")
                    else:
                        results_10x10 = data
                except:
                    pass
            
            time.sleep(0.1)
    
    except KeyboardInterrupt:
        print("\n\nInterrupted! Stopping processes...")
        stop_flag.value = 1
        p1.join(timeout=2)
        if p1.is_alive():
            p1.terminate()
        if p2:
            p2.join(timeout=2)
            if p2.is_alive():
                p2.terminate()
        return
    
    # Wait for processes to finish
    p1.join()
    if p2:
        p2.join()
    
    # Get any remaining results
    while not result_queue.empty():
        try:
            data = result_queue.get_nowait()
            if 'type' in data and data['type'] == '7x7':
                results_7x7 = data
            else:
                results_10x10 = data
        except:
            pass
    
    # Print final results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    
    if results_10x10:
        print(f"\n[10x10] Sampling Results:")
        print(f"  Valid placements found: {results_10x10['valid_count']:,}")
        print(f"  Total attempts: {results_10x10['total_attempts']:,}")
        print(f"  Unique placements: {results_10x10['unique_placements']:,}")
        print(f"  Success rate: {results_10x10['success_rate']:.8f} ({results_10x10['success_rate']*100:.6f}%)")
        print(f"  Time elapsed: {results_10x10['elapsed']:.2f}s")
        
        if results_10x10['valid_count'] > 0:
            attempts_per_valid = results_10x10['total_attempts'] / results_10x10['valid_count']
            print(f"  Average attempts per valid: {attempts_per_valid:,.0f}")
            
            # Calculate total possible samples
            total_cells = 10 * 10
            cells_to_select = 20
            total_possible_samples = calculate_combinations(total_cells, cells_to_select)
            
            print(f"\n  Total possible samples (C({total_cells}, {cells_to_select})): {total_possible_samples:.2e}")
            
            # Estimate total placements
            if results_10x10['success_rate'] > 0:
                estimated_placements = total_possible_samples * results_10x10['success_rate']
                print(f"  Estimated total placements: {estimated_placements:.2e}")
                print(f"  Estimated total placements (scientific): {estimated_placements:.6e}")
                
                # Also show as integer if reasonable
                if estimated_placements < 1e15:
                    print(f"  Estimated total placements (approx): {int(estimated_placements):,}")
    
    if results_7x7:
        print(f"\n[7x7] Enumeration Results:")
        if results_7x7.get('interrupted'):
            print(f"  Enumeration was interrupted")
        else:
            print(f"  Total placements: {results_7x7['count']:,}")
            print(f"  Time elapsed: {results_7x7['elapsed']:.2f}s")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
