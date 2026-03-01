"""Quick test to benchmark enumeration performance."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
from battleship_bot import GameConfig
from interactive_solver import enumerate_all_placements

def test_enumeration():
    # Test on smaller board first
    config = GameConfig(
        grid_width=5,
        grid_height=5,
        ship_sizes=[2, 1, 1]
    )
    
    print("=" * 70)
    print("ENUMERATION TEST - 5x5 Board")
    print("=" * 70)
    print(f"Board: {config.grid_width}x{config.grid_height}")
    print(f"Ships: {config.ship_sizes}")
    print(f"Total ship cells: {sum(config.ship_sizes)}")
    print()
    
    start_time = time.time()
    placements = enumerate_all_placements(config)
    elapsed = time.time() - start_time
    
    print(f"Found {len(placements):,} valid placements")
    print(f"Time: {elapsed:.3f} seconds")
    if elapsed > 0:
        print(f"Rate: {len(placements)/elapsed:,.0f} placements/second")
    print()
    
    # Verify: Compare with known result from exact_expected_value.py
    print("Verification:")
    from exact_expected_value import enumerate_all_placements as enumerate_original
    original_placements = enumerate_original(config)
    print(f"  Count matches original implementation: {len(placements) == len(original_placements)}")
    
    # Check placements are valid
    from battleship_bot.board import Board
    valid_count = 0
    for placement in placements[:100]:  # Check first 100
        board = Board(config)
        all_valid = True
        for ship in placement:
            if not board.can_place_ship(ship):
                all_valid = False
                break
            board.place_ship(ship)
        if all_valid and len(board.ships) == len(config.ship_sizes):
            valid_count += 1
    print(f"  First 100 placements are valid: {valid_count}/100")
    
    # Check that all ships are placed
    complete_count = sum(1 for p in placements if len(p) == len(config.ship_sizes))
    print(f"  All placements have all ships: {complete_count == len(placements)}")
    
    # Show a few example placements
    print("\nSample placements (first 5):")
    for i, placement in enumerate(placements[:5]):
        print(f"\nPlacement {i+1}:")
        for ship in sorted(placement, key=lambda s: s.size, reverse=True):
            cells_list = sorted(ship.cells)
            print(f"  Ship size {ship.size}: {cells_list}")

if __name__ == "__main__":
    test_enumeration()
