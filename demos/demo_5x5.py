"""Quick demo of the interactive solver on 5x5 board."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from battleship_bot import GameConfig
from interactive_solver import InteractiveSolver, ShotResult

def demo():
    """Run a quick demo."""
    config = GameConfig(grid_width=5, grid_height=5, ship_sizes=[2, 1, 1])
    solver = InteractiveSolver(config)
    
    print("=" * 70)
    print("DEMO: Interactive Solver on 5x5 Board")
    print("=" * 70)
    print()
    
    # Initialize
    solver.initialize()
    print(f"Found {len(solver.all_placements):,} valid placements\n")
    
    # Show initial state
    print("Initial state:")
    solver.display_board()
    
    # Make some shots
    print("\n" + "=" * 70)
    print("Making some shots...")
    print("=" * 70)
    
    print("\n1. Shooting (3, C) = MISS")
    solver.shoot(2, 2, ShotResult.MISS)  # Row 3, Col C
    solver.display_board()
    
    print("\n2. Shooting (1, A) = HIT")
    solver.shoot(0, 0, ShotResult.HIT)  # Row 1, Col A
    solver.display_board()
    
    print("\n3. Shooting (1, B) = HIT")
    solver.shoot(0, 1, ShotResult.HIT)  # Row 1, Col B
    solver.display_board()
    
    print("\n4. Shooting (1, B) = SINK (completing the size-2 ship)")
    # Actually need to undo first since we already shot it
    solver.undo()
    solver.shoot(0, 1, ShotResult.SINK)
    solver.display_board()
    
    print("\n5. Undoing last shot")
    solver.undo()
    solver.display_board()
    
    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)
    print("\nTo use interactively, run: python3 interactive_solver.py")

if __name__ == "__main__":
    demo()
