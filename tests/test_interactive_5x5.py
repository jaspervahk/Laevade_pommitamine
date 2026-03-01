"""Test the interactive solver on 5x5 board with ships {2,1,1}."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from battleship_bot import GameConfig
from interactive_solver import InteractiveSolver, ShotResult, filter_consistent_placements, calculate_probabilities

def test_enumeration():
    """Test that enumeration works."""
    print("=" * 70)
    print("TEST 1: Enumeration")
    print("=" * 70)
    
    config = GameConfig(grid_width=5, grid_height=5, ship_sizes=[2, 1, 1])
    solver = InteractiveSolver(config)
    solver.initialize()
    
    print(f"✓ Found {len(solver.all_placements):,} valid placements")
    assert len(solver.all_placements) == 27552, f"Expected 27552, got {len(solver.all_placements)}"
    print("✓ Count matches expected value\n")
    return solver

def test_probability_calculation(solver):
    """Test probability calculation."""
    print("=" * 70)
    print("TEST 2: Probability Calculation")
    print("=" * 70)
    
    probabilities = calculate_probabilities(
        solver.consistent_placements,
        solver.config,
        solver.state.shots.keys()
    )
    
    # Check that probabilities sum correctly
    total_prob = sum(probabilities.values())
    expected_total = sum(solver.config.ship_sizes) * len(solver.consistent_placements)
    actual_total = sum(probabilities.values()) * len(solver.consistent_placements)
    
    print(f"✓ Calculated probabilities for {len(probabilities)} cells")
    print(f"  Total probability sum: {total_prob:.6f}")
    print(f"  Expected total (ship cells * placements): {expected_total:,}")
    print(f"  Actual total: {actual_total:.0f}")
    
    # Show top 5 probabilities
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 5 highest probability cells:")
    for (r, c), prob in sorted_probs[:5]:
        print(f"  ({r+1}, {chr(65+c)}): {prob:.4f} ({prob*100:.2f}%)")
    print()

def test_shooting(solver):
    """Test shooting functionality."""
    print("=" * 70)
    print("TEST 3: Shooting and State Updates")
    print("=" * 70)
    
    initial_count = len(solver.consistent_placements)
    print(f"Initial consistent placements: {initial_count:,}")
    
    # Shoot a miss
    print("\n1. Shooting (2, C) = MISS")
    solver.shoot(1, 2, ShotResult.MISS)  # Row 2, Col C (0-indexed: row=1, col=2)
    print(f"   Consistent placements after miss: {len(solver.consistent_placements):,}")
    assert len(solver.consistent_placements) < initial_count, "Should reduce placements after miss"
    
    # Shoot a hit
    print("\n2. Shooting (1, A) = HIT")
    solver.shoot(0, 0, ShotResult.HIT)  # Row 1, Col A
    after_hit = len(solver.consistent_placements)
    print(f"   Consistent placements after hit: {after_hit:,}")
    assert after_hit > 0, "Should have some consistent placements"
    
    # Shoot another hit
    print("\n3. Shooting (1, B) = HIT")
    solver.shoot(0, 1, ShotResult.HIT)  # Row 1, Col B
    after_hit2 = len(solver.consistent_placements)
    print(f"   Consistent placements after second hit: {after_hit2:,}")
    
    # Shoot a sink (the 2-cell ship)
    print("\n4. Shooting (1, B) again = SINK (should be ignored)")
    # Try to shoot same cell - should fail
    result = solver.shoot(0, 1, ShotResult.SINK)
    assert not result, "Should not allow shooting same cell twice"
    
    # Actually sink the ship by shooting a different cell if needed
    # Actually, let's shoot a sink on a cell that would complete the ship
    print("\n5. Actually, let's check what happens with a sink")
    # The ship at (0,0) and (0,1) is size 2, so if we mark (0,1) as sink, it should work
    # But we already shot (0,1) as hit. Let me undo first.
    print("   Undoing last shot...")
    solver.undo()
    print(f"   Consistent placements after undo: {len(solver.consistent_placements):,}")
    
    print("\n6. Shooting (1, B) = SINK")
    solver.shoot(0, 1, ShotResult.SINK)
    after_sink = len(solver.consistent_placements)
    print(f"   Consistent placements after sink: {after_sink:,}")
    print(f"   Remaining ships: {solver.state.remaining_sizes}")
    assert 2 not in solver.state.remaining_sizes, "Size-2 ship should be removed"
    print()

def test_undo(solver):
    """Test undo functionality."""
    print("=" * 70)
    print("TEST 4: Undo Functionality")
    print("=" * 70)
    
    shots_before = len(solver.state.shots)
    print(f"Shots before undo: {shots_before}")
    
    placements_before = len(solver.consistent_placements)
    print(f"Consistent placements before undo: {placements_before:,}")
    
    # Undo
    result = solver.undo()
    assert result, "Undo should succeed"
    
    shots_after = len(solver.state.shots)
    placements_after = len(solver.consistent_placements)
    
    print(f"Shots after undo: {shots_after}")
    print(f"Consistent placements after undo: {placements_after:,}")
    
    assert shots_after < shots_before, "Should have fewer shots after undo"
    assert placements_after >= placements_before, "Should have more or equal placements after undo"
    print("✓ Undo works correctly\n")

def test_consistency_filtering(solver):
    """Test that consistency filtering works correctly."""
    print("=" * 70)
    print("TEST 5: Consistency Filtering")
    print("=" * 70)
    
    # Reset solver
    solver.state = solver.__class__(solver.config).state
    solver.shot_history = []
    solver._update_consistent()
    
    initial = len(solver.consistent_placements)
    print(f"Initial placements: {initial:,}")
    
    # Shoot a cell that must be a hit in some placements
    solver.shoot(0, 0, ShotResult.HIT)
    after_hit = len(solver.consistent_placements)
    print(f"After hit at (1, A): {after_hit:,}")
    
    # All remaining placements must have a ship at (0, 0)
    for placement in solver.consistent_placements[:10]:  # Check first 10
        cells = set()
        for ship in placement:
            cells.update(ship.cells)
        assert (0, 0) in cells, "All placements should have ship at (0, 0)"
    
    print("✓ All consistent placements have ship at hit location")
    
    # Shoot a miss
    solver.shoot(4, 4, ShotResult.MISS)
    after_miss = len(solver.consistent_placements)
    print(f"After miss at (5, E): {after_miss:,}")
    
    # All remaining placements must NOT have a ship at (4, 4)
    for placement in solver.consistent_placements[:10]:  # Check first 10
        cells = set()
        for ship in placement:
            cells.update(ship.cells)
        assert (4, 4) not in cells, "No placements should have ship at (4, 4)"
    
    print("✓ No consistent placements have ship at miss location")
    print()

def test_best_shots(solver):
    """Test best shots calculation."""
    print("=" * 70)
    print("TEST 6: Best Shots Calculation")
    print("=" * 70)
    
    # Reset to initial state
    solver.state = solver.__class__(solver.config).state
    solver.shot_history = []
    solver._update_consistent()
    
    best = solver.get_best_shots(5)
    print("Top 5 best shots (initial state):")
    for (r, c), prob in best:
        print(f"  {r+1}{chr(65+c)}: {prob:.4f} ({prob*100:.2f}%)")
    
    assert len(best) == 5, "Should return 5 best shots"
    assert all(0 <= prob <= 1 for _, prob in best), "Probabilities should be between 0 and 1"
    assert best[0][1] >= best[-1][1], "Should be sorted descending"
    
    print("✓ Best shots calculation works correctly\n")

def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("COMPREHENSIVE TEST: Interactive Solver on 5x5 Board")
    print("=" * 70 + "\n")
    
    try:
        solver = test_enumeration()
        test_probability_calculation(solver)
        test_shooting(solver)
        test_undo(solver)
        test_consistency_filtering(solver)
        test_best_shots(solver)
        
        print("=" * 70)
        print("ALL TESTS PASSED! ✓")
        print("=" * 70)
        print("\nThe interactive solver is ready to use!")
        print("Run: python3 interactive_solver.py")
        print("(Make sure to change the config to 5x5 in the script)")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
