"""
Create and visualize 3 custom placements for analysis.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from typing import Set, Tuple, List

# Fleet: [4, 3, 3, 2, 2, 2, 1, 1, 1, 1] = 20 cells total


def is_valid_placement(occupied: Set[Tuple[int, int]], width: int = 10, height: int = 10) -> bool:
    """Check if placement is valid (no touching, including diagonals)."""
    for r, c in occupied:
        # Check all 8 neighbors
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    if (nr, nc) in occupied:
                        # Check if they're part of the same ship (orthogonal neighbors)
                        if abs(dr) + abs(dc) == 1:
                            continue  # Orthogonal is allowed (same ship)
                        else:
                            return False  # Diagonal neighbor = invalid
    return True


def get_blocked(occupied: Set[Tuple[int, int]], width: int = 10, height: int = 10) -> Set[Tuple[int, int]]:
    """Get all blocked cells (occupied + all 8 neighbors)."""
    blocked = set()
    for r, c in occupied:
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    blocked.add((nr, nc))
    return blocked


def place_ship(occupied: Set[Tuple[int, int]], length: int, anchor: Tuple[int, int], 
               horizontal: bool, width: int = 10, height: int = 10) -> Set[Tuple[int, int]]:
    """Place a ship and return new occupied set, or None if invalid."""
    r, c = anchor
    cells = set()
    
    for i in range(length):
        if horizontal:
            nr, nc = r, c + i
        else:
            nr, nc = r + i, c
        
        if not (0 <= nr < height and 0 <= nc < width):
            return None
        cells.add((nr, nc))
    
    # Check if any cell is blocked
    blocked = get_blocked(occupied, width, height)
    if cells & blocked:
        return None
    
    return occupied | cells


def visualize_placement(occupied: Set[Tuple[int, int]], title: str, 
                        output_path: str, width: int = 10, height: int = 10):
    """Visualize a placement as a PNG."""
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(-0.5, height - 0.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # Draw grid
    for r in range(height + 1):
        ax.axhline(r - 0.5, color='gray', linewidth=0.5)
    for c in range(width + 1):
        ax.axvline(c - 0.5, color='gray', linewidth=0.5)
    
    # Highlight edges
    for r in range(height):
        for c in range(width):
            if r == 0 or r == height - 1 or c == 0 or c == width - 1:
                rect = patches.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    linewidth=0, facecolor='lightyellow', alpha=0.3
                )
                ax.add_patch(rect)
    
    # Draw ships
    for r, c in occupied:
        rect = patches.Rectangle(
            (c - 0.5, r - 0.5), 1, 1,
            linewidth=1, edgecolor='black', facecolor='steelblue', alpha=0.8
        )
        ax.add_patch(rect)
    
    # Add column labels (A-J)
    for c in range(width):
        ax.text(c, -0.8, chr(65 + c), ha='center', va='center', 
                fontsize=12, fontweight='bold')
    
    # Add row labels (1-10)
    for r in range(height):
        ax.text(-0.8, r, str(r + 1), ha='center', va='center', 
                fontsize=12, fontweight='bold')
    
    # Find ship components for labeling
    visited = set()
    for cell in occupied:
        if cell in visited:
            continue
        component = set()
        stack = [cell]
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in occupied:
                continue
            visited.add(cur)
            component.add(cur)
            r, c = cur
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = (r + dr, c + dc)
                if neighbor in occupied and neighbor not in visited:
                    stack.append(neighbor)
        
        # Label ship with size
        min_r = min(r for r, c in component)
        min_c = min(c for r, c in component)
        ax.text(min_c, min_r, str(len(component)), ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')
    
    ax.set_title(f'{title}\n({len(occupied)} cells)', fontsize=14, fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ============================================================
# PLACEMENT 1: All ships packed in the middle (no edges)
# ============================================================
def create_placement_1() -> Set[Tuple[int, int]]:
    """Ships packed in middle, no edges (rows 1-8, cols 1-8 = B-I, 2-9)."""
    # Manually specify all ship cells (row, col) - avoiding edges (row 0, row 9, col 0, col 9)
    # Fleet: [4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    # Ships cannot touch diagonally!
    
    occupied = set()
    
    # Ship of 4: row 2 (index 1), cols B-E (cols 1-4)
    occupied.update([(1, 1), (1, 2), (1, 3), (1, 4)])
    
    # Ship of 3: row 4 (index 3), cols B-D (cols 1-3)
    occupied.update([(3, 1), (3, 2), (3, 3)])
    
    # Ship of 3: row 4 (index 3), cols F-H (cols 5-7)
    occupied.update([(3, 5), (3, 6), (3, 7)])
    
    # Ship of 2: row 6 (index 5), cols B-C (cols 1-2)
    occupied.update([(5, 1), (5, 2)])
    
    # Ship of 2: row 6 (index 5), cols E-F (cols 4-5)
    occupied.update([(5, 4), (5, 5)])
    
    # Ship of 2: row 6 (index 5), cols H-I (cols 7-8)
    occupied.update([(5, 7), (5, 8)])
    
    # Ship of 1: row 2 (index 1), col G (col 6)
    occupied.add((1, 6))
    
    # Ship of 1: row 2 (index 1), col I (col 8)
    occupied.add((1, 8))
    
    # Ship of 1: row 8 (index 7), col C (col 2)
    occupied.add((7, 2))
    
    # Ship of 1: row 8 (index 7), col G (col 6)
    occupied.add((7, 6))
    
    return occupied


# ============================================================
# PLACEMENT 2: 1-ships at B1, J2, I10, A9 + rest in middle
# ============================================================
def create_placement_2() -> Set[Tuple[int, int]]:
    """1-ships at corners: B1=(0,1), J2=(1,9), I10=(9,8), A9=(8,0). Rest in middle."""
    # Fleet: [4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    # Four 1-ships are specified, rest [4, 3, 3, 2, 2, 2] go in middle
    # Ships cannot touch diagonally!
    
    occupied = set()
    
    # Four 1-ships at specified positions
    # B1 = row 1 (index 0), col B (col 1)
    occupied.add((0, 1))
    # J2 = row 2 (index 1), col J (col 9)
    occupied.add((1, 9))
    # I10 = row 10 (index 9), col I (col 8)
    occupied.add((9, 8))
    # A9 = row 9 (index 8), col A (col 0)
    occupied.add((8, 0))
    
    # Ship of 4: row 3 (index 2), cols C-F (cols 2-5)
    occupied.update([(2, 2), (2, 3), (2, 4), (2, 5)])
    
    # Ship of 3: row 5 (index 4), cols B-D (cols 1-3)
    occupied.update([(4, 1), (4, 2), (4, 3)])
    
    # Ship of 3: row 5 (index 4), cols F-H (cols 5-7)
    occupied.update([(4, 5), (4, 6), (4, 7)])
    
    # Ship of 2: row 7 (index 6), cols B-C (cols 1-2)
    occupied.update([(6, 1), (6, 2)])
    
    # Ship of 2: row 7 (index 6), cols E-F (cols 4-5)
    occupied.update([(6, 4), (6, 5)])
    
    # Ship of 2: row 7 (index 6), cols H-I (cols 7-8) - but col 8 is I
    occupied.update([(6, 7), (6, 8)])
    
    return occupied


# ============================================================
# PLACEMENT 3: Ships on edges as much as possible
# ============================================================
def create_placement_3() -> Set[Tuple[int, int]]:
    """Ships on edges as much as possible."""
    occupied = set()
    
    # Ship of 4: horizontal at top edge (0, 0) = row 1, cols A-D
    result = place_ship(occupied, 4, (0, 0), horizontal=True)
    if result: occupied = result
    
    # Ship of 3: vertical at right edge (2, 9) = rows 3-5, col J
    result = place_ship(occupied, 3, (2, 9), horizontal=False)
    if result: occupied = result
    
    # Ship of 3: horizontal at bottom edge (9, 5) = row 10, cols F-H
    result = place_ship(occupied, 3, (9, 5), horizontal=True)
    if result: occupied = result
    
    # Ship of 2: vertical at left edge (2, 0) = rows 3-4, col A
    result = place_ship(occupied, 2, (2, 0), horizontal=False)
    if result: occupied = result
    
    # Ship of 2: horizontal at top edge (0, 6) = row 1, cols G-H
    result = place_ship(occupied, 2, (0, 6), horizontal=True)
    if result: occupied = result
    
    # Ship of 2: vertical at right edge (7, 9) = rows 8-9, col J
    result = place_ship(occupied, 2, (7, 9), horizontal=False)
    if result: occupied = result
    
    # Ship of 1: at bottom left (9, 0) = row 10, col A
    result = place_ship(occupied, 1, (9, 0), horizontal=True)
    if result: occupied = result
    
    # Ship of 1: at left edge (6, 0) = row 7, col A
    result = place_ship(occupied, 1, (6, 0), horizontal=True)
    if result: occupied = result
    
    # Ship of 1: at bottom edge (9, 2) = row 10, col C
    result = place_ship(occupied, 1, (9, 2), horizontal=True)
    if result: occupied = result
    
    # Ship of 1: near edge (0, 9) = row 1, col J - check if available
    result = place_ship(occupied, 1, (0, 9), horizontal=True)
    if result: 
        occupied = result
    else:
        # Try another edge position
        result = place_ship(occupied, 1, (6, 9), horizontal=True)
        if result: occupied = result
    
    return occupied


# ============================================================
# PLACEMENT 4: Maximum spacing with full coverage
# ============================================================
def create_placement_4() -> Set[Tuple[int, int]]:
    """Place ships to ensure every cell is either a ship or adjacent to a ship.
    
    Strategy: Distribute ships evenly across rows 1, 4, 7/8 with overlapping 
    column coverage to guarantee all 100 cells are within 1 step of a ship.
    """
    occupied = set()
    
    # Row 1: 4-ship at cols 0-3 (covers rows 0-2, cols 0-4)
    result = place_ship(occupied, 4, (1, 0), horizontal=True)
    if result: occupied = result
    
    # Row 2: 3-ship at cols 6-8 (moved one to the right from cols 5-7)
    result = place_ship(occupied, 3, (1, 6), horizontal=True)
    if result: occupied = result
    
    # Row 5: 1-ship at B5 (row 4, col 1) - moved from row 2, col 9, place early to avoid conflicts
    result = place_ship(occupied, 1, (4, 1), horizontal=True)
    if result: occupied = result
    
    # Row 5: 3-ship vertical at col 3 (D5-6-7) - rows 4-6, col 3, moved from horizontal cols 0-2
    result = place_ship(occupied, 3, (4, 3), horizontal=False)
    if result: occupied = result
    
    # Row 4: 1-ship at col 6 (G5)
    result = place_ship(occupied, 1, (4, 6), horizontal=True)
    if result: occupied = result
    
    # Row 4: 1-ship at col 9 (moved from col 8 to avoid conflict with 1-ship at col 7 and 2-ship at col 8)
    result = place_ship(occupied, 1, (4, 9), horizontal=True)
    if result: occupied = result
    
    # Row 7/8: 2-ship vertical at col 0 (A) - moved one to the left from col 1 (B)
    result = place_ship(occupied, 2, (7, 0), horizontal=False)
    if result: occupied = result
    
    # Row 7/8: 2-ship vertical at col 5 (covers rows 6-9, cols 4-6)
    result = place_ship(occupied, 2, (7, 5), horizontal=False)
    if result: occupied = result
    
    # Row 7/8: 2-ship vertical at col 8 (covers rows 6-9, cols 7-9)
    result = place_ship(occupied, 2, (7, 8), horizontal=False)
    if result: occupied = result
    
    # Row 9: 1-ship at D9 (row 8, col 3) - moved from D8 (row 7, col 3)
    result = place_ship(occupied, 1, (8, 3), horizontal=True)
    if result: occupied = result
    
    return occupied


def main():
    print("Creating 4 custom placements...")
    print()
    
    # Create placements
    p1 = create_placement_1()
    p2 = create_placement_2()
    p3 = create_placement_3()
    p4 = create_placement_4()
    
    print(f"Placement 1 (Middle): {len(p1)} cells")
    print(f"Placement 2 (Corners): {len(p2)} cells")
    print(f"Placement 3 (Edges): {len(p3)} cells")
    print(f"Placement 4 (Max Spacing): {len(p4)} cells")
    print()
    
    # Validate
    for i, p in enumerate([p1, p2, p3, p4], 1):
        if p is None:
            print(f"ERROR: Placement {i} failed to create!")
            continue
        
        # Check ship sizes
        visited = set()
        sizes = []
        for cell in p:
            if cell in visited:
                continue
            component = set()
            stack = [cell]
            while stack:
                cur = stack.pop()
                if cur in visited or cur not in p:
                    continue
                visited.add(cur)
                component.add(cur)
                r, c = cur
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    neighbor = (r + dr, c + dc)
                    if neighbor in p and neighbor not in visited:
                        stack.append(neighbor)
            sizes.append(len(component))
        
        expected = [4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
        if sorted(sizes) == sorted(expected):
            print(f"Placement {i}: VALID - ships {sorted(sizes, reverse=True)}")
            
            # Check coverage for placement 4
            if i == 4:
                all_cells = {(r, c) for r in range(10) for c in range(10)}
                covered = get_blocked(p, 10, 10)
                uncovered = all_cells - covered
                if uncovered:
                    print(f"  WARNING: {len(uncovered)} cells not covered: {sorted(uncovered)[:10]}...")
                else:
                    print(f"  Coverage: All cells are either ships or adjacent to ships ✓")
        else:
            print(f"Placement {i}: INVALID - ships {sorted(sizes, reverse=True)} (expected {sorted(expected, reverse=True)})")
    
    print()
    
    # Visualize
    visualize_placement(p1, "Placement 1: Ships in Middle (No Edges)", "placement_1_middle.png")
    visualize_placement(p2, "Placement 2: 1-Ships at B1, J2, I10, A9 + Rest in Middle", "placement_2_corners.png")
    visualize_placement(p3, "Placement 3: Ships on Edges", "placement_3_edges.png")
    visualize_placement(p4, "Placement 4: Maximum Spacing with Full Coverage", "placement_4_max_spacing.png")
    
    print()
    print("Done! Check the PNG files to confirm placements.")
    print()
    
    # Print cell coordinates for each placement
    print("="*60)
    print("PLACEMENT DETAILS (for run_custom_placements.py)")
    print("="*60)
    print()
    print("placement_1 = " + repr(p1))
    print()
    print("placement_2 = " + repr(p2))
    print()
    print("placement_3 = " + repr(p3))
    print()
    print("placement_4 = " + repr(p4))


if __name__ == "__main__":
    main()
