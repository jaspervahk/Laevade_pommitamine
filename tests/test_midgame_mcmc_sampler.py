"""Validation tests for mid-game MCMC sampler."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from collections import defaultdict, Counter
from typing import List, Set, Tuple

from midgame_mcmc_sampler import MCMCConstraints, MidgameMCMCSampler


Coord = Tuple[int, int]


def ship_cells(length: int, horizontal: bool, anchor: Coord) -> Set[Coord]:
    r0, c0 = anchor
    if horizontal:
        return {(r0, c0 + i) for i in range(length)}
    return {(r0 + i, c0) for i in range(length)}


def adjacent_cells(cells: Set[Coord], width: int, height: int) -> Set[Coord]:
    adj = set()
    for r, c in cells:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    adj.add((nr, nc))
    return adj


def enumerate_all_consistent(
    width: int,
    height: int,
    fleet: List[int],
    hits: Set[Coord],
    misses: Set[Coord],
    sunk_sizes: List[int],
) -> List[frozenset]:
    sizes = sorted(fleet, reverse=True)
    results = []
    sunk_counts = Counter(sunk_sizes)

    def is_valid_final(ships: List[Tuple[int, Set[Coord]]], occupied: Set[Coord]) -> bool:
        if not hits.issubset(occupied):
            return False
        if occupied & misses:
            return False

        full_hit_counts = Counter()
        for size, cells in ships:
            if cells.issubset(hits):
                full_hit_counts[size] += 1
                if size not in sunk_counts:
                    return False
        return full_hit_counts == sunk_counts

    def backtrack(
        idx: int,
        occupied: Set[Coord],
        blocked: Set[Coord],
        ships: List[Tuple[int, Set[Coord]]],
        last_anchor_by_size: dict,
    ):
        if idx == len(sizes):
            if is_valid_final(ships, occupied):
                results.append(frozenset(occupied))
            return

        size = sizes[idx]
        last_key = last_anchor_by_size.get(size, None)

        for r in range(height):
            for c in range(width):
                for horizontal in (True, False):
                    cells = ship_cells(size, horizontal, (r, c))
                    if any(cr < 0 or cr >= height or cc < 0 or cc >= width for cr, cc in cells):
                        continue
                    if cells & occupied:
                        continue
                    if cells & blocked:
                        continue
                    if cells & misses:
                        continue

                    key = (r, c, horizontal)
                    if last_key is not None and key < last_key:
                        continue

                    new_occupied = occupied | cells
                    new_blocked = blocked | (adjacent_cells(cells, width, height) - cells)

                    new_last = dict(last_anchor_by_size)
                    new_last[size] = key
                    ships.append((size, cells))
                    backtrack(idx + 1, new_occupied, new_blocked, ships, new_last)
                    ships.pop()

    backtrack(0, set(), set(), [], {})
    return list(set(results))


def test_uniformity_midgame():
    width, height = 4, 2
    fleet = [2, 1]
    hits = {(0, 0)}
    misses = {(1, 1)}
    sunk_sizes = []
    remaining_sizes = fleet.copy()

    all_boards = enumerate_all_consistent(width, height, fleet, hits, misses, sunk_sizes)
    total = len(all_boards)
    assert total > 0, "No valid boards for test constraints"

    constraints = MCMCConstraints(hits=hits, misses=misses, sunk_sizes=sunk_sizes, remaining_sizes=remaining_sizes)
    sampler = MidgameMCMCSampler(width, height, constraints, seed=42)
    sampler.initialize_with_sis()
    sampler.burn_in(2000)
    samples = sampler.sample(5000, spacing=10)

    counts = defaultdict(int)
    for state in samples:
        counts[frozenset(state.occupied)] += 1

    expected = 1 / total
    max_rel_dev = 0.0
    for board in all_boards:
        obs = counts.get(board, 0) / len(samples)
        rel_dev = abs(obs - expected) / expected
        max_rel_dev = max(max_rel_dev, rel_dev)

    assert max_rel_dev <= 0.05, f"Max relative deviation {max_rel_dev:.2%} exceeds 5%"


if __name__ == "__main__":
    test_uniformity_midgame()
    print("Mid-game MCMC uniformity test passed.")
