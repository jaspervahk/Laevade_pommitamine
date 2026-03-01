"""Mid-game uniform board generation using MCMC for Battleship."""

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple, Optional
from collections import Counter

from uniform_sampler import ImportanceSampler
import random


Coord = Tuple[int, int]


@dataclass(frozen=True)
class ShipPlacement:
    """Represents a ship placement by length, orientation, and anchor."""
    ship_id: int
    length: int
    horizontal: bool
    anchor: Coord  # (row, col) start

    def cells(self) -> Set[Coord]:
        r0, c0 = self.anchor
        if self.horizontal:
            return {(r0, c0 + i) for i in range(self.length)}
        return {(r0 + i, c0) for i in range(self.length)}

    @staticmethod
    def from_cells(ship_id: int, cells: Set[Coord]) -> Optional["ShipPlacement"]:
        """Create a ShipPlacement from a set of cells if they are contiguous."""
        if not cells:
            return None
        if len(cells) == 1:
            cell = next(iter(cells))
            return ShipPlacement(ship_id=ship_id, length=1, horizontal=True, anchor=cell)

        rows = sorted({r for r, _ in cells})
        cols = sorted({c for _, c in cells})

        if len(rows) == 1:
            row = rows[0]
            cols_sorted = sorted(c for _, c in cells)
            if all(cols_sorted[i + 1] - cols_sorted[i] == 1 for i in range(len(cols_sorted) - 1)):
                anchor = (row, cols_sorted[0])
                return ShipPlacement(ship_id=ship_id, length=len(cells), horizontal=True, anchor=anchor)
        if len(cols) == 1:
            col = cols[0]
            rows_sorted = sorted(r for r, _ in cells)
            if all(rows_sorted[i + 1] - rows_sorted[i] == 1 for i in range(len(rows_sorted) - 1)):
                anchor = (rows_sorted[0], col)
                return ShipPlacement(ship_id=ship_id, length=len(cells), horizontal=False, anchor=anchor)
        return None


class BoardState:
    """Board state with ship placements and fast occupancy maps."""

    def __init__(self, width: int, height: int, ships: Dict[int, ShipPlacement]):
        self.width = width
        self.height = height
        self.ships = dict(ships)
        self.occupied: Set[Coord] = set()
        self.blocked: Set[Coord] = set()
        self.cell_to_ship: Dict[Coord, int] = {}
        self.recompute_maps()

    def copy(self) -> "BoardState":
        return BoardState(self.width, self.height, self.ships)

    def recompute_maps(self) -> None:
        self.occupied.clear()
        self.blocked.clear()
        self.cell_to_ship.clear()

        for ship in self.ships.values():
            for cell in ship.cells():
                self.occupied.add(cell)
                self.cell_to_ship[cell] = ship.ship_id

        for r, c in self.occupied:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.height and 0 <= nc < self.width:
                        if (nr, nc) not in self.occupied:
                            self.blocked.add((nr, nc))

    def is_legal_cells(self, cells: Set[Coord], misses: Set[Coord]) -> bool:
        for r, c in cells:
            if not (0 <= r < self.height and 0 <= c < self.width):
                return False
            if (r, c) in self.occupied or (r, c) in self.blocked:
                return False
            if (r, c) in misses:
                return False
        return True

    def remove_ship(self, ship_id: int) -> ShipPlacement:
        ship = self.ships.pop(ship_id)
        self.recompute_maps()
        return ship

    def place_ship(self, ship: ShipPlacement) -> None:
        self.ships[ship.ship_id] = ship
        self.recompute_maps()


class MCMCConstraints:
    """Mid-game constraints derived from hits/misses/sunk sizes."""

    def __init__(
        self,
        hits: Set[Coord],
        misses: Set[Coord],
        sunk_sizes: List[int],
        remaining_sizes: List[int],
        sunk_cells: Optional[Set[Coord]] = None,  # Cells that are definitely SUNK (not just HIT)
    ):
        self.hits = set(hits)  # All ship cells we know about (HIT + SUNK)
        self.misses = set(misses)
        self.sunk_sizes = list(sunk_sizes)
        self.remaining_sizes = list(remaining_sizes)
        # sunk_cells: cells that are definitely part of sunk ships
        # If not provided, assume all hits are potentially sunk (for backward compatibility)
        self.sunk_cells = set(sunk_cells) if sunk_cells is not None else set()
        # unsunk_hits: cells that are HIT but not part of a sunk ship
        self.unsunk_hits = self.hits - self.sunk_cells

    @property
    def full_fleet(self) -> List[int]:
        return self.remaining_sizes + self.sunk_sizes

    @property
    def sunk_counts(self) -> Counter:
        return Counter(self.sunk_sizes)


class MidgameMCMCSampler:
    """MCMC sampler for uniform mid-game board generation."""

    def __init__(
        self,
        width: int,
        height: int,
        constraints: MCMCConstraints,
        seed: Optional[int] = None,
        move_probs: Optional[Dict[str, float]] = None,
        verbose: bool = True,
    ):
        self.width = width
        self.height = height
        self.constraints = constraints
        self.rng = random.Random(seed)
        self.verbose = verbose

        self.move_probs = move_probs or {
            "remove_reinsert": 0.3,
            "slide": 0.2,
            "rotate": 0.1,
            "reshape_hits": 0.2,
            "swap_hit_ships": 0.2,  # Swap which ship covers a hit cell
        }
        self._move_keys = list(self.move_probs.keys())
        self._move_weights = [self.move_probs[k] for k in self._move_keys]

        self.state: Optional[BoardState] = None

    def initialize(self, initial_state: BoardState) -> None:
        if not self.is_state_valid(initial_state):
            raise ValueError("Initial state is not valid for current constraints")
        self.state = initial_state

    def initialize_with_sis(self, max_attempts: int = 10000) -> None:
        """Initialize the chain using SIS sampler and rejection on constraints.
        
        First tries to place sunk ships at their required locations, then uses SIS for remaining ships.
        """
        # Try to place sunk ships first at their required locations
        # Also use this path when we have hits to cover (more efficient than random SIS)
        has_sunk_ships = self.constraints.sunk_sizes and len(self.constraints.hits) >= sum(self.constraints.sunk_sizes)
        has_hits_to_cover = bool(self.constraints.hits)
        
        if has_sunk_ships or has_hits_to_cover:
            try:
                state = self._try_place_sunk_ships_first()
                if state and self.is_state_valid(state):
                    self.state = state
                    return
            except Exception as e:
                print(f"_try_place_sunk_ships_first failed: {e}")
                pass  # Fall through to full SIS initialization
        
        # Fall back to full SIS initialization
        sampler = ImportanceSampler(self.width, self.height, self.constraints.full_fleet, seed=None)
        attempts = 0
        valid_attempts = 0
        
        while attempts < max_attempts:
            attempts += 1
            board, _ = sampler.sample()
            if board is None:
                continue
            
            valid_attempts += 1
            occupied = board.get_occupied_cells()
            state = self._board_from_occupied(occupied)
            if state and self.is_state_valid(state):
                self.state = state
                return
            
            # Print progress every 1000 attempts
            if self.verbose and valid_attempts % 1000 == 0:
                print(f"MCMC initialization: {valid_attempts} valid samples tried, {attempts} total attempts")
        
        # If we have a lot of sunk ships with specific locations, generation might be very difficult
        if len(self.constraints.sunk_sizes) > 0 and len(self.constraints.hits) > sum(self.constraints.sunk_sizes):
            raise RuntimeError(
                f"Failed to initialize MCMC after {attempts} attempts ({valid_attempts} valid samples). "
                f"Constraints may be too restrictive. Hits: {len(self.constraints.hits)}, "
                f"Sunk sizes: {self.constraints.sunk_sizes}, Misses: {len(self.constraints.misses)}"
            )
        raise RuntimeError(f"Failed to initialize MCMC with a consistent board after {attempts} attempts ({valid_attempts} valid samples)")
    
    def _try_place_sunk_ships_first(self) -> Optional[BoardState]:
        """Try to initialize by placing sunk ships first at their required locations.
        
        Key insight: Use sunk_cells (not all hits) to find sunk ship components.
        This avoids the bug where adjacent unsunk HIT cells merge with SUNK cells
        into a larger component that doesn't match any sunk size.
        """
        from collections import Counter
        
        # Use ONLY sunk_cells to find sunk ship components
        # This is critical: if we use all hits, adjacent unsunk HITs will merge with SUNK cells
        sunk_cells_to_use = self.constraints.sunk_cells if self.constraints.sunk_cells else self.constraints.hits
        sunk_components = self._get_ship_components(sunk_cells_to_use)
        
        # Match components to sunk sizes
        sunk_size_counts = Counter(self.constraints.sunk_sizes)
        matched_components = []
        
        # Try to match each sunk size to a component
        for size in sorted(sunk_size_counts.keys(), reverse=True):
            count_needed = sunk_size_counts[size]
            for _ in range(count_needed):
                found_match = False
                for comp in list(sunk_components):  # Use list() to allow removal during iteration
                    if len(comp) == size and self._is_valid_ship_line(comp):
                        matched_components.append((size, comp))
                        sunk_components.remove(comp)
                        found_match = True
                        break
                if not found_match:
                    # Can't find a matching component - try to continue anyway
                    # This handles cases where sunk_cells might not be set properly
                    pass
        
        # If we couldn't match all sunk ships, fall back to None
        if len(matched_components) != len(self.constraints.sunk_sizes):
            return None
        
        # Place matched sunk ships
        placed_ships: Dict[int, ShipPlacement] = {}
        ship_id = 0
        
        for size, comp in matched_components:
            placement = ShipPlacement.from_cells(ship_id, comp)
            if placement is None:
                return None
            placed_ships[ship_id] = placement
            ship_id += 1
        
        # Compute blocked cells from sunk ships
        occupied_by_sunk = set()
        blocked_by_sunk = set()
        for ship in placed_ships.values():
            occupied_by_sunk.update(ship.cells())
            for r, c in ship.cells():
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.height and 0 <= nc < self.width:
                            if (nr, nc) not in occupied_by_sunk:
                                blocked_by_sunk.add((nr, nc))
        
        # Unsunk hits = hits that are not part of sunk ships
        unsunk_hits = self.constraints.unsunk_hits
        
        # If no remaining ships needed, we're done
        if not self.constraints.remaining_sizes:
            if not unsunk_hits:  # No unsunk hits to cover
                state = self._board_from_occupied(occupied_by_sunk)
                if state and self.is_state_valid(state):
                    return state
            return None
        
        # Pre-check: if there are unsunk hits, we need ships long enough to cover them
        unsunk_components = []
        if unsunk_hits:
            unsunk_components = self._get_ship_components(unsunk_hits)
            max_component_size = max(len(comp) for comp in unsunk_components)
            # We need at least one remaining ship with length > max_component_size
            if not any(size > max_component_size for size in self.constraints.remaining_sizes):
                return None  # Impossible - no ship long enough
        
        # Strategy: First place ships covering unsunk hits, then place remaining free ships
        forbidden = occupied_by_sunk | blocked_by_sunk | self.constraints.misses
        
        # For each unsunk hit component, we need to place a ship covering it
        # Try multiple random assignments of ships to hit components
        num_sunk_ships = len(placed_ships)
        
        for attempt in range(10000):
            placed_hit_ships: Dict[int, ShipPlacement] = {}
            remaining_for_free = list(self.constraints.remaining_sizes)
            occupied_by_hit_ships = set()
            blocked_by_hit_ships = set()
            success = True
            hit_ship_id = num_sunk_ships  # Start IDs after sunk ships
            
            # Shuffle components and ship sizes for randomness
            shuffled_components = list(unsunk_components)
            self.rng.shuffle(shuffled_components)
            
            for comp in shuffled_components:
                comp_size = len(comp)
                # Find ships that can cover this component (length > comp_size)
                candidates = [s for s in remaining_for_free if s > comp_size]
                if not candidates:
                    success = False
                    break
                
                # Try each candidate ship size
                self.rng.shuffle(candidates)
                placed = False
                for ship_size in candidates:
                    # Enumerate placements for this ship that cover all cells in comp
                    placements = self._enumerate_placements(
                        ship_size,
                        occupied_by_sunk | occupied_by_hit_ships,
                        blocked_by_sunk | blocked_by_hit_ships,
                        fixed_hits=comp,
                        forbidden_hits=unsunk_hits - comp,  # Don't cover other hit components
                    )
                    # Also filter by misses
                    placements = [p for p in placements if not (p.cells() & self.constraints.misses)]
                    
                    if placements:
                        placement = self.rng.choice(placements)
                        placement = ShipPlacement(ship_id=hit_ship_id, length=ship_size, 
                                                  horizontal=placement.horizontal, anchor=placement.anchor)
                        placed_hit_ships[hit_ship_id] = placement
                        hit_ship_id += 1
                        remaining_for_free.remove(ship_size)
                        
                        # Update occupied and blocked
                        cells = placement.cells()
                        occupied_by_hit_ships.update(cells)
                        for r, c in cells:
                            for dr in (-1, 0, 1):
                                for dc in (-1, 0, 1):
                                    if dr == 0 and dc == 0:
                                        continue
                                    nr, nc = r + dr, c + dc
                                    if 0 <= nr < self.height and 0 <= nc < self.width:
                                        if (nr, nc) not in occupied_by_hit_ships:
                                            blocked_by_hit_ships.add((nr, nc))
                        placed = True
                        break
                
                if not placed:
                    success = False
                    break
            
            if not success:
                continue
            
            # Now place remaining free ships using SIS
            if remaining_for_free:
                all_forbidden = forbidden | occupied_by_hit_ships | blocked_by_hit_ships
                
                sampler = ImportanceSampler(self.width, self.height, remaining_for_free, seed=None)
                for sis_attempt in range(100):  # Inner loop for SIS
                    board, _ = sampler.sample()
                    if board is None:
                        continue
                    occupied_free = board.get_occupied_cells()
                    
                    if occupied_free & all_forbidden:
                        continue
                    
                    # Build final state
                    occupied_all = occupied_by_sunk | occupied_by_hit_ships | occupied_free
                    state = self._board_from_occupied(occupied_all)
                    if state and self.is_state_valid(state):
                        return state
            else:
                # No free ships needed
                occupied_all = occupied_by_sunk | occupied_by_hit_ships
                state = self._board_from_occupied(occupied_all)
                if state and self.is_state_valid(state):
                    return state
        
        return None
    
    def _is_valid_ship_line(self, cells: Set[Coord]) -> bool:
        """Check if cells form a valid contiguous straight line ship."""
        if not cells or len(cells) == 0:
            return False
        if len(cells) == 1:
            return True
        
        rows = sorted({r for r, _ in cells})
        cols = sorted({c for _, c in cells})
        
        # Check horizontal line
        if len(rows) == 1 and len(cols) == len(cells):
            cols_sorted = sorted(c for _, c in cells)
            if all(cols_sorted[i + 1] - cols_sorted[i] == 1 for i in range(len(cols_sorted) - 1)):
                return True
        
        # Check vertical line
        if len(cols) == 1 and len(rows) == len(cells):
            rows_sorted = sorted(r for r, _ in cells)
            if all(rows_sorted[i + 1] - rows_sorted[i] == 1 for i in range(len(rows_sorted) - 1)):
                return True
        
        return False

    def is_state_valid(self, board: BoardState) -> bool:
        """Comprehensive validation of board state against constraints."""
        constraints = self.constraints

        # 1. Bounds check - all occupied cells must be within bounds
        for r, c in board.occupied:
            if not (0 <= r < self.height and 0 <= c < self.width):
                return False

        # 2. Miss constraint - no misses can be occupied
        if any(cell in constraints.misses for cell in board.occupied):
            return False

        # 3. Hit constraint - all hits (HIT + SUNK) must be occupied
        if not constraints.hits.issubset(board.occupied):
            return False

        # 4. Fleet size check - total occupied cells must match total ship cells
        expected_total = sum(constraints.full_fleet)
        if len(board.occupied) != expected_total:
            return False

        # 5. Ship lengths match full fleet
        lengths = sorted(ship.length for ship in board.ships.values())
        if sorted(lengths) != sorted(constraints.full_fleet):
            return False

        # 6. No touching rule - ships cannot touch even diagonally
        for ship in board.ships.values():
            for cell in ship.cells():
                # Check all 8 neighbors (including diagonals)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cell[0] + dr, cell[1] + dc
                        if (nr, nc) in board.occupied:
                            # If neighbor is occupied, it must be part of the same ship
                            if board.cell_to_ship.get((nr, nc)) != ship.ship_id:
                                return False

        # 7. Sunk ship constraint
        # A ship is sunk IFF all its cells are in sunk_cells (not just hits).
        # This is important: unsunk hits are cells we know are ships but haven't sunk yet.
        sunk_counts = Counter()
        sunk_ship_cells = set()
        
        # Use sunk_cells if available, otherwise fall back to hits (backward compat)
        sunk_cells_set = constraints.sunk_cells if constraints.sunk_cells else set()
        
        if sunk_cells_set:
            # Find ships that are completely within sunk_cells (actually sunk)
            for ship in board.ships.values():
                ship_cells = ship.cells()
                if ship_cells.issubset(sunk_cells_set):
                    sunk_counts[ship.length] += 1
                    sunk_ship_cells.update(ship_cells)
            
            # Must have exactly the required sunk ship counts
            if sunk_counts != constraints.sunk_counts:
                return False
            
            # All sunk_cells must be covered by sunk ships
            if sunk_cells_set != sunk_ship_cells:
                return False
        else:
            # Backward compatibility: if no sunk_cells, use the old logic
            for ship in board.ships.values():
                ship_cells = ship.cells()
                if ship_cells.issubset(constraints.hits):
                    sunk_counts[ship.length] += 1
                    sunk_ship_cells.update(ship_cells)
            
            for size, required_count in constraints.sunk_counts.items():
                if sunk_counts[size] < required_count:
                    return False

        # 8. Unsunk hits constraint - unsunk hits must be covered by remaining ships
        # CRITICAL: If we have N connected unsunk hits, the ship covering them must have length > N
        # Because if the ship had exactly N cells and we hit all N, it would be SUNK, not HIT
        unsunk_hits = constraints.unsunk_hits if hasattr(constraints, 'unsunk_hits') else (constraints.hits - sunk_ship_cells)
        if unsunk_hits:
            # Find connected components of unsunk hits
            unsunk_components = self._get_ship_components(unsunk_hits)
            
            for component in unsunk_components:
                # All cells in this component must be covered by the SAME ship
                # (since ships can't touch, adjacent hits must be same ship)
                ship_ids_in_component = set()
                for hit_cell in component:
                    ship_id = board.cell_to_ship.get(hit_cell)
                    if ship_id is None:
                        return False
                    ship_ids_in_component.add(ship_id)
                
                # All hits in component must be same ship
                if len(ship_ids_in_component) != 1:
                    return False
                
                ship_id = ship_ids_in_component.pop()
                ship = board.ships.get(ship_id)
                if ship is None:
                    return False
                
                # The ship must NOT be fully within sunk_cells
                if sunk_cells_set and ship.cells().issubset(sunk_cells_set):
                    return False
                
                # CRITICAL CHECK: Ship must be longer than the unsunk hit component
                # If we hit N cells of a ship and it's not sunk, ship length > N
                if ship.length <= len(component):
                    return False
                
                # Also verify the component is a subset of ship cells
                if not component.issubset(ship.cells()):
                    return False

        # 9. Verify total occupied cells from remaining ships match expected
        remaining_cells = board.occupied - sunk_ship_cells
        expected_remaining = sum(constraints.remaining_sizes)
        if len(remaining_cells) != expected_remaining:
            return False

        # 10. Verify no extra cells - all occupied cells should be either sunk or remaining ships
        # This is already covered by check 4, but double-check
        if len(board.occupied) != len(sunk_ship_cells) + len(remaining_cells):
            return False

        return True

    def _get_ship_components(self, occupied: Set[Coord]) -> List[Set[Coord]]:
        visited = set()
        components = []
        for cell in occupied:
            if cell in visited:
                continue
            stack = [cell]
            comp = set()
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.add(cur)
                r, c = cur
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nb = (r + dr, c + dc)
                    if nb in occupied and nb not in visited:
                        stack.append(nb)
            components.append(comp)
        return components

    def _board_from_occupied(self, occupied: Set[Coord]) -> Optional[BoardState]:
        """Construct a BoardState from occupied cells by extracting ship components."""
        components = self._get_ship_components(occupied)
        ships: Dict[int, ShipPlacement] = {}
        ship_id = 0
        for comp in components:
            placement = ShipPlacement.from_cells(ship_id, comp)
            if placement is None:
                return None
            ships[ship_id] = placement
            ship_id += 1
        return BoardState(self.width, self.height, ships)

    def _enumerate_placements(
        self,
        length: int,
        occupied_other: Set[Coord],
        blocked_other: Set[Coord],
        fixed_hits: Optional[Set[Coord]] = None,
        forbidden_hits: Optional[Set[Coord]] = None,
        orientation: Optional[bool] = None,
    ) -> List[ShipPlacement]:
        placements = []
        orientations = [orientation] if orientation is not None else [True, False]

        for horiz in orientations:
            for r in range(self.height):
                for c in range(self.width):
                    ship = ShipPlacement(ship_id=-1, length=length, horizontal=horiz, anchor=(r, c))
                    cells = ship.cells()
                    if any(cr < 0 or cr >= self.height or cc < 0 or cc >= self.width for cr, cc in cells):
                        continue
                    if cells & occupied_other:
                        continue
                    if cells & blocked_other:
                        continue
                    if cells & self.constraints.misses:
                        continue
                    if fixed_hits and not fixed_hits.issubset(cells):
                        continue
                    if forbidden_hits and cells & forbidden_hits:
                        continue
                    placements.append(ship)

        return placements

    def _classify_sunk_ship_ids(self, board: BoardState) -> Set[int]:
        """Return IDs of ships that are definitively sunk.
        
        A ship is sunk IFF all its cells are in sunk_cells.
        These ships should not be moved by MCMC - they are frozen in place.
        """
        sunk_ids = set()
        sunk_cells_set = self.constraints.sunk_cells if self.constraints.sunk_cells else set()
        
        if sunk_cells_set:
            for ship in board.ships.values():
                if ship.cells().issubset(sunk_cells_set):
                    sunk_ids.add(ship.ship_id)
        
        return sunk_ids

    def _move_remove_reinsert(self) -> bool:
        """Remove and reinsert a free ship (one that doesn't contain any hits)."""
        board = self.state
        if board is None:
            return False

        # Only move ships that don't contain any hits (sunk ships have all cells in hits)
        free_ships = [
            ship for ship in board.ships.values()
            if not (ship.cells() & self.constraints.hits)
        ]
        if not free_ships:
            return False

        ship = self.rng.choice(free_ships)
        removed = board.remove_ship(ship.ship_id)

        occupied_other = board.occupied
        blocked_other = board.blocked
        placements = self._enumerate_placements(removed.length, occupied_other, blocked_other)

        if not placements:
            board.place_ship(removed)
            return False

        new_ship = self.rng.choice(placements)
        new_ship = ShipPlacement(ship_id=removed.ship_id, length=removed.length, horizontal=new_ship.horizontal, anchor=new_ship.anchor)
        board.place_ship(new_ship)
        if self.is_state_valid(board):
            return True
        board.remove_ship(new_ship.ship_id)
        board.place_ship(removed)
        return False

    def _move_slide(self) -> bool:
        """Slide a ship by ±1 in one direction."""
        board = self.state
        if board is None:
            return False

        # Only slide remaining ships (not sunk ships)
        sunk_ids = self._classify_sunk_ship_ids(board)
        slideable_ships = [
            ship for ship in board.ships.values()
            if ship.ship_id not in sunk_ids
        ]
        if not slideable_ships:
            return False

        ship = self.rng.choice(slideable_ships)
        dr, dc = self.rng.choice([(-1, 0), (1, 0), (0, -1), (0, 1)])
        new_anchor = (ship.anchor[0] + dr, ship.anchor[1] + dc)
        candidate = ShipPlacement(ship_id=ship.ship_id, length=ship.length, horizontal=ship.horizontal, anchor=new_anchor)

        board.remove_ship(ship.ship_id)
        occupied_other = board.occupied
        blocked_other = board.blocked
        
        # Check candidate is valid placement
        cells = candidate.cells()
        if any(r < 0 or r >= self.height or c < 0 or c >= self.width for r, c in cells):
            board.place_ship(ship)
            return False
        if (
            cells
            and not (cells & occupied_other)
            and not (cells & blocked_other)
            and not (cells & self.constraints.misses)
        ):
            # Check that if ship had hits, they're preserved
            old_hits = ship.cells() & self.constraints.hits
            new_hits = cells & self.constraints.hits
            if old_hits and not old_hits.issubset(new_hits):
                # Ship had hits that would be lost - invalid move
                board.place_ship(ship)
                return False
            
            board.place_ship(candidate)
            if self.is_state_valid(board):
                return True
            board.remove_ship(candidate.ship_id)
            board.place_ship(ship)
            return False

        board.place_ship(ship)
        return False

    def _move_rotate(self) -> bool:
        """Rotate a ship (H ↔ V)."""
        board = self.state
        if board is None:
            return False

        # Only rotate remaining ships (not sunk ships) with length >= 2
        sunk_ids = self._classify_sunk_ship_ids(board)
        rotatable = [
            s for s in board.ships.values()
            if s.length >= 2 and s.ship_id not in sunk_ids
        ]
        if not rotatable:
            return False
        
        ship = self.rng.choice(rotatable)
        candidate = ShipPlacement(
            ship_id=ship.ship_id,
            length=ship.length,
            horizontal=not ship.horizontal,
            anchor=ship.anchor,
        )

        board.remove_ship(ship.ship_id)
        occupied_other = board.occupied
        blocked_other = board.blocked
        cells = candidate.cells()
        
        if any(r < 0 or r >= self.height or c < 0 or c >= self.width for r, c in cells):
            board.place_ship(ship)
            return False
        
        # Check that if ship had hits, they're preserved after rotation
        old_hits = ship.cells() & self.constraints.hits
        new_hits = cells & self.constraints.hits
        if old_hits and not old_hits.issubset(new_hits):
            # Ship had hits that would be lost - invalid move
            board.place_ship(ship)
            return False
        
        if (
            cells
            and not (cells & occupied_other)
            and not (cells & blocked_other)
            and not (cells & self.constraints.misses)
        ):
            board.place_ship(candidate)
            if self.is_state_valid(board):
                return True
            board.remove_ship(candidate.ship_id)
            board.place_ship(ship)
            return False

        board.place_ship(ship)
        return False

    def _move_reshape_hits(self) -> bool:
        board = self.state
        if board is None:
            return False

        sunk_ids = self._classify_sunk_ship_ids(board)
        hit_ships = [
            s for s in board.ships.values()
            if s.ship_id not in sunk_ids and (s.cells() & self.constraints.hits)
        ]
        if not hit_ships:
            return False

        ship = self.rng.choice(hit_ships)
        fixed_hits = ship.cells() & self.constraints.hits
        forbidden_hits = self.constraints.hits - fixed_hits

        board.remove_ship(ship.ship_id)
        placements = self._enumerate_placements(
            ship.length,
            board.occupied,
            board.blocked,
            fixed_hits=fixed_hits,
            forbidden_hits=forbidden_hits,
        )
        if not placements:
            board.place_ship(ship)
            return False

        new_ship = self.rng.choice(placements)
        new_ship = ShipPlacement(ship_id=ship.ship_id, length=ship.length, horizontal=new_ship.horizontal, anchor=new_ship.anchor)
        board.place_ship(new_ship)
        if self.is_state_valid(board):
            return True
        board.remove_ship(new_ship.ship_id)
        board.place_ship(ship)
        return False

    def _move_swap_hit_ships(self) -> bool:
        """Swap which ship covers a hit cell.
        
        This is essential for ergodicity: a hit cell could be covered by any
        remaining ship size, not just the one currently assigned.
        
        Algorithm:
        1. Pick a ship that has unsunk hits
        2. Pick another ship of a DIFFERENT size (unsunk, no hits)
        3. Remove both
        4. Try to place the second ship so it covers the first ship's hits
        5. Try to place the first ship somewhere else (no hits required)
        6. If valid, accept the swap
        """
        board = self.state
        if board is None:
            return False

        sunk_ids = self._classify_sunk_ship_ids(board)
        
        # Ships with unsunk hits
        hit_ships = [
            s for s in board.ships.values()
            if s.ship_id not in sunk_ids and (s.cells() & self.constraints.hits)
        ]
        if not hit_ships:
            return False
        
        ship_with_hits = self.rng.choice(hit_ships)
        fixed_hits = ship_with_hits.cells() & self.constraints.hits
        
        # Ships without hits that could potentially cover these hits (different sizes only)
        # We need ships of different length to make this move meaningful
        no_hit_ships = [
            s for s in board.ships.values()
            if s.ship_id not in sunk_ids 
            and not (s.cells() & self.constraints.hits)
            and s.length != ship_with_hits.length
        ]
        if not no_hit_ships:
            return False
        
        swap_ship = self.rng.choice(no_hit_ships)
        
        # The swap_ship must be able to cover all the fixed_hits AND have extra cells
        # If ship.length == len(fixed_hits), it would be sunk, not hit
        # So we need swap_ship.length > len(fixed_hits)
        if swap_ship.length <= len(fixed_hits):
            return False
        
        # Remove both ships
        board.remove_ship(ship_with_hits.ship_id)
        board.remove_ship(swap_ship.ship_id)
        
        # Find placements for swap_ship that cover all fixed_hits
        # Forbidden hits: all other hits (that swap_ship shouldn't cover)
        forbidden_hits = self.constraints.hits - fixed_hits
        
        swap_placements = self._enumerate_placements(
            swap_ship.length,
            board.occupied,
            board.blocked,
            fixed_hits=fixed_hits,
            forbidden_hits=forbidden_hits,
        )
        
        if not swap_placements:
            # Can't place swap_ship to cover the hits, restore both
            board.place_ship(ship_with_hits)
            board.place_ship(swap_ship)
            return False
        
        # Try a random placement for swap_ship
        new_swap = self.rng.choice(swap_placements)
        new_swap = ShipPlacement(
            ship_id=swap_ship.ship_id,
            length=swap_ship.length,
            horizontal=new_swap.horizontal,
            anchor=new_swap.anchor,
        )
        board.place_ship(new_swap)
        
        # Now find a placement for ship_with_hits (no hits required, no forbidden)
        # It should not cover any hits at all (since those are now covered by swap_ship)
        orig_placements = self._enumerate_placements(
            ship_with_hits.length,
            board.occupied,
            board.blocked,
            fixed_hits=set(),  # No required hits
            forbidden_hits=self.constraints.hits,  # Must not touch any hits
        )
        
        if not orig_placements:
            # Can't place original ship, restore both
            board.remove_ship(new_swap.ship_id)
            board.place_ship(ship_with_hits)
            board.place_ship(swap_ship)
            return False
        
        new_orig = self.rng.choice(orig_placements)
        new_orig = ShipPlacement(
            ship_id=ship_with_hits.ship_id,
            length=ship_with_hits.length,
            horizontal=new_orig.horizontal,
            anchor=new_orig.anchor,
        )
        board.place_ship(new_orig)
        
        # Validate the final state
        if self.is_state_valid(board):
            return True
        
        # Invalid, restore original state
        board.remove_ship(new_swap.ship_id)
        board.remove_ship(new_orig.ship_id)
        board.place_ship(ship_with_hits)
        board.place_ship(swap_ship)
        return False

    def step(self) -> bool:
        if self.state is None:
            raise ValueError("MCMC state not initialized")

        move = self.rng.choices(self._move_keys, weights=self._move_weights, k=1)[0]
        if move == "remove_reinsert":
            return self._move_remove_reinsert()
        if move == "slide":
            return self._move_slide()
        if move == "rotate":
            return self._move_rotate()
        if move == "reshape_hits":
            return self._move_reshape_hits()
        if move == "swap_hit_ships":
            return self._move_swap_hit_ships()
        return False

    def burn_in(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step()

    def sample(self, k: int, spacing: int = 10) -> List[BoardState]:
        samples = []
        for _ in range(k):
            for _ in range(spacing):
                self.step()
            samples.append(self.state.copy())
        return samples
