"""Web-based Interactive Battleship Solver using MCMC mid-game sampling."""

import gradio as gr
from typing import Tuple, Dict, List, Optional, Set
from collections import defaultdict, deque
import threading
import time
from battleship_bot import GameConfig
from interactive_solver import ShotResult
from midgame_mcmc_sampler import MCMCConstraints, MidgameMCMCSampler


class UniformWebSolver:
    """Web-based interactive solver using MCMC mid-game sampling."""

    def __init__(self, config: GameConfig, samples_per_batch: int = 500, spacing: int = 10):
        self.config = config
        self.samples_per_batch = samples_per_batch
        self.spacing = spacing
        self.shots: Dict[Tuple[int, int], ShotResult] = {}
        self.sunk_sizes: List[int] = []
        self.remaining_sizes = config.ship_sizes.copy()
        # shot_history: (cell, result, sunk_size, changed_cells_dict)
        # changed_cells_dict: {cell: old_result | None} for cells that were changed
        self.shot_history: List[Tuple[Tuple[int, int], ShotResult, Optional[int], Dict[Tuple[int, int], Optional[ShotResult]]]] = []

        self._lock = threading.Lock()
        self._stop_sampling = threading.Event()
        self._sampling_thread: Optional[threading.Thread] = None
        self._state_version = 0
        self._max_samples = 100000
        self._samples = deque(maxlen=self._max_samples)
        self._mcmc: Optional[MidgameMCMCSampler] = None
        self._samples_generated = 0
        self._last_error: Optional[str] = None

        self._start_continuous_sampling()

    def _constraints(self) -> MCMCConstraints:
        # All cells that are ships (HIT or SUNK)
        hits = {cell for cell, result in self.shots.items() if result in (ShotResult.HIT, ShotResult.SINK)}
        # Only cells that are definitely SUNK (part of a sunk ship)
        sunk_cells = {cell for cell, result in self.shots.items() if result == ShotResult.SINK}
        misses = {cell for cell, result in self.shots.items() if result == ShotResult.MISS}
        return MCMCConstraints(
            hits=hits, 
            misses=misses, 
            sunk_sizes=self.sunk_sizes, 
            remaining_sizes=self.remaining_sizes,
            sunk_cells=sunk_cells,  # Pass sunk cells separately for proper component matching
        )

    def _filter_consistent_samples(self) -> int:
        """Filter existing samples to keep only those consistent with current constraints.
        
        Returns the number of samples that were kept.
        """
        constraints = self._constraints()
        if not self._mcmc or not self._samples:
            return 0
        
        # Update constraints for validation
        self._mcmc.constraints = constraints
        
        # Filter samples - keep only those consistent with new constraints
        consistent_samples = []
        for sample in self._samples:
            if self._mcmc.is_state_valid(sample):
                consistent_samples.append(sample)
        
        # Replace samples with filtered ones
        kept_count = len(consistent_samples)
        self._samples.clear()
        self._samples.extend(consistent_samples)
        self._samples_generated = kept_count  # Update count after filtering
        
        return kept_count
    
    def _ensure_mcmc(self) -> None:
        constraints = self._constraints()
        if self._mcmc is None:
            self._mcmc = MidgameMCMCSampler(self.config.grid_width, self.config.grid_height, constraints)
            try:
                self._mcmc.initialize_with_sis(max_attempts=20000)
                self._mcmc.burn_in(500)
            except Exception as e:
                self._last_error = str(e)
                print(f"MCMC initialization failed: {e}")
                raise
            return
        
        # Update constraints
        self._mcmc.constraints = constraints
        
        # Check if current state is still valid for new constraints
        if self._mcmc.state is None or not self._mcmc.is_state_valid(self._mcmc.state):
            # Try to initialize with more attempts
            try:
                self._mcmc.initialize_with_sis(max_attempts=20000)
                self._mcmc.burn_in(500)
            except Exception as e:
                self._last_error = str(e)
                print(f"MCMC re-initialization failed: {e}")
                raise

    def _start_continuous_sampling(self) -> None:
        self._stop_sampling.clear()
        self._sampling_thread = threading.Thread(target=self._sampling_loop, daemon=True)
        self._sampling_thread.start()

    def _sampling_loop(self) -> None:
        local_version = None
        while not self._stop_sampling.is_set():
            try:
                if local_version != self._state_version:
                    # State changed - samples were already filtered in shoot_cell/undo_shot
                    # Just ensure MCMC is ready
                    with self._lock:
                        self._last_error = None
                        self._ensure_mcmc()
                        local_version = self._state_version

                for _ in range(self.samples_per_batch):
                    for _ in range(self.spacing):
                        self._mcmc.step()
                    with self._lock:
                        self._samples.append(self._mcmc.state.copy())
                        # _samples_generated tracks total samples in buffer (for display)
                        self._samples_generated = len(self._samples)

                time.sleep(0.01)
            except Exception as e:
                self._last_error = str(e)
                print(f"Sampling error: {e}")
                time.sleep(0.1)

    def _calculate_probabilities(self) -> Dict[Tuple[int, int], float]:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {}
        counts = defaultdict(int)
        for state in samples:
            for cell in state.occupied:
                if cell not in self.shots:
                    counts[cell] += 1
        total = len(samples)
        return {cell: cnt / total for cell, cnt in counts.items()}

    def get_board_html(self) -> str:
        """Generate HTML for the board with probabilities."""
        probabilities = self._calculate_probabilities()

        prob_values = [prob for prob in probabilities.values() if prob > 0]
        if prob_values:
            min_prob = 0.0
            max_prob = max(prob_values)
            prob_range = max_prob - min_prob if max_prob > min_prob else 1.0
        else:
            min_prob = 0.0
            max_prob = 1.0
            prob_range = 1.0

        html = '''
        <style>
        .battleship-board {
            font-family: 'Courier New', monospace;
            margin: 20px auto;
            border-collapse: collapse;
            box-shadow: 0 4px 8px rgba(0,0,0,0.2);
            position: relative;
        }
        .battleship-cell {
            width: 80px;
            height: 80px;
            border: 2px solid #333;
            text-align: center;
            vertical-align: middle;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
            transition: all 0.2s;
            position: relative;
        }
        .battleship-cell:hover:not(.shot) {
            transform: scale(1.1);
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            z-index: 10;
        }
        .battleship-header {
            background: #4a5568;
            color: white;
            font-weight: bold;
        }
        .shot-miss { background: #ffcccc; color: black; cursor: not-allowed; }
        .shot-hit { background: #ff6666; color: white; cursor: not-allowed; }
        .shot-sink { background: #cc0000; color: white; cursor: not-allowed; }
        .result-selector {
            position: absolute;
            background: white;
            border: 2px solid #333;
            border-radius: 8px;
            padding: 10px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.4);
            z-index: 1000;
            display: none;
        }
        .result-selector button {
            display: block;
            width: 100%;
            padding: 8px 16px;
            margin: 4px 0;
            border: 1px solid #ccc;
            border-radius: 4px;
            cursor: pointer;
            font-size: 14px;
            font-weight: bold;
        }
        .result-selector button:hover {
            background: #f0f0f0;
        }
        .result-selector .miss-btn { background: #ffcccc; }
        .result-selector .hit-btn { background: #ffaa66; }
        .result-selector .sink-btn { background: #ff6666; color: white; }
        </style>
        '''

        html += '<table class="battleship-board">'
        html += '<tr><th class="battleship-header" style="width: 50px;"></th>'
        for c in range(self.config.grid_width):
            html += f'<th class="battleship-header">{chr(65+c)}</th>'
        html += '</tr>'

        for r in range(self.config.grid_height):
            html += f'<tr><th class="battleship-header">{r+1}</th>'
            for c in range(self.config.grid_width):
                cell = (r, c)
                prob = probabilities.get(cell, 0.0)

                if cell in self.shots:
                    result = self.shots[cell]
                    if result == ShotResult.MISS:
                        content = 'MISS'
                        bg_color = '#4a90e2'
                        text_color = '#fff'
                        css_class = 'shot'
                    elif result == ShotResult.HIT:
                        content = 'HIT'
                        bg_color = '#f5a623'
                        text_color = '#000'
                        css_class = 'shot'
                    else:
                        content = 'SUNK'
                        bg_color = '#7b68ee'
                        text_color = '#fff'
                        css_class = 'shot'
                    data_row = -1
                    data_col = -1
                else:
                    if prob_range > 0:
                        normalized_prob = (prob - min_prob) / prob_range
                    else:
                        normalized_prob = 0.0
                    normalized_prob = max(0.0, min(1.0, normalized_prob))
                    r_color = int(255 - normalized_prob * 255)
                    g_color = int(255 - normalized_prob * 255)
                    b_color = int(255 - normalized_prob * 255)
                    text_color = '#000' if normalized_prob < 0.5 else '#fff'
                    bg_color = f'rgb({r_color}, {g_color}, {b_color})'
                    css_class = 'clickable-cell'
                    content = f'{prob:.2f}'
                    data_row = r
                    data_col = c

                cell_id = f'cell_{r}_{c}'
                if css_class == 'clickable-cell':
                    html += f'<td id="{cell_id}" class="battleship-cell {css_class}" data-row="{data_row}" data-col="{data_col}" style="background: {bg_color}; color: {text_color};" '
                else:
                    html += f'<td id="{cell_id}" class="battleship-cell {css_class}" style="background: {bg_color}; color: {text_color};" '
                html += f'title="Row {r+1}, Col {chr(65+c)}: {prob:.4f} ({prob*100:.2f}%)">'
                html += f'{content}</td>'
            html += '</tr>'

        html += '</table>'
        html += '''
        <div id="resultSelector" class="result-selector" style="display: none;">
            <div style="font-weight: bold; margin-bottom: 8px;">Select Result:</div>
            <button class="miss-btn" id="missBtn">MISS</button>
            <button class="hit-btn" id="hitBtn">HIT</button>
            <button class="sink-btn" id="sinkBtn">SINK</button>
            <button id="cancelBtn" style="margin-top: 8px; background: #ccc;">Cancel</button>
        </div>
        '''
        return html

    def get_stats_html(self) -> str:
        """Generate HTML for statistics."""
        stats = []
        stats.append("<h3>📊 Statistics</h3>")
        stats.append(f"<p><b>Boards used:</b> {len(self._samples):,}</p>")
        stats.append(f"<p><b>Total samples:</b> {self._samples_generated:,}</p>")
        if self._last_error:
            stats.append(f"<p><b>Sampler error:</b> {self._last_error}</p>")
        stats.append(f"<p><b>Remaining ships:</b> {sorted(self.remaining_sizes, reverse=True)}</p>")
        if self.sunk_sizes:
            stats.append(f"<p><b>Sunk ships (sizes):</b> {sorted(self.sunk_sizes, reverse=True)}</p>")

        probabilities = self._calculate_probabilities()
        if probabilities:
            available_probs = {cell: prob for cell, prob in probabilities.items() if cell not in self.shots}
            if available_probs:
                sorted_cells = sorted(available_probs.items(), key=lambda x: x[1], reverse=True)
                top_shots = sorted_cells[:5]
                if top_shots:
                    stats.append("<h4>🎯 Top Shots</h4>")
                    stats.append("<ul>")
                    for (r, c), prob in top_shots:
                        stats.append(f"<li><b>{r+1}{chr(65+c)}</b>: {prob:.4f} ({prob*100:.2f}%)</li>")
                    stats.append("</ul>")
        return "".join(stats)

    def shoot_cell(self, row: int, col: int, result: str, sunk_size: Optional[int] = None) -> Tuple[str, str, str]:
        # sunk_size parameter is ignored now - size is auto-detected from connected hits
        """Shoot a cell and return updated board, stats, and message."""
        if row < 1 or row > self.config.grid_height or col < 0 or col >= self.config.grid_width:
            return self.get_board_html(), self.get_stats_html(), "❌ Invalid cell!"

        row_idx = row - 1
        cell = (row_idx, col)

        if cell in self.shots:
            return self.get_board_html(), self.get_stats_html(), f"❌ Cell ({row}, {chr(65+col)}) already shot!"

        result_map = {"miss": ShotResult.MISS, "hit": ShotResult.HIT, "sink": ShotResult.SINK}
        if result.lower() not in result_map:
            return self.get_board_html(), self.get_stats_html(), "❌ Invalid result! Use: miss, hit, or sink"

        shot_result = result_map[result.lower()]
        
        recorded_sunk_size = None
        changed_cells = {}
        
        if shot_result == ShotResult.SINK:
            # Auto-detect size from connected hit cells
            # Note: cell should already be in self.shots as HIT if this is a proper sink
            # But handle case where it might not be yet (user clicking SINK directly)
            was_already_hit = cell in self.shots and self.shots[cell] in (ShotResult.HIT, ShotResult.SINK)
            
            if not was_already_hit:
                # Temporarily add as HIT to include it in the search
                self.shots[cell] = ShotResult.HIT
            
            sunk_cells = self._find_all_connected_hits(cell)
            
            # Remove the temporary hit if we need to return early
            if not sunk_cells:
                if not was_already_hit:
                    del self.shots[cell]
                return self.get_board_html(), self.get_stats_html(), "❌ No connected hit cells found. Make sure you've hit all cells of the ship."
            
            detected_size = len(sunk_cells)
            
            # Validate detected size is in remaining fleet
            if detected_size not in self.remaining_sizes:
                if not was_already_hit:
                    del self.shots[cell]
                return self.get_board_html(), self.get_stats_html(), f"❌ Detected ship size {detected_size} is not in remaining fleet {sorted(self.remaining_sizes)}. Make sure all cells are hit."
            
            # Verify cells form a valid straight line ship
            if not self._is_valid_ship_line(sunk_cells):
                if not was_already_hit:
                    del self.shots[cell]
                return self.get_board_html(), self.get_stats_html(), "❌ Connected hit cells do not form a valid straight-line ship."
            
            recorded_sunk_size = detected_size
            
            # Mark all cells of the sunk ship as SUNK, tracking what they were before
            for sunk_cell in sunk_cells:
                old_result = self.shots.get(sunk_cell)
                changed_cells[sunk_cell] = old_result
                self.shots[sunk_cell] = ShotResult.SINK
            
            self.sunk_sizes.append(recorded_sunk_size)
            self.remaining_sizes.remove(recorded_sunk_size)
            msg = f"✅ Ship sunk: {len(sunk_cells)} cells marked as SUNK (size {recorded_sunk_size}, auto-detected)"
        else:
            # Record previous state before changing
            old_result = self.shots.get(cell)
            changed_cells[cell] = old_result
            self.shots[cell] = shot_result
            msg = f"✅ Shot recorded: {row}{chr(65+col)} = {result.upper()}"

        self.shot_history.append((cell, shot_result, recorded_sunk_size, changed_cells))
        self._state_version += 1
        
        # Filter existing samples to keep only consistent ones, then update MCMC
        with self._lock:
            kept_count = self._filter_consistent_samples()  # This updates constraints
            self._last_error = None
            
            # Check if current MCMC state is still valid (constraints already updated in filter)
            if self._mcmc is not None:
                if self._mcmc.state is None or not self._mcmc.is_state_valid(self._mcmc.state):
                    # State invalid - will be re-initialized in sampling loop
                    self._mcmc.state = None
                # If state is still valid, we can continue from it (more efficient!)
        
        return self.get_board_html(), self.get_stats_html(), msg

    def _find_all_connected_hits(self, start_cell: Tuple[int, int]) -> Set[Tuple[int, int]]:
        """Find all orthogonally connected HIT/SINK cells starting from start_cell.
        
        Works even if start_cell is in the middle of the ship.
        Returns all connected hit/sunk cells.
        """
        visited = set()
        to_visit = [start_cell]
        connected = set()
        
        # Include start_cell if it's a hit/sunk
        if start_cell in self.shots and self.shots[start_cell] in (ShotResult.HIT, ShotResult.SINK):
            connected.add(start_cell)
            visited.add(start_cell)
        
        # BFS to find all connected hit/sunk cells
        while to_visit:
            current = to_visit.pop()
            
            # Explore all orthogonal neighbors
            r, c = current
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = (r + dr, c + dc)
                if 0 <= neighbor[0] < self.config.grid_height and 0 <= neighbor[1] < self.config.grid_width:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        # Include neighbor if it's a HIT or SUNK
                        if neighbor in self.shots and self.shots[neighbor] in (ShotResult.HIT, ShotResult.SINK):
                            connected.add(neighbor)
                            to_visit.append(neighbor)
        
        return connected
    
    def _is_valid_ship_line(self, cells: Set[Tuple[int, int]]) -> bool:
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
    
    def _find_sunk_ship_cells(self, start_cell: Tuple[int, int], size: int) -> Set[Tuple[int, int]]:
        """Find all orthogonally connected HIT/SINK cells that form a ship of given size.
        
        Works even if start_cell is in the middle of the ship.
        Returns the complete set of cells that form the ship, or empty set if invalid.
        """
        # Step 1: Find all orthogonally connected HIT/SINK cells (including start_cell)
        visited = set()
        to_visit = [start_cell]
        connected = set()
        
        # Include start_cell (it's being sunk now, even if not yet in shots)
        connected.add(start_cell)
        visited.add(start_cell)
        
        # BFS to find all connected hit/sunk cells
        while to_visit:
            current = to_visit.pop()
            
            # Explore all orthogonal neighbors
            r, c = current
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = (r + dr, c + dc)
                if 0 <= neighbor[0] < self.config.grid_height and 0 <= neighbor[1] < self.config.grid_width:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        # Include neighbor if it's a HIT or SUNK (or is the start cell)
                        if neighbor == start_cell or (neighbor in self.shots and self.shots[neighbor] in (ShotResult.HIT, ShotResult.SINK)):
                            connected.add(neighbor)
                            to_visit.append(neighbor)
        
        # Step 2: Verify cells form a contiguous straight line of exactly the given size
        if len(connected) != size:
            return set()  # Wrong number of cells
        
        # Check if cells form a straight horizontal or vertical line
        rows = sorted({r for r, _ in connected})
        cols = sorted({c for _, c in connected})
        
        # Check horizontal line
        if len(rows) == 1 and len(cols) == size:
            cols_sorted = sorted(c for _, c in connected)
            if all(cols_sorted[i + 1] - cols_sorted[i] == 1 for i in range(size - 1)):
                return connected
        
        # Check vertical line
        if len(cols) == 1 and len(rows) == size:
            rows_sorted = sorted(r for r, _ in connected)
            if all(rows_sorted[i + 1] - rows_sorted[i] == 1 for i in range(size - 1)):
                return connected
        
        # Not a valid straight line
        return set()

    def undo_shot(self) -> Tuple[str, str, str]:
        """Undo last shot."""
        if not self.shot_history:
            return self.get_board_html(), self.get_stats_html(), "⚠️ Nothing to undo!"

        history_item = self.shot_history.pop()
        if len(history_item) == 4:
            last_cell, last_result, last_sunk_size, changed_cells = history_item
        else:
            # Backward compatibility (shouldn't happen with new code)
            last_cell, last_result, last_sunk_size = history_item[:3]
            changed_cells = {last_cell: None}
        
        # Revert all changed cells to their previous state
        for changed_cell, old_result in changed_cells.items():
            if old_result is None:
                # Cell was new (not in shots before), remove it completely
                if changed_cell in self.shots:
                    del self.shots[changed_cell]
            else:
                # Revert to old state (was HIT before, restore as HIT)
                self.shots[changed_cell] = old_result
        
        # If it was a SINK, restore the ship size
        if last_result == ShotResult.SINK and last_sunk_size is not None:
            if last_sunk_size in self.sunk_sizes:
                self.sunk_sizes.remove(last_sunk_size)
                self.remaining_sizes.append(last_sunk_size)

        self._state_version += 1
        
        # Filter existing samples to keep only consistent ones, then update MCMC
        with self._lock:
            kept_count = self._filter_consistent_samples()  # This updates constraints
            self._last_error = None
            
            # Check if current MCMC state is still valid (constraints already updated in filter)
            if self._mcmc is not None:
                if self._mcmc.state is None or not self._mcmc.is_state_valid(self._mcmc.state):
                    # State invalid - will be re-initialized in sampling loop
                    self._mcmc.state = None
                # If state is still valid, we can continue from it (more efficient!)
        
        return self.get_board_html(), self.get_stats_html(), "↶ Undone!"

    def reset_game(self) -> Tuple[str, str, str]:
        """Reset the game."""
        self.shots = {}
        self.sunk_sizes = []
        self.remaining_sizes = self.config.ship_sizes.copy()
        self.shot_history = []
        self._state_version += 1
        
        # Clear all samples since we're starting fresh
        with self._lock:
            self._samples.clear()
            self._samples_generated = 0
            self._last_error = None
            if self._mcmc is not None:
                self._mcmc.constraints = self._constraints()
                self._mcmc.state = None  # Force re-initialization
        
        return self.get_board_html(), self.get_stats_html(), "🔄 Game reset!"

    def refresh_board(self) -> Tuple[str, str]:
        """Refresh board with latest probabilities."""
        return self.get_board_html(), self.get_stats_html()


def create_interface(config: GameConfig, samples_per_batch: int = 500, spacing: int = 10):
    """Create Gradio interface."""
    solver = UniformWebSolver(config, samples_per_batch=samples_per_batch, spacing=spacing)

    js_code = """
    () => {
        window.battleshipSelectedCell = null;
        window.battleshipSelectedRow = null;
        window.battleshipSelectedCol = null;
        
        if (!window.battleshipDocumentHandlerSet) {
            window.battleshipDocumentHandlerSet = true;
            
            document.addEventListener('click', function(event) {
                const cell = event.target.closest('.clickable-cell');
                const resultSelector = document.getElementById('resultSelector');
                
                // If clicking inside result selector, stop propagation to prevent closing
                if (resultSelector && resultSelector.contains(event.target)) {
                    event.stopPropagation();
                }
                
                if (cell && !cell.classList.contains('shot') && resultSelector && !resultSelector.contains(event.target)) {
                    const row = parseInt(cell.getAttribute('data-row'));
                    const col = parseInt(cell.getAttribute('data-col'));
                    
                    if (!isNaN(row) && !isNaN(col)) {
                        resultSelector.style.display = 'none';
                        if (window.battleshipSelectedCell && window.battleshipSelectedCell !== cell) {
                            try { window.battleshipSelectedCell.style.border = '2px solid #333'; } catch(e) {}
                        }
                        
                        window.battleshipSelectedRow = row;
                        window.battleshipSelectedCol = col;
                        window.battleshipSelectedCell = cell;
                        
                        resultSelector.style.display = 'block';
                        const rect = cell.getBoundingClientRect();
                        resultSelector.style.position = 'fixed';
                        resultSelector.style.left = Math.max(10, rect.left + rect.width/2 - 60) + 'px';
                        resultSelector.style.top = (rect.bottom + 10) + 'px';
                        resultSelector.style.zIndex = '9999';
                        
                        cell.style.border = '4px solid #00ff00';
                        event.stopPropagation();
                        return;
                    }
                }
                
                const id = event.target.id;
                if (id === 'missBtn' || id === 'hitBtn' || id === 'sinkBtn') {
                    const result = id.replace('Btn', '');
                    
                    // Submit the shot directly (size auto-detected for SINK)
                    if (window.battleshipSelectedRow !== null && window.battleshipSelectedCol !== null) {
                        const hiddenContainer = document.getElementById('hidden_shoot_input');
                        let hiddenInput = null;
                        
                        if (hiddenContainer) {
                            hiddenInput = hiddenContainer.querySelector('input, textarea');
                        }
                        if (!hiddenInput) {
                            hiddenInput = document.querySelector('#hidden_shoot_input input');
                        }
                        
                        if (hiddenInput) {
                            // No need for sunk size anymore - auto-detected
                            const value = window.battleshipSelectedRow + ',' + window.battleshipSelectedCol + ',' + result + ',';
                            try {
                                const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                                setter.call(hiddenInput, value);
                            } catch(e) {
                                hiddenInput.value = value;
                            }
                            
                            hiddenInput.dispatchEvent(new Event('input', {bubbles: true}));
                            hiddenInput.dispatchEvent(new Event('change', {bubbles: true}));
                        }
                    }
                    
                    // Hide popup and reset selection
                    if (resultSelector) resultSelector.style.display = 'none';
                    if (window.battleshipSelectedCell) {
                        try { window.battleshipSelectedCell.style.border = '2px solid #333'; } catch(e) {}
                    }
                    window.battleshipSelectedCell = null;
                    window.battleshipSelectedRow = null;
                    window.battleshipSelectedCol = null;
                    event.stopPropagation();
                    return;
                }
                
                if (id === 'cancelBtn') {
                    if (resultSelector) resultSelector.style.display = 'none';
                    if (window.battleshipSelectedCell) {
                        try { window.battleshipSelectedCell.style.border = '2px solid #333'; } catch(e) {}
                    }
                    window.battleshipSelectedCell = null;
                    window.battleshipSelectedRow = null;
                    window.battleshipSelectedCol = null;
                    event.stopPropagation();
                }
            }, true);
        }
    }
    """

    with gr.Blocks(title="Battleship Solver", theme=gr.themes.Soft(), js=js_code) as demo:
        gr.Markdown(f"""
        # 🎯 Interactive Battleship Solver (MCMC Sampling)
        
        **Board:** {config.grid_width}x{config.grid_height} | **Ships:** {sorted(config.ship_sizes, reverse=True)}
        """)
        
        with gr.Row(visible=False):
            cell_shoot_input = gr.Textbox(value="", label="", interactive=True, elem_id="hidden_shoot_input")
        
        with gr.Row():
            with gr.Column(scale=3):
                board_html = gr.HTML(value=solver.get_board_html(), label="Board")
            with gr.Column(scale=1):
                stats_html = gr.HTML(value=solver.get_stats_html(), label="Statistics")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🎯 Shoot a Cell")
                with gr.Row():
                    row_input = gr.Number(label="Row", value=1, minimum=1, maximum=config.grid_height, step=1, precision=0)
                    col_input = gr.Dropdown(choices=[chr(65+i) for i in range(config.grid_width)], label="Column", value="A")
                    result_input = gr.Dropdown(choices=["miss", "hit", "sink"], label="Result", value="miss")
                
                with gr.Row():
                    shoot_btn = gr.Button("🎯 Shoot", variant="primary", size="lg")
                    refresh_btn = gr.Button("🔄 Refresh", variant="secondary")
                    undo_btn = gr.Button("↶ Undo", variant="secondary")
                    reset_btn = gr.Button("🗑️ Reset", variant="stop")
                
                result_display = gr.Markdown("Ready to play!")
        
        gr.Markdown("""
        ### 📖 Instructions
        - **Click cells** on the board or use the form above to shoot
        - **Click Refresh** to update probabilities with more samples
        - **Result options:** miss (blue), hit (orange), sink (purple)
        - **Sink detection:** When you click SINK, the ship size is automatically detected from connected hit cells
        """)
        
        def shoot_handler(row, col_char, result):
            # Size is auto-detected for SINK
            col_idx = ord(col_char) - ord('A')
            return solver.shoot_cell(int(row), col_idx, result, None)
        
        def shoot_from_click(cell_data):
            if not cell_data or cell_data == "":
                return solver.get_board_html(), solver.get_stats_html(), ""
            try:
                parts = cell_data.split(',')
                if len(parts) >= 3:
                    row_idx = int(parts[0])
                    col_idx = int(parts[1])
                    result = parts[2]
                    # Size is auto-detected for SINK, no need to require it
                    return solver.shoot_cell(row_idx + 1, col_idx, result, None)
            except:
                pass
            return solver.get_board_html(), solver.get_stats_html(), ""
        
        cell_shoot_input.change(fn=shoot_from_click, inputs=[cell_shoot_input], outputs=[board_html, stats_html, result_display])
        shoot_btn.click(fn=shoot_handler, inputs=[row_input, col_input, result_input], outputs=[board_html, stats_html, result_display])
        refresh_btn.click(fn=solver.refresh_board, outputs=[board_html, stats_html])
        undo_btn.click(fn=solver.undo_shot, outputs=[board_html, stats_html, result_display])
        reset_btn.click(fn=solver.reset_game, outputs=[board_html, stats_html, result_display])
    
    return demo


if __name__ == "__main__":
    import sys
    
    samples_per_batch = 500
    spacing = 10
    board_type = "10x10"
    
    for arg in sys.argv[1:]:
        if arg in ["5x5", "7x7", "10x10"]:
            board_type = arg
        else:
            try:
                samples_per_batch = int(arg)
            except ValueError:
                pass
    
    if board_type == "5x5":
        config = GameConfig(grid_width=5, grid_height=5, ship_sizes=[2, 1, 1])
    elif board_type == "7x7":
        config = GameConfig(grid_width=7, grid_height=7, ship_sizes=[3, 2, 2, 1, 1, 1])
    else:
        config = GameConfig(grid_width=10, grid_height=10, ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1])
    
    print(f"Board: {board_type}")
    print(f"Samples per batch: {samples_per_batch}")
    
    demo = create_interface(config, samples_per_batch=samples_per_batch, spacing=spacing)
    print("\nStarting at http://localhost:7862")
    demo.launch(share=False, server_name="0.0.0.0", server_port=7862, show_error=True)
