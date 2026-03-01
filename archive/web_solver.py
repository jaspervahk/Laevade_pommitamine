"""Web-based Interactive Battleship Solver using Gradio."""

import gradio as gr
from typing import Tuple
from battleship_bot import GameConfig
from interactive_solver import (
    InteractiveSolver, ShotResult, 
    calculate_probabilities
)

class WebSolver:
    """Web-based interactive solver."""
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.solver = InteractiveSolver(config)
        self.solver.initialize()
        self.last_clicked_cell = None
    
    def get_board_html(self) -> str:
        """Generate HTML for the board with probabilities."""
        probabilities = calculate_probabilities(
            self.solver.consistent_placements,
            self.config,
            self.solver.state.shots.keys()
        )
        
        # Find min and max probabilities for normalization
        prob_values = [prob for prob in probabilities.values() if prob > 0]
        if prob_values:
            min_prob = 0.0  # Always start from 0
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
        
        # Header row
        html += '<tr><th class="battleship-header" style="width: 50px;"></th>'
        for c in range(self.config.grid_width):
            html += f'<th class="battleship-header">{chr(65+c)}</th>'
        html += '</tr>'
        
        # Data rows
        for r in range(self.config.grid_height):
            html += f'<tr><th class="battleship-header">{r+1}</th>'
            for c in range(self.config.grid_width):
                cell = (r, c)
                prob = probabilities.get(cell, 0.0)
                
                # Determine cell content and styling
                if cell in self.solver.state.shots:
                    result = self.solver.state.shots[cell]
                    if result == ShotResult.MISS:
                        content = 'MISS'
                        bg_color = '#4a90e2'  # Blue - distinct from unchecked cells
                        text_color = '#fff'
                        css_class = 'shot'
                    elif result == ShotResult.HIT:
                        content = 'HIT'
                        bg_color = '#f5a623'  # Orange/yellow - distinct color
                        text_color = '#000'
                        css_class = 'shot'
                    elif result == ShotResult.SINK:
                        content = 'SUNK'
                        bg_color = '#7b68ee'  # Purple/violet - distinct from hit and unchecked
                        text_color = '#fff'
                        css_class = 'shot'
                    data_row = -1
                    data_col = -1
                else:
                    # White to red gradient based on probability, normalized to current range
                    # Normalize probability to [0, 1] based on current min/max on board
                    if prob_range > 0:
                        normalized_prob = (prob - min_prob) / prob_range
                    else:
                        normalized_prob = 0.0
                    
                    # Clamp to [0, 1]
                    normalized_prob = max(0.0, min(1.0, normalized_prob))
                    
                    # Interpolate from white (low) to red (high)
                    # normalized_prob = 0.0 -> white (#ffffff), 1.0 -> red (#ff0000)
                    r_color = int(255 - normalized_prob * 255)  # 255 -> 0
                    g_color = int(255 - normalized_prob * 255)  # 255 -> 0
                    b_color = int(255 - normalized_prob * 255)  # 255 -> 0
                    
                    # Use black text for light backgrounds, white for dark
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
        
        # Result selector popup (no script tags - JS is injected via Gradio)
        html += '''
        <div id="resultSelector" class="result-selector" style="display: none;">
            <div style="font-weight: bold; margin-bottom: 8px;">Select Result:</div>
            <button class="miss-btn" id="missBtn">MISS</button>
            <button class="hit-btn" id="hitBtn">HIT</button>
            <button class="sink-btn" id="sinkBtn">SINK</button>
            <button id="cancelBtn" style="margin-top: 8px; background: #ccc;">Cancel</button>
        </div>
        <!--
        // Use event delegation for cell clicks
        document.addEventListener('DOMContentLoaded', function() {
            setupCellClickHandlers();
        });
        
        // Also set up immediately if DOM is already loaded
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', setupCellClickHandlers);
        } else {
            setupCellClickHandlers();
        }
        
        function setupCellClickHandlers() {
            // Use event delegation on the board
            const board = document.querySelector('.battleship-board');
            if (board) {
                board.addEventListener('click', function(event) {
                    const cell = event.target.closest('.clickable-cell');
                    if (cell && !cell.classList.contains('shot')) {
                        const row = parseInt(cell.getAttribute('data-row'));
                        const col = parseInt(cell.getAttribute('data-col'));
                        if (!isNaN(row) && !isNaN(col)) {
                            showResultSelector(event, row, col);
                        }
                    }
                });
            }
        }
        
        let selectedCell = null;
        let selectedRow = null;
        let selectedCol = null;
        
        function showResultSelector(event, row, col) {
            // Don't show selector for already-shot cells
            const cell = document.getElementById('cell_' + row + '_' + col);
            if (cell && cell.classList.contains('shot')) {
                return;
            }
            
            // Hide any existing selector
            hideResultSelector();
            
            selectedRow = row;
            selectedCol = col;
            selectedCell = cell;
            
            // Show selector near the clicked cell
            const selector = document.getElementById('resultSelector');
            selector.style.display = 'block';
            
            // Position selector near the cell
            const rect = cell.getBoundingClientRect();
            const boardRect = document.querySelector('.battleship-board').getBoundingClientRect();
            selector.style.left = (rect.left - boardRect.left + rect.width / 2 - 60) + 'px';
            selector.style.top = (rect.bottom - boardRect.top + 10) + 'px';
            
            // Highlight the cell
            cell.style.border = '4px solid #00ff00';
            cell.style.zIndex = '100';
        }
        
        function hideResultSelector() {
            document.getElementById('resultSelector').style.display = 'none';
            if (selectedCell) {
                selectedCell.style.border = '2px solid #333';
                selectedCell.style.zIndex = '';
            }
            selectedCell = null;
            selectedRow = null;
            selectedCol = null;
        }
        
        function shootCell(result) {
            if (selectedRow !== null && selectedCol !== null) {
                const value = selectedRow + ',' + selectedCol + ',' + result;
                
                // Try multiple methods to trigger Gradio update
                // Method 1: Find by ID
                let hiddenInput = document.getElementById('hidden_shoot_input');
                
                // Method 2: Find by data-testid or other Gradio attributes
                if (!hiddenInput) {
                    hiddenInput = document.querySelector('input[data-testid*="hidden"], input[aria-label*="hidden"]');
                }
                
                // Method 3: Find all text inputs and check for hidden ones
                if (!hiddenInput) {
                    const allInputs = Array.from(document.querySelectorAll('input'));
                    for (let inp of allInputs) {
                        if (inp.type === 'text' || inp.type === '') {
                            const style = window.getComputedStyle(inp);
                            if (style.display === 'none' || style.visibility === 'hidden') {
                                hiddenInput = inp;
                                break;
                            }
                        }
                    }
                }
                
                if (hiddenInput) {
                    // Set value
                    hiddenInput.value = value;
                    
                    // Trigger events that Gradio listens to
                    ['input', 'change', 'blur', 'keyup'].forEach(eventType => {
                        const evt = new Event(eventType, { bubbles: true, cancelable: true });
                        hiddenInput.dispatchEvent(evt);
                    });
                    
                    // Also try setting value property directly and triggering
                    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(hiddenInput, value);
                    hiddenInput.dispatchEvent(new Event('input', { bubbles: true }));
                    
                    console.log('Shot triggered:', value);
                } else {
                    console.error('Could not find hidden input. Available inputs:', document.querySelectorAll('input'));
                    // Fallback: Update form fields and click shoot button
                    updateFormAndShoot(selectedRow, selectedCol, result);
                }
                hideResultSelector();
            }
        }
        
        function updateFormAndShoot(row, col, result) {
            // Fallback method: update form inputs and click shoot button
            const rowInputs = document.querySelectorAll('input[type="number"]');
            const selects = document.querySelectorAll('select');
            const buttons = document.querySelectorAll('button');
            
            // Find row input
            for (let inp of rowInputs) {
                if (inp.getAttribute('aria-label') && inp.getAttribute('aria-label').includes('Row')) {
                    inp.value = row + 1;
                    inp.dispatchEvent(new Event('input', { bubbles: true }));
                    break;
                }
            }
            
            // Find column select
            const colChar = String.fromCharCode(65 + col);
            for (let sel of selects) {
                if (sel.getAttribute('aria-label') && sel.getAttribute('aria-label').includes('Column')) {
                    sel.value = colChar;
                    sel.dispatchEvent(new Event('change', { bubbles: true }));
                    break;
                }
            }
            
            // Find result select
            for (let sel of selects) {
                if (sel.getAttribute('aria-label') && sel.getAttribute('aria-label').includes('Result')) {
                    sel.value = result;
                    sel.dispatchEvent(new Event('change', { bubbles: true }));
                    break;
                }
            }
            
            // Find and click shoot button
            for (let btn of buttons) {
                if (btn.textContent.includes('Shoot') || btn.getAttribute('aria-label')?.includes('Shoot')) {
                    setTimeout(() => btn.click(), 100);
                    break;
                }
            }
        }
        
        // Hide selector when clicking outside
        document.addEventListener('click', function(event) {
            const selector = document.getElementById('resultSelector');
            if (selector && !selector.contains(event.target) && 
                !event.target.classList.contains('battleship-cell') &&
                !event.target.closest('.battleship-cell')) {
                hideResultSelector();
            }
        });
        
        Script removed - JavaScript is injected via Gradio's js parameter
        -->
        '''
        
        return html
    
    def get_stats_html(self) -> str:
        """Generate HTML for statistics."""
        stats = []
        stats.append(f"<h3>📊 Statistics</h3>")
        stats.append(f"<p><b>Consistent placements:</b> {len(self.solver.consistent_placements):,}</p>")
        stats.append(f"<p><b>Remaining ships:</b> {self.solver.state.remaining_sizes}</p>")
        
        if self.solver.state.unsunk_hits:
            stats.append(f"<p><b>Unsunk hits:</b> {len(self.solver.state.unsunk_hits)}</p>")
        if self.solver.state.sunk_ships:
            stats.append(f"<p><b>Sunk ships:</b> {len(self.solver.state.sunk_ships)}</p>")
        
        # Top shots
        best = self.solver.get_best_shots(5)
        if best:
            stats.append("<h4>🎯 Top Shots</h4>")
            stats.append("<ul>")
            for (r, c), prob in best:
                stats.append(f"<li><b>{r+1}{chr(65+c)}</b>: {prob:.4f} ({prob*100:.2f}%)</li>")
            stats.append("</ul>")
        
        return "".join(stats)
    
    def shoot_cell(self, row: int, col: int, result: str) -> Tuple[str, str, str]:
        """Shoot a cell and return updated board, stats, and message."""
        if row < 1 or row > self.config.grid_height or col < 0 or col >= self.config.grid_width:
            return self.get_board_html(), self.get_stats_html(), "❌ Invalid cell!"
        
        row_idx = row - 1
        
        # Convert result string to ShotResult
        result_map = {
            "miss": ShotResult.MISS,
            "hit": ShotResult.HIT,
            "sink": ShotResult.SINK
        }
        
        if result.lower() not in result_map:
            return self.get_board_html(), self.get_stats_html(), "❌ Invalid result! Use: miss, hit, or sink"
        
        shot_result = result_map[result.lower()]
        success = self.solver.shoot(row_idx, col, shot_result)
        
        if not success:
            return self.get_board_html(), self.get_stats_html(), f"❌ Cell ({row}, {chr(65+col)}) already shot!"
        
        msg = f"✅ Shot recorded: {row}{chr(65+col)} = {result.upper()}"
        return self.get_board_html(), self.get_stats_html(), msg
    
    def undo_shot(self) -> Tuple[str, str, str]:
        """Undo last shot."""
        success = self.solver.undo()
        if not success:
            return self.get_board_html(), self.get_stats_html(), "⚠️ Nothing to undo!"
        return self.get_board_html(), self.get_stats_html(), "↶ Undone!"
    
    def reset_game(self) -> Tuple[str, str, str]:
        """Reset the game."""
        self.solver = InteractiveSolver(self.config)
        self.solver.initialize()
        return self.get_board_html(), self.get_stats_html(), "🔄 Game reset!"


def create_interface(config: GameConfig):
    """Create Gradio interface."""
    solver = WebSolver(config)
    
    # JavaScript for cell click handling - uses event delegation on document level
    js_code = """
    () => {
        // Global state for cell selection
        window.battleshipSelectedCell = null;
        window.battleshipSelectedRow = null;
        window.battleshipSelectedCol = null;
        
        // Use document-level event delegation - this persists across DOM updates
        if (!window.battleshipDocumentHandlerSet) {
            window.battleshipDocumentHandlerSet = true;
            
            // Click handler for cells - uses event delegation
            document.addEventListener('click', function(event) {
                // Check if clicked on a cell
                const cell = event.target.closest('.clickable-cell');
                const resultSelector = document.getElementById('resultSelector');
                
                if (cell && !cell.classList.contains('shot') && resultSelector) {
                    const row = parseInt(cell.getAttribute('data-row'));
                    const col = parseInt(cell.getAttribute('data-col'));
                    
                    if (!isNaN(row) && !isNaN(col)) {
                        // Hide any existing selector and reset previous cell
                        resultSelector.style.display = 'none';
                        if (window.battleshipSelectedCell && window.battleshipSelectedCell !== cell) {
                            try { window.battleshipSelectedCell.style.border = '2px solid #333'; } catch(e) {}
                        }
                        
                        window.battleshipSelectedRow = row;
                        window.battleshipSelectedCol = col;
                        window.battleshipSelectedCell = cell;
                        
                        // Show and position selector
                        resultSelector.style.display = 'block';
                        const rect = cell.getBoundingClientRect();
                        resultSelector.style.position = 'fixed';
                        resultSelector.style.left = Math.max(10, rect.left + rect.width/2 - 60) + 'px';
                        resultSelector.style.top = (rect.bottom + 10) + 'px';
                        resultSelector.style.zIndex = '9999';
                        
                        // Highlight cell
                        cell.style.border = '4px solid #00ff00';
                        
                        event.stopPropagation();
                        return;
                    }
                }
                
                // Check if clicked on result buttons
                const id = event.target.id;
                if (id === 'missBtn' || id === 'hitBtn' || id === 'sinkBtn') {
                    const result = id.replace('Btn', '');
                    if (window.battleshipSelectedRow !== null && window.battleshipSelectedCol !== null) {
                        // Find the hidden input element by looking for the Gradio textbox with elem_id
                        const hiddenContainer = document.getElementById('hidden_shoot_input');
                        let hiddenInput = null;
                        
                        if (hiddenContainer) {
                            // Gradio wraps inputs in a container - find the actual input or textarea
                            hiddenInput = hiddenContainer.querySelector('input, textarea');
                        }
                        
                        // If not found, try looking for input with the placeholder or by scanning
                        if (!hiddenInput) {
                            hiddenInput = document.querySelector('#hidden_shoot_input input');
                        }
                        if (!hiddenInput) {
                            hiddenInput = document.querySelector('[data-testid="textbox"] input');
                        }
                        
                        if (hiddenInput) {
                            const value = window.battleshipSelectedRow + ',' + window.battleshipSelectedCol + ',' + result;
                            console.log('Setting hidden input to:', value, 'Element:', hiddenInput.tagName);
                            
                            // Determine if it's an input or textarea and use appropriate setter
                            try {
                                if (hiddenInput.tagName === 'TEXTAREA') {
                                    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
                                    setter.call(hiddenInput, value);
                                } else {
                                    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                                    setter.call(hiddenInput, value);
                                }
                            } catch(e) {
                                // Fallback: just set value directly
                                hiddenInput.value = value;
                            }
                            
                            // Dispatch multiple events to trigger Gradio
                            hiddenInput.dispatchEvent(new Event('input', {bubbles: true}));
                            hiddenInput.dispatchEvent(new Event('change', {bubbles: true}));
                            
                            // Also try blur to trigger change
                            setTimeout(() => {
                                hiddenInput.dispatchEvent(new Event('blur', {bubbles: true}));
                            }, 50);
                        } else {
                            console.error('Could not find hidden input');
                        }
                    }
                    
                    // Hide selector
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
                
                // Cancel button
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
            }, true); // Use capture phase
            
            console.log('Battleship document-level handlers set up!');
        }
    }
    """
    
    with gr.Blocks(title="Battleship Solver", theme=gr.themes.Soft(), js=js_code) as demo:
        gr.Markdown(f"""
        # 🎯 Interactive Battleship Solver
        
        **Board:** {config.grid_width}x{config.grid_height} | **Ships:** {config.ship_sizes}
        
        **Click on any cell** in the board below to shoot it! A popup will appear to select the result (miss/hit/sink).
        """)
        
        # Hidden input for cell clicks with result - use elem_id for JS access
        # We'll hide it with CSS but keep it in DOM
        with gr.Row(visible=False):
            cell_shoot_input = gr.Textbox(
                value="", 
                label="",
                interactive=True,
                elem_id="hidden_shoot_input"
            )
        
        with gr.Row():
            with gr.Column(scale=3):
                board_html = gr.HTML(value=solver.get_board_html(), label="Board")
            with gr.Column(scale=1):
                stats_html = gr.HTML(value=solver.get_stats_html(), label="Statistics")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🎯 Shoot a Cell")
                with gr.Row():
                    row_input = gr.Number(
                        label="Row", 
                        value=1, 
                        minimum=1, 
                        maximum=config.grid_height, 
                        step=1,
                        precision=0
                    )
                    col_input = gr.Dropdown(
                        choices=[chr(65+i) for i in range(config.grid_width)],
                        label="Column",
                        value="A"
                    )
                    result_input = gr.Dropdown(
                        choices=["miss", "hit", "sink"],
                        label="Result",
                        value="miss"
                    )
                
                with gr.Row():
                    shoot_btn = gr.Button("🎯 Shoot", variant="primary", size="lg")
                    undo_btn = gr.Button("↶ Undo", variant="secondary")
                    reset_btn = gr.Button("🔄 Reset", variant="stop")
                
                result_display = gr.Markdown("Ready to play!")
        
        gr.Markdown("""
        ### 📖 Instructions
        - **Click cells** on the board or use the form above to shoot
        - **Result options:**
          - `miss`: No ship at this location (blue)
          - `hit`: Ship hit but not sunk (orange/yellow)
          - `sink`: Ship sunk (purple)
        - **Probabilities** update in real-time based on consistent placements
        - **Color coding for unchecked squares:** 
          - White = Low probability
          - Pink/Red = High probability (gradient from white to red)
        """)
        
        # Event handlers
        def shoot_handler(row, col_char, result):
            col_idx = ord(col_char) - ord('A')
            return solver.shoot_cell(int(row), col_idx, result)
        
        def shoot_from_click(cell_data):
            """Handle shooting from cell click."""
            if not cell_data or cell_data == "":
                return solver.get_board_html(), solver.get_stats_html(), ""
            try:
                parts = cell_data.split(',')
                if len(parts) == 3:
                    row_idx = int(parts[0])
                    col_idx = int(parts[1])
                    result = parts[2]
                    return solver.shoot_cell(row_idx + 1, col_idx, result)
            except:
                pass
            return solver.get_board_html(), solver.get_stats_html(), ""
        
        # Handle cell click with result
        cell_shoot_input.change(
            fn=shoot_from_click,
            inputs=[cell_shoot_input],
            outputs=[board_html, stats_html, result_display]
        )
        
        shoot_btn.click(
            fn=shoot_handler,
            inputs=[row_input, col_input, result_input],
            outputs=[board_html, stats_html, result_display]
        )
        
        undo_btn.click(
            fn=solver.undo_shot,
            outputs=[board_html, stats_html, result_display]
        )
        
        reset_btn.click(
            fn=solver.reset_game,
            outputs=[board_html, stats_html, result_display]
        )
    
    return demo


if __name__ == "__main__":
    import sys
    
    # Default to 7x7
    if len(sys.argv) > 1 and sys.argv[1] == "5x5":
        config = GameConfig(
            grid_width=5,
            grid_height=5,
            ship_sizes=[2, 1, 1]
        )
        print("Using 5x5 board configuration")
    else:
        config = GameConfig(
            grid_width=7,
            grid_height=7,
            ship_sizes=[3, 2, 2, 1, 1, 1]
        )
        print("Using 7x7 board configuration (default)")
        print("Run with 'python3 web_solver.py 5x5' for 5x5 board")
    
    demo = create_interface(config)
    print("\n" + "=" * 70)
    print("Starting web server...")
    print("=" * 70)
    print("\nThe web interface will open in your browser.")
    print("If it doesn't, navigate to: http://localhost:7861")
    print("\nPress Ctrl+C to stop the server.")
    print("=" * 70 + "\n")
    demo.launch(share=False, server_name="0.0.0.0", server_port=7861, show_error=True)
