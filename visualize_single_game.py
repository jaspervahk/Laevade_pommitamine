"""
Visualize a single Battleship game played by the bot.
Shows the board state after each shot with color coding.
Outputs a PNG image showing all shots with turn numbers.
"""

import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import defaultdict
from battleship_bot_runner import GameBoard, GameSimulator, BattleshipBot
from battleship_bot.config import GameConfig


def create_png_visualization(board: GameBoard, shot_history: list, output_path: str = "battleship_game.png"):
    """Create a PNG visualization of the game showing all shots with turn numbers.
    
    Args:
        board: The game board
        shot_history: List of (move_num, cell, result) tuples
        output_path: Path to save the PNG
    """
    width = board.width
    height = board.height
    
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(-0.5, height - 0.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()  # Row 0 at top
    
    # Draw grid
    for r in range(height + 1):
        ax.axhline(r - 0.5, color='gray', linewidth=0.5)
    for c in range(width + 1):
        ax.axvline(c - 0.5, color='gray', linewidth=0.5)
    
    # Color mapping
    color_map = {
        'miss': '#87CEEB',  # Light blue
        'hit': '#FFA500',   # Orange
        'sink': '#FF4500'   # Red-orange
    }
    
    # Draw each shot
    for move_num, cell, result in shot_history:
        r, c = cell
        color = color_map.get(result, 'gray')
        
        # Draw cell background
        rect = patches.Rectangle(
            (c - 0.5, r - 0.5), 1, 1,
            linewidth=1, edgecolor='black', facecolor=color, alpha=0.7
        )
        ax.add_patch(rect)
        
        # Add turn number
        ax.text(c, r, str(move_num), ha='center', va='center', 
                fontsize=10, fontweight='bold', color='black')
    
    # Add column labels (A-J)
    for c in range(width):
        ax.text(c, -0.8, chr(65 + c), ha='center', va='center', 
                fontsize=12, fontweight='bold')
    
    # Add row labels (1-10)
    for r in range(height):
        ax.text(-0.8, r, str(r + 1), ha='center', va='center', 
                fontsize=12, fontweight='bold')
    
    # Add legend
    legend_elements = [
        patches.Patch(facecolor=color_map['miss'], label='Miss', alpha=0.7),
        patches.Patch(facecolor=color_map['hit'], label='Hit', alpha=0.7),
        patches.Patch(facecolor=color_map['sink'], label='Sink', alpha=0.7),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    # Title
    ax.set_title(f'Battleship Game - {len(shot_history)} moves', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Remove axes
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nVisualization saved to: {output_path}")


def visualize_board(board: GameBoard, bot: BattleshipBot, move_num: int, show_ships: bool = False) -> str:
    """Create a visual representation of the board state.
    
    Args:
        board: The actual game board
        bot: The bot's state
        move_num: Current move number
        show_ships: If True, reveal all ships (for final board)
    """
    width = board.width
    height = board.height
    
    # Create grid - show what bot knows
    grid = [['.' for _ in range(width)] for _ in range(height)]
    
    # Mark shots (bot's knowledge)
    for (r, c), result in bot.shots.items():
        if result == 'miss':
            grid[r][c] = 'M'  # Miss
        elif result == 'hit':
            grid[r][c] = 'H'  # Hit
        elif result == 'sink':
            grid[r][c] = 'S'  # Sunk
    
    # If showing ships, mark unshot ship cells
    if show_ships:
        for ship in board.ships:
            for r, c in ship.cells:
                if (r, c) not in bot.shots:
                    grid[r][c] = 'X'  # Ship not yet hit
    
    # Build output
    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"MOVE {move_num}")
    lines.append(f"{'='*60}")
    
    # Header
    lines.append("   " + " ".join(chr(65 + c) for c in range(width)))
    
    # Rows
    for r in range(height):
        row_str = f"{r+1:2} "
        for c in range(width):
            cell = grid[r][c]
            if cell == 'M':
                row_str += "M "  # Miss
            elif cell == 'H':
                row_str += "H "  # Hit
            elif cell == 'S':
                row_str += "S "  # Sunk
            elif cell == 'X':
                row_str += "X "  # Ship (only shown if show_ships=True)
            else:
                row_str += ". "  # Empty/unknown
        lines.append(row_str)
    
    # Statistics
    lines.append(f"\nShots taken: {len(bot.shots)}")
    lines.append(f"Ships sunk: {len(bot.sunk_sizes)} ({sorted(bot.sunk_sizes)})")
    lines.append(f"Remaining ships: {sorted(bot.remaining_sizes)}")
    
    return "\n".join(lines)


def play_and_visualize_game(seed: int = None) -> None:
    """Play a single game and visualize each move."""
    config = GameConfig(
        grid_width=10,
        grid_height=10,
        ship_sizes=[4, 3, 3, 2, 2, 2, 1, 1, 1, 1]
    )
    
    # Generate random board
    rng = random.Random(seed)
    board = GameBoard.generate_random(
        config.grid_width,
        config.grid_height,
        config.ship_sizes,
        rng
    )
    
    print("="*60)
    print("BATTLESHIP BOT GAME VISUALIZATION")
    print("="*60)
    print(f"Board: {config.grid_width}x{config.grid_height}")
    print(f"Fleet: {config.ship_sizes}")
    print(f"Target samples per move: 1000")
    print(f"Seed: {seed if seed is not None else 'random'}")
    print()
    
    # Create bot and simulator
    # Use 1000 samples as requested
    bot = BattleshipBot(config, target_samples=1000, seed=seed, verbose=True)
    
    # Track game state
    hits_per_ship: dict[int, set] = defaultdict(set)
    move_num = 0
    shot_history = []  # List of (move_num, cell, result) tuples
    cell_to_move = {}  # Track first move number for each cell
    
    # Play game
    while not bot.is_game_over():
        move_num += 1
        
        # Choose shot
        cell = bot.choose_shot()
        r, c = cell
        
        # Determine result
        if not board.is_cell_occupied(cell):
            result = 'miss'
            sunk_size = None
            sunk_cells = None
        else:
            ship = board.get_ship_at(cell)
            ship_idx = board.cell_to_ship[cell]
            
            hits_per_ship[ship_idx].add(cell)
            
            # Check if ship is sunk
            if hits_per_ship[ship_idx] == ship.cells:
                result = 'sink'
                sunk_size = ship.size
                sunk_cells = ship.cells
                ship.is_sunk = True
            else:
                result = 'hit'
                sunk_size = None
                sunk_cells = None
        
        # Track when each cell was first shot
        if cell not in cell_to_move:
            cell_to_move[cell] = move_num
        
        # Record result (this will mark all sunk ship cells as 'sink')
        bot.record_result(cell, result, sunk_size, sunk_cells)
        
        # If ship just sunk, track all its cells with the current move number
        if result == 'sink' and sunk_cells:
            for sunk_cell in sunk_cells:
                if sunk_cell not in cell_to_move:
                    cell_to_move[sunk_cell] = move_num
        
        # Show progress
        print(f"Move {move_num}: Shot {r+1}{chr(65+c)} → {result.upper()}", end="")
        if result == 'sink':
            print(f" (Ship size {sunk_size} sunk)")
        else:
            print()
    
    # Final summary
    print("\n" + "="*60)
    print("GAME OVER!")
    print("="*60)
    print(f"Total moves: {move_num}")
    print(f"Total shots: {len(bot.shots)}")
    print(f"All ships sunk: {sorted(bot.sunk_sizes)}")
    print()
    
    # Build final shot history from bot.shots (includes all sunk cells)
    # Use cell_to_move to get turn numbers, bot.shots for final results
    final_shot_history = []
    for cell, result in bot.shots.items():
        move = cell_to_move.get(cell, move_num)  # Use tracked move, or last move if not found
        final_shot_history.append((move, cell, result))
    
    # Sort by move number
    final_shot_history.sort(key=lambda x: x[0])
    
    # Create PNG visualization
    output_file = f"battleship_game_seed_{seed if seed is not None else 'random'}.png"
    create_png_visualization(board, final_shot_history, output_file)


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
    play_and_visualize_game(seed=seed)
