"""PNG visualization for Battleship games using matplotlib."""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

from .config import GameConfig
from .board import Board, Ship
from .game import GameRecord
from .game_state import ShotResult
from .test_runner import TestResults


class PNGVisualizer:
    """Creates PNG visualizations of Battleship games."""
    
    # Color scheme matching the reference image
    COLORS = {
        'miss': '#E0E0E0',  # Light gray
        'hit': '#FFD700',   # Yellow
        'sunk': '#FF8C00',  # Orange
        'sunk_border': '#FF0000',  # Red border for sunk
        'water': '#B0E0E6',  # Light blue for water
        'grid': '#808080',   # Gray grid lines
        'text': '#000000',   # Black text
    }
    
    # Ship colors (different colors for each ship)
    SHIP_COLORS = [
        '#FF8C00',  # Orange
        '#9370DB',  # Purple
        '#4169E1',  # Blue
        '#32CD32',  # Green
        '#FF1493',  # Pink
        '#00CED1',  # Dark turquoise
    ]
    
    def __init__(self, config: GameConfig):
        self.config = config
    
    def visualize_game(
        self, 
        record: GameRecord, 
        episode_num: int = 0,
        game_num: int = 1,
        output_path: Optional[str] = None
    ) -> str:
        """Create a PNG visualization of a game.
        
        Args:
            record: Game record to visualize.
            episode_num: Episode/training number (for title).
            game_num: Game number (for title).
            output_path: Path to save PNG. If None, generates filename.
            
        Returns:
            Path to saved PNG file.
        """
        if output_path is None:
            output_path = f"gameplay_ep{episode_num}_game{game_num}.png"
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        # Left grid: Ship Positions
        self._draw_ship_positions(ax1, record.board)
        
        # Right grid: Shot Sequence
        self._draw_shot_sequence(ax2, record)
        
        # Title
        title = f"Episode {episode_num} - Game {game_num} ({record.num_shots} shots)"
        fig.suptitle(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def _draw_ship_positions(self, ax, board: Board):
        """Draw the ship positions grid."""
        ax.set_title("Ship Positions", fontsize=12, fontweight='bold')
        ax.set_xlim(-0.5, self.config.grid_width - 0.5)
        ax.set_ylim(-0.5, self.config.grid_height - 0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # So row 0 is at top
        
        # Draw grid
        for i in range(self.config.grid_width + 1):
            ax.axvline(i - 0.5, color=self.COLORS['grid'], linewidth=0.5)
        for i in range(self.config.grid_height + 1):
            ax.axhline(i - 0.5, color=self.COLORS['grid'], linewidth=0.5)
        
        # Draw ships with different colors
        for idx, ship in enumerate(board.ships):
            color = self.SHIP_COLORS[idx % len(self.SHIP_COLORS)]
            for r, c in ship.cells:
                rect = Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    facecolor=color,
                    edgecolor='black',
                    linewidth=2
                )
                ax.add_patch(rect)
                # Add ship number
                ax.text(c, r, str(ship.size), 
                       ha='center', va='center', 
                       fontsize=10, fontweight='bold')
        
        # Set axis labels
        ax.set_xticks(range(self.config.grid_width))
        ax.set_yticks(range(self.config.grid_height))
        ax.set_xlabel("Column", fontsize=10)
        ax.set_ylabel("Row", fontsize=10)
        ax.grid(False)
    
    def _draw_shot_sequence(self, ax, record: GameRecord):
        """Draw the shot sequence grid."""
        ax.set_title("Shot Sequence", fontsize=12, fontweight='bold')
        ax.set_xlim(-0.5, self.config.grid_width - 0.5)
        ax.set_ylim(-0.5, self.config.grid_height - 0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        
        # Draw grid
        for i in range(self.config.grid_width + 1):
            ax.axvline(i - 0.5, color=self.COLORS['grid'], linewidth=0.5)
        for i in range(self.config.grid_height + 1):
            ax.axhline(i - 0.5, color=self.COLORS['grid'], linewidth=0.5)
        
        # Track which cells are sunk (for red border)
        sunk_cells = set()
        for turn in record.turns:
            if turn.sunk_ship:
                sunk_cells.update(turn.sunk_ship.cells)
        
        # Draw shots
        for turn in record.turns:
            r, c = turn.shot
            
            # Determine color based on result
            if turn.result == ShotResult.MISS:
                color = self.COLORS['miss']
                border_color = self.COLORS['grid']
                border_width = 1
            elif turn.result == ShotResult.HIT:
                color = self.COLORS['hit']
                border_color = 'black'
                border_width = 1
            elif turn.result == ShotResult.SINK:
                color = self.COLORS['sunk']
                border_color = self.COLORS['sunk_border']
                border_width = 2
            
            rect = Rectangle(
                (c - 0.5, r - 0.5), 1, 1,
                facecolor=color,
                edgecolor=border_color,
                linewidth=border_width
            )
            ax.add_patch(rect)
            
            # Add shot number
            ax.text(c, r, str(turn.turn_number),
                   ha='center', va='center',
                   fontsize=9, fontweight='bold')
        
        # Set axis labels
        ax.set_xticks(range(self.config.grid_width))
        ax.set_yticks(range(self.config.grid_height))
        ax.set_xlabel("Column", fontsize=10)
        ax.set_ylabel("Row", fontsize=10)
        ax.grid(False)
        
        # Add legend
        legend_elements = [
            patches.Patch(facecolor=self.COLORS['miss'], edgecolor='black', label='Miss'),
            patches.Patch(facecolor=self.COLORS['hit'], edgecolor='black', label='Hit'),
            patches.Patch(facecolor=self.COLORS['sunk'], edgecolor=self.COLORS['sunk_border'], label='Sunk')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    def visualize_results(
        self,
        results: TestResults,
        output_path: Optional[str] = None
    ) -> str:
        """Create a PNG visualization of test results.
        
        Args:
            results: TestResults object.
            output_path: Path to save PNG. If None, generates filename.
            
        Returns:
            Path to saved PNG file.
        """
        if output_path is None:
            output_path = "test_results.png"
        
        fig = plt.figure(figsize=(14, 8))
        
        # Create grid layout
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # Top left: Summary statistics
        ax1 = fig.add_subplot(gs[0, 0])
        self._draw_summary_stats(ax1, results)
        
        # Top right: Histogram
        ax2 = fig.add_subplot(gs[0, 1])
        self._draw_histogram(ax2, results)
        
        # Bottom: Distribution details
        ax3 = fig.add_subplot(gs[1, :])
        self._draw_distribution_details(ax3, results)
        
        # Overall title
        title = f"Battleship Bot Test Results ({results.num_games} games)"
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def _draw_summary_stats(self, ax, results: TestResults):
        """Draw summary statistics."""
        ax.axis('off')
        
        stats_text = [
            "SUMMARY STATISTICS",
            "=" * 30,
            "",
            f"Board: {results.config.grid_width}x{results.config.grid_height}",
            f"Ships: {results.config.ship_sizes}",
            f"Samples per turn: {results.config.num_samples}",
            "",
            f"Games played: {results.num_games}",
            f"Win rate: {results.win_rate * 100:.1f}%",
            "",
            "Shots to win:",
            f"  Average: {results.average_shots:.2f}",
            f"  Median: {results.median_shots:.1f}",
            f"  Std Dev: {results.std_shots:.2f}",
            f"  Min: {results.min_shots}",
            f"  Max: {results.max_shots}",
            "",
            "Percentiles:",
            f"  25th: {results.percentile(25):.1f}",
            f"  75th: {results.percentile(75):.1f}",
            f"  90th: {results.percentile(90):.1f}",
        ]
        
        ax.text(0.1, 0.95, '\n'.join(stats_text),
               transform=ax.transAxes,
               fontsize=10,
               verticalalignment='top',
               fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    def _draw_histogram(self, ax, results: TestResults):
        """Draw histogram of shot distribution."""
        dist = results.shot_distribution
        shots = sorted(dist.keys())
        counts = [dist[s] for s in shots]
        
        bars = ax.bar(shots, counts, color='steelblue', edgecolor='black', linewidth=1)
        
        # Highlight average
        avg = results.average_shots
        ax.axvline(avg, color='red', linestyle='--', linewidth=2, label=f'Average: {avg:.2f}')
        
        ax.set_xlabel('Shots to Win', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Shot Distribution', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend()
        
        # Rotate x-axis labels if needed
        if len(shots) > 10:
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    def _draw_distribution_details(self, ax, results: TestResults):
        """Draw detailed distribution table."""
        ax.axis('off')
        
        dist = results.shot_distribution
        shots = sorted(dist.keys())
        
        # Create table data
        table_data = []
        for shot_count in shots:
            count = dist[shot_count]
            percentage = (count / results.num_games) * 100
            bar = '█' * int(count / max(dist.values()) * 50)
            table_data.append([shot_count, count, f"{percentage:.1f}%", bar])
        
        # Create table
        table = ax.table(
            cellText=table_data,
            colLabels=['Shots', 'Count', 'Percentage', 'Visual'],
            cellLoc='left',
            loc='center',
            colWidths=[0.1, 0.1, 0.1, 0.7]
        )
        
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        # Style header
        for i in range(4):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax.set_title('Detailed Distribution', fontsize=12, fontweight='bold', pad=20)

