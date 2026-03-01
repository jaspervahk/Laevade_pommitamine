"""Test runner for evaluating bot performance."""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import statistics
from collections import Counter
from tqdm import tqdm

from .config import GameConfig
from .game import Game, GameRecord


@dataclass
class TestResults:
    """Results from running multiple test games."""
    config: GameConfig
    num_games: int
    shots_per_game: List[int]
    records: List[GameRecord]
    
    @property
    def average_shots(self) -> float:
        """Average shots to win."""
        return statistics.mean(self.shots_per_game)
    
    @property
    def median_shots(self) -> float:
        """Median shots to win."""
        return statistics.median(self.shots_per_game)
    
    @property
    def std_shots(self) -> float:
        """Standard deviation of shots."""
        if len(self.shots_per_game) < 2:
            return 0.0
        return statistics.stdev(self.shots_per_game)
    
    @property
    def min_shots(self) -> int:
        """Minimum shots to win."""
        return min(self.shots_per_game)
    
    @property
    def max_shots(self) -> int:
        """Maximum shots to win."""
        return max(self.shots_per_game)
    
    @property
    def shot_distribution(self) -> Dict[int, int]:
        """Distribution of shots (shots -> count)."""
        return dict(Counter(self.shots_per_game))
    
    @property
    def win_rate(self) -> float:
        """Proportion of games won (should be 1.0)."""
        return sum(1 for r in self.records if r.is_won) / len(self.records)
    
    def percentile(self, p: float) -> float:
        """Get p-th percentile of shots."""
        sorted_shots = sorted(self.shots_per_game)
        k = (len(sorted_shots) - 1) * (p / 100)
        f = int(k)
        c = f + 1 if f + 1 < len(sorted_shots) else f
        return sorted_shots[f] + (k - f) * (sorted_shots[c] - sorted_shots[f])
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = []
        lines.append("=" * 50)
        lines.append("TEST RESULTS SUMMARY")
        lines.append("=" * 50)
        lines.append(f"Configuration:")
        lines.append(f"  Board: {self.config.grid_width}x{self.config.grid_height}")
        lines.append(f"  Ships: {self.config.ship_sizes}")
        lines.append(f"  Samples per turn: {self.config.num_samples}")
        lines.append(f"")
        lines.append(f"Games played: {self.num_games}")
        lines.append(f"Win rate: {self.win_rate * 100:.1f}%")
        lines.append(f"")
        lines.append(f"Shots to win:")
        lines.append(f"  Average: {self.average_shots:.2f}")
        lines.append(f"  Median: {self.median_shots:.1f}")
        lines.append(f"  Std Dev: {self.std_shots:.2f}")
        lines.append(f"  Min: {self.min_shots}")
        lines.append(f"  Max: {self.max_shots}")
        lines.append(f"  25th percentile: {self.percentile(25):.1f}")
        lines.append(f"  75th percentile: {self.percentile(75):.1f}")
        lines.append(f"  90th percentile: {self.percentile(90):.1f}")
        lines.append("=" * 50)
        
        return "\n".join(lines)
    
    def histogram(self, width: int = 50) -> str:
        """Generate ASCII histogram of shot distribution."""
        dist = self.shot_distribution
        if not dist:
            return "No data"
        
        min_shots = min(dist.keys())
        max_shots = max(dist.keys())
        max_count = max(dist.values())
        
        lines = []
        lines.append(f"Shot Distribution (n={self.num_games})")
        lines.append("-" * (width + 15))
        
        for shots in range(min_shots, max_shots + 1):
            count = dist.get(shots, 0)
            bar_len = int(count / max_count * width) if max_count > 0 else 0
            bar = "█" * bar_len
            lines.append(f"{shots:3d} | {bar} {count}")
        
        lines.append("-" * (width + 15))
        
        return "\n".join(lines)


class TestRunner:
    """Runs test games and collects statistics."""
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.game = Game(config)
    
    def run(
        self, 
        num_games: int = 100,
        show_progress: bool = True,
        store_records: bool = True
    ) -> TestResults:
        """Run multiple test games.
        
        Args:
            num_games: Number of games to run.
            show_progress: Show progress bar.
            store_records: Keep full game records (uses more memory).
            
        Returns:
            TestResults with statistics.
        """
        shots_per_game = []
        records = []
        
        iterator = range(num_games)
        if show_progress:
            iterator = tqdm(iterator, desc="Running games")
        
        for _ in iterator:
            record = self.game.play()
            shots_per_game.append(record.num_shots)
            if store_records:
                records.append(record)
        
        return TestResults(
            config=self.config,
            num_games=num_games,
            shots_per_game=shots_per_game,
            records=records
        )
    
    def run_comparison(
        self,
        num_games: int = 100,
        sample_counts: List[int] = None,
        show_progress: bool = True
    ) -> Dict[int, TestResults]:
        """Run tests with different sample counts to compare.
        
        Args:
            num_games: Games per sample count.
            sample_counts: List of sample counts to test.
            
        Returns:
            Dict mapping sample count to results.
        """
        if sample_counts is None:
            sample_counts = [10, 50, 100, 200, 500]
        
        results = {}
        
        for count in sample_counts:
            print(f"\nTesting with {count} samples...")
            config = GameConfig(
                grid_width=self.config.grid_width,
                grid_height=self.config.grid_height,
                ship_sizes=self.config.ship_sizes,
                num_samples=count
            )
            runner = TestRunner(config)
            results[count] = runner.run(num_games, show_progress, store_records=False)
        
        return results
    
    @staticmethod
    def print_comparison(results: Dict[int, TestResults]):
        """Print comparison of results with different sample counts."""
        print("\n" + "=" * 60)
        print("SAMPLE COUNT COMPARISON")
        print("=" * 60)
        print(f"{'Samples':>10} | {'Avg Shots':>10} | {'Std Dev':>10} | {'Median':>10}")
        print("-" * 60)
        
        for count in sorted(results.keys()):
            r = results[count]
            print(f"{count:>10} | {r.average_shots:>10.2f} | {r.std_shots:>10.2f} | {r.median_shots:>10.1f}")
        
        print("=" * 60)

