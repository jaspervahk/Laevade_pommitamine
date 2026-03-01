"""Main entry point for the Battleship bot."""

import argparse
import random
from typing import Optional

from .config import GameConfig
from .game import Game
from .visualizer import GameVisualizer, print_game_quick
from .test_runner import TestRunner


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Battleship Bot - Near Nash Equilibrium Player"
    )
    
    # Mode selection
    subparsers = parser.add_subparsers(dest="mode", help="Mode to run")
    
    # Test mode
    test_parser = subparsers.add_parser("test", help="Run test games and show statistics")
    test_parser.add_argument(
        "-n", "--num-games", type=int, default=100,
        help="Number of games to run (default: 100)"
    )
    test_parser.add_argument(
        "--histogram", action="store_true",
        help="Show histogram of shot distribution"
    )
    
    # Play mode (single game with visualization)
    play_parser = subparsers.add_parser("play", help="Play a single game with visualization")
    play_parser.add_argument(
        "--replay", action="store_true",
        help="Show turn-by-turn replay"
    )
    play_parser.add_argument(
        "--pause", action="store_true",
        help="Pause between turns in replay mode"
    )
    
    # Compare mode (test different sample counts)
    compare_parser = subparsers.add_parser("compare", help="Compare different sample counts")
    compare_parser.add_argument(
        "-n", "--num-games", type=int, default=50,
        help="Number of games per sample count (default: 50)"
    )
    compare_parser.add_argument(
        "--sample-counts", type=int, nargs="+", default=[10, 50, 100, 200, 500],
        help="Sample counts to compare (default: 10 50 100 200 500)"
    )
    
    # Common arguments
    for p in [test_parser, play_parser, compare_parser]:
        p.add_argument(
            "--width", type=int, default=5,
            help="Board width (default: 5)"
        )
        p.add_argument(
            "--height", type=int, default=5,
            help="Board height (default: 5)"
        )
        p.add_argument(
            "--ships", type=int, nargs="+", default=[2, 1, 1],
            help="Ship sizes (default: 2 1 1)"
        )
        p.add_argument(
            "--samples", type=int, default=200, dest="num_samples",
            help="Number of samples per turn (default: 200)"
        )
        p.add_argument(
            "--seed", type=int, default=None,
            help="Random seed for reproducibility"
        )
    
    return parser.parse_args()


def run_test(args):
    """Run test mode."""
    config = GameConfig(
        grid_width=args.width,
        grid_height=args.height,
        ship_sizes=args.ships,
        num_samples=args.num_samples
    )
    
    runner = TestRunner(config)
    results = runner.run(args.num_games, show_progress=True)
    
    print(results.summary())
    
    if args.histogram:
        print("\n" + results.histogram())


def run_play(args):
    """Run play mode (single game)."""
    config = GameConfig(
        grid_width=args.width,
        grid_height=args.height,
        ship_sizes=args.ships,
        num_samples=args.num_samples
    )
    
    game = Game(config)
    record = game.play()
    
    if args.replay:
        viz = GameVisualizer(config)
        viz.print_game_replay(record, pause=args.pause)
    else:
        print_game_quick(record)


def run_compare(args):
    """Run comparison mode."""
    config = GameConfig(
        grid_width=args.width,
        grid_height=args.height,
        ship_sizes=args.ships,
        num_samples=args.num_samples
    )
    
    runner = TestRunner(config)
    results = runner.run_comparison(
        num_games=args.num_games,
        sample_counts=args.sample_counts,
        show_progress=True
    )
    
    TestRunner.print_comparison(results)


def main():
    """Main entry point."""
    args = parse_args()
    
    # Set random seed if provided
    if hasattr(args, 'seed') and args.seed is not None:
        random.seed(args.seed)
    
    if args.mode == "test":
        run_test(args)
    elif args.mode == "play":
        run_play(args)
    elif args.mode == "compare":
        run_compare(args)
    else:
        # Default: run a quick test
        print("No mode specified. Running quick test...")
        config = GameConfig()
        runner = TestRunner(config)
        results = runner.run(num_games=20, show_progress=True)
        print(results.summary())


if __name__ == "__main__":
    main()

