"""Helper script to generate and save test results and game visualizations as PNG."""

import sys
from battleship_bot import Game, GameConfig, TestRunner
from battleship_bot.png_visualizer import PNGVisualizer

def save_test_results(num_games=100, output_file="test_results.png"):
    """Run tests and save results as PNG."""
    print(f"Running {num_games} test games...")
    config = GameConfig()
    runner = TestRunner(config)
    results = runner.run(num_games, show_progress=True)
    
    png_viz = PNGVisualizer(config)
    png_path = png_viz.visualize_results(results, output_file)
    
    print(f"\nResults saved to: {png_path}")
    print("\n" + results.summary())
    return results

def save_game_visualizations(num_games=3, episode_num=0):
    """Generate and save PNG visualizations of games."""
    print(f"Generating {num_games} game visualizations...")
    config = GameConfig()
    game = Game(config)
    png_viz = PNGVisualizer(config)
    
    saved_files = []
    for i in range(num_games):
        print(f"  Game {i+1}/{num_games}...")
        record = game.play()
        png_path = png_viz.visualize_game(record, episode_num=episode_num, game_num=i+1)
        saved_files.append(png_path)
    
    print(f"\nVisualizations saved:")
    for f in saved_files:
        print(f"  - {f}")
    return saved_files

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "results":
        num_games = int(sys.argv[2]) if len(sys.argv) > 2 else 100
        save_test_results(num_games)
    elif len(sys.argv) > 1 and sys.argv[1] == "visualize":
        num_games = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        episode_num = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        save_game_visualizations(num_games, episode_num)
    else:
        print("Usage:")
        print("  python3 view_results.py results [num_games]  # Generate test results PNG")
        print("  python3 view_results.py visualize [num_games] [episode_num]  # Generate game PNGs")
        print("\nOr use the CLI directly:")
        print("  python3 -m battleship_bot.main test -n 100 --histogram")
        print("  python3 -m battleship_bot.main play --replay")

