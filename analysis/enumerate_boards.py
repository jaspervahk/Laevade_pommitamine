#!/usr/bin/env python3
"""Enumerate placements for different board configurations.
Run in parallel to check multiple configurations without saving placements."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from battleship_bot import GameConfig
from interactive_solver import enumerate_all_placements

def enumerate_config(width, height, ship_sizes, use_cache=True):
    """Enumerate a single configuration and return count."""
    config = GameConfig(
        grid_width=width,
        grid_height=height,
        ship_sizes=ship_sizes
    )
    
    print(f"Enumerating {width}x{height} with ships {ship_sizes}...")
    try:
        placements = enumerate_all_placements(config, use_cache=use_cache, load_into_memory=False)
        print(f"Enumeration complete, counting placements...", flush=True)
        # Count from cache file instead
        if len(placements) == 0:
            # Load from cache to get count
            from interactive_solver import load_cached_placements
            cached = load_cached_placements(config)
            count = len(cached) if cached else 0
        else:
            count = len(placements)
        print(f"✅ {width}x{height} {ship_sizes}: {count:,} placements", flush=True)
        return count
    except KeyboardInterrupt:
        print(f"❌ {width}x{height} {ship_sizes}: Interrupted")
        return None
    except Exception as e:
        print(f"❌ {width}x{height} {ship_sizes}: Error - {e}")
        return None

if __name__ == "__main__":
    # Default configurations to enumerate
    configs = [
        # (width, height, ship_sizes)
        (5, 5, [2, 1, 1]),
        (6, 6, [3, 2, 1]),
        (6, 6, [2, 2, 1, 1]),
        (7, 7, [3, 2, 2, 1, 1, 1]),
        (8, 8, [4, 3, 2, 2, 1, 1, 1]),
        (10, 10, [5, 4, 3, 3, 2]),
    ]
    
    # Allow custom config from command line
    if len(sys.argv) > 1:
        if sys.argv[1] == "--help" or sys.argv[1] == "-h":
            print("Usage:")
            print("  python3 enumerate_boards.py                    # Run default configs")
            print("  python3 enumerate_boards.py WIDTH HEIGHT SIZE1 SIZE2 ...  # Custom config")
            print("\nExamples:")
            print("  python3 enumerate_boards.py 5 5 2 1 1")
            print("  python3 enumerate_boards.py 7 7 3 2 2 1 1 1")
            sys.exit(0)
        
        # Parse custom config: WIDTH HEIGHT SIZE1 SIZE2 ...
        try:
            width = int(sys.argv[1])
            height = int(sys.argv[2])
            ship_sizes = [int(s) for s in sys.argv[3:]]
            configs = [(width, height, ship_sizes)]
        except (ValueError, IndexError) as e:
            print(f"Error parsing arguments: {e}")
            print("Usage: python3 enumerate_boards.py WIDTH HEIGHT SIZE1 SIZE2 ...")
            sys.exit(1)
    
    print("=" * 70)
    print("Enumerating board configurations (with caching)")
    print("=" * 70)
    print()
    
    results = []
    for width, height, ship_sizes in configs:
        count = enumerate_config(width, height, ship_sizes, use_cache=True)
        if count is not None:
            results.append((width, height, ship_sizes, count))
        print()
    
    # Summary
    if results:
        print("=" * 70)
        print("SUMMARY")
        print("=" * 70)
        for width, height, ship_sizes, count in results:
            print(f"{width}x{height} {ship_sizes}: {count:,} placements")
        print("=" * 70)
