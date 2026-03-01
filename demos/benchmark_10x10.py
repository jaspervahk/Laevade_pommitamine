"""Benchmark uniform sampler performance on 10×10 board."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import statistics
from uniform_sampler import ImportanceSampler

def benchmark_10x10(n_samples=1000, seed=42):
    """Benchmark single placement generation time for 10×10 board.
    
    Args:
        n_samples: Number of samples to generate for timing.
        seed: Random seed for reproducibility.
    """
    width, height = 10, 10
    fleet = [4, 3, 3, 2, 2, 2, 1, 1, 1, 1]  # Standard Estonian Battleship fleet
    
    print("="*70)
    print("BENCHMARK: 10×10 Board Placement Generation")
    print("="*70)
    print(f"Board: {width}×{height}")
    print(f"Fleet: {fleet}")
    print(f"Total ship cells: {sum(fleet)}")
    print(f"Number of samples: {n_samples:,}")
    print()
    
    sampler = ImportanceSampler(width, height, fleet, seed=seed)
    
    # Warm-up run (to account for any initialization overhead)
    print("Warm-up run...")
    for _ in range(10):
        board, log_weight = sampler.sample()
        if board is None:
            print("  Warning: Some samples were rejected during warm-up")
    print("  Warm-up complete")
    print()
    
    # Actual benchmark
    print(f"Generating {n_samples:,} samples...")
    times = []
    successful_samples = 0
    rejected_samples = 0
    
    start_total = time.time()
    
    for i in range(n_samples):
        start_sample = time.time()
        board, log_weight = sampler.sample()
        end_sample = time.time()
        
        sample_time = end_sample - start_sample
        times.append(sample_time)
        
        if board is not None:
            successful_samples += 1
        else:
            rejected_samples += 1
        
        # Progress update every 10%
        if (i + 1) % (n_samples // 10) == 0:
            elapsed = time.time() - start_total
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            print(f"  Progress: {i+1:,}/{n_samples:,} samples "
                  f"({(i+1)/n_samples*100:.1f}%) - "
                  f"Rate: {rate:.1f} samples/sec")
    
    total_time = time.time() - start_total
    
    # Calculate statistics
    if times:
        avg_time = statistics.mean(times)
        median_time = statistics.median(times)
        min_time = min(times)
        max_time = max(times)
        std_dev = statistics.stdev(times) if len(times) > 1 else 0.0
        
        # Percentiles
        sorted_times = sorted(times)
        p50 = sorted_times[len(sorted_times) // 2]
        p95 = sorted_times[int(len(sorted_times) * 0.95)]
        p99 = sorted_times[int(len(sorted_times) * 0.99)]
    else:
        avg_time = median_time = min_time = max_time = std_dev = 0.0
        p50 = p95 = p99 = 0.0
    
    # Results
    print()
    print("="*70)
    print("RESULTS")
    print("="*70)
    print(f"Total time: {total_time:.3f} seconds")
    print(f"Total samples: {successful_samples + rejected_samples:,}")
    print(f"  Successful: {successful_samples:,} ({successful_samples/(successful_samples+rejected_samples)*100:.2f}%)")
    print(f"  Rejected: {rejected_samples:,} ({rejected_samples/(successful_samples+rejected_samples)*100:.2f}%)")
    print()
    print("Timing Statistics (per sample):")
    print(f"  Average: {avg_time*1000:.3f} ms")
    print(f"  Median: {median_time*1000:.3f} ms")
    print(f"  Min: {min_time*1000:.3f} ms")
    print(f"  Max: {max_time*1000:.3f} ms")
    print(f"  Std Dev: {std_dev*1000:.3f} ms")
    print()
    print("Percentiles:")
    print(f"  P50 (median): {p50*1000:.3f} ms")
    print(f"  P95: {p95*1000:.3f} ms")
    print(f"  P99: {p99*1000:.3f} ms")
    print()
    print("Throughput:")
    if total_time > 0:
        samples_per_sec = successful_samples / total_time
        print(f"  {samples_per_sec:.1f} successful samples/second")
        print(f"  {total_time/successful_samples*1000:.3f} ms per successful sample")
    print("="*70)
    
    return {
        'avg_time_ms': avg_time * 1000,
        'median_time_ms': median_time * 1000,
        'min_time_ms': min_time * 1000,
        'max_time_ms': max_time * 1000,
        'std_dev_ms': std_dev * 1000,
        'p95_ms': p95 * 1000,
        'p99_ms': p99 * 1000,
        'samples_per_sec': successful_samples / total_time if total_time > 0 else 0,
        'success_rate': successful_samples / (successful_samples + rejected_samples) if (successful_samples + rejected_samples) > 0 else 0
    }


if __name__ == "__main__":
    # Run benchmark with 1000 samples (adjust as needed)
    # For more accurate results, use more samples, but it will take longer
    import sys
    
    n_samples = 1000
    if len(sys.argv) > 1:
        try:
            n_samples = int(sys.argv[1])
        except ValueError:
            print(f"Invalid number of samples: {sys.argv[1]}")
            print("Using default: 1000")
    
    results = benchmark_10x10(n_samples=n_samples, seed=42)
    
    print()
    print("Summary:")
    print(f"  Average time per placement: {results['avg_time_ms']:.3f} ms")
    print(f"  Throughput: {results['samples_per_sec']:.1f} placements/second")
