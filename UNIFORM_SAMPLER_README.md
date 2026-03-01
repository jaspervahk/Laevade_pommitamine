# Uniform Sampler Module

This module implements a **uniform Monte-Carlo board generator** for the Estonian Battleship variant using **Sequential Importance Sampling (SIS)** with exact weight tracking.

## Overview

The `uniform_sampler` module generates uniformly distributed valid board placements by:
1. Placing ships sequentially in descending order of length
2. Tracking exact importance weights for each placement decision
3. Using log-space arithmetic for numerical stability
4. Providing exhaustive enumeration for validation on small boards

## Key Features

- **Uniform Sampling**: Generates boards with correct statistical properties
- **Exact Weight Tracking**: Each sample includes its importance weight
- **Validation Mode**: Exhaustive enumeration for small boards (≤10 ship cells)
- **Pure Python**: No external dependencies except standard library
- **Deterministic**: Reproducible with explicit random seeds

## Module Structure

### Core Classes

#### `ShipPosition`
A candidate ship placement position:
- `length`: Ship length
- `orientation`: `True` for horizontal, `False` for vertical
- `anchor`: `(row, col)` starting position

#### `Board`
Board representation with occupied and blocked squares:
- `width`, `height`: Board dimensions
- `can_place(position)`: Check if placement is legal
- `place(position)`: Place a ship and update blocked cells
- `get_canonical_representation()`: Returns `frozenset` of occupied cells

#### `PlacementEnumerator`
Enumerates all legal placements for a ship on a given board state.

#### `ImportanceSampler`
Implements Sequential Importance Sampling:
- `sample()`: Generate one sample with log-weight

#### `SamplerController`
Controls repeated sampling and weight normalization:
- `generate_samples(n)`: Generate `n` samples with normalized probabilities

#### `ExhaustiveEnumerator`
Exhaustive enumeration for validation (small boards only):
- `enumerate_all()`: Returns all valid board configurations

## Usage Examples

### Basic Sampling

```python
from uniform_sampler import SamplerController

# Create sampler for 5×5 board with fleet [3, 2, 1]
controller = SamplerController(width=5, height=5, fleet=[3, 2, 1], seed=42)

# Generate 1000 samples
raw_samples, normalized_probs = controller.generate_samples(1000)

# Each sample is (board, log_weight)
for (board, log_weight), prob in zip(raw_samples, normalized_probs):
    occupied_cells = board.get_canonical_representation()
    print(f"Board: {occupied_cells}, weight: {log_weight:.4f}, prob: {prob:.6f}")
```

### Single Sample

```python
from uniform_sampler import ImportanceSampler

sampler = ImportanceSampler(width=4, height=4, fleet=[2, 1], seed=42)
board, log_weight = sampler.sample()

if board is not None:
    print(f"Sampled board with log-weight: {log_weight:.4f}")
    print(f"Occupied cells: {sorted(board.get_occupied_cells())}")
```

### Exhaustive Enumeration

```python
from uniform_sampler import ExhaustiveEnumerator

# Only works for small boards (≤10 ship cells)
enumerator = ExhaustiveEnumerator(width=4, height=2, fleet=[2, 1])
all_boards = enumerator.enumerate_all()

print(f"Found {len(all_boards)} unique valid boards")
for board in all_boards:
    print(f"  {sorted(board)}")
```

## Validation

The module includes comprehensive uniformity validation tests in `test_uniform_sampler.py`:

```bash
python test_uniform_sampler.py
```

Test cases:
- 4×2 board, fleet [2, 1]
- 3×3 board, fleet [2]
- 4×4 board, fleet [2, 1]
- 5×5 board, fleet [3, 1]

## Example Demonstration

Run the example script to see uniformity in action:

```bash
python example_uniformity_demo.py
```

This demonstrates:
1. Exhaustive enumeration of all valid boards
2. SIS sampling with 100,000 samples
3. Frequency comparison showing uniform distribution

## Algorithm Details

### Sequential Importance Sampling

For each sample:
1. Start with empty board, `log_weight = 0`
2. For each ship (in descending length order):
   - Enumerate all legal placements: `k` options
   - If `k == 0`, reject sample (return `None, -inf`)
   - Choose one placement uniformly at random
   - Update: `log_weight += log(k)`
   - Place ship and update blocked cells
3. Return completed board and `log_weight`

The importance weight is: `w(P) = ∏ k_i`, where `k_i` is the number of legal placements at step `i`.

### Weight Normalization

Weights are normalized using log-sum-exp:
```
log_sum_exp = log(Σ exp(log_weight_i))
normalized_prob_i = exp(log_weight_i - log_sum_exp)
```

### Canonical Representation

Boards are represented canonically as `frozenset` of occupied cell coordinates. This ensures:
- Ships of the same length are indistinguishable
- Identical placements compare equal
- Order-independent representation

## Integration with Existing Code

This module is **independent** of the existing `battleship_bot` gameplay code:
- No dependencies on `battleship_bot` modules
- Can coexist with existing sampling code
- Designed for statistical correctness, not gameplay heuristics

## Performance Considerations

- **Small boards (≤10 ship cells)**: Use exhaustive enumeration
- **Medium boards**: SIS sampling is efficient
- **Large boards**: SIS scales well, but enumeration becomes impractical

Caching of legal placements is optional and can be added if needed for performance.

## Requirements

- Python 3.7+
- Standard library only (`math`, `random`, `itertools`, `collections`, `dataclasses`, `typing`)

## Files

- `uniform_sampler.py`: Main implementation
- `test_uniform_sampler.py`: Uniformity validation tests
- `example_uniformity_demo.py`: Demonstration script
- `UNIFORM_SAMPLER_README.md`: This documentation
