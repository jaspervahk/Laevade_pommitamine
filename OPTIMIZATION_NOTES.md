# Sampling Optimization Strategies

## Current Problem
Random square sampling on 10x10 board takes ~333,000 attempts on average to find one valid placement. This is because:
- Randomly selected cells rarely form contiguous horizontal/vertical lines
- Expensive backtracking is performed on invalid cell sets
- No early rejection of clearly invalid configurations

## Optimizations (While Keeping Core Logic)

### 1. **Fast Early Rejection** ✅ (Most Impactful)
**What:** Add a quick pre-check before expensive backtracking
**How:** 
- Check if cells form enough connected components
- Verify largest component can hold largest ship
- Reject if components > number of ships

**Impact:** Can reject ~90%+ of invalid sets in microseconds vs milliseconds

**Implementation:** See `can_form_ships_fast()` in `optimized_sampler.py`

### 2. **Pre-compute Adjacency Graph** ✅
**What:** Build adjacency graph once, reuse for ordering
**How:**
- Count neighbors for each cell upfront
- Use counts to order cells in backtracking

**Impact:** ~10-30% speedup when backtracking does run

### 3. **Smart Cell Ordering in Backtracking** ✅
**What:** Try cells with more neighbors first
**How:**
- Sort cells by adjacency count (descending)
- Cells with more connections are more likely to form valid ships

**Impact:** Finds solutions faster when they exist, reduces backtracking depth

### 4. **Orientation Ordering**
**What:** Try horizontal before vertical for larger ships
**How:** 
- Larger ships are more commonly horizontal
- Check horizontal orientation first

**Impact:** Small improvement (~5-10%)

### 5. **Early Termination Checks**
**What:** Fail fast if largest ship can't be formed
**How:**
- Before backtracking, check if any component can form the largest ship
- If not, reject immediately

**Impact:** Moderate improvement when combined with early rejection

## Expected Combined Impact

With all optimizations:
- **Early rejection:** Rejects ~95% of invalid sets quickly
- **Optimized backtracking:** 2-3x faster when it does run
- **Overall:** ~10-20x speedup in finding valid placements

## Integration

The optimized functions can be integrated into `battleship_bot/sampler.py`:

1. Replace `_try_form_ships()` with `try_form_ships_optimized()`
2. Add `can_form_ships_fast()` check before calling ship formation
3. Keep the same interface - no changes to bot logic needed

## Trade-offs

- **Memory:** Slightly more (adjacency graph)
- **Code complexity:** Moderate increase
- **Uniformity:** Preserved (same random selection, just faster validation)

## Alternative Approaches (If Still Too Slow)

If optimizations aren't enough, consider:

1. **Hybrid approach:** Use ship-by-ship placement for initial board generation, random square sampling only during gameplay
2. **Caching:** Cache valid placements for common game states
3. **Parallel sampling:** Run multiple attempts in parallel
4. **Progressive sampling:** Start with smaller sample counts, increase if needed

