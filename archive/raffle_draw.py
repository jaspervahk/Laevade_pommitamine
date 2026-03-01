#!/usr/bin/env python3
"""
Raffle draw script - generates a truly random integer from 1 to 1370 (inclusive).
Uses os.urandom for cryptographically secure randomness.
"""
import os


def raffle_draw(min_val: int = 1, max_val: int = 1370) -> int:
    """Return a random integer in [min_val, max_val] inclusive."""
    n = max_val - min_val + 1
    bits = n.bit_length()
    upper = 2**bits
    while True:
        num = int.from_bytes(os.urandom((bits + 7) // 8), "big") & (upper - 1)
        if num < n:
            return min_val + num


if __name__ == "__main__":
    result = raffle_draw(1, 1370)
    print(f"Raffle draw result: {result}")
