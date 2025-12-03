#!/usr/bin/env python3
"""
Benchmark 1: CPU-bound numeric loop with modular arithmetic.
- Deterministic
- No I/O
- Single-threaded
- Fixed workload size (optionally adjustable via N)
"""

import os

def main() -> None:
    n = int(os.environ.get("N", "20000"))  # adjust externally if desired
    x = 0
    for i in range(1, n + 1):
        x = (x * 1664525 + i) & 0xFFFFFFFF  # LCG-style mixing
        x ^= (x >> 13)
        x = (x + (i % 97)) & 0xFFFFFFFF

    # Prevent dead-code elimination and keep output tiny/constant size.
    print(x)

if __name__ == "__main__":
    main()
