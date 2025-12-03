#!/usr/bin/env python3
"""
Benchmark 2: JSON parse + transform + aggregate over a synthetic dataset.
- Mix of CPU + memory allocations
- Deterministic (fixed PRNG seed)
- No filesystem I/O (everything in-memory)
"""

import json
import os
import random
from collections import Counter


def make_blob(records: int, payload_size: int) -> str:
    rnd = random.Random(12345)
    data = []
    for i in range(records):
        payload = "".join(chr(97 + rnd.randrange(26)) for _ in range(payload_size))
        data.append(
            {
                "id": i,
                "group": i % 128,
                "value": (i * 48271) % 1000003,
                "payload": payload,
            }
        )
    return json.dumps(data, separators=(",", ":"))


def main() -> None:
    records = int(os.environ.get("RECORDS", "6000"))
    payload_size = int(os.environ.get("PAYLOAD", "120"))

    blob = make_blob(records, payload_size)
    rows = json.loads(blob)

    counts = Counter()
    checksum = 0

    for r in rows:
        # Tokenize payload into a simple 3-gram hash stream (CPU-ish)
        p = r["payload"]
        h = 2166136261  # FNV-ish
        for j in range(0, len(p) - 2):
            h ^= (ord(p[j]) << 16) ^ (ord(p[j + 1]) << 8) ^ ord(p[j + 2])
            h = (h * 16777619) & 0xFFFFFFFF

        score = (r["value"] ^ h) % 1024
        counts[(r["group"], score // 16)] += 1
        checksum = (checksum + score * 1315423911) & 0xFFFFFFFF

    # Small, deterministic output.
    print(checksum, sum(counts.values()))


if __name__ == "__main__":
    main()
