#!/usr/bin/env python3
"""
Benchmark 3: Concurrent pipeline with compression, hashing, and graph traversal.
- Mixed workload: CPU (hashing/compress), memory, scheduling overhead, algorithmic traversal
- Deterministic (fixed seed, fixed structure)
- No filesystem I/O (all in-memory)
"""

import base64
import concurrent.futures as cf
import hashlib
import os
import random
import zlib
from collections import deque


def make_graph(n: int, degree: int, seed: int) -> list[list[int]]:
    rnd = random.Random(seed)
    g = [[] for _ in range(n)]
    for u in range(n):
        # Deterministic "random" neighbors, avoid self-loops, allow repeats filtered out
        nbrs = set()
        while len(nbrs) < degree:
            v = rnd.randrange(n)
            if v != u:
                nbrs.add(v)
        g[u] = list(nbrs)
    return g


def make_block(i: int, block_size: int, seed: int) -> bytes:
    rnd = random.Random(seed ^ (i * 0x9E3779B1))
    b = bytearray(block_size)
    # Fill with structured-yet-variable data (compressible-ish, but not trivial)
    for j in range(block_size):
        b[j] = (rnd.randrange(256) ^ ((j * 31 + i * 17) & 0xFF))
    # Add a repeated motif to give compression something to do
    motif = b"BENCHMARK" * 32
    for k in range(0, block_size, 256):
        b[k : k + len(motif)] = motif[: max(0, min(len(motif), block_size - k))]
    return bytes(b)


def compress_and_hash(payload: bytes) -> tuple[int, bytes]:
    comp = zlib.compress(payload, level=6)
    h = hashlib.blake2b(comp, digest_size=16).digest()
    return len(comp), h


def bfs_mix(graph: list[list[int]], starts: int, seed: int) -> int:
    rnd = random.Random(seed)
    n = len(graph)
    seen = bytearray(n)
    q = deque()

    for _ in range(starts):
        s = rnd.randrange(n)
        if not seen[s]:
            seen[s] = 1
            q.append(s)

    checksum = 0
    steps = 0
    # Bounded traversal to keep runtime finite and predictable
    limit = n * 12
    while q and steps < limit:
        u = q.popleft()
        # Mix node id into checksum
        checksum = (checksum * 1315423911 + (u ^ (u >> 3))) & 0xFFFFFFFF
        for v in graph[u]:
            if not seen[v]:
                seen[v] = 1
                q.append(v)
        steps += 1

    return checksum ^ steps


def main() -> None:
    # Tune externally via env vars if needed
    blocks = int(os.environ.get("BLOCKS", "320"))
    block_size = int(os.environ.get("BLOCK_SIZE", "16384"))  # 16 KiB
    workers = int(os.environ.get("WORKERS", str(os.cpu_count() or 4)))

    graph_n = int(os.environ.get("GRAPH_N", "40000"))
    graph_deg = int(os.environ.get("GRAPH_DEG", "6"))

    seed = 424242

    graph = make_graph(graph_n, graph_deg, seed)

    total_comp = 0
    digest_acc = bytearray(16)  # XOR accumulator for 16-byte digests

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = []
        for i in range(blocks):
            payload = make_block(i, block_size, seed)
            futures.append(ex.submit(compress_and_hash, payload))

        for fut in futures:
            clen, h = fut.result()
            total_comp += clen
            for i, b in enumerate(h):
                digest_acc[i] ^= b

    # Add a traversal phase to stress caches/branching/algorithmic work
    bfs_checksum = bfs_mix(graph, starts=64, seed=seed)

    # Tiny deterministic output to anchor the work
    print(total_comp, bfs_checksum, base64.b16encode(bytes(digest_acc)).decode("ascii"))


if __name__ == "__main__":
    main()
