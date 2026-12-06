"""Exact sharding of independent derived runs over worker processes (PLAN "TCN family at epoch cap 100", 2026-11-05).

At the 90 W GPU limit, small evaluation and adaptation workloads leave the GPU partly idle, so two or three
processes finish more of them per hour (alpha modes about 1.5x, recovery runs about 1.4-1.7x; training runs
gain at most 1.2x and are not sharded). Results do not depend on it: deterministic kernels give bit-identical
checkpoints and metrics with or without concurrency (measured).

A work unit is claimed by exactly one shard. For a work list that can change while workers start (the alpha
modes' completed finals), ``in_shard(key, shard)`` hashes a stable key (the run's repo-relative directory), so
workers never overlap; a static plan (recovery) takes every N-th entry instead, which also balances the load.
Workers started by ``spawn_workers`` are not stopped if the launcher is killed; stop them too.
Each worker resumes as before (completed runs are skipped), so a stopped launch can be restarted with any
number of workers.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys


def parse_shard(text: str | None) -> tuple[int, int] | None:
    """"i/N" -> (i, N) with 0 <= i < N; None stays None."""
    if text is None:
        return None
    i, n = (int(x) for x in text.split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"shard must be i/N with 0 <= i < N, got {text!r}")
    return i, n


def in_shard(key: str, shard: tuple[int, int] | None) -> bool:
    if shard is None:
        return True
    i, n = shard
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") % n == i


def spawn_workers(script: str, argv: list[str], workers: int) -> int:
    """Run ``script argv --shard i/workers`` for every i at once and wait; the largest exit code."""
    procs = [subprocess.Popen([sys.executable, script, *argv, "--shard", f"{i}/{workers}"]) for i in range(workers)]
    return max(p.wait() for p in procs)
