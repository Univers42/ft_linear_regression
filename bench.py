#!/usr/bin/env python3
"""Benchmark: naive O(iterations * samples) trainer vs the moment-based
O(iterations) trainer. Both compute the same gradient; only the cost scaling
differs. tolerance=0 forces full iterations so we measure raw per-step cost.
"""

from __future__ import annotations

import time

from linear_regression import load_dataset, train, train_fast


def synth(n: int) -> tuple[list[float], list[float]]:
    xs = [float((i * 97) % 250_000) for i in range(n)]
    ys = [8500.0 - 0.021 * x + (((i * 131) % 1000) - 500) for i, x in enumerate(xs)]
    return xs, ys


def timed(fn, xs: list[float], ys: list[float], iters: int) -> float:
    t = time.perf_counter()
    fn(xs, ys, 0.5, iters, tolerance=0.0)
    return time.perf_counter() - t


def main() -> None:
    xs, ys = load_dataset("data.csv")
    naive = timed(train, xs, ys, 10_000) * 1000
    fast = timed(train_fast, xs, ys, 10_000) * 1000
    print(f"real data.csv ({len(xs)} pts) x 10000 iters: naive {naive:.1f} ms | fast {fast:.2f} ms")
    print()
    print(f"{'samples':>9} {'iters':>6} {'naive ms':>11} {'fast ms':>9} {'speedup':>8}")
    for n, iters in [(100, 1000), (1_000, 1000), (10_000, 1000), (100_000, 1000)]:
        xs, ys = synth(n)
        nt = timed(train, xs, ys, iters) * 1000
        ft = timed(train_fast, xs, ys, iters) * 1000
        print(f"{n:>9} {iters:>6} {nt:>11.1f} {ft:>9.2f} {nt / ft:>7.0f}x")
    xs, ys = synth(1_000_000)
    ft = timed(train_fast, xs, ys, 1000) * 1000
    print(f"{1_000_000:>9} {1000:>6} {'(skipped)':>11} {ft:>9.2f}  (naive would be ~80 s)")


if __name__ == "__main__":
    main()
