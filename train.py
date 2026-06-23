#!/usr/bin/env python3
"""Training program: run gradient descent over the dataset and save the thetas.

Usage:
    python3 train.py [--data data.csv] [--learning-rate 0.5] [--iterations 10000]
"""

from __future__ import annotations

import argparse
import sys

from linear_regression import (
    DEFAULT_ITERS,
    DEFAULT_LR,
    THETA_FILE,
    load_dataset,
    metrics,
    save_model,
    train,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data.csv", help="dataset CSV (km,price)")
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LR)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--out", default=THETA_FILE, help="where to write thetas")
    args = parser.parse_args(argv)

    if args.learning_rate <= 0 or args.iterations <= 0:
        print("train: learning-rate and iterations must be positive", file=sys.stderr)
        return 1
    try:
        xs, ys = load_dataset(args.data)
    except (OSError, ValueError) as exc:
        print(f"train: cannot read {args.data}: {exc}", file=sys.stderr)
        return 1

    model, history = train(xs, ys, args.learning_rate, args.iterations)
    save_model(model, args.out)
    mt = metrics(xs, ys, model)
    print(f"Trained on {len(xs)} points in {len(history)} iterations.")
    print(f"  theta0 = {model.theta0:.6f}")
    print(f"  theta1 = {model.theta1:.8f}")
    print(f"  R^2 = {mt['r2']:.4f}   RMSE = {mt['rmse']:.2f}")
    print(f"Saved thetas to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
