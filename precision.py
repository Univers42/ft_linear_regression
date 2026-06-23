#!/usr/bin/env python3
"""Bonus: report the precision of the trained model.

Computes the coefficient of determination R^2 (1.0 = perfect fit) along with
MSE, RMSE and MAE over the dataset, using the thetas saved by train.py.

Usage:
    python3 precision.py [data.csv]
"""

from __future__ import annotations

import sys

from linear_regression import THETA_FILE, load_dataset, load_model, metrics


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    data = argv[1] if len(argv) > 1 else "data.csv"
    try:
        xs, ys = load_dataset(data)
    except (OSError, ValueError) as exc:
        print(f"precision: cannot read {data}: {exc}", file=sys.stderr)
        return 1

    model = load_model(THETA_FILE)
    if model.theta0 == 0.0 and model.theta1 == 0.0:
        print("precision: model looks untrained — run train.py first.", file=sys.stderr)
    mt = metrics(xs, ys, model)
    pct = mt["r2"] * 100
    print(f"Data points     : {len(xs)}")
    print(f"theta0 / theta1 : {model.theta0:.6f} / {model.theta1:.8f}")
    print(f"R^2 (precision) : {mt['r2']:.4f}  ({pct:.1f}% of variance explained)")
    print(f"MSE             : {mt['mse']:.2f}")
    print(f"RMSE            : {mt['rmse']:.2f}")
    print(f"MAE             : {mt['mae']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
