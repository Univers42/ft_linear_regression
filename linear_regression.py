"""Core of ft_linear_regression.

A single-feature linear regression trained with the exact gradient-descent
update from the subject. Everything here is plain Python on purpose: no library
does the regression for us (no ``numpy.polyfit`` / ``lstsq`` / scikit-learn), so
every step is inspectable and defensible at evaluation.

The hypothesis and the two update rules are written literally as the subject
states them; the only addition is min-max feature scaling so gradient descent
converges on real mileages (~10^5) instead of diverging. The scaled thetas are
de-normalised back to raw units before saving, so the prediction program uses
the plain ``theta0 + theta1 * mileage`` on real kilometres.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

THETA_FILE = "theta.csv"
DEFAULT_LR = 0.5
DEFAULT_ITERS = 10_000


@dataclass
class Model:
    """The two learned parameters, in raw (un-normalised) units."""

    theta0: float = 0.0
    theta1: float = 0.0


def estimate_price(mileage: float, theta0: float, theta1: float) -> float:
    """The subject's hypothesis: estimatePrice(mileage) = theta0 + theta1 * mileage."""
    return theta0 + theta1 * mileage


def load_dataset(path: str | Path) -> tuple[list[float], list[float]]:
    """Read a ``km,price`` CSV into parallel float lists.

    A non-numeric first row is treated as a header and skipped. Raises
    ``ValueError`` on malformed content so callers report instead of crashing.
    """
    xs: list[float] = []
    ys: list[float] = []
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    for n, row in enumerate(rows, start=1):
        if not row or all(not cell.strip() for cell in row):
            continue  # skip blank lines
        if len(row) != 2:
            raise ValueError(f"line {n}: expected 2 columns, got {len(row)}")
        try:
            x, y = float(row[0]), float(row[1])
        except ValueError:
            if n == 1:
                continue  # header line such as "km,price"
            raise ValueError(f"line {n}: non-numeric value {row!r}") from None
        xs.append(x)
        ys.append(y)
    if len(xs) < 2:
        raise ValueError("need at least 2 data points")
    return xs, ys


def train(
    xs: list[float],
    ys: list[float],
    learning_rate: float = DEFAULT_LR,
    iterations: int = DEFAULT_ITERS,
    tolerance: float = 1e-12,
) -> tuple[Model, list[float]]:
    """Gradient descent on min-max-normalised data, de-normalised on the way out.

    The two updates below are exactly the subject's formulas applied to the
    scaled feature; only the feature scale changes, not the algorithm. theta0
    and theta1 are updated simultaneously. Returns the de-normalised model and
    the per-iteration cost history (normalised space, for plotting/analysis).
    """
    m = len(xs)
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xspan = (xmax - xmin) or 1.0
    yspan = (ymax - ymin) or 1.0
    xn = [(x - xmin) / xspan for x in xs]
    yn = [(y - ymin) / yspan for y in ys]

    t0 = 0.0
    t1 = 0.0
    history: list[float] = []
    prev: float | None = None
    for _ in range(iterations):
        errors = [estimate_price(xn[i], t0, t1) - yn[i] for i in range(m)]
        tmp0 = learning_rate * sum(errors) / m
        tmp1 = learning_rate * sum(errors[i] * xn[i] for i in range(m)) / m
        t0 -= tmp0
        t1 -= tmp1
        c = sum(e * e for e in errors) / (2 * m)
        history.append(c)
        if not math.isfinite(c):
            break  # diverged (learning rate too high)
        if prev is not None and abs(prev - c) < tolerance:
            break
        prev = c

    theta1 = t1 * yspan / xspan
    theta0 = ymin + t0 * yspan - theta1 * xmin
    return Model(theta0, theta1), history


def train_fast(
    xs: list[float],
    ys: list[float],
    learning_rate: float = DEFAULT_LR,
    iterations: int = DEFAULT_ITERS,
    tolerance: float = 1e-12,
) -> tuple[Model, list[float]]:
    """Same result as ``train`` but O(iterations) instead of O(iterations * m).

    Both gradient sums are linear in the data, so they collapse to constant
    moments (mean x, mean y, mean x^2, mean xy) computed once; each iteration is
    then arithmetic on five scalars. The update is identical to ``train``'s — the
    tests assert the two agree to many decimals — it just does not re-walk the
    samples every step, so training time stops depending on the dataset size.
    """
    m = len(xs)
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xspan = (xmax - xmin) or 1.0
    yspan = (ymax - ymin) or 1.0
    sx = sy = sxx = sxy = syy = 0.0
    for x, y in zip(xs, ys, strict=True):
        nx = (x - xmin) / xspan
        ny = (y - ymin) / yspan
        sx += nx
        sy += ny
        sxx += nx * nx
        sxy += nx * ny
        syy += ny * ny
    sx, sy, sxx, sxy, syy = sx / m, sy / m, sxx / m, sxy / m, syy / m

    t0 = 0.0
    t1 = 0.0
    history: list[float] = []
    prev: float | None = None
    for _ in range(iterations):
        # grad0 = mean(estimate - y); grad1 = mean((estimate - y) * x)
        grad0 = t0 + t1 * sx - sy
        grad1 = t0 * sx + t1 * sxx - sxy
        c = 0.5 * (t0 * t0 + 2 * t0 * t1 * sx - 2 * t0 * sy + t1 * t1 * sxx - 2 * t1 * sxy + syy)
        t0 -= learning_rate * grad0
        t1 -= learning_rate * grad1
        history.append(c)
        if not math.isfinite(c):
            break
        if prev is not None and abs(prev - c) < tolerance:
            break
        prev = c

    theta1 = t1 * yspan / xspan
    theta0 = ymin + t0 * yspan - theta1 * xmin
    return Model(theta0, theta1), history


def r_squared(xs: list[float], ys: list[float], model: Model) -> float:
    """Coefficient of determination: 1 - SS_res / SS_tot (1.0 is a perfect fit).

    Uses plain multiplication rather than ``** 2`` so a diverged (huge) model
    overflows to ``inf`` instead of raising OverflowError.
    """
    mean_y = sum(ys) / len(ys)
    ss_tot = sum((y - mean_y) * (y - mean_y) for y in ys)
    ss_res = 0.0
    for x, y in zip(xs, ys, strict=True):
        d = y - estimate_price(x, model.theta0, model.theta1)
        ss_res += d * d
    if ss_tot == 0:
        return 1.0
    return 1.0 - ss_res / ss_tot


def metrics(xs: list[float], ys: list[float], model: Model) -> dict[str, float]:
    """Precision metrics for the model over a dataset."""
    m = len(xs)
    res = [estimate_price(x, model.theta0, model.theta1) - y for x, y in zip(xs, ys, strict=True)]
    mse = sum(e * e for e in res) / m
    mae = sum(abs(e) for e in res) / m
    return {"mse": mse, "rmse": mse**0.5, "mae": mae, "r2": r_squared(xs, ys, model)}


def save_model(model: Model, path: str | Path = THETA_FILE) -> None:
    """Persist thetas with full float precision (repr round-trips exactly)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta0", "theta1"])
        w.writerow([repr(model.theta0), repr(model.theta1)])


def load_model(path: str | Path = THETA_FILE) -> Model:
    """Load the trained model, or a zeroed one if it is missing/invalid.

    Per the subject, theta0 and theta1 are 0 before any training has run.
    """
    p = Path(path)
    if not p.exists():
        return Model()
    try:
        with open(p, newline="") as f:
            rows = list(csv.reader(f))
        row = rows[-1]
        return Model(float(row[0]), float(row[1]))
    except (OSError, ValueError, IndexError):
        return Model()
