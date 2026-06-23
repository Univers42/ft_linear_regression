# ft_linear_regression

A single-feature **linear regression** that predicts a car's price from its
mileage, trained with **gradient descent** — implemented from scratch in pure
Python. No library does the regression (no `numpy.polyfit`, `lstsq`, or
scikit-learn), so every step is inspectable and defensible at evaluation.

## Mandatory — the two programs

```sh
python3 train.py            # gradient descent over data.csv -> theta.csv
python3 predict.py          # prompts for a mileage -> estimated price
python3 predict.py 50000    # or pass the mileage directly
```

`predict.py` uses the subject's hypothesis exactly:

```
estimatePrice(mileage) = theta0 + theta1 * mileage
```

Before training, `theta0 = theta1 = 0`, so the estimate is `0`.

`train.py` applies the subject's update rules verbatim, updating both thetas
simultaneously:

```
tmp_theta0 = learningRate * (1/m) * Σ (estimatePrice(x[i]) - y[i])
tmp_theta1 = learningRate * (1/m) * Σ (estimatePrice(x[i]) - y[i]) * x[i]
```

### Why normalisation (the crux)

Real mileages are ~10⁵, so the `x[i]` factor in `tmp_theta1` makes raw gradient
descent diverge for any usable learning rate. The trainer min-max **normalises**
the feature and target, runs the exact update above in that scaled space, then
**de-normalises** the thetas back to real units before saving:

```
theta1 = t1 * yspan / xspan
theta0 = ymin + t0 * yspan - theta1 * xmin
```

The algorithm is unchanged — only the feature scale is. The saved thetas work
directly on real kilometres and match the closed-form least-squares solution to
5+ significant figures (the test suite asserts this).

## Bonus

```sh
python3 precision.py   # R² (coefficient of determination) + MSE / RMSE / MAE
python3 plot.py        # ASCII scatter in the terminal + regression.svg
```

`plot.py` draws the data and the fitted line and is **dependency-free**: it
writes a self-contained SVG (open in any browser) plus a quick ASCII preview, so
the visualisation needs no plotting library.

On this dataset: **R² ≈ 0.733** (73 % of the price variance explained),
`theta0 ≈ 8499.6`, `theta1 ≈ -0.0214`.

## Develop

```sh
make test     # stdlib unittest suite (zero dependencies)
make lint     # ruff check + ruff format --check
make format   # ruff format + autofix
make fclean   # remove theta.csv / regression.svg / caches
```

Requires only Python 3.10+ (developed on 3.12); `ruff` is the sole dev tool.

## Files

| File                   | Role                                                  |
|------------------------|-------------------------------------------------------|
| `linear_regression.py` | core: load, normalise→GD→de-normalise, metrics, IO    |
| `train.py`             | mandatory: train and save `theta.csv`                 |
| `predict.py`           | mandatory: mileage → estimated price                  |
| `precision.py`         | bonus: model precision (R²/MSE/RMSE/MAE)              |
| `plot.py`              | bonus: SVG + ASCII visualisation                      |
| `tests/test_core.py`   | unittest verification (incl. vs closed-form)          |
| `data.csv`             | the provided dataset (`km,price`)                     |
