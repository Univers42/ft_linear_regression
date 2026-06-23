# Math & defense notes

Everything you should be able to explain on a whiteboard during peer review.

## 1. The model (hypothesis)

```
estimatePrice(mileage) = theta0 + theta1 * mileage
```

- `theta0` — intercept: the predicted price at 0 km.
- `theta1` — slope: price change per km (negative — cars lose value with use).
- Before training `theta0 = theta1 = 0`, so the prediction is `0`.

## 2. Cost function (what training minimises)

Mean squared error:

```
J(theta0, theta1) = (1 / 2m) * Σ (estimatePrice(x_i) - y_i)^2
```

- `m` = number of training examples (24 here).
- The `1/2` is a convention; it cancels when we differentiate.

## 3. Gradient descent (the specified training function)

Repeat, updating **simultaneously**:

```
tmp_theta0 = learningRate * (1/m) * Σ (estimatePrice(x_i) - y_i)
tmp_theta1 = learningRate * (1/m) * Σ (estimatePrice(x_i) - y_i) * x_i
theta0 := theta0 - tmp_theta0
theta1 := theta1 - tmp_theta1
```

- These two sums are exactly the partial derivatives `∂J/∂theta0` and `∂J/∂theta1`.
- `learningRate` (lr) is the step size.
- **Simultaneous** = compute both `tmp` from the *current* thetas, then assign —
  updating `theta0` first would feed a changed value into `theta1`'s gradient.

## 4. Why normalisation (the one design choice to defend)

Raw mileage is ~10^5. In `tmp_theta1`, the `(...) * x_i` term is then ~10^5 ×
error, while `tmp_theta0` is ~1 × error. No single learning rate updates both
sanely — the big one overshoots and the cost blows up to infinity (divergence).

Fix: min-max scale the feature and target into `[0, 1]` before descending:

```
x' = (x - xmin) / (xmax - xmin)
y' = (y - ymin) / (ymax - ymin)
```

Now everything is the same order of magnitude, so lr ≈ 0.5 converges in a few
hundred steps. **The training formula is unchanged — only the feature scale is.**

## 5. De-normalisation (thetas back to real units)

Gradient descent gives `y' = t0 + t1 * x'`. Substitute the scalings back:

```
y = ymin + (ymax - ymin) * y'
  = ymin + (ymax - ymin) * (t0 + t1 * (x - xmin)/(xmax - xmin))
  = [ymin + (ymax - ymin)*t0 - theta1*xmin] + theta1 * x
```

so

```
theta1 = t1 * (ymax - ymin) / (xmax - xmin)
theta0 = ymin + t0 * (ymax - ymin) - theta1 * xmin
```

These raw-unit thetas are what `train.py` saves, so `predict.py` runs the plain
`theta0 + theta1 * mileage` on real kilometres.

## 6. Precision (bonus)

```
R^2 = 1 - SS_res / SS_tot
SS_res = Σ (y_i - estimatePrice(x_i))^2     # error left over
SS_tot = Σ (y_i - mean(y))^2                # error of just predicting the mean
```

`R^2 = 1` is perfect; `R^2 = 0` is no better than predicting the average.
Here **R^2 ≈ 0.733** — the model explains ~73 % of the price variance. Also
reported: MSE, RMSE (~€668 typical error), MAE.

## 7. Numbers on data.csv

`theta0 ≈ 8499.6`, `theta1 ≈ -0.0214`: about **€8500 at 0 km**, losing **~€21.4
per 1000 km**. This matches the closed-form least-squares solution to 5+
significant figures (asserted in `tests/test_core.py`).

## Likely peer-review questions

- **Where is the hypothesis?** `estimate_price()` in `linear_regression.py`.
- **Where is the training function?** The `tmp_theta0/tmp_theta1` sums in
  `train()`, updated simultaneously.
- **What is `m`?** The number of training examples (24).
- **What does predict output before training?** `0` — `theta0 = theta1 = 0`
  (`load_model` returns zeros when `theta.csv` is absent).
- **Which library does the regression?** None — pure Python. No `numpy.polyfit`,
  `lstsq`, or scikit-learn.
- **The formula uses `mileage[i]`, but you normalised — is it still the
  specified function?** Yes. Normalisation is feature scaling (preprocessing).
  The gradient formula is applied exactly; the thetas are then de-normalised
  (§5) into real units. Without scaling, gradient descent diverges on mileages
  ~10^5.
- **Why simultaneous update?** Both partials must use the same (old) thetas.
- **Learning rate too big / too small?** Too big → overshoot and diverge (the
  program detects this and says "try a smaller --learning-rate"); too small →
  slow. Default 0.5 on normalised data.
- **How do you know it's correct?** Cost decreases every step and the thetas
  match the closed-form least-squares solution (tests assert both).
- **Why does the line slope down?** More mileage → lower price; `theta1 < 0`.
- **Bad input (letters, negative, empty, nan)?** Validated — a clear error and a
  non-zero exit, never a crash.
