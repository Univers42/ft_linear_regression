"""Root-free unit tests for the regression core (stdlib unittest, zero deps)."""

from __future__ import annotations

import itertools
import math
import os
import tempfile
import unittest

from linear_regression import (
    Model,
    estimate_price,
    load_dataset,
    load_model,
    metrics,
    r_squared,
    save_model,
    train,
    train_fast,
)


def closed_form(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Reference least-squares solution to validate gradient descent against."""
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mean_x) ** 2 for x in xs
    )
    return mean_y - slope * mean_x, slope


def write_csv(text: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.write(fd, text.encode())
    os.close(fd)
    return path


class TestHypothesis(unittest.TestCase):
    def test_untrained_is_zero(self) -> None:
        self.assertEqual(estimate_price(50000, 0.0, 0.0), 0.0)

    def test_basic(self) -> None:
        self.assertAlmostEqual(estimate_price(100, 5.0, 2.0), 205.0)

    def test_negative_mileage(self) -> None:
        self.assertAlmostEqual(estimate_price(-10, 5.0, 2.0), -15.0)


class TestTraining(unittest.TestCase):
    def test_recovers_known_line(self) -> None:
        xs = [float(i) for i in range(20)]
        ys = [3.0 * x + 7.0 for x in xs]
        model, _ = train(xs, ys, 0.5, 50000)
        self.assertAlmostEqual(model.theta1, 3.0, places=3)
        self.assertAlmostEqual(model.theta0, 7.0, places=2)

    def test_negative_slope(self) -> None:
        xs = [float(i) for i in range(30)]
        ys = [100.0 - 2.5 * x for x in xs]
        model, _ = train(xs, ys, 0.5, 50000)
        self.assertAlmostEqual(model.theta1, -2.5, places=3)

    def test_zero_slope(self) -> None:
        xs = [float(i) for i in range(10)]
        ys = [42.0] * 10
        model, _ = train(xs, ys, 0.5, 5000)
        self.assertAlmostEqual(model.theta1, 0.0, places=4)
        self.assertAlmostEqual(model.theta0, 42.0, places=3)

    def test_two_points(self) -> None:
        model, _ = train([1.0, 2.0], [10.0, 20.0], 0.5, 50000)
        self.assertAlmostEqual(estimate_price(3.0, model.theta0, model.theta1), 30.0, places=1)

    def test_degenerate_same_x(self) -> None:
        # all-identical feature must not crash or divide by zero
        model, _ = train([5.0, 5.0, 5.0], [1.0, 2.0, 3.0], 0.5, 1000)
        self.assertTrue(math.isfinite(model.theta0))
        self.assertTrue(math.isfinite(model.theta1))

    def test_degenerate_same_y(self) -> None:
        model, _ = train([1.0, 2.0, 3.0], [7.0, 7.0, 7.0], 0.5, 1000)
        self.assertAlmostEqual(estimate_price(99.0, model.theta0, model.theta1), 7.0, places=2)

    def test_cost_is_non_increasing(self) -> None:
        xs, ys = load_dataset("data.csv")
        _, history = train(xs, ys, 0.5, 2000, tolerance=0.0)
        for a, b in itertools.pairwise(history):
            self.assertLessEqual(b, a + 1e-9)

    def test_high_lr_does_not_crash(self) -> None:
        xs, ys = load_dataset("data.csv")
        model, _ = train(xs, ys, 5.0, 5000)  # may diverge; must not raise
        self.assertIsInstance(model.theta0, float)


class TestFastEquivalence(unittest.TestCase):
    def _same(self, xs: list[float], ys: list[float]) -> None:
        a, _ = train(xs, ys, 0.5, 3000, tolerance=0.0)
        b, _ = train_fast(xs, ys, 0.5, 3000, tolerance=0.0)
        self.assertAlmostEqual(a.theta1, b.theta1, places=7)
        self.assertAlmostEqual(a.theta0, b.theta0, delta=1e-3)

    def test_on_dataset(self) -> None:
        self._same(*load_dataset("data.csv"))

    def test_on_synthetic(self) -> None:
        xs = [float((i * 97) % 9000) for i in range(500)]
        ys = [3.0 + 0.5 * x for x in xs]
        self._same(xs, ys)

    def test_fast_matches_closed_form(self) -> None:
        xs, ys = load_dataset("data.csv")
        model, _ = train_fast(xs, ys)
        b0, b1 = closed_form(xs, ys)
        self.assertAlmostEqual(model.theta1, b1, places=5)
        self.assertAlmostEqual(model.theta0, b0, delta=5.0)


class TestMetrics(unittest.TestCase):
    def test_dataset_matches_closed_form(self) -> None:
        xs, ys = load_dataset("data.csv")
        model, _ = train(xs, ys)
        b0, b1 = closed_form(xs, ys)
        self.assertAlmostEqual(model.theta1, b1, places=5)
        self.assertAlmostEqual(model.theta0, b0, delta=5.0)
        self.assertGreater(metrics(xs, ys, model)["r2"], 0.7)

    def test_perfect_fit_r2(self) -> None:
        xs = [1.0, 2.0, 3.0, 4.0]
        ys = [2.0, 4.0, 6.0, 8.0]
        model, _ = train(xs, ys, 0.5, 50000)
        self.assertGreater(r_squared(xs, ys, model), 0.999)

    def test_metrics_keys_non_negative(self) -> None:
        xs, ys = load_dataset("data.csv")
        mt = metrics(xs, ys, Model(8499.6, -0.0214))
        for key in ("mse", "rmse", "mae", "r2"):
            self.assertIn(key, mt)
        self.assertGreaterEqual(mt["mse"], 0.0)
        self.assertGreaterEqual(mt["mae"], 0.0)


class TestDatasetIO(unittest.TestCase):
    def test_header_skipped(self) -> None:
        xs, ys = load_dataset(write_csv("km,price\n1,2\n3,4\n"))
        self.assertEqual((xs, ys), ([1.0, 3.0], [2.0, 4.0]))

    def test_no_header(self) -> None:
        xs, _ = load_dataset(write_csv("1,2\n3,4\n"))
        self.assertEqual(xs, [1.0, 3.0])

    def test_blank_lines_skipped(self) -> None:
        xs, _ = load_dataset(write_csv("km,price\n1,2\n\n3,4\n   \n5,6\n"))
        self.assertEqual(xs, [1.0, 3.0, 5.0])

    def test_crlf(self) -> None:
        xs, _ = load_dataset(write_csv("km,price\r\n1,2\r\n3,4\r\n"))
        self.assertEqual(xs, [1.0, 3.0])

    def test_negative_values_ok(self) -> None:
        xs, ys = load_dataset(write_csv("-1,-2\n-3,-4\n"))
        self.assertEqual((xs, ys), ([-1.0, -3.0], [-2.0, -4.0]))

    def test_three_columns_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset(write_csv("1,2,3\n4,5,6\n"))

    def test_one_point_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset(write_csv("km,price\n1,2\n"))

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset(write_csv(""))

    def test_non_numeric_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset(write_csv("km,price\n1,2\nbad,row\n"))


class TestModelIO(unittest.TestCase):
    def test_load_missing_is_zero(self) -> None:
        self.assertEqual(load_model("/nonexistent/theta.csv"), Model(0.0, 0.0))

    def test_load_malformed_is_zero(self) -> None:
        self.assertEqual(load_model(write_csv("garbage\n")), Model(0.0, 0.0))

    def test_roundtrip(self) -> None:
        model = Model(8499.542790003594, -0.021448422837880933)
        path = write_csv("")
        save_model(model, path)
        self.assertEqual(load_model(path), model)


if __name__ == "__main__":
    unittest.main()
