"""Root-free unit tests for the regression core (stdlib unittest, zero deps)."""

from __future__ import annotations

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
)


class TestCore(unittest.TestCase):
    def test_estimate_price_untrained_is_zero(self) -> None:
        self.assertEqual(estimate_price(50000, 0.0, 0.0), 0.0)

    def test_estimate_price(self) -> None:
        self.assertAlmostEqual(estimate_price(100, 5.0, 2.0), 205.0)

    def test_recovers_known_line(self) -> None:
        xs = [float(i) for i in range(20)]
        ys = [3.0 * x + 7.0 for x in xs]
        model, _ = train(xs, ys, 0.5, 50000)
        self.assertAlmostEqual(model.theta1, 3.0, places=3)
        self.assertAlmostEqual(model.theta0, 7.0, places=2)

    def test_perfect_fit_r2(self) -> None:
        xs = [1.0, 2.0, 3.0, 4.0]
        ys = [2.0, 4.0, 6.0, 8.0]
        model, _ = train(xs, ys, 0.5, 50000)
        self.assertGreater(r_squared(xs, ys, model), 0.999)

    def test_dataset_matches_closed_form(self) -> None:
        xs, ys = load_dataset("data.csv")
        model, _ = train(xs, ys)
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / sum(
            (x - mean_x) ** 2 for x in xs
        )
        intercept = mean_y - slope * mean_x
        self.assertAlmostEqual(model.theta1, slope, places=5)
        self.assertAlmostEqual(model.theta0, intercept, delta=5.0)
        self.assertGreater(metrics(xs, ys, model)["r2"], 0.7)

    def test_load_missing_model_is_zero(self) -> None:
        self.assertEqual(load_model("/nonexistent/theta.csv"), Model(0.0, 0.0))

    def test_save_load_roundtrip(self) -> None:
        model = Model(8499.542790003594, -0.021448422837880933)
        fd, path = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        try:
            save_model(model, path)
            self.assertEqual(load_model(path), model)
        finally:
            os.unlink(path)

    def test_malformed_dataset_raises(self) -> None:
        fd, path = tempfile.mkstemp(suffix=".csv")
        os.write(fd, b"km,price\n1,2\nbad,row\n")
        os.close(fd)
        try:
            with self.assertRaises(ValueError):
                load_dataset(path)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
