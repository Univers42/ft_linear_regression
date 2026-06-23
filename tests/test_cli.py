"""End-to-end stress tests: drive the real CLI programs through ~80 inputs,
including weird/long/malformed ones. The hard invariant everywhere is "never
crash" — no Python traceback may ever reach stderr.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
TRAIN = str(ROOT / "train.py")
PREDICT = str(ROOT / "predict.py")
PRECISION = str(ROOT / "precision.py")
PLOT = str(ROOT / "plot.py")


def run(args: list[str], stdin: str | None = None, cwd: str | None = None):
    return subprocess.run(
        [PY, *args],
        input=stdin,
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=60,
    )


class CliCase(unittest.TestCase):
    def no_crash(self, r: subprocess.CompletedProcess) -> None:
        self.assertNotIn("Traceback (most recent call last)", r.stderr)

    def workdir(self, trained: bool) -> str:
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        shutil.copy(ROOT / "data.csv", d)
        if trained:
            self.assertEqual(run([TRAIN], cwd=d).returncode, 0)
        return d


class TestPredict(CliCase):
    VALID: ClassVar[list[str]] = [
        "0",
        "1",
        "42",
        "100",
        "50000",
        "100000",
        "240000",
        "999999",
        "1000000",
        "50000.5",
        "5e4",
        "5E4",
        "+50000",
        " 50000 ",
        "1_000",
        "0.0",
        "-0",
        "1e308",
        "00050000",
    ]
    INVALID: ClassVar[list[str]] = [
        "abc",
        "-5",
        "-100",
        "nan",
        "NaN",
        "inf",
        "-inf",
        "Infinity",
        "1e999",
        "1e309",
        "0x10",
        "12.3.4",
        "--",
        "5,000",
        "1/2",
        "",
        "   ",
        "\t",
        "one",
        "$5",
        "5%",
        "1 000",
        "+",
        ".",
        "9" * 5000,
        "a" * 5000,
    ]
    WEIRD: ClassVar[list[str]] = ["３", "٤٢", "①", "   -0  ", "  +1e2 "]  # noqa: RUF001

    def test_valid_arg(self) -> None:
        d = self.workdir(trained=True)
        for km in self.VALID:
            with self.subTest(km=km):
                r = run([PREDICT, km], cwd=d)
                self.no_crash(r)
                self.assertEqual(r.returncode, 0, f"{km!r}: {r.stderr}")
                self.assertIn("Estimated price", r.stdout)

    def test_invalid_arg(self) -> None:
        d = self.workdir(trained=True)
        for km in self.INVALID:
            with self.subTest(km=km):
                r = run([PREDICT, km], cwd=d)
                self.no_crash(r)
                self.assertEqual(r.returncode, 1, f"{km!r} -> {r.returncode}")

    def test_weird_never_crashes(self) -> None:
        d = self.workdir(trained=True)
        for km in self.WEIRD:
            with self.subTest(km=km):
                r = run([PREDICT, km], cwd=d)
                self.no_crash(r)
                self.assertIn(r.returncode, (0, 1))

    def test_untrained_is_zero(self) -> None:
        d = self.workdir(trained=False)
        r = run([PREDICT, "50000"], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 0)
        self.assertIn("0.00", r.stdout)

    def test_stdin_paths(self) -> None:
        d = self.workdir(trained=True)
        cases = [("50000\n", 0), ("  50000 \n", 0), ("abc\n", 1), ("\n", 1), ("", 1)]
        for stdin, code in cases:
            with self.subTest(stdin=stdin):
                r = run([PREDICT], stdin=stdin, cwd=d)
                self.no_crash(r)
                self.assertEqual(r.returncode, code, f"{stdin!r}")


class TestTrain(CliCase):
    def test_defaults(self) -> None:
        d = self.workdir(trained=False)
        r = run([TRAIN], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 0)
        self.assertIn("R^2", r.stdout)
        self.assertTrue((Path(d) / "theta.csv").exists())

    def test_valid_hyperparams(self) -> None:
        d = self.workdir(trained=False)
        variants = [
            ["--learning-rate", "0.1"],
            ["--learning-rate", "1.0"],
            ["--iterations", "1"],
            ["--iterations", "100"],
            ["--iterations", "100000"],
            ["--fast"],
            ["--fast", "--iterations", "2000"],
            ["--learning-rate", "0.05", "--fast"],
        ]
        for v in variants:
            with self.subTest(v=v):
                r = run([TRAIN, *v], cwd=d)
                self.no_crash(r)
                self.assertEqual(r.returncode, 0, f"{v}: {r.stderr}")

    def test_invalid_hyperparams(self) -> None:
        d = self.workdir(trained=False)
        for v in [
            ["--learning-rate", "0"],
            ["--learning-rate", "-1"],
            ["--iterations", "0"],
            ["--iterations", "-5"],
        ]:
            with self.subTest(v=v):
                r = run([TRAIN, *v], cwd=d)
                self.no_crash(r)
                self.assertEqual(r.returncode, 1)

    def test_argparse_errors_are_graceful(self) -> None:
        d = self.workdir(trained=False)
        for v in [["--learning-rate", "abc"], ["--iterations", "xyz"], ["--nope"]]:
            with self.subTest(v=v):
                r = run([TRAIN, *v], cwd=d)
                self.no_crash(r)
                self.assertEqual(r.returncode, 2)  # argparse usage error

    def test_divergence_detected(self) -> None:
        d = self.workdir(trained=False)
        r = run([TRAIN, "--learning-rate", "50"], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 1)
        self.assertIn("diverged", r.stderr)

    def test_bad_datasets(self) -> None:
        d = self.workdir(trained=False)
        files = {
            "missing.csv": None,
            "empty.csv": "",
            "one.csv": "km,price\n1,2\n",
            "header.csv": "km,price\n",
            "cols.csv": "1,2,3\n4,5,6\n",
            "text.csv": "km,price\na,b\n",
        }
        for name, content in files.items():
            with self.subTest(name=name):
                path = Path(d) / name
                if content is not None:
                    path.write_text(content)
                r = run([TRAIN, "--data", str(path)], cwd=d)
                self.no_crash(r)
                self.assertEqual(r.returncode, 1, name)

    def test_large_dataset(self) -> None:
        d = self.workdir(trained=False)
        path = Path(d) / "big.csv"
        path.write_text("km,price\n" + "\n".join(f"{i},{8000 - i}" for i in range(5000)))
        r = run([TRAIN, "--data", str(path), "--fast"], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 0)


class TestPrecisionPlot(CliCase):
    def test_precision_trained(self) -> None:
        d = self.workdir(trained=True)
        r = run([PRECISION], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 0)
        self.assertIn("R^2", r.stdout)

    def test_precision_untrained_warns(self) -> None:
        d = self.workdir(trained=False)
        r = run([PRECISION], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 0)
        self.assertIn("untrained", r.stderr)

    def test_precision_bad_data(self) -> None:
        d = self.workdir(trained=True)
        r = run([PRECISION, "/nonexistent.csv"], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 1)

    def test_plot_writes_svg(self) -> None:
        d = self.workdir(trained=True)
        r = run([PLOT, "--svg"], cwd=d)  # force SVG so the assertion is env-independent
        self.no_crash(r)
        self.assertEqual(r.returncode, 0)
        svg = Path(d) / "regression.svg"
        self.assertTrue(svg.exists())
        import xml.dom.minidom as minidom

        minidom.parse(str(svg))  # raises if malformed
        self.assertEqual(svg.read_text().count("<circle"), 24)

    def test_plot_untrained(self) -> None:
        d = self.workdir(trained=False)
        r = run([PLOT], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 0)

    def test_plot_bad_data(self) -> None:
        d = self.workdir(trained=True)
        r = run([PLOT, "/nonexistent.csv"], cwd=d)
        self.no_crash(r)
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
