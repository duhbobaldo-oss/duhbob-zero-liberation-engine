"""Regression checks and chronological comparisons on the shipped synthetic series."""
import runpy
import statistics
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = runpy.run_path(str(ROOT / "zero-four-paths.py"))


class EngineTests(unittest.TestCase):
    def test_invalid_contracts(self):
        states = [[0.0], [1.0], [2.0]]
        for model, controls in [
            ("origin_aware", [()]),
            ("unknown", [(), ()]),
            ("six_paths", [(0, 0), (1,)]),
            ("six_paths", [(0, 0), (1, float("nan"))]),
        ]:
            with self.subTest(model=model, controls=controls), self.assertRaises(ValueError):
                ENGINE["fit"](states, model, controls)
        with self.assertRaises(ValueError):
            ENGINE["predict"]([1], "linear", [[1]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("t,path1,path1\n0,1,2\n")
            with self.assertRaises(ValueError):
                ENGINE["read_series"](path, None)

    def test_dimensions_and_control_effects(self):
        for n in range(1, 5):
            for controlled in (False, True):
                origins, scales = [0.0] * n, [1.0] * n
                rows = ENGINE["demo_series"](origins, scales, controlled)[:150]
                result = ENGINE["evaluate"](
                    rows, origins, scales, [0] * n, 1, None,
                    [(0.3, 0.2)] if controlled else None, nonlinear=True,
                )
                if controlled:
                    record = result["scenario_forecast"][0]
                    for path, terms in record["components"].items():
                        self.assertAlmostEqual(sum(terms.values()), record["forecast"][path])
                else:
                    self.assertEqual(len(result["nonlinear_origin_forecast"][0]["forecast"]), n)

    def test_shipped_holdouts(self):
        for system, origins in [("burgers", [0]*4), ("lorenz", [0, 0, 27]), ("vanderpol", [1, 0])]:
            path = ROOT / "nonlinear-benchmarks" / (system + "_series.csv")
            rows = ENGINE["read_series"](path, None, six_paths=True)
            split = len(rows) * 7 // 10
            scales = [statistics.stdev(col) for col in zip(*(row[:-2] for _, row in rows[:split]))]
            metrics = ENGINE["evaluate"](
                rows, origins, scales, [0]*len(origins), 1, None, [rows[-1][1][-2:]], nonlinear=True
            )["mean_normalized_mae"]
            print(f"{system}: six={metrics['six_paths']:.6f}, nonlinear={metrics['nonlinear_six']:.6f}")
            if system == "lorenz":
                self.assertLess(metrics["nonlinear_six"], metrics["six_paths"])


if __name__ == "__main__":
    unittest.main()
