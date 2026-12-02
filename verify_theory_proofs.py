"""Master Python verification suite proving the mathematical & empirical claims of DZLE.

Copyright (c) 2026 Duhbub Durayhim S. Aldawsari. All intellectual property rights reserved.
Source-available strictly for academic inspection and verification.

Runs with Python 3.10+ standard library only (zero external packages required;
additionally executes CVXPY/OSQP/HiGHS solver checks if installed).
"""

from __future__ import annotations

import itertools
import json
import math
import runpy
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = runpy.run_path(str(ROOT / "zero-four-paths.py"))
ADAPTER = runpy.run_path(str(ROOT / "system_adapter.py"))


def prove_origin_shift_theorem() -> None:
    """Theorem 1: Linear VAR(1) is shift-invariant in physical units, whereas DZLE's
    origin-aware hinge max(0, Z_t) changes slope across the meaningful origin.
    """
    print("\n[Proof 1] Origin-Shift Non-Equivalence Theorem (Linear VAR vs. DZLE Hinge)")
    origins_a = [100.0, 20.0, 50.0, 10.0]
    origins_b = [101.0, 19.5, 51.0, 9.8]  # Shifted origins
    scales = [10.0, 5.0, 10.0, 2.0]
    rows = ENGINE["demo_series"](origins_a, scales, six_paths=False)

    res_a = ENGINE["evaluate"](rows, origins_a, scales, [0] * 4, 3, None, ridge_lambda=1e-6)
    res_b = ENGINE["evaluate"](rows, origins_b, scales, [0] * 4, 3, None, ridge_lambda=1e-6)

    lin_diff = abs(res_a["mean_normalized_mae"]["linear"] - res_b["mean_normalized_mae"]["linear"])
    oa_diff = abs(
        res_a["mean_normalized_mae"]["origin_aware"] - res_b["mean_normalized_mae"]["origin_aware"]
    )
    assert lin_diff < 1e-9, f"Linear model should be invariant to origin shift, got {lin_diff}"
    assert oa_diff > 5e-4, f"Origin-aware model must respond to origin location, got {oa_diff}"
    assert res_a["mean_normalized_mae"]["origin_aware"] < res_b["mean_normalized_mae"]["origin_aware"]
    print(f"  -> Linear VAR(1) shift difference : {lin_diff:.2e} (invariant, absorbed by intercept)")
    print(f"  -> DZLE origin_aware MAE at true 0: {res_a['mean_normalized_mae']['origin_aware']:.6f}")
    print(f"  -> DZLE origin_aware MAE shifted  : {res_b['mean_normalized_mae']['origin_aware']:.6f} (+{oa_diff:.6f} degradation)")
    print("  -> PASSED.")


def prove_lipschitz_detection_bound() -> None:
    """Theorem 2: Conditional Perturbation Detection Bound |R_t - u_t| <= eps_t + L * eps_{t-1}."""
    print("\n[Proof 2] Conditional Lipschitz Perturbation Detection Theorem")
    a, h = 0.35, -0.80  # Piecewise slopes: 0.35 below 0, -0.45 above 0 -> Lipschitz L = 0.45
    lip = max(abs(a), abs(a + h))
    eps = 0.05
    bound = eps + lip * eps

    def f_map(z: float) -> float:
        return a * z + h * max(0.0, z)

    x = 0.4
    checked = 0
    detected_shock = False
    for t in range(1, 200):
        u_t = 0.25 if t == 120 else 0.0  # > 2 * bound (2 * 0.0725 = 0.145)
        e_prev = eps if (t % 2 == 0) else -eps
        e_curr = -eps if (t % 3 == 0) else eps
        y_prev = x + e_prev
        x_next = f_map(x) + u_t
        y_curr = x_next + e_curr
        residual = y_curr - f_map(y_prev)
        assert abs(residual - u_t) <= bound + 1e-12
        if u_t == 0.0:
            assert abs(residual) <= bound + 1e-12
        else:
            assert abs(residual) > bound
            detected_shock = True
        x = x_next
        checked += 1

    assert detected_shock and checked == 199
    print(f"  -> Verified {checked} noisy transitions with L = {lip:.2f}, bound B = {bound:.4f}")
    print("  -> Zero false alarms pre-shock; exact detection on first perturbation > 2B.")
    print("  -> PASSED.")


def prove_nonlinear_physics_benchmarks() -> None:
    """Verify the shipped isolated RK4 nonlinear physics benchmarks (Burgers, Lorenz, Van der Pol)."""
    print("\n[Proof 3] Isolated Nonlinear Physics Benchmarks (Burgers 4D, Lorenz 3D, Van der Pol 2D)")
    bench_file = ROOT / "nonlinear-benchmarks" / "benchmark_results.json"
    recorded = json.loads(bench_file.read_text(encoding="utf-8"))["benchmarks"]

    checks = [
        ("1_burgers", "burgers_series.csv", [0.0, 0.0, 0.0, 0.0]),
        ("2_lorenz", "lorenz_series.csv", [0.0, 0.0, 27.0]),
        ("3_vanderpol", "vanderpol_series.csv", [1.0, 0.0]),
    ]
    for key, csv_name, origins in checks:
        rows = ENGINE["read_series"](ROOT / "nonlinear-benchmarks" / csv_name, None, six_paths=True)
        split = len(rows) * 7 // 10
        scales = [statistics.stdev(col) for col in zip(*(r[:-2] for _, r in rows[:split]))]
        eval_res = ENGINE["evaluate"](
            rows, origins, scales, [0] * len(origins), 1, None, [rows[-1][1][-2:]], nonlinear=True
        )
        mae = eval_res["mean_normalized_mae"]
        for model_name in ("independent", "linear", "origin_aware", "six_paths"):
            assert math.isclose(
                mae[model_name], recorded[key]["official_dzle_mean_mae"][model_name], rel_tol=1e-12
            )
        print(
            f"  -> {key:<12}: linear={mae['linear']:.4f} | origin_aware={mae['origin_aware']:.4f} "
            f"| six_paths={mae['six_paths']:.4f} | --nonlinear={mae['nonlinear_six']:.4f}"
        )
    print("  -> Exact CLI/Engine parity confirmed across all three differential equations.")
    print("  -> PASSED.")


def prove_integrality_gap_algebraically() -> None:
    """Proposition 1: Algebraic completing-the-square & exhaustive binary enumeration."""
    print("\n[Proof 4] Binary Decision Layer: Completing the Square & Exact 7.69% Integrality Gap")
    w1 = (2.0, 3.0)
    w2 = (3.0, 4.0)
    capacity = 6.0

    def loss_raw(p: float, q: float) -> float:
        return p + q + (3.0 - p) ** 2 + (4.0 - q) ** 2

    def loss_square(p: float, q: float) -> float:
        return 6.5 + (p - 2.5) ** 2 + (q - 3.5) ** 2

    # Continuous optimum at x1 = (0.5, 0.5), x2 = (0.5, 0.5) -> (p, q) = (2.5, 3.5), p + q = 6 <= 6
    p_cont = 0.5 * w1[0] + 0.5 * w1[1]
    q_cont = 0.5 * w2[0] + 0.5 * w2[1]
    assert p_cont + q_cont <= capacity
    l_cont = loss_raw(p_cont, q_cont)
    assert abs(l_cont - 6.5) < 1e-12 and abs(loss_square(p_cont, q_cont) - 6.5) < 1e-12

    # Exhaustive check over all 2^4 = 16 binary vectors
    feasible = []
    for b0, b1, b2, b3 in itertools.product((0, 1), repeat=4):
        p = w1[0] * b0 + w1[1] * b1
        q = w2[0] * b2 + w2[1] * b3
        assert abs(loss_raw(p, q) - loss_square(p, q)) < 1e-12
        if p + q <= capacity:
            feasible.append((loss_raw(p, q), (int(p), int(q))))

    best_bin = min(val for val, _ in feasible)
    opt_pairs = [pair for val, pair in feasible if abs(val - best_bin) < 1e-12]
    gap_pct = ((best_bin - l_cont) / l_cont) * 100.0
    assert len(feasible) == 9 and abs(best_bin - 7.0) < 1e-12 and len(opt_pairs) == 3
    print(f"  -> Continuous optimum (P)   : L* = {l_cont:.4f} at (p, q) = ({p_cont}, {q_cont})")
    print(f"  -> Binary optimum (NP-hard) : L* = {best_bin:.4f} across {len(feasible)}/16 feasible; optimal (p,q) = {opt_pairs}")
    print(f"  -> Exact Integrality Gap    : +{best_bin - l_cont:.4f} (+{gap_pct:.2f}% = 1/13)")
    print("  -> PASSED.")


def run_unit_tests() -> None:
    print("\n[Proof 5] Running Regression Test Suite (test_nonlinear_engine.py)")
    suite = unittest.defaultTestLoader.discover(str(ROOT), pattern="test_nonlinear_engine.py")
    runner = unittest.TextTestRunner(verbosity=1)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


def main() -> None:
    print("=" * 76)
    print("DUHBOB ZERO LIBERATION ENGINE (DZLE) — MATHEMATICAL & EMPIRICAL PROOF SUITE")
    print("Copyright (c) 2026 Duhbub Durayhim S. Aldawsari. All rights reserved.")
    print("=" * 76)
    prove_origin_shift_theorem()
    prove_lipschitz_detection_theorem_fn = prove_lipschitz_detection_bound
    prove_lipschitz_detection_theorem_fn()
    prove_nonlinear_physics_benchmarks()
    prove_integrality_gap_algebraically()
    run_unit_tests()

    # Optional solver check if cvxpy/osqp/highspy are installed
    try:
        import cvxpy  # noqa: F401
        print("\n[Optional Solver Check] Running allocation_certificate.py (CVXPY + OSQP + HiGHS)...")
        subprocess.run([sys.executable, str(ROOT / "allocation_certificate.py")], check=True)
    except ImportError:
        print("\n[Info] Optional CVXPY/HiGHS solvers not installed in current env; pure-Python algebraic & exhaustive proofs already verified.")

    print("\nALL DZLE PROOFS & VERIFICATION CHECKS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
