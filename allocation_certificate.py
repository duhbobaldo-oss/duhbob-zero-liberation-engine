"""
allocation_certificate.py
Independent algebraic, exhaustive, and solver-based verification of the
DZLE binary allocation layer:
  - Completing the square: L(p, q) = 6.5 + (p - 2.5)^2 + (q - 3.5)^2
  - Continuous relaxation (Class P, Convex QP via OSQP): L* = 6.5
  - Binary allocation (NP-hard, Exact Tangent-Line MILP via HiGHS): L* = 7.0
  - Exact integrality gap: +0.5000 (+7.69%)

Requirements:
    pip install numpy cvxpy osqp highspy
"""

from __future__ import annotations

import importlib.util
import itertools
import pathlib
import time
import numpy as np
import cvxpy as cp


def quadratic_loss(p: float, q: float) -> float:
    """Original quadratic allocation loss: p + q + (3 - p)^2 + (4 - q)^2."""
    return p + q + (3.0 - p) ** 2 + (4.0 - q) ** 2


def completed_square_loss(p: float, q: float) -> float:
    """Algebraic identity obtained by completing the square."""
    return 6.5 + (p - 2.5) ** 2 + (q - 3.5) ** 2


def tangent_linear_square(expr, grid_values):
    """
    Exact epigraph linearization of (expr)^2 on integer points in grid_values:
        (expr)^2 = max_{v in grid_values} (2*v*expr - v^2)
    """
    t = cp.Variable()
    constraints = [t >= 2.0 * v * expr - (v ** 2) for v in grid_values]
    return t, constraints


def load_dzle_reference_state() -> list[float] | None:
    """
    Optionally call fit() and predict() from zero-four-paths.py in the project
    root to confirm end-to-end integration before solving the allocation layer.
    """
    engine_path = pathlib.Path(__file__).resolve().parent / "zero-four-paths.py"
    if not engine_path.exists():
        return None

    spec = importlib.util.spec_from_file_location("dzle_engine", engine_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Minimal 2-path synthetic trajectory to obtain a valid reference forecast
    states = [
        [0.0, 0.0],
        [0.4, 0.6],
        [0.9, 1.1],
        [0.5, 0.8],
        [0.2, 0.3],
        [0.7, 1.0],
    ]
    controls = [(0.1, 0.0), (0.6, 0.1), (0.8, 0.4), (0.2, 0.6), (0.5, 0.2)]
    coefs = module.fit(states, "six_paths", controls, ridge_lambda=1.0)
    return module.predict(states[-1], "six_paths", coefs, controls=(0.7, 0.0))


def verify_exhaustive_enumeration(w1: np.ndarray, w2: np.ndarray, capacity: float):
    """Independent brute-force check over all 2^4 = 16 binary decisions."""
    all_combos = list(itertools.product((0, 1), repeat=4))
    assert len(all_combos) == 16

    feasible = []
    for bits in all_combos:
        x1 = np.array(bits[:2], dtype=float)
        x2 = np.array(bits[2:], dtype=float)
        p = float(w1 @ x1)
        q = float(w2 @ x2)
        if p + q <= capacity + 1e-12:
            val = quadratic_loss(p, q)
            alg = completed_square_loss(p, q)
            assert abs(val - alg) < 1e-12, "Completing-the-square identity failed."
            feasible.append((val, p, q, bits[:2], bits[2:]))

    assert len(feasible) == 9, f"Expected 9 feasible combinations, got {len(feasible)}"
    best_val = min(row[0] for row in feasible)
    assert abs(best_val - 7.0) < 1e-12, f"Expected binary optimum 7.0, got {best_val}"

    optimal = [row for row in feasible if abs(row[0] - best_val) < 1e-12]
    assert len(optimal) == 3, f"Expected 3 optimal combinations, got {len(optimal)}"
    return feasible, optimal


def run_certificate() -> None:
    w1 = np.array([2.0, 3.0], dtype=float)
    w2 = np.array([3.0, 4.0], dtype=float)
    capacity = 6.0

    # Optional hook to DZLE engine
    ref_state = load_dzle_reference_state()
    if ref_state is not None:
        print(f"DZLE engine hook verified (reference 2-path forecast): {[round(v, 4) for v in ref_state]}")
    else:
        print("DZLE engine file not found in current directory; running standalone allocation certificate.")

    # Verify tangent envelope exactness on all relevant integer residuals
    grid = range(-5, 6)
    for u in grid:
        envelope = max(2.0 * v * u - v * v for v in grid)
        assert abs(envelope - u * u) < 1e-12

    # ------------------------------------------------------------------
    # (A) Continuous Relaxation (Class P — Convex QP via OSQP)
    # ------------------------------------------------------------------
    x1_c = cp.Variable(2)
    x2_c = cp.Variable(2)
    p_c = w1 @ x1_c
    q_c = w2 @ x2_c

    loss_c = p_c + q_c + cp.square(3.0 - p_c) + cp.square(4.0 - q_c)
    prob_c = cp.Problem(
        cp.Minimize(loss_c),
        [
            x1_c >= 0.0,
            x1_c <= 1.0,
            x2_c >= 0.0,
            x2_c <= 1.0,
            p_c + q_c <= capacity,
        ],
    )
    t0 = time.perf_counter()
    prob_c.solve(solver=cp.OSQP, eps_abs=1e-9, eps_rel=1e-9)
    t_cont_ms = (time.perf_counter() - t0) * 1000.0

    p_c_val, q_c_val = float(p_c.value), float(q_c.value)
    loss_c_exact = quadratic_loss(p_c_val, q_c_val)
    loss_c_alg = completed_square_loss(p_c_val, q_c_val)

    # ------------------------------------------------------------------
    # (B) Binary Decision Path (NP-Hard — Exact Tangent MILP via HiGHS)
    # ------------------------------------------------------------------
    x1_b = cp.Variable(2, boolean=True)
    x2_b = cp.Variable(2, boolean=True)
    p_b = w1 @ x1_b
    q_b = w2 @ x2_b

    t1, cons1 = tangent_linear_square(3.0 - p_b, grid)
    t2, cons2 = tangent_linear_square(4.0 - q_b, grid)

    prob_b = cp.Problem(
        cp.Minimize(p_b + q_b + t1 + t2),
        [p_b + q_b <= capacity] + cons1 + cons2,
    )
    t0 = time.perf_counter()
    prob_b.solve(solver=cp.HIGHS)
    t_bin_ms = (time.perf_counter() - t0) * 1000.0

    x1_b_val = np.round(x1_b.value).astype(int)
    x2_b_val = np.round(x2_b.value).astype(int)
    p_b_val = float(w1 @ x1_b_val)
    q_b_val = float(w2 @ x2_b_val)

    # Re-evaluate binary solution on the original quadratic objective
    loss_b_exact = quadratic_loss(p_b_val, q_b_val)
    loss_b_alg = completed_square_loss(p_b_val, q_b_val)

    # ------------------------------------------------------------------
    # (C) Independent Exhaustive Verification & Strict Assertions
    # ------------------------------------------------------------------
    feasible, optimal = verify_exhaustive_enumeration(w1, w2, capacity)

    assert np.all((x1_b_val == 0) | (x1_b_val == 1))
    assert np.all((x2_b_val == 0) | (x2_b_val == 1))
    assert p_c_val + q_c_val <= capacity + 1e-6
    assert p_b_val + q_b_val <= capacity + 1e-9
    assert abs(loss_c_exact - 6.5) < 1e-6
    assert abs(loss_c_alg - 6.5) < 1e-6
    assert abs(float(prob_b.value) - 7.0) < 1e-6
    assert abs(loss_b_exact - 7.0) < 1e-6
    assert abs(loss_b_alg - 7.0) < 1e-6

    gap_abs = loss_b_exact - loss_c_exact
    gap_pct = (gap_abs / loss_c_exact) * 100.0
    assert abs(gap_abs - 0.5) < 1e-6

    # ------------------------------------------------------------------
    # (D) Summary Output
    # ------------------------------------------------------------------
    print("\n=== Allocation Certificate (Completing the Square & Integrality Gap) ===")
    print(f"Continuous (P)   : (p, q) = ({p_c_val:.2f}, {q_c_val:.2f}) | cap = {p_c_val + q_c_val:.2f}/{capacity:.0f} "
          f"| Loss = {loss_c_exact:.4f} (Alg = {loss_c_alg:.4f}) | Time = {t_cont_ms:.1f} ms")
    print(f"Binary (NP-hard) : (p, q) = ({p_b_val:.0f}, {q_b_val:.0f})     | cap = {p_b_val + q_b_val:.0f}/{capacity:.0f} "
          f"| Loss = {loss_b_exact:.4f} (Alg = {loss_b_alg:.4f}) | Time = {t_bin_ms:.1f} ms")
    print(f"Integrality Gap  : +{gap_abs:.4f} (+{gap_pct:.2f}%)")
    print(f"Exhaustive Check : 16 total combinations | {len(feasible)} feasible | {len(optimal)} optimal at L = 7.0:")
    for val, p, q, bx1, bx2 in optimal:
        print(f"  -> (p={p:.0f}, q={q:.0f}) via x1={bx1}, x2={bx2} | L = {val:.1f}")
    print("\nVERIFICATION PASSED (exit code 0).")


if __name__ == "__main__":
    run_certificate()