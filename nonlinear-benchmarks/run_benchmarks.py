"""Independent nonlinear physics benchmarks for Duhbob Zero Liberation Engine (DZLE).

Tests three canonical nonlinear dynamical systems strictly in isolation using only
Python's standard library, system_adapter.py, and zero-four-paths.py:
  1. 1D Viscous Burgers' Equation (4 spatial sensor paths)
  2. Lorenz-63 Chaotic System (3 coupled state paths: x, y, z)
  3. Forced Van der Pol Relaxation Oscillator (2 state paths: x, dx/dt)
"""

import csv
import json
import math
import random
import runpy
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
ENGINE = runpy.run_path(str(PROJECT_ROOT / "zero-four-paths.py"))
ADAPTER = runpy.run_path(str(PROJECT_ROOT / "system_adapter.py"))

ALL_METHODS = ("persistence", "independent", "linear", "origin_aware", "six_paths")
RIDGE_CANDIDATES = (1e-6, 0.01, 0.1, 1.0, 5.0, 15.0, 50.0)


def rk4_step(state, t, dt, rhs):
    k1 = rhs(state, t)
    s2 = [x + 0.5 * dt * dx for x, dx in zip(state, k1)]
    k2 = rhs(s2, t + 0.5 * dt)
    s3 = [x + 0.5 * dt * dx for x, dx in zip(state, k2)]
    k3 = rhs(s3, t + 0.5 * dt)
    s4 = [x + dt * dx for x, dx in zip(state, k3)]
    k4 = rhs(s4, t + dt)
    return [
        x + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d)
        for x, a, b, c, d in zip(state, k1, k2, k3, k4)
    ]


def generate_control_schedule(total_steps, seed):
    """Generate realistic sparse shock pulses d_k in [0,1] and delayed relief u_k in [0,1]."""
    rng = random.Random(seed)
    controls = []
    d_prev = 0.0
    for k in range(total_steps):
        if d_prev < 0.2 and rng.random() < 0.08:
            d_k = round(rng.uniform(0.55, 1.0), 4)
        elif d_prev >= 0.2 and rng.random() < 0.35:
            d_k = round(max(0.0, d_prev * rng.uniform(0.5, 0.85)), 4)
        else:
            d_k = 0.0
        if d_prev >= 0.5:
            u_k = round(min(1.0, d_prev * rng.uniform(0.6, 0.95)), 4)
        elif d_k >= 0.7 and rng.random() < 0.3:
            u_k = round(rng.uniform(0.3, 0.6), 4)
        else:
            u_k = 0.0
        controls.append((d_k, u_k))
        d_prev = d_k
    return controls


# ============================================================================
# 1. 1D Viscous Burgers' Equation: du/dt + u du/dx = nu d2u/dx2 + forcing + d_k
# ============================================================================
def simulate_burgers(total_steps=1200, dt_obs=0.08, substeps=60, nu=0.05, nx=64, seed=101):
    """Simulate 1D Viscous Burgers PDE on periodic [0, 2*pi) with 4 fixed spatial sensors.

    Uses exact energy-conserving skew-symmetric discretization of u * du/dx:
      (1/3) * u * du/dx + (1/3) * d(u^2)/dx
    to prevent finite-difference aliasing blowup at sharp shock fronts.
    """
    dx = 2.0 * math.pi / nx
    dt = dt_obs / substeps
    xs = [i * dx for i in range(nx)]
    u = [0.8 * math.sin(x) + 0.35 * math.cos(2.0 * x) for x in xs]
    # Sensor locations: compression crest (pi/2), pre-shock ramp (3pi/4),
    # shock front (pi), and rarefaction trough (3pi/2)
    probes = (nx // 4, (3 * nx) // 8, nx // 2, (3 * nx) // 4)
    controls = generate_control_schedule(total_steps, seed)

    def burgers_rhs(field, time_now, d_val=0.0, u_val=0.0):
        out = [0.0] * nx
        for i in range(nx):
            um = field[(i - 1) % nx]
            ui = field[i]
            up = field[(i + 1) % nx]
            adv = (ui * (up - um) + (up * up - um * um)) / (6.0 * dx)
            uxx = (up - 2.0 * ui + um) / (dx * dx)
            bg = 0.35 * math.sin(xs[i] - 0.6 * time_now)
            shock_drive = 1.8 * d_val * math.sin(xs[i])
            relief_damp = -1.2 * u_val * ui
            out[i] = -adv + nu * uxx + bg + shock_drive + relief_damp
        return out

    # Warmup to settle onto traveling steepened wave regime
    t = 0.0
    for _ in range(100 * substeps):
        u = rk4_step(u, t, dt, burgers_rhs)
        t += dt

    rows = []
    max_grad_history = []
    for k in range(total_steps):
        d_k, u_k = controls[k]
        probe_vals = [u[idx] for idx in probes]
        max_steepness = max(
            abs(u[(i + 1) % nx] - u[(i - 1) % nx]) / (2.0 * dx) for i in range(nx)
        )
        max_grad_history.append(max_steepness)
        rows.append({
            "t": k,
            "u_crest": probe_vals[0],
            "u_ramp": probe_vals[1],
            "u_shock": probe_vals[2],
            "u_trough": probe_vals[3],
            "hazard_intensity": d_k,
            "intervention_intensity": u_k,
        })
        for _ in range(substeps):
            u = rk4_step(u, t, dt, lambda fld, tm, dv=d_k, uv=u_k: burgers_rhs(fld, tm, dv, uv))
            t += dt

    meta = {
        "equation": "du/dt + u du/dx = nu d2u/dx2 + bg(x,t) + d_k(x) - u_k(x)",
        "nu": nu,
        "nx": nx,
        "dt_obs": dt_obs,
        "substeps": substeps,
        "max_spatial_gradient": max(max_grad_history),
        "mean_spatial_gradient": statistics.mean(max_grad_history),
        "fields": ("u_crest", "u_ramp", "u_shock", "u_trough"),
        "meaningful_origins": [0.0, 0.0, 0.0, 0.0],
        "naive_origins": [1.5, 1.5, 1.5, 1.5],
        "origin_meaning": "Zero velocity stagnation / advection sign-reversal threshold (u = 0)",
    }
    return rows, meta


# ============================================================================
# 2. Lorenz Chaotic System: dx/dt = s(y-x), dy/dt = x(r-z)-y + d_k, dz/dt = xy - b z
# ============================================================================
def simulate_lorenz(total_steps=1200, dt_obs=0.05, substeps=50,
                    sigma=10.0, rho=28.0, beta=8.0 / 3.0, seed=202):
    """Simulate 3D Lorenz-63 strange attractor driven by shock pulses d_k and control u_k."""
    dt = dt_obs / substeps
    state = [1.0, 1.0, 20.0]
    controls = generate_control_schedule(total_steps, seed)

    # Settle onto the strange attractor
    t = 0.0
    for _ in range(200 * substeps):
        def rhs_warm(s, _time):
            x, y, z = s
            return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]
        state = rk4_step(state, t, dt, rhs_warm)
        t += dt

    # Also measure Butterfly Effect divergence with 1e-5 perturbation on identical unforced flow
    pert_state = [state[0] + 1e-5, state[1], state[2]]
    ref_state = list(state)
    t_div = 0.0
    divergences = []
    for step_idx in range(400):
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref_state, pert_state)))
        divergences.append((round(step_idx * dt_obs, 4), dist))
        for _ in range(substeps):
            def rhs_free(s, _time):
                x, y, z = s
                return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]
            ref_state = rk4_step(ref_state, t_div, dt, rhs_free)
            pert_state = rk4_step(pert_state, t_div, dt, rhs_free)
            t_div += dt

    rows = []
    lobe_switches = 0
    for k in range(total_steps):
        d_k, u_k = controls[k]
        if k > 0 and (state[0] >= 0) != (rows[-1]["x"] >= 0):
            lobe_switches += 1
        rows.append({
            "t": k,
            "x": state[0],
            "y": state[1],
            "z": state[2],
            "hazard_intensity": d_k,
            "intervention_intensity": u_k,
        })
        for _ in range(substeps):
            def rhs(s, _time, d_val=d_k, u_val=u_k):
                x, y, z = s
                # d_k injects thermal buoyancy shock in dy/dt; u_k applies stabilizing feedback
                dy_shock = 18.0 * d_val - 12.0 * u_val * (y / 10.0)
                return [sigma * (y - x), x * (rho - z) - y + dy_shock, x * y - beta * z]
            state = rk4_step(state, t, dt, rhs)
            t += dt

    # Time for 1e-5 perturbation to exceed 1.0 unit on attractor
    t_exceed_1 = next((tm for tm, dst in divergences if dst >= 1.0), None)
    meta = {
        "equation": "dx/dt = sigma(y-x), dy/dt = x(rho-z) - y + d_k - u_k, dz/dt = xy - beta z",
        "sigma": sigma,
        "rho": rho,
        "beta": beta,
        "dt_obs": dt_obs,
        "substeps": substeps,
        "lyapunov_time_approx": 1.104,
        "steps_per_lyapunov_time": round(1.104 / dt_obs, 2),
        "lobe_switches_observed": lobe_switches,
        "perturbation_1e5_exceeds_1_at_time": t_exceed_1,
        "perturbation_1e5_final_distance_at_20s": divergences[-1][1],
        "fields": ("x", "y", "z"),
        "meaningful_origins": [0.0, 0.0, rho - 1.0],
        "naive_origins": [0.0, 0.0, 0.0],
        "origin_meaning": "Butterfly lobe separatrix (x=0, y=0) and convective equilibrium plane (z = rho - 1 = 27)",
    }
    return rows, meta


# ============================================================================
# 3. Forced Van der Pol Oscillator: x'' - mu(1 - x^2)x' + x = A sin(w t) + d_k
# ============================================================================
def simulate_vanderpol(total_steps=1200, dt_obs=0.10, substeps=50,
                       mu=4.0, amp=1.2, omega=0.8, seed=303):
    """Simulate stiff Forced Van der Pol relaxation oscillator (2 state paths: x, v=dx/dt)."""
    dt = dt_obs / substeps
    state = [0.5, 0.0]
    controls = generate_control_schedule(total_steps, seed)

    t = 0.0
    for _ in range(150 * substeps):
        def rhs_warm(s, time_now):
            x, v = s
            return [v, mu * (1.0 - x * x) * v - x + amp * math.sin(omega * time_now)]
        state = rk4_step(state, t, dt, rhs_warm)
        t += dt

    rows = []
    violent_jumps = 0
    for k in range(total_steps):
        d_k, u_k = controls[k]
        if k > 0 and abs(state[1] - rows[-1]["v"]) > 3.0:
            violent_jumps += 1
        rows.append({
            "t": k,
            "x": state[0],
            "v": state[1],
            "hazard_intensity": d_k,
            "intervention_intensity": u_k,
        })
        for _ in range(substeps):
            def rhs(s, time_now, d_val=d_k, u_val=u_k):
                x, v = s
                drive = amp * math.sin(omega * time_now) + 2.5 * d_val - 1.6 * u_val * v
                return [v, mu * (1.0 - x * x) * v - x + drive]
            state = rk4_step(state, t, dt, rhs)
            t += dt

    meta = {
        "equation": "d2x/dt2 - mu(1 - x^2)dx/dt + x = A sin(omega t) + d_k - u_k",
        "mu": mu,
        "A": amp,
        "omega": omega,
        "dt_obs": dt_obs,
        "substeps": substeps,
        "violent_velocity_jumps_gt_3": violent_jumps,
        "fields": ("x", "v"),
        "meaningful_origins": [1.0, 0.0],
        "alt_origins_zero": [0.0, 0.0],
        "origin_meaning": "Damping-sign bifurcation threshold x = 1.0 (where 1 - x^2 flips from energy pumping to dissipation) and v = 0",
    }
    return rows, meta


# ============================================================================
# Evaluation strictly via DZLE (system_adapter.py + zero-four-paths.py)
# ============================================================================
def write_dzle_csv(path, rows, fields):
    """Write CSV compatible with zero-four-paths.py CLI (t, path1..pathN, hazard, treatment)."""
    n = len(fields)
    headers = ["t", *[f"path{i+1}" for i in range(n)], "hazard", "treatment"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            out = {"t": row["t"], "hazard": row["hazard_intensity"], "treatment": row["intervention_intensity"]}
            for i, field in enumerate(fields):
                out[f"path{i+1}"] = row[field]
            writer.writerow(out)


def evaluate_system(name, rows, meta):
    """Evaluate one dynamical system completely independently using DZLE."""
    fields = meta["fields"]
    origins = meta["meaningful_origins"]
    adapter = ADAPTER["SystemAdapter"](name, fields)

    parsed = [adapter.read_row(row) for row in rows]
    raw_states = [item[0] for item in parsed]
    controls = [item[1] for item in parsed]

    split = len(rows) * 7 // 10  # 840 train, 360 holdout (exact DZLE split)
    train_raw = raw_states[:split]
    scales = [statistics.stdev(col) for col in zip(*train_raw)]

    # 1. Direct call to ENGINE["evaluate"] (exact official DZLE pipeline)
    dzle_rows = [
        (row["t"], [*raw_states[idx], *controls[idx]])
        for idx, row in enumerate(rows)
    ]
    horizon = 10
    holdout_last_controls = controls[-1:] * horizon
    official_eval = ENGINE["evaluate"](
        dzle_rows,
        origins=origins,
        scales=scales,
        origin_times=[0] * len(fields),
        horizon=horizon,
        threshold=0.5,
        scenario=holdout_last_controls,
        time_step=meta["dt_obs"],
        clock_origin=0.0,
        ridge_lambda=1e-6,
    )

    # 2. Comprehensive holdout metrics across all 5 methods + Persistence + R^2 + NRMSE + DirAcc + Shock window
    norm_states = [
        [(val - orig) / scl for val, orig, scl in zip(st, origins, scales)]
        for st in raw_states
    ]
    # Nested validation on last 120 steps of training to select optimal ridge_lambda without leakage
    val_len = 120
    val_start = split - val_len
    selected_lambdas = {}
    for method in ALL_METHODS[1:]:
        best_lam = 1e-6
        best_score = float("inf")
        for lam in RIDGE_CANDIDATES:
            errs = []
            # Evaluate in blocks of 10 inside validation tail for speed & zero leakage
            fit_inner = ENGINE["fit"](norm_states[:val_start], method, controls[:val_start - 1], ridge_lambda=lam)
            for v_idx in range(val_start, split):
                pred_v = ENGINE["predict"](norm_states[v_idx - 1], method, fit_inner, controls[v_idx - 1])
                errs.append(statistics.mean(abs(a - p) for a, p in zip(norm_states[v_idx], pred_v)))
            sc = statistics.mean(errs)
            if sc < best_score:
                best_score = sc
                best_lam = lam
        selected_lambdas[method] = best_lam

    fits_default = {
        m: ENGINE["fit"](norm_states[:split], m, controls[:split - 1], ridge_lambda=1e-6)
        for m in ALL_METHODS[1:]
    }
    fits_tuned = {
        m: ENGINE["fit"](norm_states[:split], m, controls[:split - 1], ridge_lambda=selected_lambdas[m])
        for m in ALL_METHODS[1:]
    }

    def collect_metrics(fits_map):
        n = len(fields)
        abs_errs = {m: [[] for _ in range(n)] for m in ALL_METHODS}
        sq_errs = {m: [[] for _ in range(n)] for m in ALL_METHODS}
        shock_abs_errs = {m: [] for m in ALL_METHODS}
        quiet_abs_errs = {m: [] for m in ALL_METHODS}
        dir_hits = {m: [0, 0] for m in ALL_METHODS}
        dir_hits_shock = {m: [0, 0] for m in ALL_METHODS}

        actual_holdout_cols = list(zip(*norm_states[split:]))
        var_cols = [statistics.pvariance(col) for col in actual_holdout_cols]
        std_cols = [math.sqrt(v) for v in var_cols]

        for idx in range(split, len(norm_states)):
            prev_s = norm_states[idx - 1]
            curr_s = norm_states[idx]
            ctrl = controls[idx - 1]
            is_shock = max(ctrl) >= 0.5

            preds = {"persistence": list(prev_s)}
            for m in ALL_METHODS[1:]:
                preds[m] = ENGINE["predict"](prev_s, m, fits_map[m], ctrl)

            for m, pred in preds.items():
                step_ae = []
                for j in range(n):
                    err = curr_s[j] - pred[j]
                    abs_errs[m][j].append(abs(err))
                    sq_errs[m][j].append(err * err)
                    step_ae.append(abs(err))

                    actual_delta = curr_s[j] - prev_s[j]
                    pred_delta = pred[j] - prev_s[j]
                    if abs(actual_delta) > 1e-9 and abs(pred_delta) > 1e-9:
                        dir_hits[m][1] += 1
                        if (actual_delta > 0) == (pred_delta > 0):
                            dir_hits[m][0] += 1
                        if is_shock:
                            dir_hits_shock[m][1] += 1
                            if (actual_delta > 0) == (pred_delta > 0):
                                dir_hits_shock[m][0] += 1
                mean_step = statistics.mean(step_ae)
                if is_shock:
                    shock_abs_errs[m].append(mean_step)
                else:
                    quiet_abs_errs[m].append(mean_step)

        summary = {}
        for m in ALL_METHODS:
            mae_by_field = {fields[j]: statistics.mean(abs_errs[m][j]) for j in range(n)}
            rmse_by_field = {fields[j]: math.sqrt(statistics.mean(sq_errs[m][j])) for j in range(n)}
            nrmse_by_field = {
                fields[j]: rmse_by_field[fields[j]] / std_cols[j] for j in range(n)
            }
            r2_by_field = {
                fields[j]: 1.0 - (statistics.mean(sq_errs[m][j]) / var_cols[j])
                for j in range(n)
            }
            summary[m] = {
                "mean_normalized_mae": statistics.mean(mae_by_field.values()),
                "mae_by_field": mae_by_field,
                "mean_nrmse": statistics.mean(nrmse_by_field.values()),
                "mean_r2": statistics.mean(r2_by_field.values()),
                "r2_by_field": r2_by_field,
                "shock_window_mae": statistics.mean(shock_abs_errs[m]) if shock_abs_errs[m] else None,
                "quiet_window_mae": statistics.mean(quiet_abs_errs[m]) if quiet_abs_errs[m] else None,
                "direction_accuracy_overall": (
                    dir_hits[m][0] / dir_hits[m][1] if dir_hits[m][1] > 0 else None
                ),
                "direction_accuracy_shock": (
                    dir_hits_shock[m][0] / dir_hits_shock[m][1] if dir_hits_shock[m][1] > 0 else None
                ),
            }
        return summary

    metrics_default = collect_metrics(fits_default)
    metrics_tuned = collect_metrics(fits_tuned)

    # 3. Origin ablation: compare meaningful origins vs alternative/naive origins
    alt_origins = meta.get("naive_origins") or meta.get("alt_origins_zero")
    alt_eval = ENGINE["evaluate"](
        dzle_rows,
        origins=alt_origins,
        scales=scales,
        origin_times=[0] * len(fields),
        horizon=horizon,
        threshold=0.5,
        scenario=holdout_last_controls,
        time_step=meta["dt_obs"],
        clock_origin=0.0,
        ridge_lambda=1e-6,
    )

    # 4. Multi-step Iterative Rollout Horizon (k = 1..25 steps ahead) across holdout origins
    max_h = 25
    rollout_nrmse = {m: [0.0] * max_h for m in ("persistence", "linear", "origin_aware", "six_paths")}
    holdout_std = [
        statistics.stdev(col) for col in zip(*norm_states[split:])
    ]
    starts = list(range(split, len(norm_states) - max_h, 5))
    for h in range(1, max_h + 1):
        for m in rollout_nrmse:
            sq_by_dim = [[] for _ in range(len(fields))]
            for s0 in starts:
                cur = list(norm_states[s0])
                for step in range(h):
                    if m != "persistence":
                        cur = ENGINE["predict"](cur, m, fits_default[m], controls[s0 + step])
                target_s = norm_states[s0 + h]
                for j in range(len(fields)):
                    sq_by_dim[j].append((target_s[j] - cur[j]) ** 2)
            nrmse_h = statistics.mean(
                math.sqrt(statistics.mean(sq_by_dim[j])) / holdout_std[j]
                for j in range(len(fields))
            )
            rollout_nrmse[m][h - 1] = nrmse_h

    # Valid Prediction Time (VPT): number of steps where multi-step NRMSE < 0.4 (standard global chaos threshold)
    vpt_steps_04 = {
        m: next((h for h, val in enumerate(vals) if val > 0.4), max_h)
        for m, vals in rollout_nrmse.items()
    }
    vpt_steps_10 = {
        m: next((h for h, val in enumerate(vals) if val > 1.0), max_h)
        for m, vals in rollout_nrmse.items()
    }

    return {
        "system_name": name,
        "metadata": meta,
        "train_rows": split,
        "holdout_rows": len(rows) - split,
        "scales": dict(zip(fields, scales)),
        "selected_lambdas": selected_lambdas,
        "official_dzle_mean_mae": official_eval["mean_normalized_mae"],
        "origin_ablation": {
            "meaningful_origins": origins,
            "alternative_origins": alt_origins,
            "meaningful_six_paths_mae": official_eval["mean_normalized_mae"]["six_paths"],
            "alternative_six_paths_mae": alt_eval["mean_normalized_mae"]["six_paths"],
            "meaningful_origin_aware_mae": official_eval["mean_normalized_mae"]["origin_aware"],
            "alternative_origin_aware_mae": alt_eval["mean_normalized_mae"]["origin_aware"],
        },
        "metrics_default_lambda_1e6": metrics_default,
        "metrics_auto_ridge": metrics_tuned,
        "multistep_rollout": {
            "nrmse_steps_1_to_10": {m: vals[:10] for m, vals in rollout_nrmse.items()},
            "vpt_steps_nrmse_lt_04": vpt_steps_04,
            "vpt_steps_nrmse_lt_10": vpt_steps_10,
        },
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)

    # Test 1: Burgers (Strictly Isolated)
    burgers_rows, burgers_meta = simulate_burgers()
    write_dzle_csv(ROOT / "burgers_series.csv", burgers_rows, burgers_meta["fields"])
    burgers_res = evaluate_system("burgers_1d_viscous", burgers_rows, burgers_meta)

    # Test 2: Lorenz (Strictly Isolated)
    lorenz_rows, lorenz_meta = simulate_lorenz()
    write_dzle_csv(ROOT / "lorenz_series.csv", lorenz_rows, lorenz_meta["fields"])
    lorenz_res = evaluate_system("lorenz_63_chaotic", lorenz_rows, lorenz_meta)

    # Test 3: Forced Van der Pol (Strictly Isolated)
    vdp_rows, vdp_meta = simulate_vanderpol()
    write_dzle_csv(ROOT / "vanderpol_series.csv", vdp_rows, vdp_meta["fields"])
    vdp_res = evaluate_system("vanderpol_forced", vdp_rows, vdp_meta)

    output = {
        "engine": "Duhbob Zero Liberation Engine (DZLE)",
        "engine_files": ["zero-four-paths.py", "system_adapter.py"],
        "isolation_guarantee": "Each system simulated and evaluated in strict isolation with zero external libraries.",
        "benchmarks": {
            "1_burgers": burgers_res,
            "2_lorenz": lorenz_res,
            "3_vanderpol": vdp_res,
        },
    }
    out_path = ROOT / "benchmark_results.json"
    out_path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
