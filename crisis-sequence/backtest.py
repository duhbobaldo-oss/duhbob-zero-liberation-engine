"""Replay world and Gulf crisis sequences on a rolling, chronological test."""

import argparse
import calendar
import csv
import json
import math
import random
import runpy
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = runpy.run_path(str(ROOT.parent / "zero-four-paths.py"))
ADAPTER = runpy.run_path(str(ROOT.parent / "system_adapter.py"))
SCOPES = {
    "world": ("brent", "gas_europe", "fao_food", "gscpi"),
    "gulf": ("dubai_oil", "lng_japan", "fao_food", "hormuz_daily"),
}
METHODS = ("persistence", "origin_aware", "six_paths")
RIDGE_GRID = (1e-6, 1.0, 5.0, 15.0, 50.0, 100.0, 500.0, 1000.0)
AUTO_RIDGE_GRID = (0.1, 1.0, 5.0, 15.0, 50.0, 100.0, 250.0, 500.0)
VAL_WINDOW = 12
TEST_START = "2022-01"
COMMON_CUTOFF = "2026-10"


def number(row, field):
    value = float(row[field])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {field} for {row['month']}")
    return value


def _intensity(row, col):
    return ADAPTER["read_intensity"](row, col)


def index(month):
    year, month_number = map(int, month.split("-"))
    return year * 12 + month_number - 1


def monthly_changes(series, scope):
    before, after = series
    first_three = [100 * math.log(new / old) for old, new in zip(before[:3], after[:3])]
    trade = after[3] - before[3]
    if scope == "gulf":
        trade = -100 * (math.log1p(after[3]) - math.log1p(before[3]))
    return [*first_three, trade]


def read_scope(rows, scope):
    adapter = ADAPTER["SystemAdapter"](scope, SCOPES[scope])
    fields = adapter.fields
    series = []
    for row in rows:
        if row["month"] > COMMON_CUTOFF or any(not row[field] for field in fields):
            continue
        if scope == "gulf":
            y, m = map(int, row["month"].split("-"))
            if number(row, "hormuz_days") != calendar.monthrange(y, m)[1]:
                continue
        series.append((row["month"], adapter.state(row),
                       (_intensity(row, "hazard_intensity"), _intensity(row, "intervention_intensity"))))
    for before, after in zip(series, series[1:]):
        if index(after[0]) - index(before[0]) != 1:
            raise ValueError(f"Missing month in {scope}: {before[0]} to {after[0]}")
    return [
        (new[0], monthly_changes((old[1], new[1]), scope), new[2])
        for old, new in zip(series, series[1:])
    ]


def summarize(records, fields):
    if not records:
        return {method: {"mean": None, "by_field": {}} for method in METHODS}
    mean_errors = {}
    for method in METHODS:
        errors = [record["errors"][method] for record in records]
        by_field = [statistics.mean(column) for column in zip(*errors)]
        mean_errors[method] = {
            "mean": statistics.mean(by_field),
            "by_field": dict(zip(fields, by_field)),
        }
    return mean_errors


def summarize_magnitude(records, fields):
    dynamic_methods = ("origin_aware", "six_paths")
    if not records:
        return {method: {"mean": None, "by_field": {}} for method in dynamic_methods}
    magnitudes = {}
    for method in dynamic_methods:
        abs_preds = [
            [abs(value) for value in record["predictions_scaled"][method]]
            for record in records
        ]
        by_field = [statistics.mean(column) for column in zip(*abs_preds)]
        magnitudes[method] = {
            "mean": statistics.mean(by_field),
            "by_field": dict(zip(fields, by_field)),
        }
    return magnitudes


def replay(rows, scope, ridge_lambda=1e-6):
    data = read_scope(rows, scope)
    test_index = next(i for i, row in enumerate(data) if row[0] == TEST_START)
    reference = [row[1] for row in data[:test_index]]
    scales = [statistics.stdev(column) for column in zip(*reference)]
    if len(reference) < 12 or min(scales) <= 0:
        raise ValueError(f"Invalid training period for {scope}")
    states = [[value / scale for value, scale in zip(row[1], scales)] for row in data]
    controls = [row[2] for row in data]
    records = []
    for target in range(test_index, len(data)):
        train = states[:target]
        known_inputs = controls[target - 1]
        predictions = {"persistence": [0.0] * len(scales)}
        for method in METHODS[1:]:
            fit = ENGINE["fit"](
                train, method, controls[:target - 1], ridge_lambda=ridge_lambda,
            )
            predictions[method] = ENGINE["predict"](states[target - 1], method, fit, known_inputs)
        records.append({
            "month": data[target][0],
            "predictor_month": data[target - 1][0],
            "hazard": known_inputs[0],
            "intervention": known_inputs[1],
            "errors": {
                method: [abs(actual - forecast) for actual, forecast in zip(states[target], forecast)]
                for method, forecast in predictions.items()
            },
            "predictions_scaled": {
                method: list(forecast) for method, forecast in predictions.items()
            },
            "predictions_raw": {
                method: dict(zip(SCOPES[scope], [f * s for f, s in zip(forecast, scales)]))
                for method, forecast in predictions.items()
            },
            "actual_transformed": dict(zip(SCOPES[scope], data[target][1])),
            "six_paths_transformed": dict(zip(
                SCOPES[scope], [a * b for a, b in zip(predictions["six_paths"], scales)],
            )),
        })
    iran_records = [record for record in records if record["month"] >= "2026-03"]
    shock_records = [
        record for record in records if max(record["hazard"], record["intervention"]) >= 0.5
    ]
    return {
        "ridge_lambda": ridge_lambda,
        "first_training_change": data[0][0],
        "initial_training_months": len(reference),
        "test_months": len(records),
        "test_range": [records[0]["month"], records[-1]["month"]],
        "pretest_scales": dict(zip(SCOPES[scope], scales)),
        "overall_mae_scaled": summarize(records, SCOPES[scope]),
        "iran_window_mae_scaled": summarize(iran_records, SCOPES[scope]),
        "shock_window_mae_scaled": summarize(shock_records, SCOPES[scope]),
        "mean_pred_magnitude_scaled": {
            "overall": summarize_magnitude(records, SCOPES[scope]),
            "iran": summarize_magnitude(iran_records, SCOPES[scope]),
            "shock": summarize_magnitude(shock_records, SCOPES[scope]),
        },
        "direction_accuracy": {
            method: {
                "overall": direction_accuracy(records, method),
                "shock": direction_accuracy(shock_records, method),
                "iran": direction_accuracy(iran_records, method),
            }
            for method in METHODS
        },
        "direction_accuracy_bootstrap": {
            method: {
                "overall": bootstrap_dir_acc(records, method),
                "shock": bootstrap_dir_acc(shock_records, method),
                "iran": bootstrap_dir_acc(iran_records, method),
            }
            for method in METHODS
        },
        "march_april_2026": {
            record["month"]: {
                "actual_transformed": record["actual_transformed"],
                "origin_aware": record["predictions_raw"]["origin_aware"],
                "six_paths": record["predictions_raw"]["six_paths"],
            }
            for record in records
            if record["month"] in ("2026-03", "2026-04")
        },
        "records": records,
    }


def direction_accuracy(records, method):
    """نسبة الأشهر التي أصاب فيها المحرك إشارة التغيّر (صعود/هبوط).

    - نتجاهل القيم الفعلية = 0 (لا إشارة).
    - نتجاهل التوقعات = 0 (لا إشارة، لا تُحسب لا صوابًا ولا خطأً).
    """
    correct = total = 0
    for r in records:
        if method not in r.get("predictions_raw", {}):
            continue
        pred = r["predictions_raw"][method]
        actual = r["actual_transformed"]
        for field in actual:
            if abs(actual[field]) < 1e-6 or abs(pred[field]) < 1e-6:
                continue
            total += 1
            if (pred[field] > 0) == (actual[field] > 0):
                correct += 1
    return correct / total if total > 0 else None


def _percentile(sorted_values, q):
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def bootstrap_dir_acc(records, method, n_boot=1000, seed=42):
    """Month-block bootstrap confidence interval for pooled directional accuracy."""
    if not records:
        return None
    rng = random.Random(seed)
    n = len(records)
    accs = []
    for _ in range(n_boot):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        acc = direction_accuracy(sample, method)
        if acc is not None:
            accs.append(acc)
    if not accs:
        return None
    accs.sort()
    return {
        "mean": statistics.mean(accs),
        "ci_2.5": _percentile(accs, 0.025),
        "ci_97.5": _percentile(accs, 0.975),
    }


def bootstrap_delta_mae(records, method, baseline="persistence", n_boot=2000, seed=42):
    """Paired month-block bootstrap for delta_mae = mae(model) - mae(baseline)."""
    if not records or method == baseline:
        return None
    diffs = [
        statistics.mean(record["errors"][method]) - statistics.mean(record["errors"][baseline])
        for record in records
    ]
    rng = random.Random(seed)
    n = len(diffs)
    boot_means = [
        statistics.mean(diffs[rng.randrange(n)] for _ in range(n))
        for _ in range(n_boot)
    ]
    boot_means.sort()
    ci_low = _percentile(boot_means, 0.025)
    ci_high = _percentile(boot_means, 0.975)
    return {
        "delta_mae": statistics.mean(diffs),
        "boot_mean": statistics.mean(boot_means),
        "ci_2.5": ci_low,
        "ci_97.5": ci_high,
        "significant_95": ci_high < 0.0,
    }


def _select_best_lambda(train, train_controls, method):
    """Select ridge_lambda strictly within training data via nested rolling validation."""
    val_start = len(train) - VAL_WINDOW
    if val_start < 12 or len(train_controls) != len(train) - 1:
        raise ValueError("Insufficient training history for nested validation.")
    scores = {}
    for lam in AUTO_RIDGE_GRID:
        step_errors = []
        for val_idx in range(val_start, len(train)):
            inner_fit = ENGINE["fit"](
                train[:val_idx], method, train_controls[:val_idx - 1], ridge_lambda=lam,
            )
            inner_pred = ENGINE["predict"](
                train[val_idx - 1], method, inner_fit, train_controls[val_idx - 1],
            )
            step_errors.append(
                statistics.mean(abs(a - f) for a, f in zip(train[val_idx], inner_pred))
            )
        scores[lam] = statistics.mean(step_errors)
    return min(AUTO_RIDGE_GRID, key=lambda lam: scores[lam])


def replay_auto_ridge(rows, scope):
    data = read_scope(rows, scope)
    test_index = next(i for i, row in enumerate(data) if row[0] == TEST_START)
    reference = [row[1] for row in data[:test_index]]
    scales = [statistics.stdev(column) for column in zip(*reference)]
    if len(reference) < 12 + VAL_WINDOW or min(scales) <= 0:
        raise ValueError(f"Invalid training period for auto_ridge in {scope}")
    states = [[value / scale for value, scale in zip(row[1], scales)] for row in data]
    controls = [row[2] for row in data]
    records = []
    for target in range(test_index, len(data)):
        train = states[:target]
        train_controls = controls[:target - 1]
        known_inputs = controls[target - 1]
        predictions = {"persistence": [0.0] * len(scales)}
        selected = {}
        for method in METHODS[1:]:
            best_lambda = _select_best_lambda(train, train_controls, method)
            selected[method] = best_lambda
            fit = ENGINE["fit"](train, method, train_controls, ridge_lambda=best_lambda)
            predictions[method] = ENGINE["predict"](states[target - 1], method, fit, known_inputs)
        records.append({
            "month": data[target][0],
            "predictor_month": data[target - 1][0],
            "hazard": known_inputs[0],
            "intervention": known_inputs[1],
            "selected_lambda": selected,
            "errors": {
                method: [abs(actual - forecast) for actual, forecast in zip(states[target], forecast)]
                for method, forecast in predictions.items()
            },
            "predictions_scaled": {
                method: list(forecast) for method, forecast in predictions.items()
            },
            "predictions_raw": {
                method: dict(zip(SCOPES[scope], [f * s for f, s in zip(forecast, scales)]))
                for method, forecast in predictions.items()
            },
            "actual_transformed": dict(zip(SCOPES[scope], data[target][1])),
            "six_paths_transformed": dict(zip(
                SCOPES[scope], [a * b for a, b in zip(predictions["six_paths"], scales)],
            )),
        })
    iran_records = [record for record in records if record["month"] >= "2026-03"]
    shock_records = [
        record for record in records if max(record["hazard"], record["intervention"]) >= 0.5
    ]
    lambda_summary = {}
    for method in METHODS[1:]:
        chosen = [record["selected_lambda"][method] for record in records]
        lambda_summary[method] = {
            "median": statistics.median(chosen),
            "min": min(chosen),
            "max": max(chosen),
            "counts": {
                str(lam): chosen.count(lam)
                for lam in AUTO_RIDGE_GRID
                if chosen.count(lam) > 0
            },
        }
    return {
        "mode": "auto_ridge",
        "val_window": VAL_WINDOW,
        "auto_ridge_grid": list(AUTO_RIDGE_GRID),
        "first_training_change": data[0][0],
        "initial_training_months": len(reference),
        "test_months": len(records),
        "test_range": [records[0]["month"], records[-1]["month"]],
        "pretest_scales": dict(zip(SCOPES[scope], scales)),
        "selected_lambda_summary": lambda_summary,
        "overall_mae_scaled": summarize(records, SCOPES[scope]),
        "iran_window_mae_scaled": summarize(iran_records, SCOPES[scope]),
        "shock_window_mae_scaled": summarize(shock_records, SCOPES[scope]),
        "delta_mae_vs_persistence": {
            method: {
                "overall": bootstrap_delta_mae(records, method),
                "iran": bootstrap_delta_mae(iran_records, method),
                "shock": bootstrap_delta_mae(shock_records, method),
            }
            for method in METHODS[1:]
        },
        "mean_pred_magnitude_scaled": {
            "overall": summarize_magnitude(records, SCOPES[scope]),
            "iran": summarize_magnitude(iran_records, SCOPES[scope]),
            "shock": summarize_magnitude(shock_records, SCOPES[scope]),
        },
        "direction_accuracy": {
            method: {
                "overall": direction_accuracy(records, method),
                "shock": direction_accuracy(shock_records, method),
                "iran": direction_accuracy(iran_records, method),
            }
            for method in METHODS
        },
        "direction_accuracy_bootstrap": {
            method: {
                "overall": bootstrap_dir_acc(records, method),
                "shock": bootstrap_dir_acc(shock_records, method),
                "iran": bootstrap_dir_acc(iran_records, method),
            }
            for method in METHODS
        },
        "march_april_2026": {
            record["month"]: {
                "selected_lambda": record["selected_lambda"],
                "actual_transformed": record["actual_transformed"],
                "origin_aware": record["predictions_raw"]["origin_aware"],
                "six_paths": record["predictions_raw"]["six_paths"],
            }
            for record in records
            if record["month"] in ("2026-03", "2026-04")
        },
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--auto-ridge",
        action="store_true",
        help="Select ridge_lambda via nested rolling validation strictly inside training data",
    )
    args = parser.parse_args()
    with (ROOT / "monthly-indicators.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if len({row["month"] for row in rows}) != len(rows):
        raise ValueError("Duplicate months in data")
    if args.auto_ridge:
        result = {
            "mode": "auto_ridge",
            "val_window": VAL_WINDOW,
            "auto_ridge_grid": list(AUTO_RIDGE_GRID),
            **{scope: replay_auto_ridge(rows, scope) for scope in SCOPES},
        }
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    by_ridge = {
        str(ridge_lambda): {
            scope: replay(rows, scope, ridge_lambda=ridge_lambda)
            for scope in SCOPES
        }
        for ridge_lambda in RIDGE_GRID
    }
    result = {
        "ridge_grid": list(RIDGE_GRID),
        "march_april_2026": {
            lam_key: {
                scope: scope_data["march_april_2026"]
                for scope, scope_data in scopes_map.items()
            }
            for lam_key, scopes_map in by_ridge.items()
        },
        "by_ridge": by_ridge,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
