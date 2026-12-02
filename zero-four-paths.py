"""Forecast up to four interacting states, optionally driven by hazard and treatment."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

PATHS = ("path1", "path2", "path3", "path4")
CONTROL_INPUTS = ("hazard", "treatment")
MODELS = ("independent", "linear", "origin_aware")


def resolve_dimensions(states):
    if not states:
        raise ValueError("At least one state is required.")
    n = len(states[0])
    if not 1 <= n <= 4:
        raise ValueError("The state must contain between 1 and 4 paths.")
    if any(len(state) != n for state in states):
        raise ValueError("All states must have the same number of paths.")
    return n


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


CONTROLLED = ("six_paths", "nonlinear_six")
NONLINEAR = ("nonlinear_origin", "nonlinear_six")


def features(state, model, output, controls):
    if model == "independent":
        return (1.0, state[output])
    if model == "linear":
        return (1.0, *state)
    origin_features = (1.0, *state, *(max(0.0, value) for value in state))
    if model in NONLINEAR:
        pairs = (x * y for i, x in enumerate(state) for y in state[i:])
        tails = (max(0.0, sign * x - 1.0) for x in state for sign in (-1, 1))
        origin_features = (*origin_features, *pairs, *tails)
    elif model not in ("origin_aware", "six_paths"):
        raise ValueError(f"Unknown model: {model}")
    if model in CONTROLLED:
        if len(controls) != 2 or not all(map(math.isfinite, controls)):
            raise ValueError("Expected two finite inputs: hazard and treatment.")
        return (*origin_features, *controls)
    return origin_features


def solve(matrix, target):
    """Solve a small linear system using partial pivoting."""
    rows = [list(row) + [value] for row, value in zip(matrix, target)]
    size = len(rows)
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        if not math.isfinite(scale) or abs(scale) < 1e-14:
            raise ValueError("Unable to fit. Check scales and the training data.")
        rows[column] = [value / scale for value in rows[column]]
        for row in range(size):
            if row != column:
                factor = rows[row][column]
                rows[row] = [
                    value - factor * reference
                    for value, reference in zip(rows[row], rows[column])
                ]
    return [row[-1] for row in rows]


def fit(states, model, controls, ridge_lambda=1e-6):
    if not math.isfinite(ridge_lambda) or ridge_lambda < 0:
        raise ValueError("Ridge lambda must be finite and non-negative.")
    n = resolve_dimensions(states)
    if len(states) < 2 or len(controls) != len(states) - 1:
        raise ValueError("Supply one input row per training transition.")
    if not all(math.isfinite(x) for state in states for x in state):
        raise ValueError("Training states must be finite.")
    coefficients = []
    for output in range(n):
        design = [
            features(state, model, output, inputs)
            for state, inputs in zip(states[:-1], controls)
        ]
        columns = list(zip(*design))
        gram = [[dot(left, right) for right in columns] for left in columns]
        target = [state[output] for state in states[1:]]
        for feature in range(1, len(columns)):
            gram[feature][feature] += ridge_lambda
        coefficients.append(solve(gram, [dot(column, target) for column in columns]))
    if not all(math.isfinite(v) for row in coefficients for v in row):
        raise ValueError("Non-finite coefficients. Check input scales.")
    return coefficients


def predict(state, model, coefficients, controls=()):
    if len(coefficients) != resolve_dimensions([state]):
        raise ValueError("Expected one coefficient row per path.")
    prediction = []
    for output, row in enumerate(coefficients):
        values = features(state, model, output, controls)
        if len(row) != len(values):
            raise ValueError("Coefficient width does not match model features.")
        prediction.append(dot(row, values))
    if not all(math.isfinite(value) for value in prediction):
        raise ValueError("Non-finite forecast. Check scales or shorten the horizon.")
    return prediction


def read_series(path, columns=PATHS, *, six_paths=False):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if len(set(reader.fieldnames or ())) != len(reader.fieldnames or ()):
            raise ValueError("CSV header contains duplicate columns.")
        if columns is None:
            header = reader.fieldnames or ()
            state_columns = [name for name in header if name.startswith("path") and name[4:].isdigit()]
            n = resolve_dimensions([state_columns])
            if set(state_columns) != set(PATHS[:n]):
                raise ValueError("CSV state columns must run consecutively from path1.")
            columns = (*PATHS[:n], *CONTROL_INPUTS) if six_paths else PATHS[:n]
        if not reader.fieldnames or not {"t", *columns}.issubset(reader.fieldnames):
            raise ValueError(f"CSV needs columns t,{','.join(columns)}.")
        rows = [(int(row["t"]), [float(row[name]) for name in columns]) for row in reader]
    if any(time != earlier + 1 for (earlier, _), (time, _) in zip(rows, rows[1:])):
        raise ValueError("Time t must be ordered, integer, and consecutive.")
    return rows


def demo_series(origins, scales, six_paths=False):
    """Generate the original coupled process restricted to the selected paths."""
    n = resolve_dimensions([origins])
    if len(scales) != n:
        raise ValueError("Origins and scales must match the number of paths.")
    randomizer = random.Random(17)
    input_randomizer = random.Random(18)
    state = [0.0] * n
    hazard_effect = (0.55, 0.10, 0.0, 0.20)
    treatment_effect = (-0.50, -0.15, 0.10, -0.12)
    previous_controls = (0.0, 0.0)
    rows = []
    for t in range(1200):
        a, b, c, d = (*state, *([0.0] * (len(PATHS) - n)))
        expected = (
            0.36*a + 0.20*b + 0.08*c - 0.21*d - 1.25*max(0.0, d),
            0.42*a + 0.34*b,
            0.25*b + 0.40*c + 0.08*d + 0.53*max(0.0, a),
            -0.20*c + 0.45*d,
        )
        hazard, treatment = previous_controls
        state = [
            value + hazard * e + treatment * b + randomizer.gauss(0.0, 0.12)
            for value, e, b in zip(expected[:n], hazard_effect, treatment_effect)
        ]
        values = [origin + scale * value for origin, scale, value in zip(origins, scales, state)]
        if six_paths:
            previous_controls = (input_randomizer.random(), input_randomizer.random())
            values.extend(previous_controls)
        rows.append((t, values))
    return rows


def evaluate(rows, origins, scales, origin_times, horizon, threshold, scenario=None,
             time_step=1.0, clock_origin=0.0, ridge_lambda=1e-6, nonlinear=False):
    split = len(rows) * 7 // 10
    six_paths = scenario is not None
    control_count = len(CONTROL_INPUTS) if six_paths else 0
    observed_states = [values[:-control_count] if control_count else values for _, values in rows]
    n = resolve_dimensions(observed_states)
    if not len(origins) == len(scales) == len(origin_times) == n:
        raise ValueError("Origins, scales, and origin times must match the number of paths.")
    paths = PATHS[:n]
    forecast_model = "six_paths" if six_paths else "origin_aware"
    if nonlinear:
        forecast_model = "nonlinear_six" if six_paths else "nonlinear_origin"
    parameter_count = len(features([0.0] * n, forecast_model, 0, [0.0] * control_count))
    if split - 1 <= parameter_count or split >= len(rows):
        raise ValueError("The split needs more training transitions than coefficients and a nonempty holdout.")
    states = [
        [(value - origin) / scale for value, origin, scale in zip(values, origins, scales)]
        for values in observed_states
    ]
    if not all(math.isfinite(value) for state in states for value in state):
        raise ValueError("Every normalized observation must be finite.")
    controls = [values[n:] for _, values in rows]
    if not all(math.isfinite(value) for inputs in controls for value in inputs):
        raise ValueError("Every historical hazard and treatment value must be finite.")
    models = (*MODELS, "six_paths") if six_paths else MODELS
    if nonlinear:
        models = (*models, forecast_model)
    fits = {
        model: fit(states[:split], model, controls[:split - 1], ridge_lambda=ridge_lambda)
        for model in models
    }
    errors = {}
    first_breaks = {}
    for model, coefficients in fits.items():
        totals = [0.0] * n
        for index in range(split, len(states)):
            estimate = predict(states[index - 1], model, coefficients, controls[index - 1])
            time = rows[index][0]
            for output, (actual, expected) in enumerate(zip(states[index], estimate)):
                residual = actual - expected
                totals[output] += abs(residual)
                name = paths[output]
                if model == forecast_model and threshold is not None and abs(residual) > threshold and name not in first_breaks:
                    first_breaks[name] = {"t": time, "relative_t": time - origin_times[output], "residual": residual}
        errors[model] = dict(zip(paths, (total / (len(states) - split) for total in totals)))
    result = {
        "train_rows": split,
        "holdout_rows": len(states) - split,
        "ridge_lambda": ridge_lambda,
        "normalized_mae": errors,
        "mean_normalized_mae": {model: sum(mae.values()) / n for model, mae in errors.items()},
    }
    if six_paths:
        coefficients = fits[forecast_model]
        no_treatment = [(hazard, 0.0) for hazard, _ in scenario]
        result["input_coefficients"] = {
            name: dict(zip(paths, (row[-control_count + i] for row in coefficients)))
            for i, name in enumerate(CONTROL_INPUTS)
        }
        result["scenario_forecast"] = forecast(
            states[-1], forecast_model, coefficients, rows[-1][0], origins, scales,
            origin_times, scenario, time_step, clock_origin,
        )
        result["without_treatment"] = forecast(
            states[-1], forecast_model, coefficients, rows[-1][0], origins, scales,
            origin_times, no_treatment, time_step, clock_origin,
        )
    else:
        result[forecast_model + "_forecast"] = forecast(
            states[-1], forecast_model, fits[forecast_model], rows[-1][0], origins, scales,
            origin_times, [()] * horizon, time_step, clock_origin,
        )
    if threshold is not None:
        result["first_holdout_threshold_crossing"] = first_breaks
    return result


def forecast(state, model, coefficients, last_t, origins, scales, origin_times,
             scenario, time_step, clock_origin):
    n = resolve_dimensions([state])
    if not len(origins) == len(scales) == len(origin_times) == len(coefficients) == n:
        raise ValueError("Forecast configuration must match the number of paths.")
    paths = PATHS[:n]
    future = []
    for step, inputs in enumerate(scenario, start=1):
        state = predict(state, model, coefficients, inputs)
        t = last_t + step
        values = [origin + scale * value for origin, scale, value in zip(origins, scales, state)]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Forecast is non-finite in the original units.")
        record = {
            "t": t,
            "relative_t": dict(zip(paths, (t - origin for origin in origin_times))),
            "forecast": dict(zip(paths, values)),
        }
        if model in CONTROLLED:
            hazard, treatment = inputs
            effects = {}
            for name, value, scale, row in zip(paths, values, scales, coefficients):
                hazard_effect = scale * row[-2] * hazard
                treatment_effect = scale * row[-1] * treatment
                effects[name] = {
                    "natural_forecast": value - hazard_effect - treatment_effect,
                    "hazard_effect": hazard_effect,
                    "treatment_effect": treatment_effect,
                }
            record.update(
                input_t=t - 1,
                clock_time=clock_origin + t * time_step,
                inputs=dict(zip(CONTROL_INPUTS, inputs)),
                components=effects,
            )
        future.append(record)
    return future


def read_scenario(path, last_t, horizon):
    rows = read_series(path, CONTROL_INPUTS)
    if len(rows) != horizon or not rows or rows[0][0] != last_t:
        raise ValueError("Scenario needs one row per forecast step, starting at the last observed t.")
    if not all(math.isfinite(value) for _, inputs in rows for value in inputs):
        raise ValueError("Scenario inputs must be finite.")
    return [inputs for _, inputs in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--csv", type=Path)
    parser.add_argument("--origins", nargs="+", type=float)
    parser.add_argument("--scales", nargs="+", type=float)
    parser.add_argument("--origin-times", nargs="+", type=int,
                        help="Local origin indices on the common clock")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--residual-threshold", type=float)
    parser.add_argument("--six-paths", action="store_true",
                        help="Include separate hazard and treatment inputs")
    parser.add_argument("--nonlinear", action="store_true",
                        help="Include quadratic interactions and hinges at normalized +/-1")
    parser.add_argument("--scenario", type=Path,
                        help="Future inputs as CSV t,hazard,treatment; t drives the step to t+1")
    parser.add_argument("--time-step", type=float, default=1.0,
                        help="Fixed time increment in six-path mode")
    parser.add_argument("--clock-origin", type=float, default=0.0,
                        help="Clock value at t=0 in six-path mode")
    parser.add_argument("--ridge-lambda", type=float, default=1e-6,
                        help="L2 regularization on non-intercept features")
    args = parser.parse_args()
    if args.csv and (args.origins is None or args.scales is None):
        parser.error("--csv requires explicit --origins and --scales.")
    if args.horizon < 1:
        parser.error("Forecast horizon must be positive.")
    if not math.isfinite(args.time_step) or args.time_step <= 0 or not math.isfinite(args.clock_origin):
        parser.error("Time step must be finite and positive, and clock origin must be finite.")
    if not math.isfinite(args.ridge_lambda) or args.ridge_lambda < 0:
        parser.error("Ridge lambda must be finite and non-negative.")
    if not args.six_paths and (args.scenario or args.time_step != 1.0 or args.clock_origin != 0.0):
        parser.error("Scenario and clock options require --six-paths.")
    threshold = args.residual_threshold
    if threshold is not None and (not math.isfinite(threshold) or threshold <= 0):
        parser.error("Residual threshold must be finite and positive.")
    try:
        rows = None
        if args.csv:
            rows = read_series(args.csv, None, six_paths=args.six_paths)
            if not rows:
                raise ValueError("Historical CSV contains no observations.")
            n = len(rows[0][1]) - (len(CONTROL_INPUTS) if args.six_paths else 0)
        else:
            n = len(args.origins or args.scales or args.origin_times or PATHS)
        origins = args.origins or [100.0, 20.0, 50.0, 10.0][:n]
        scales = args.scales or [10.0, 5.0, 10.0, 2.0][:n]
        origin_times = args.origin_times or [0] * n
        if not 1 <= n <= 4 or not len(origins) == len(scales) == len(origin_times) == n:
            raise ValueError("Origins, scales, and origin times must match the 1 to 4 data paths.")
        if not all(map(math.isfinite, origins)) or not all(math.isfinite(s) and s > 0 for s in scales):
            raise ValueError("Origins must be finite and scales must be finite and positive.")
        if args.demo:
            rows = demo_series(origins, scales, args.six_paths)
        scenario = None
        if args.six_paths:
            if args.scenario:
                scenario = read_scenario(args.scenario, rows[-1][0], args.horizon)
            else:
                scenario = ([(1.0, 0.8)] if args.demo else [(0.0, 0.0)]) * args.horizon
        result = evaluate(rows, origins, scales, origin_times, args.horizon, threshold,
                          scenario, args.time_step, args.clock_origin, args.ridge_lambda, args.nonlinear)
        result["data_source"] = "synthetic" if args.demo else "csv"
        if args.six_paths:
            if args.scenario:
                result["scenario_source"] = "scenario_csv"
            elif args.demo:
                result["scenario_source"] = "synthetic_inputs"
            else:
                result["scenario_source"] = "assumed_zero_inputs"
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
