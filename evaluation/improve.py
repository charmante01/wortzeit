"""Compare interpretable logistic variants on the existing chronological split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from audit import (BASELINE, RESULTS, calibration, design, loss, metrics, original_numeric,
                   predict_array, read_events, save_json, slice_metrics)
from features import predict_v3_array

KNOTS = [60, 3600, 86400, 7 * 86400, 30 * 86400]
L2 = 0.0001
MIN_GAIN = 0.0001
COMPACT_NAMES = ["log1p_history_correct", "log1p_history_wrong", "word_length"]


def numeric_features(frame, recipe):
    base = original_numeric(frame)
    if recipe == "original":
        return base
    compact = base[:, [1, 2, 5]]
    if recipe == "compact":
        return np.column_stack((base[:, 0], compact))
    edges = np.r_[0, np.log1p(KNOTS), np.inf]
    u = base[:, 0:1]
    segments = np.minimum(np.maximum(u - edges[:-1], 0), np.diff(edges))
    if recipe == "segments":
        return np.column_stack((segments, compact))
    early = frame.history_seen.to_numpy()[:, None] <= 5
    return np.column_stack((segments * early, segments * ~early, compact, early))


def fit(train, recipe, provenance):
    numeric = numeric_features(train, recipe)
    pos_counts = train.part_of_speech.value_counts()
    vocabulary = sorted(pos_counts[pos_counts >= 100].index)
    means = numeric.mean(axis=0)
    scales = numeric.std(axis=0)
    scales[scales == 0] = 1
    count = len(KNOTS) + 1
    time_names = ["log_elapsed_segment_" + str(i + 1) for i in range(count)]
    if recipe == "compact":
        time_names = ["log1p_delta_seconds"]
    if recipe == "history_segments":
        time_names = [f"{name}_{group}" for group in ("up_to_5", "over_5") for name in time_names]
    numeric_names = time_names + COMPACT_NAMES
    if recipe == "history_segments":
        numeric_names += ["history_up_to_5"]
    model = {"model_type": "fractional_logistic_regression", "feature_recipe": recipe,
             "candidate_name": recipe, "numeric_feature_names": numeric_names,
             "feature_names": numeric_names + ["pos=" + tag for tag in vocabulary],
             "numeric_means": means.tolist(), "numeric_scales": scales.tolist(),
             "part_of_speech_vocabulary": vocabulary, "prediction_clip": 1e-6,
             "elapsed_time_knots_seconds": KNOTS, "penalty_l2": L2,
             "elapsed_time_coefficient_constrained_nonpositive": True, **provenance}
    x = design(train, model, numeric)
    y = train.p_recall.to_numpy()
    n = len(y)
    start = np.zeros(x.shape[1] + 1)
    start[0] = np.log(y.mean() / (1 - y.mean()))

    def objective(theta):
        z = theta[0] + x @ theta[1:]
        penalty = L2 * np.dot(theta[1:], theta[1:]) / 2
        residual = expit(z) - y
        value = np.mean(np.logaddexp(0, z) - y * z) + penalty
        gradient = np.r_[residual.mean(), x.T @ residual / n + L2 * theta[1:]]
        return value, gradient

    bounds = [(None, None)] + [(None, 0)] * len(time_names) + [(None, None)] * (x.shape[1] - len(time_names))
    fitted = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 250, "ftol": 1e-10, "gtol": 2e-6})
    if not fitted.success:
        raise RuntimeError(f"{recipe}: {fitted.message}")
    model.update(intercept=float(fitted.x[0]), coefficients=fitted.x[1:].tolist(),
                 fit_iterations=int(fitted.nit))
    return model


def predict(frame, model):
    recipe = model.get("feature_recipe", "original")
    if recipe in ("pwl_interactions_v3", "mono_interactions_v3"):
        return predict_v3_array(frame, model)
    return predict_array(design(frame, model, numeric_features(frame, recipe)), model)


def coverage(train):
    intervals = (train.delta / 86400).quantile([.01, .99])
    return {
        "typical_delta_days_min": float(intervals.loc[.01]),
        "typical_delta_days_max": float(intervals.loc[.99]),
        "observed_delta_days_min": float(train.delta.min() / 86400),
        "observed_delta_days_max": float(train.delta.max() / 86400),
        "typical_history_seen_max": int(train.history_seen.quantile(.99)),
        "observed_history_seen_max": int(train.history_seen.max()),
        "typical_word_length_min": int(train.word_length.quantile(.01)),
        "typical_word_length_max": int(train.word_length.quantile(.99)),
        "minimum_pos_train_rows": 100,
        "pos_train_counts": {str(k): int(v) for k, v in train.part_of_speech.value_counts().items()},
    }


def bootstrap(frame, delta):
    groups = pd.DataFrame({"user": frame.user_id.to_numpy(), "loss_delta": delta}).groupby("user")
    totals = groups.loss_delta.sum().to_numpy()
    counts = groups.size().to_numpy()
    rng = np.random.default_rng(42)
    values = []
    for _ in range(2000):
        i = rng.integers(0, len(counts), len(counts))
        values.append(float(totals[i].sum() / counts[i].sum()))
    return {"replicates": len(values), "learners": len(counts), "mean": float(delta.mean()),
            "percentile_95": np.quantile(values, [.025, .975]).tolist()}


def run(destination):
    destination.mkdir(parents=True, exist_ok=True)
    data = read_events()
    train = data.loc[data.split.eq("train")]
    val = data.loc[data.split.eq("validation")]
    y_counts = {"training_rows": len(train), "validation_rows": len(val)}
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    models = {"v1": base}
    validation = {"v1": metrics(val, predict(val, base))}
    for recipe in ("compact", "segments", "history_segments"):
        print(f"Fitting {recipe}", flush=True)
        models[recipe] = fit(train, recipe, y_counts)
        validation[recipe] = metrics(val, predict(val, models[recipe]))
        print(recipe, validation[recipe], flush=True)
    best = min(validation, key=lambda name: validation[name]["log_loss"])
    selected = best if validation["v1"]["log_loss"] - validation[best]["log_loss"] >= MIN_GAIN else "v1"
    save_json(destination / "selection.json",
              {"selected": selected, "validation_only": True, "min_log_loss_gain": MIN_GAIN,
               "test_previously_used_in_project": True, "validation": validation})
    model = models[selected]
    model["version"] = "2"
    model["coverage"] = coverage(train)
    model["validation_metrics"] = validation[selected]
    print(f"Frozen choice: {selected}. Scoring the existing test split.", flush=True)
    test = data.loc[data.split.eq("test")]
    before = predict(test, base)
    after = predict(test, model)
    model["test_rows"] = len(test)
    model["test_metrics"] = metrics(test, after)
    save_json(destination / "model.json", model)
    report = {"selected": selected, "test": {"v1": metrics(test, before), "v2": model["test_metrics"]},
              "loss_difference_v2_minus_v1": bootstrap(test, loss(test.p_recall, after) - loss(test.p_recall, before)),
              "training_coverage": model["coverage"]}
    save_json(destination / "comparison.json", report)
    predictions = {"v1": before, "v2": after}
    pd.DataFrame(slice_metrics(train, test, predictions)).to_csv(destination / "test_slices.csv", index=False)
    pd.DataFrame(calibration(test, predictions)).to_csv(destination / "test_calibration.csv", index=False)
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    run(parser.parse_args().out)
