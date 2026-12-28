"""Reproduce the baseline diagnostics from the prepared Duolingo events."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "hlr-comparison" / "data"
BASELINE = ROOT / "hlr-comparison" / "reference" / "logistic_model.json"
RESULTS = Path(__file__).with_name("results")
INTERVALS = [0, 1 / 1440, 1 / 24, 1, 7, 30, 90, np.inf]
INTERVAL_LABELS = ["<1m", "1m–1h", "1h–1d", "1–7d", "7–30d", "30–90d", ">90d"]
HISTORY_LIMITS = [0, 2, 5, 20, np.inf]
HISTORY_LABELS = ["1–2", "3–5", "6–20", "21+"]


from features import resolve_data_path, verify_dataset_sha256


def save_json(path, values):
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_events(data_path=None, verify_file_hash=True):
    path = resolve_data_path(data_path)
    if verify_file_hash:
        verify_dataset_sha256(path)
    columns = ["source_row", "timestamp", "split", "delta", "history_seen", "history_correct",
               "lexeme_string", "lexeme_id", "user_id", "session_seen", "p_recall"]
    data = pd.read_csv(path, usecols=columns)
    data["word_length"] = data.lexeme_string.str.split("/", n=1).str[0].str.len()
    data["part_of_speech"] = data.lexeme_string.str.extract(r"<([^<>]+)>", expand=False).fillna("UNKNOWN")
    splits = json.loads((DATA / "expected_splits.json").read_text(encoding="utf-8"))
    for name, expected in splits.items():
        ids = data.loc[data.split.eq(name), "source_row"].to_numpy(dtype="<i8")
        assert len(ids) == expected["rows"]
        assert hashlib.sha256(ids.tobytes()).hexdigest() == expected["source_row_sha256"]
    assert data.timestamp.is_monotonic_increasing and data.source_row.is_unique
    return data


def original_numeric(frame):
    seen = frame.history_seen.to_numpy()
    correct = frame.history_correct.to_numpy()
    return np.column_stack((np.log1p(frame.delta), np.log1p(correct), np.log1p(seen - correct),
                            (correct + 1) / (seen + 2), np.log1p(seen), frame.word_length))


def design(frame, parameters, numeric):
    pos = frame.part_of_speech.to_numpy()
    categorical = np.stack([pos == tag for tag in parameters["part_of_speech_vocabulary"]], axis=1)
    scaled = (numeric - parameters["numeric_means"]) / parameters["numeric_scales"]
    return np.column_stack((scaled, categorical))


def predict_array(x, model):
    p = expit(model["intercept"] + x @ np.asarray(model["coefficients"]))
    eps = model["prediction_clip"]
    return np.clip(p, eps, 1 - eps)


def loss(y, p):
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def metrics(frame, p):
    y = frame.p_recall.to_numpy()
    sample_loss = loss(y, p)
    return {"rows": len(frame), "observed": float(y.mean()), "predicted": float(p.mean()),
            "bias_pp": float(100 * (p.mean() - y.mean())),
            "log_loss": float(sample_loss.mean()), "rmse": float(np.sqrt(np.mean((p - y)**2))),
            "mae": float(np.abs(p - y).mean()),
            "attempt_weighted_log_loss": float(np.average(sample_loss, weights=frame.session_seen))}


def slices(train, frame):
    interval = pd.cut(frame.delta / 86400, INTERVALS, labels=INTERVAL_LABELS, include_lowest=True)
    history = pd.cut(frame.history_seen, HISTORY_LIMITS, labels=HISTORY_LABELS)
    users = frame.user_id.isin(train.user_id.unique())
    words = frame.lexeme_id.isin(train.lexeme_id.unique())
    pos_counts = train.part_of_speech.value_counts()
    pos = frame.part_of_speech.map(pos_counts).fillna(0)
    return {
        "interval": interval, "past_attempts": history,
        "learner": np.where(users, "seen_train", "unseen_train"),
        "lexeme": np.where(words, "seen_train", "unseen_train"),
        "part_of_speech_support": np.where(pos >= 100, ">=100 train rows", "<100 train rows"),
        "current_session_attempts": np.where(frame.session_seen == 1, "one", "multiple"),
    }


def slice_metrics(train, frame, predictions):
    rows = []
    for axis, values in slices(train, frame).items():
        values = np.asarray(values)
        for group in pd.unique(values):
            mask = values == group
            for name, p in predictions.items():
                rows.append({"slice": axis, "group": group, "model": name, **metrics(frame.loc[mask], p[mask])})
    return rows


def calibration(frame, predictions):
    rows = []
    for name, p in predictions.items():
        edges = np.array([0, .5, .65, .75, .8, .85, .875, .9, .925, .95, .975, 1])
        bins = np.digitize(p, edges) - 1
        for i in range(len(edges) - 1):
            mask = bins == i
            if mask.any():
                rows.append({"model": name, "from": edges[i], "to": edges[i + 1], **metrics(frame.loc[mask], p[mask])})
    return rows


def audit_baseline():
    data = read_events()
    train = data.loc[data.split.eq("train")]
    validation = data.loc[data.split.eq("validation")]
    model = json.loads(BASELINE.read_text(encoding="utf-8"))
    p = predict_array(design(validation, model, original_numeric(validation)), model)
    report = metrics(validation, p)
    assert abs(report["log_loss"] - 0.32710706295463676) < 1e-10
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(slice_metrics(train, validation, {"v1": p})).to_csv(RESULTS / "baseline_validation_slices.csv", index=False)
    pd.DataFrame(calibration(validation, {"v1": p})).to_csv(RESULTS / "baseline_validation_calibration.csv", index=False)
    print(report)
    print("Training minimum history:", train.history_seen.min())
    print("Training interval quantiles in days:", (train.delta / 86400).quantile([0, .01, .5, .95, .99, 1]).to_dict())
    print("Training history-feature correlation:")
    print(np.corrcoef(original_numeric(train)[:, 1:5], rowvar=False).round(3))


if __name__ == "__main__":
    audit_baseline()
