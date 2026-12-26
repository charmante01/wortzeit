"""Shared feature builders, SHA-256 verification, and compact model fitting for Wortzeit."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE_PATH = ROOT / "hlr-comparison" / "provenance.json"
SPLITS_PATH = ROOT / "hlr-comparison" / "data" / "expected_splits.json"
DEFAULT_DATA_PATH = ROOT / "hlr-comparison" / "data" / "german_events.csv.gz"

# Frozen validation-selected configuration for pwl_interactions_v3
TIME_KNOTS_V3 = [30, 60, 90, 120, 180, 300, 3600, 86400, 7 * 86400, 30 * 86400]
MONOTONIC_FROM_SECONDS_V3 = 180
TIME_KNOTS_MONO_V3 = [60, 120, 300, 3600, 86400, 7 * 86400, 30 * 86400]
SEEN_KNOTS_V3 = [2, 5, 15, 50]
WRONG_KNOTS_V3 = [1, 3, 10]
WL_KNOTS_V3 = [2, 3, 4, 6, 9]
MAJOR_POS_V3 = ["n", "det", "vblex", "prn", "adj", "adv", "pr", "vbhaver", "vbser", "vbmod"]
L2_V3 = 1e-4


def sha256_file(path: Path) -> str:
    """Compute the hex SHA-256 digest of a file in streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset_sha256(
    data_path: Path,
    expected_sha256: str | None = None,
    provenance_path: Path = PROVENANCE_PATH,
) -> dict:
    """Verify the dataset archive SHA-256 against provenance.json (or an explicit expected hash)."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")
    if expected_sha256 is None:
        prov = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
        expected_sha256 = prov["files"]["data/german_events.csv.gz"]["sha256"]
    actual_sha256 = sha256_file(data_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Dataset SHA-256 mismatch for {data_path}: expected {expected_sha256}, got {actual_sha256}"
        )
    return {
        "filename": data_path.name,
        "bytes": int(data_path.stat().st_size),
        "sha256": actual_sha256,
        "verified": True,
    }


def resolve_data_path(explicit: Path | str | None = None) -> Path:
    """Resolve dataset path from CLI arg, WORTZEIT_DATA_PATH env var, or default repo path."""
    if explicit is not None:
        return Path(explicit)
    env_path = os.environ.get("WORTZEIT_DATA_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DATA_PATH


def load_verified_events(
    data_path: Path | str | None = None,
    verify_file_hash: bool = True,
    extra_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load german_events.csv.gz and verify both archive SHA-256 and exact chronological split hashes."""
    path = resolve_data_path(data_path)
    file_check = verify_dataset_sha256(path) if verify_file_hash else {"path": str(path), "verified": False}
    columns = [
        "source_row",
        "timestamp",
        "split",
        "delta",
        "history_seen",
        "history_correct",
        "lexeme_string",
        "lexeme_id",
        "user_id",
        "session_seen",
        "session_correct",
        "p_recall",
    ]
    if extra_columns:
        for col in extra_columns:
            if col not in columns:
                columns.append(col)
    data = pd.read_csv(path, usecols=columns)
    data["word_length"] = data.lexeme_string.str.split("/", n=1).str[0].str.len()
    data["part_of_speech"] = data.lexeme_string.str.extract(r"<([^<>]+)>", expand=False).fillna("UNKNOWN")

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    split_checks = {}
    for name, expected in splits.items():
        ids = data.loc[data.split.eq(name), "source_row"].to_numpy(dtype="<i8")
        if len(ids) != expected["rows"]:
            raise ValueError(f"Split {name!r} row count mismatch: expected {expected['rows']}, got {len(ids)}")
        actual = hashlib.sha256(ids.tobytes()).hexdigest()
        if actual != expected["source_row_sha256"]:
            raise ValueError(f"Split {name!r} source_row SHA-256 mismatch: expected {expected['source_row_sha256']}, got {actual}")
        split_checks[name] = {"rows": int(len(ids)), "source_row_sha256": actual, "verified": True}

    if not (data.timestamp.is_monotonic_increasing and data.source_row.is_unique):
        raise ValueError("Events must have monotonic timestamps and unique source_row IDs.")

    return data, {"archive": file_check, "splits": split_checks}


def pwl_segments_from_edges(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Compute piecewise-linear bounded segments on `values` given increasing `edges`."""
    edges_arr = np.asarray(edges, dtype=np.float64)
    return np.minimum(np.maximum(values[:, None] - edges_arr[:-1], 0.0), np.diff(edges_arr))


def v3_numeric_feature_names(
    time_knots: list[float],
    time_start_at_first_knot: bool,
    seen_knots: list[float],
    wrong_knots: list[float],
    wl_knots: list[float],
    major_pos: list[str],
) -> list[str]:
    """Return deterministic human-readable names for all numeric features in v3 recipes."""
    n_t = len(time_knots) if time_start_at_first_knot else len(time_knots) + 1
    names = [f"time_seg_{i + 1}_x_acc" for i in range(n_t)]
    names += [f"time_seg_{i + 1}_x_err" for i in range(n_t)]
    names += [
        "log1p_history_correct",
        "history_accuracy_raw",
        "history_accuracy_smoothed",
        "zero_history_wrong",
        "log1p_history_wrong_sq",
        "log1p_history_seen_x_acc",
        "log1p_history_wrong_x_acc",
    ]
    names += [f"seen_seg_{i + 1}" for i in range(len(seen_knots) + 1)]
    names += [f"wrong_seg_{i + 1}" for i in range(len(wrong_knots) + 1)]
    names += [f"word_length_seg_{i + 1}" for i in range(len(wl_knots) + 1)]
    for suffix in ("x_word_length", "x_short_le3", "x_long_ge7", "x_acc", "x_log1p_seen"):
        names += [f"pos={tag}_{suffix}" for tag in major_pos]
    return names


def build_v3_numeric(
    frame: pd.DataFrame,
    time_knots: list[float] = TIME_KNOTS_V3,
    time_start_at_first_knot: bool = True,
    seen_knots: list[float] = SEEN_KNOTS_V3,
    wrong_knots: list[float] = WRONG_KNOTS_V3,
    wl_knots: list[float] = WL_KNOTS_V3,
    major_pos: list[str] = MAJOR_POS_V3,
) -> np.ndarray:
    """Build the standardized-ready numeric feature matrix for `pwl_interactions_v3` / `mono_interactions_v3`."""
    delta = frame["delta"].to_numpy(dtype=np.float64)
    seen = frame["history_seen"].to_numpy(dtype=np.float64)
    corr = frame["history_correct"].to_numpy(dtype=np.float64)
    wrong = seen - corr
    wl = frame["word_length"].to_numpy(dtype=np.float64)
    pos = frame["part_of_speech"].to_numpy()

    ld = np.log1p(delta)
    log_c = np.log1p(corr)
    log_w = np.log1p(wrong)
    log_s = np.log1p(seen)
    acc_raw = np.where(seen > 0.0, corr / np.maximum(seen, 1.0), 0.0)
    acc_sm = (corr + 1.0) / (seen + 2.0)
    err_sm = 1.0 - acc_sm
    zero_w = (wrong == 0.0).astype(np.float64)

    t_edges = (
        np.r_[np.log1p(time_knots), np.inf]
        if time_start_at_first_knot
        else np.r_[0.0, np.log1p(time_knots), np.inf]
    )
    t_seg = pwl_segments_from_edges(ld, t_edges)
    seen_s = pwl_segments_from_edges(log_s, np.r_[0.0, np.log1p(seen_knots), np.inf])
    wrong_s = pwl_segments_from_edges(log_w, np.r_[0.0, np.log1p(wrong_knots), np.inf])
    wl_s = pwl_segments_from_edges(wl, np.r_[0.0, wl_knots, np.inf])

    mp = np.column_stack([(pos == tag).astype(np.float64) for tag in major_pos])

    return np.column_stack(
        [
            t_seg * acc_sm[:, None],
            t_seg * err_sm[:, None],
            log_c,
            acc_raw,
            acc_sm,
            zero_w,
            log_w ** 2,
            log_s * acc_sm,
            log_w * acc_sm,
            seen_s,
            wrong_s,
            wl_s,
            mp * wl[:, None],
            mp * (wl <= 3.0).astype(np.float64)[:, None],
            mp * (wl >= 7.0).astype(np.float64)[:, None],
            mp * acc_sm[:, None],
            mp * log_s[:, None],
        ]
    )


def design_v3(frame: pd.DataFrame, model: dict) -> np.ndarray:
    """Construct the full standardized design matrix matching a serialized v3 model dict."""
    numeric = build_v3_numeric(
        frame,
        time_knots=model["elapsed_time_knots_seconds"],
        time_start_at_first_knot=model.get("time_start_at_first_knot", True),
        seen_knots=model["history_seen_knots"],
        wrong_knots=model["history_wrong_knots"],
        wl_knots=model["word_length_knots"],
        major_pos=model["major_pos_vocabulary"],
    )
    scaled = (numeric - np.asarray(model["numeric_means"], dtype=np.float64)) / np.asarray(
        model["numeric_scales"], dtype=np.float64
    )
    pos = frame["part_of_speech"].to_numpy()
    categorical = np.column_stack([(pos == tag).astype(np.float64) for tag in model["part_of_speech_vocabulary"]])
    return np.column_stack((scaled, categorical))


def predict_v3_array(frame: pd.DataFrame, model: dict) -> np.ndarray:
    """Vectorized prediction for a serialized v3 model dict."""
    x = design_v3(frame, model)
    p = expit(model["intercept"] + x @ np.asarray(model["coefficients"], dtype=np.float64))
    eps = model["prediction_clip"]
    return np.clip(p, eps, 1.0 - eps)


def fit_v3_model(
    train: pd.DataFrame,
    recipe: str = "pwl_interactions_v3",
    l2: float = L2_V3,
    min_pos_rows: int = 100,
    provenance: dict | None = None,
    maxiter: int = 350,
) -> dict:
    """Fit either `pwl_interactions_v3` (monotonic >= 180s) or `mono_interactions_v3` (globally monotonic)."""
    if recipe == "pwl_interactions_v3":
        time_knots = list(TIME_KNOTS_V3)
        time_start_at_first_knot = True
        monotonic_from_seconds = MONOTONIC_FROM_SECONDS_V3
        # Edges: [30, 60, 90, 120, 180, 300, 3600, 86400, 7d, 30d, inf] -> 10 segments
        # Segments 0..3 cover [30, 180)s (free); segments 4..9 cover [180, inf)s (<= 0)
        n_free = time_knots.index(monotonic_from_seconds)
        n_t = len(time_knots)
    elif recipe == "mono_interactions_v3":
        time_knots = list(TIME_KNOTS_MONO_V3)
        time_start_at_first_knot = False
        monotonic_from_seconds = 0
        n_free = 0
        n_t = len(time_knots) + 1
    else:
        raise ValueError(f"Unsupported v3 recipe: {recipe!r}")

    pos_counts = train["part_of_speech"].value_counts()
    vocabulary = sorted(pos_counts[pos_counts >= min_pos_rows].index.tolist())
    if not vocabulary:
        vocabulary = sorted(pos_counts.index.tolist())
    major_pos = [tag for tag in MAJOR_POS_V3 if tag in vocabulary]
    if not major_pos:
        major_pos = vocabulary[: min(10, len(vocabulary))]

    numeric = build_v3_numeric(
        train,
        time_knots=time_knots,
        time_start_at_first_knot=time_start_at_first_knot,
        seen_knots=SEEN_KNOTS_V3,
        wrong_knots=WRONG_KNOTS_V3,
        wl_knots=WL_KNOTS_V3,
        major_pos=major_pos,
    )
    means = numeric.mean(axis=0)
    scales = numeric.std(axis=0)
    scales[scales == 0.0] = 1.0

    pos = train["part_of_speech"].to_numpy()
    categorical = np.column_stack([(pos == tag).astype(np.float64) for tag in vocabulary])
    X = np.ascontiguousarray(np.column_stack(((numeric - means) / scales, categorical)), dtype=np.float64)
    y = train["p_recall"].to_numpy(dtype=np.float64)
    n, d = X.shape

    start = np.zeros(d + 1, dtype=np.float64)
    start[0] = float(logit(np.clip(y.mean(), 1e-6, 1.0 - 1e-6)))

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        z = theta[0] + X @ theta[1:]
        residual = expit(z) - y
        val_loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * np.dot(theta[1:], theta[1:]))
        grad = np.empty(d + 1, dtype=np.float64)
        grad[0] = float(residual.mean())
        grad[1:] = (X.T @ residual) / n + l2 * theta[1:]
        return val_loss, grad

    nonpos_set = set(range(n_free, n_t)) | set(range(n_t + n_free, 2 * n_t))
    bounds = [(None, None)] + [((None, 0.0) if i in nonpos_set else (None, None)) for i in range(d)]

    fitted = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 2e-6},
    )
    if not fitted.success:
        raise RuntimeError(f"Optimization failed for {recipe}: {fitted.message}")

    numeric_names = v3_numeric_feature_names(
        time_knots=time_knots,
        time_start_at_first_knot=time_start_at_first_knot,
        seen_knots=SEEN_KNOTS_V3,
        wrong_knots=WRONG_KNOTS_V3,
        wl_knots=WL_KNOTS_V3,
        major_pos=major_pos,
    )
    model = {
        "model_type": "fractional_logistic_regression",
        "feature_recipe": recipe,
        "candidate_name": f"{recipe}_l2_{l2:g}",
        "numeric_feature_names": numeric_names,
        "feature_names": numeric_names + ["pos=" + tag for tag in vocabulary],
        "numeric_means": means.tolist(),
        "numeric_scales": scales.tolist(),
        "part_of_speech_vocabulary": vocabulary,
        "major_pos_vocabulary": major_pos,
        "elapsed_time_knots_seconds": time_knots,
        "time_start_at_first_knot": time_start_at_first_knot,
        "monotonic_from_seconds": monotonic_from_seconds,
        "history_seen_knots": list(SEEN_KNOTS_V3),
        "history_wrong_knots": list(WRONG_KNOTS_V3),
        "word_length_knots": list(WL_KNOTS_V3),
        "intercept": float(fitted.x[0]),
        "coefficients": fitted.x[1:].tolist(),
        "prediction_clip": 1e-6,
        "penalty_l2": float(l2),
        "elapsed_time_coefficient_constrained_nonpositive": bool(monotonic_from_seconds == 0),
        "elapsed_time_monotonic_from_seconds": monotonic_from_seconds,
        "formula": "p = clip(sigmoid(intercept + sum(coefficient * transformed_feature)), 1e-6, 1-1e-6)",
        "fit_iterations": int(fitted.nit),
        **(provenance or {}),
    }
    return model
