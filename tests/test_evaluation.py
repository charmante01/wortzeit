"""Reproducibility tests for evaluation/ formulas, fitting, parity, and committed artifacts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
for p in (str(ROOT), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import audit  # noqa: E402
import improve  # noqa: E402
from predict import WordRecallModel  # noqa: E402


def _synthetic_events(n_rows: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pos_choices = np.where(rng.random(n_rows) < 0.6, "n", "vblex")
    delta = np.exp(rng.uniform(np.log(30), np.log(60 * 86400), size=n_rows))
    seen = rng.integers(1, 30, size=n_rows)
    correct = np.array([int(rng.integers(0, s + 1)) for s in seen])
    word_length = rng.integers(3, 12, size=n_rows)
    # Generate smooth recall probability decreasing with log(delta) and increasing with accuracy
    logit = 1.5 - 0.15 * np.log1p(delta) + 1.8 * (correct / np.maximum(seen, 1))
    p_recall = 1.0 / (1.0 + np.exp(-logit))
    return pd.DataFrame(
        {
            "delta": delta,
            "history_seen": seen,
            "history_correct": correct,
            "word_length": word_length,
            "part_of_speech": pos_choices,
            "user_id": [f"u{i % 25}" for i in range(n_rows)],
            "lexeme_id": [f"l{i % 40}" for i in range(n_rows)],
            "session_seen": rng.integers(1, 4, size=n_rows),
            "p_recall": p_recall,
        }
    )


def test_vectorized_and_scalar_prediction_parity():
    events = _synthetic_events(120)
    for model_path in (
        ROOT / "model.json",
        ROOT / "hlr-comparison" / "reference" / "logistic_model.json",
    ):
        scalar_model = WordRecallModel(model_path)
        vec = improve.predict(events, scalar_model.parameters)
        manual = np.array(
            [
                scalar_model.predict(
                    delta_days=row.delta / 86400.0,
                    history_seen=int(row.history_seen),
                    history_correct=int(row.history_correct),
                    word_length=int(row.word_length),
                    part_of_speech=row.part_of_speech,
                )
                for row in events.itertuples(index=False)
            ]
        )
        assert np.max(np.abs(vec - manual)) < 1e-12


@pytest.mark.parametrize("recipe", ["compact", "segments", "history_segments"])
def test_improve_fit_and_predict_recipes_match_word_recall_model(tmp_path: Path, recipe: str):
    train = _synthetic_events(400, seed=11)
    val = _synthetic_events(100, seed=13)
    fitted = improve.fit(train, recipe, {"training_rows": len(train), "validation_rows": len(val)})

    # Elapsed-time coefficients must be constrained non-positive
    time_count = 1 if recipe == "compact" else (len(improve.KNOTS) + 1) * (2 if recipe == "history_segments" else 1)
    assert all(c <= 1e-12 for c in fitted["coefficients"][:time_count])

    model_file = tmp_path / f"{recipe}.json"
    model_file.write_text(json.dumps(fitted), encoding="utf-8")
    scalar = WordRecallModel(model_file)

    vec = improve.predict(val, fitted)
    manual = np.array(
        [
            scalar.predict(
                delta_days=row.delta / 86400.0,
                history_seen=int(row.history_seen),
                history_correct=int(row.history_correct),
                word_length=int(row.word_length),
                part_of_speech=row.part_of_speech,
            )
            for row in val.itertuples(index=False)
        ]
    )
    assert np.max(np.abs(vec - manual)) < 1e-12


def test_audit_metrics_slices_calibration_and_bootstrap():
    train = _synthetic_events(200, seed=1)
    test_df = _synthetic_events(120, seed=2)
    model = WordRecallModel()
    p = improve.predict(test_df, model.parameters)

    m = audit.metrics(test_df, p)
    assert m["rows"] == len(test_df)
    assert m["log_loss"] > 0
    assert 0 <= m["rmse"] <= 1
    assert 0 <= m["mae"] <= 1

    sl = audit.slice_metrics(train, test_df, {"v2": p})
    assert len(sl) > 0
    cal = audit.calibration(test_df, {"v2": p})
    assert sum(row["rows"] for row in cal) == len(test_df)

    cov = improve.coverage(train)
    assert cov["observed_delta_days_min"] <= cov["typical_delta_days_min"] <= cov["typical_delta_days_max"]

    boot = improve.bootstrap(test_df, np.zeros(len(test_df)))
    assert boot["mean"] == pytest.approx(0.0)
    assert boot["percentile_95"] == [0.0, 0.0]


def test_committed_evaluation_artifacts_are_consistent_with_model():
    model = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
    comparison = json.loads((EVAL_DIR / "results" / "comparison.json").read_text(encoding="utf-8"))
    selection = json.loads((EVAL_DIR / "results" / "selection.json").read_text(encoding="utf-8"))
    verification = json.loads((EVAL_DIR / "results" / "verification.json").read_text(encoding="utf-8"))

    assert selection["selected"] == "v1"
    assert comparison["selected"] == "v1"
    assert verification["coverage_cases_passed"] is True
    assert verification["invalid_inputs_rejected"] is True
    assert model["test_metrics"]["log_loss"] == pytest.approx(comparison["test"]["v2"]["log_loss"], abs=1e-12)
    assert model["validation_metrics"]["log_loss"] == pytest.approx(
        selection["validation"]["v1"]["log_loss"], abs=1e-12
    )

    test_slices = pd.read_csv(EVAL_DIR / "results" / "test_slices.csv")
    test_cal = pd.read_csv(EVAL_DIR / "results" / "test_calibration.csv")
    assert not test_slices.empty
    assert not test_cal.empty


def test_web_model_parameters_are_in_sync():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "web" / "sync_model.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "match model.json" in proc.stdout
