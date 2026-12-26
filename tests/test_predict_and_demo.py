"""Tests for predict.py and demo.py (standard-library inference, monotonicity, and coverage checks)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predict import WordRecallModel  # noqa: E402


EXAMPLE = {
    "history_seen": 10,
    "history_correct": 8,
    "word_length": 6,
    "part_of_speech": "n",
}


def test_predict_bounds_and_monotonicity():
    model = WordRecallModel()
    mono_from_s = float(model.parameters.get("monotonic_from_seconds", 0.0))
    mono_from_d = mono_from_s / 86400.0

    # All elapsed intervals must yield finite probabilities strictly in (0, 1)
    all_deltas = [0.0, 1 / 2880, 1 / 1440, 3 / 1440, 1 / 24, 1.0, 2.0, 7.0, 30.0, 180.0]
    for d in all_deltas:
        p = model.predict(delta_days=d, **EXAMPLE)
        assert math.isfinite(p)
        assert 0.0 < p < 1.0

    # Recall probability must be non-increasing for all intervals >= monotonic_from_seconds
    mono_deltas = [max(mono_from_d, d) for d in [mono_from_d, 5 / 1440, 1 / 24, 1.0, 2.0, 7.0, 30.0, 180.0]]
    preds = [model.predict(delta_days=d, **EXAMPLE) for d in mono_deltas]
    for prev, curr in zip(preds, preds[1:]):
        assert curr <= prev + 1e-12

    # Demo sweep [0, 1h, 1d, 2d, 7d, 30d] is also non-increasing
    demo_preds = [model.predict(delta_days=d, **EXAMPLE) for d in [0.0, 1 / 24, 1.0, 2.0, 7.0, 30.0]]
    for prev, curr in zip(demo_preds, demo_preds[1:]):
        assert curr <= prev + 1e-12

    # Backward compatibility: v1 model remains globally non-increasing from 0s
    baseline = WordRecallModel(ROOT / "hlr-comparison" / "reference" / "logistic_model.json")
    v1_preds = [baseline.predict(delta_days=d, **EXAMPLE) for d in all_deltas]
    for prev, curr in zip(v1_preds, v1_preds[1:]):
        assert curr <= prev + 1e-12


def test_predict_validation_errors():
    model = WordRecallModel()
    bad_cases = [
        {"delta_days": -0.1, **EXAMPLE},
        {"delta_days": math.nan, **EXAMPLE},
        {"delta_days": math.inf, **EXAMPLE},
        {"delta_days": 1.0, **EXAMPLE, "history_correct": 11},
        {"delta_days": 1.0, **EXAMPLE, "history_seen": -1, "history_correct": -1},
        {"delta_days": 1.0, **EXAMPLE, "word_length": -2},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            model.predict(**kwargs)


def test_assess_coverage_statuses():
    model = WordRecallModel()

    in_range = model.assess(delta_days=2.0, **EXAMPLE)
    assert in_range["status"] == "in_range"
    assert in_range["flags"] == []
    assert 0.0 < in_range["probability"] < 1.0

    # Very short interval (< 1st percentile) triggers limited_support
    short = model.assess(delta_days=1 / 86400, **EXAMPLE)
    assert short["status"] == "limited_support"
    assert "limited_interval_support" in short["flags"]
    assert short["probability"] is not None

    # Sparse history (1-2 reviews) triggers limited_support
    sparse_hist = model.assess(
        delta_days=2.0, history_seen=2, history_correct=2, word_length=6, part_of_speech="n"
    )
    assert sparse_hist["status"] == "limited_support"
    assert "limited_history_support" in sparse_hist["flags"]

    # Uncommon POS tag triggers limited_support
    unknown_pos = model.assess(delta_days=2.0, **{**EXAMPLE, "part_of_speech": "unknown_tag"})
    assert unknown_pos["status"] == "limited_support"
    assert "uncommon_part_of_speech" in unknown_pos["flags"]

    # Cold-start (history_seen == 0) is outside_training with probability None
    cold = model.assess(
        delta_days=0.0, history_seen=0, history_correct=0, word_length=6, part_of_speech="n"
    )
    assert cold["status"] == "outside_training"
    assert "no_review_history" in cold["flags"]
    assert cold["probability"] is None

    # Interval above observed max is outside_training
    huge_gap = model.assess(delta_days=10_000.0, **EXAMPLE)
    assert huge_gap["status"] == "outside_training"
    assert "interval_outside_training" in huge_gap["flags"]
    assert huge_gap["probability"] is None

    # Baseline v1 model (no coverage block) returns unassessed with finite prediction
    baseline = WordRecallModel(ROOT / "hlr-comparison" / "reference" / "logistic_model.json")
    unassessed = baseline.assess(delta_days=2.0, **EXAMPLE)
    assert unassessed["status"] == "unassessed"
    assert unassessed["flags"] == []
    assert 0.0 < unassessed["probability"] < 1.0


def test_demo_script_runs_with_stdlib():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "demo.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "in_range" in proc.stdout
    assert "Дней после занятия" in proc.stdout
    assert "30.0000" in proc.stdout
