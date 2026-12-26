"""Reproducibility tests for evaluation/ formulas, v3 fitting, SHA-256 verification, queue metrics, and artifacts."""

from __future__ import annotations

import hashlib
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
import features  # noqa: E402
import improve  # noqa: E402
import queue_eval  # noqa: E402
from predict import WordRecallModel  # noqa: E402


def _synthetic_events(n_rows: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pos_choices = np.where(rng.random(n_rows) < 0.6, "n", "vblex")
    delta = np.exp(rng.uniform(np.log(20), np.log(60 * 86400), size=n_rows))
    seen = rng.integers(1, 30, size=n_rows)
    correct = np.array([int(rng.integers(0, s + 1)) for s in seen])
    word_length = rng.integers(3, 12, size=n_rows)
    logit = 1.5 - 0.15 * np.log1p(delta) + 1.8 * (correct / np.maximum(seen, 1))
    p_recall = 1.0 / (1.0 + np.exp(-logit))
    # Synthetic timestamps grouped across 20 users and 2 UTC days
    base_ts = 1_362_096_000
    day_offsets = (np.arange(n_rows) // 150) * 86400
    ts = base_ts + day_offsets + (np.arange(n_rows) % 15) * 600
    return pd.DataFrame(
        {
            "source_row": np.arange(1, n_rows + 1, dtype=np.int64),
            "timestamp": ts,
            "delta": delta,
            "history_seen": seen,
            "history_correct": correct,
            "word_length": word_length,
            "part_of_speech": pos_choices,
            "user_id": [f"u{i % 20}" for i in range(n_rows)],
            "lexeme_id": [f"l{i % 45}" for i in range(n_rows)],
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


@pytest.mark.parametrize("recipe", ["pwl_interactions_v3", "mono_interactions_v3"])
def test_v3_fit_predict_parity_and_monotonicity(tmp_path: Path, recipe: str):
    train = _synthetic_events(500, seed=21)
    val = _synthetic_events(120, seed=23)
    fitted = features.fit_v3_model(train, recipe=recipe, l2=1e-3, min_pos_rows=20, maxiter=200)

    model_file = tmp_path / f"{recipe}.json"
    model_file.write_text(json.dumps(fitted), encoding="utf-8")
    scalar = WordRecallModel(model_file)

    vec = features.predict_v3_array(val, fitted)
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

    # Check non-increasing monotonicity from monotonic_from_seconds onward
    start_d = max(1e-5, float(fitted["monotonic_from_seconds"]) / 86400.0)
    grid = np.geomspace(start_d, 180.0, 25)
    vals = [
        scalar.predict(delta_days=float(d), history_seen=12, history_correct=9, word_length=6, part_of_speech="n")
        for d in grid
    ]
    assert np.max(np.diff(vals)) < 1e-12


def test_dataset_sha256_verification(tmp_path: Path):
    payload = b"synthetic-wortzeit-dataset-bytes"
    fake_file = tmp_path / "german_events.csv.gz"
    fake_file.write_bytes(payload)
    good_hash = hashlib.sha256(payload).hexdigest()

    check = features.verify_dataset_sha256(fake_file, expected_sha256=good_hash)
    assert check["verified"] is True
    assert check["sha256"] == good_hash
    assert check["bytes"] == len(payload)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        features.verify_dataset_sha256(fake_file, expected_sha256="0" * 64)

    with pytest.raises(FileNotFoundError):
        features.verify_dataset_sha256(tmp_path / "missing.csv.gz", expected_sha256=good_hash)


def test_queue_eval_tie_averaging_and_bootstrap_on_synthetic_data():
    # Exact tie-averaging sanity checks: constant score must equal analytical random expectation
    y_one = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)  # n=12, P=2
    const_s = np.zeros(len(y_one), dtype=np.float64)
    perfect_s = y_one.astype(np.float64)
    worst_s = -y_one.astype(np.float64)

    m_rand = queue_eval.tie_aware_group_metrics(y_one, const_s, ks=(5, 10))
    m_perf = queue_eval.tie_aware_group_metrics(y_one, perfect_s, ks=(5, 10))
    m_worst = queue_eval.tie_aware_group_metrics(y_one, worst_s, ks=(5, 10))

    assert m_rand["auroc"] == pytest.approx(0.5)
    assert m_rand["precision@5"] == pytest.approx(2.0 / 12.0)
    assert m_rand["recall@5"] == pytest.approx(5.0 / 12.0)
    assert m_rand["recall@10"] == pytest.approx(10.0 / 12.0)

    assert m_perf["auroc"] == pytest.approx(1.0)
    assert m_perf["recall@5"] == pytest.approx(1.0)
    assert m_perf["ndcg@5"] == pytest.approx(1.0)
    assert m_worst["auroc"] == pytest.approx(0.0)
    assert m_worst["recall@5"] == pytest.approx(0.0)

    # Pure-NumPy binary AUROC & PR-AUC sanity checks
    assert queue_eval.binary_auroc(y_one, perfect_s) == pytest.approx(1.0)
    assert queue_eval.binary_auroc(y_one, const_s) == pytest.approx(0.5)
    assert queue_eval.binary_pr_auc(y_one, perfect_s) == pytest.approx(1.0)

    # Full synthetic queue pipeline across multiple users and days
    rng = np.random.default_rng(101)
    rows = []
    for u in range(18):
        for card in range(14):
            true_risk = rng.random()
            forgot = int(rng.random() < (0.05 + 0.65 * true_risk))
            rows.append(
                {
                    "source_row": u * 100 + card,
                    "timestamp": 1_362_096_000 + card * 30,
                    "utc_day": "2013-03-01",
                    "user_id": f"u{u}",
                    "lexeme_id": f"lex{card}",
                    "forgot": forgot,
                    "good_score": true_risk + 0.1 * rng.normal(),
                    "random_score": 0.0,
                }
            )
    df = pd.DataFrame(rows)
    # Test first-encounter deduplication (add one duplicate row)
    dup_df = pd.concat([df, df.iloc[[0]].assign(timestamp=df.iloc[0]["timestamp"] + 120)], ignore_index=True)
    dedup_idx = queue_eval.daily_first_encounter_indices(dup_df)
    assert len(dedup_idx) == len(df)

    gdfs = queue_eval.evaluate_queue_groups(
        df,
        ["user_id", "utc_day"],
        {"good": df["good_score"].to_numpy(), "random": df["random_score"].to_numpy()},
        df["forgot"].to_numpy(),
        ks=(5, 10),
    )
    sum_good = queue_eval.summarize_group_metrics(gdfs["good"], ks=(5, 10))
    sum_rand = queue_eval.summarize_group_metrics(gdfs["random"], ks=(5, 10))
    assert sum_good["auroc_macro"] > sum_rand["auroc_macro"] + 0.15
    assert sum_good["capture@10"] > sum_rand["capture@10"]
    assert sum_good["ndcg@10"] > sum_rand["ndcg@10"]

    boot = queue_eval.bootstrap_queue_metrics(gdfs["good"], k=10, n_boot=200, seed=42)
    assert boot["auroc_macro"]["ci95"][0] <= boot["auroc_macro"]["mean"] <= boot["auroc_macro"]["ci95"][1]
    diff = queue_eval.bootstrap_paired_diff(gdfs["good"], gdfs["random"], k=10, n_boot=200, seed=42)
    assert diff["auroc_macro"]["ci95"][0] > 0.0

    user_sum = queue_eval.per_user_ranking_summary(gdfs["good"], {"random": gdfs["random"]}, k=10)
    assert user_sum["vs_baselines"]["random"]["auroc_win_rate"] > 0.7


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

    sl = audit.slice_metrics(train, test_df, {"v3": p})
    assert len(sl) > 0
    cal = audit.calibration(test_df, {"v3": p})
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
    summary = json.loads((EVAL_DIR / "results" / "research_summary.json").read_text(encoding="utf-8"))
    queue_test = json.loads((EVAL_DIR / "results" / "queue_test.json").read_text(encoding="utf-8"))

    selected = selection["selected"]
    assert selected == "pwl_interactions_v3"
    assert comparison["selected"] == selected
    assert summary["selected_model"] == selected
    assert summary["dataset_verification"]["archive"]["verified"] is True
    assert verification["coverage_cases_passed"] is True
    assert verification["invalid_inputs_rejected"] is True
    assert model["test_metrics"]["log_loss"] == pytest.approx(comparison["test"]["v3"]["log_loss"], abs=1e-12)
    assert model["validation_metrics"]["log_loss"] == pytest.approx(
        selection["validation"][selected]["log_loss"], abs=1e-12
    )
    assert queue_test["daily_unique_queue"]["policies"][selected]["summary"]["capture@10"] > (
        queue_test["daily_unique_queue"]["policies"]["elapsed_time"]["summary"]["capture@10"]
    )

    for rel in (
        "test_slices.csv",
        "test_calibration.csv",
        "model_benchmark_validation.csv",
        "model_benchmark_test.csv",
        "short_interval_profile.csv",
        "queue_capture_curve_test.csv",
        "queue_slices_test.csv",
    ):
        assert not pd.read_csv(EVAL_DIR / "results" / rel).empty

    for img in ("calibration.png", "calibration_comparison.png", "queue_capture_curve.png", "model_tradeoff.png"):
        assert (EVAL_DIR / "results" / img).is_file()


def test_web_model_parameters_are_in_sync():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "web" / "sync_model.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "match model.json" in proc.stdout
