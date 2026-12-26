"""Verify the project entry point against the full test prediction calculation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from audit import BASELINE, RESULTS, ROOT, metrics, read_events, save_json
from improve import predict

sys.path.insert(0, str(ROOT))
from predict import WordRecallModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="Path to german_events.csv.gz")
    args = parser.parse_args()

    current = WordRecallModel()
    baseline = WordRecallModel(BASELINE)
    events = read_events(args.data)
    test = events.loc[events.split.eq("test")]
    names = ["delta", "history_seen", "history_correct", "word_length", "part_of_speech"]
    comparison = json.loads((RESULTS / "comparison.json").read_text(encoding="utf-8"))
    current_key = "v3" if "v3" in comparison["test"] else "v2"
    predictors = {}
    for version, model in (("v1", baseline), (current_key, current)):
        manual = np.array([model.predict(delta_days=seconds / 86400, history_seen=seen,
                                         history_correct=correct, word_length=length, part_of_speech=pos)
                           for seconds, seen, correct, length, pos in test[names].itertuples(index=False, name=None)])
        vector = predict(test, model.parameters)
        assert np.isfinite(manual).all() and np.all((manual > 0) & (manual < 1))
        error = float(np.max(np.abs(manual - vector)))
        assert error < 1e-12
        expected = comparison["test"][version]
        assert abs(expected["log_loss"] - metrics(test, manual)["log_loss"]) < 1e-12
        predictors[version] = {"test_predictions": len(test), "max_difference": error}

    mono_start_s = float(current.parameters.get("monotonic_from_seconds", 0.0))
    min_days = max(1e-5, mono_start_s / 86400.0)
    grid = np.geomspace(min_days, 500, 100)
    knots = [k for k in current.parameters.get("elapsed_time_knots_seconds", []) if k >= mono_start_s]
    near_knots = np.array([k * ratio / 86400 for k in knots for ratio in (.999, 1, 1.001) if k * ratio >= mono_start_s])
    grid = np.sort(np.r_[grid, near_knots])
    for _, seen, correct, length, pos in test[names].sample(200, random_state=42).itertuples(index=False, name=None):
        values = [current.predict(delta_days=days, history_seen=seen, history_correct=correct,
                                  word_length=length, part_of_speech=pos) for days in grid]
        assert np.max(np.diff(values)) < 1e-12

    example = {"history_seen": 10, "history_correct": 8, "word_length": 6, "part_of_speech": "n"}
    assert current.assess(delta_days=2, **example)["status"] == "in_range"
    assert current.assess(delta_days=1/86400, **example)["status"] == "limited_support"
    assert current.assess(delta_days=1e10, **example)["status"] == "outside_training"
    cold = current.assess(delta_days=0, **{**example, "history_seen": 0, "history_correct": 0})
    assert cold["status"] == "outside_training" and "no_review_history" in cold["flags"]
    assert cold["probability"] is None
    unknown = current.assess(delta_days=2, **{**example, "part_of_speech": "missing"})
    assert "uncommon_part_of_speech" in unknown["flags"]
    assert baseline.assess(delta_days=2, **example)["status"] == "unassessed"
    for overrides in ({"delta_days": -1}, {"delta_days": np.nan}, {"history_correct": 11}):
        try:
            current.assess(**({"delta_days": 2, **example} | overrides))
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid input accepted: {overrides}")

    checks = {
        "parity": predictors,
        "monotonic_from_seconds": mono_start_s,
        "monotonic_histories": 200,
        "intervals_per_history": len(grid),
        "coverage_cases_passed": True,
        "invalid_inputs_rejected": True,
    }
    save_json(RESULTS / "verification.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
