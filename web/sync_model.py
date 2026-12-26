"""Export the project's trained logistic parameters into a portable browser script."""
import argparse
import json
from pathlib import Path

WEB = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the export matches model.json.")
    args = parser.parse_args()
    model = json.loads((WEB.parent / "model.json").read_text(encoding="utf-8"))
    recipe = model.get("feature_recipe", "original")
    supported = ("original", "pwl_interactions_v3", "mono_interactions_v3")
    if recipe not in supported:
        raise ValueError(f"Update web/study.js for the new model recipe {recipe!r} before exporting.")
    keys = [
        "intercept",
        "coefficients",
        "numeric_means",
        "numeric_scales",
        "part_of_speech_vocabulary",
        "prediction_clip",
        "coverage",
    ]
    if recipe != "original":
        keys = [
            "version",
            "feature_recipe",
            "elapsed_time_knots_seconds",
            "time_start_at_first_knot",
            "monotonic_from_seconds",
            "history_seen_knots",
            "history_wrong_knots",
            "word_length_knots",
            "major_pos_vocabulary",
            *keys,
        ]
    parameters = {key: model[key] for key in keys if key in model}
    contents = ("// Generated from model.json by web/sync_model.py.\n"
                "globalThis.MODEL_PARAMETERS = " + json.dumps(parameters, indent=2) + ";\n")
    path = WEB / "model-parameters.js"
    if args.check:
        if path.read_text(encoding="utf-8") != contents:
            raise SystemExit("Browser model is outdated. Run web/sync_model.py.")
        print("Browser parameters match model.json.")
    else:
        path.write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    main()
