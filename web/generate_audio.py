"""Generate the bundled German word and example audio with Piper."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import wave

WEB = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--piper-directory", type=Path, required=True,
                        help="Directory containing piper/, the German ONNX model and its JSON.")
    args = parser.parse_args()
    tools = args.piper_directory.resolve()
    cards = json.loads(subprocess.check_output(
        ["node", "-e", "require('./cards.js'); console.log(JSON.stringify(globalThis.STARTER_CARDS))"],
        cwd=WEB, encoding="utf-8"))
    output = WEB / "audio"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="clips-", dir=tools) as temp:
        staging = Path(temp)
        jobs = {}
        for card in cards:
            for part, value in (("word", card["de"]), ("example", card["example"])):
                if value:
                    jobs[card["id"] + "-" + part + ".wav"] = value
        lines = []
        for filename, value in jobs.items():
            text = value if value[-1] in ".!?" else value + "."
            lines.append(json.dumps({"text": text, "output_file": f"{staging.name}/{filename}"},
                                    ensure_ascii=False))
        subprocess.run([str(tools / "piper" / "piper.exe"), "--model", "de_DE-thorsten-low.onnx",
                        "--espeak_data", "piper/espeak-ng-data", "--length_scale", "1.08",
                        "--sentence_silence", "0.10", "--json-input", "--quiet"],
                       input=("\n".join(lines) + "\n").encode("utf-8"),
                       cwd=tools, check=True, capture_output=True)
        for filename in jobs:
            with wave.open(str(staging / filename), "rb") as clip:
                duration = clip.getnframes() / clip.getframerate()
                if not 0.15 < duration < 20 or clip.getnchannels() != 1:
                    raise ValueError(f"Invalid audio clip: {filename}")
        for filename in jobs:
            (staging / filename).replace(output / filename)
    print(f"Generated and checked {len(jobs)} German clips.")


if __name__ == "__main__":
    main()
