"""Static asset, audio, and documentation link verification tests."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def test_web_index_assets_and_starter_audio_exist():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for asset in (
        "styles.css",
        "model-parameters.js",
        "cards.js",
        "level-cards.js",
        "study.js",
        "dictionary-audio.js",
        "pronunciation.js",
        "profile-state.js",
        "app.js",
    ):
        assert asset in html, f"web/index.html missing reference to {asset}"
        assert (WEB / asset).is_file(), f"Missing web asset: {asset}"

    # 40 starter cards * 2 recordings (word + example) = 80 bundled WAV files
    for idx in range(1, 41):
        assert (WEB / "audio" / f"starter-{idx}-word.wav").is_file()
        assert (WEB / "audio" / f"starter-{idx}-example.wav").is_file()


def test_markdown_local_links_resolve():
    md_files = [
        ROOT / "README.md",
        ROOT / "web" / "README.md",
        ROOT / "evaluation" / "README.md",
        ROOT / "evaluation" / "RESEARCH_REPORT.md",
    ]
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    img_re = re.compile(r'<img\s+[^>]*src="([^"]+)"')

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        targets = link_re.findall(text) + img_re.findall(text)
        for target in targets:
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel = target.split("#", 1)[0]
            resolved = (md_path.parent / rel).resolve()
            assert resolved.exists(), f"Broken link in {md_path.relative_to(ROOT)}: {target}"
