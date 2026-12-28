"""Static asset, PWA manifest/Service Worker, audio, and documentation link verification tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def test_web_index_assets_and_starter_audio_exist():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for asset in (
        "manifest.webmanifest",
        "icons/icon.svg",
        "icons/icon-192.png",
        "assets/studio-accent.webp",
        "assets/session-complete.webp",
        "styles.css",
        "model-parameters.js",
        "cards.js",
        "level-cards.js",
        "study.js",
        "dictionary-audio.js",
        "pronunciation.js",
        "profile-state.js",
        "motion.js",
        "app.js",
        "showcase.html",
    ):
        assert asset in html, f"web/index.html missing reference to {asset}"
        assert (WEB / asset).is_file(), f"Missing web asset: {asset}"

    showcase_html = (WEB / "showcase.html").read_text(encoding="utf-8")
    for asset in ("showcase.css", "showcase.js", "model-parameters.js", "study.js", "motion.js"):
        assert asset in showcase_html, f"web/showcase.html missing reference to {asset}"
        assert (WEB / asset).is_file(), f"Missing showcase asset: {asset}"

    # 40 starter cards * 2 recordings (word + example) = 80 bundled WAV files
    for idx in range(1, 41):
        assert (WEB / "audio" / f"starter-{idx}-word.wav").is_file()
        assert (WEB / "audio" / f"starter-{idx}-example.wav").is_file()


def test_pwa_manifest_and_service_worker_assets():
    manifest_path = WEB / "manifest.webmanifest"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for field in ("name", "short_name", "start_url", "display", "theme_color", "background_color", "icons"):
        assert field in manifest and manifest[field], f"manifest missing {field}"

    assert len(manifest["icons"]) >= 2
    for icon in manifest["icons"]:
        icon_file = WEB / icon["src"]
        assert icon_file.is_file(), f"Missing PWA icon referenced in manifest: {icon['src']}"
        assert icon_file.stat().st_size > 100

    sw_path = WEB / "sw.js"
    assert sw_path.is_file()
    sw_text = sw_path.read_text(encoding="utf-8")
    assert "CACHE_NAME" in sw_text
    assert "starter-" in sw_text
    assert "caches.open" in sw_text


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
