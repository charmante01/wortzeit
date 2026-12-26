"""Headless browser E2E smoke tests for Wortzeit using Playwright + local HTTP server.

Verifies key user journeys:
  1. Start session, reveal card, grade Remembered, Undo review
  2. Switch translation direction (RU -> DE / DE -> RU)
  3. Interactive ML Inspector with real model.json/model-parameters.js (p(recall), status,
     log-odds feature contributions, SVG forgetting curve, ML priority vs due-date queue preview)
  4. Article practice mode (der / die / das) on nouns
  5. Umlaut helper (ä ö ü ß) in deck search and word editor + custom word creation
  6. Bulk CSV/TSV word import + JSON backup export/import backward compatibility
  7. PWA manifest & Service Worker registration on localhost
"""

from __future__ import annotations

import functools
import http.server
import json
import socketserver
import threading
import time
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright.sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        pass


@pytest.fixture(scope="module")
def web_server():
    handler = functools.partial(_QuietHandler, directory=str(WEB_DIR))
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _launch_chromium(p):
    """Launch Playwright bundled Chromium (CI), falling back to system Chrome/Edge locally."""
    last_err = None
    for kwargs in ({"headless": True}, {"channel": "chrome", "headless": True}, {"channel": "msedge", "headless": True}):
        try:
            return p.chromium.launch(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Could not launch any Chromium browser for E2E tests: {last_err}")


def _legacy_v1_backup_with_due_cards() -> dict:
    """Create a real backward-compatible v1 backup (without articleMode) with 3 due in_range cards."""
    now_ms = int(time.time() * 1000)
    day_ms = 86_400_000

    def day_str(days_ago: int) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime((now_ms - days_ago * day_ms) / 1000))

    # starter-1 (der Termin): 4/4 correct, due earliest (8 days ago) -> high recall
    # starter-2 (der Schlüssel): 3/4 correct, due 5 days ago -> medium recall
    # starter-3 (die Wohnung): 1/4 correct, due latest (2 days ago) -> lowest recall (ML promotes to #1!)
    reviews = [
        {"cardId": "starter-1", "direction": "ru-de", "at": now_ms - 20 * day_ms, "day": day_str(20), "correct": True, "streak": 1, "due": day_str(19), "modelStatus": "outside_training", "forecast": None},
        {"cardId": "starter-1", "direction": "ru-de", "at": now_ms - 16 * day_ms, "day": day_str(16), "correct": True, "streak": 2, "due": day_str(13), "modelStatus": "limited_support", "forecast": None},
        {"cardId": "starter-1", "direction": "ru-de", "at": now_ms - 12 * day_ms, "day": day_str(12), "correct": True, "streak": 3, "due": day_str(8), "modelStatus": "limited_support", "forecast": None},
        {"cardId": "starter-1", "direction": "ru-de", "at": now_ms - 10 * day_ms, "day": day_str(10), "correct": True, "streak": 4, "due": day_str(8), "modelStatus": "in_range", "forecast": 0.91},

        {"cardId": "starter-2", "direction": "ru-de", "at": now_ms - 18 * day_ms, "day": day_str(18), "correct": True, "streak": 1, "due": day_str(17), "modelStatus": "outside_training", "forecast": None},
        {"cardId": "starter-2", "direction": "ru-de", "at": now_ms - 15 * day_ms, "day": day_str(15), "correct": False, "streak": 0, "due": day_str(14), "modelStatus": "limited_support", "forecast": None},
        {"cardId": "starter-2", "direction": "ru-de", "at": now_ms - 11 * day_ms, "day": day_str(11), "correct": True, "streak": 1, "due": day_str(10), "modelStatus": "limited_support", "forecast": None},
        {"cardId": "starter-2", "direction": "ru-de", "at": now_ms - 7 * day_ms, "day": day_str(7), "correct": True, "streak": 2, "due": day_str(5), "modelStatus": "in_range", "forecast": 0.86},

        {"cardId": "starter-3", "direction": "ru-de", "at": now_ms - 12 * day_ms, "day": day_str(12), "correct": False, "streak": 0, "due": day_str(11), "modelStatus": "outside_training", "forecast": None},
        {"cardId": "starter-3", "direction": "ru-de", "at": now_ms - 9 * day_ms, "day": day_str(9), "correct": False, "streak": 0, "due": day_str(8), "modelStatus": "limited_support", "forecast": None},
        {"cardId": "starter-3", "direction": "ru-de", "at": now_ms - 6 * day_ms, "day": day_str(6), "correct": False, "streak": 0, "due": day_str(5), "modelStatus": "limited_support", "forecast": None},
        {"cardId": "starter-3", "direction": "ru-de", "at": now_ms - 3 * day_ms, "day": day_str(3), "correct": True, "streak": 1, "due": day_str(2), "modelStatus": "in_range", "forecast": 0.78},
    ]
    return {
        "version": 1,
        "customCards": [],
        "edits": [],
        "reviews": reviews,
        "excludedIds": [],
        "collections": [],
        "activePack": "starter",
        "direction": "ru-de",
        "limits": {"total": 10, "fresh": 6},
    }


def test_wortzeit_e2e_user_journeys(web_server: str, tmp_path: Path):
    errors: list[str] = []
    with sync_playwright() as p:
        browser = _launch_chromium(p)
        context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
        page = context.new_page()
        page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
        page.on("console", lambda msg: errors.append(f"console.error: {msg.text}") if msg.type == "error" else None)

        # 1. Start session, reveal card, answer Remembered, Undo
        page.goto(f"{web_server}/index.html", wait_until="networkidle")
        assert page.locator("#flashcard").is_visible()
        assert page.locator("#done-count").inner_text() == "0"
        page.locator("#flashcard").click()
        assert page.locator("#flashcard").get_attribute("aria-pressed") == "true"
        page.locator("#remembered").click()
        assert page.locator("#done-count").inner_text() == "1"
        assert not page.locator("#undo-review").is_disabled()
        page.locator("#undo-review").click()
        assert page.locator("#done-count").inner_text() == "0"
        assert "отменён" in page.locator("#notice").inner_text().lower()

        # 2. Switch direction (RU -> DE to DE -> RU)
        page.locator('[data-direction="de-ru"]').click()
        assert page.locator('[data-direction="de-ru"]').get_attribute("aria-pressed") == "true"
        assert page.locator("#card-main").get_attribute("lang") == "de"

        # 3. Article practice mode on German noun
        page.locator("#article-mode-toggle").click()
        assert page.locator("#article-mode-toggle").get_attribute("aria-checked") == "true"
        assert page.locator("#article-drill").is_visible()
        # Card front should mask article as "___ <stem>"
        assert page.locator("#card-main").inner_text().startswith("___ ")
        # Starter-1 is "der Termin" -> click "der"
        page.locator('#article-drill [data-article="der"]').click()
        assert page.locator("#article-feedback").is_visible()
        assert "Верно" in page.locator("#article-feedback").inner_text()
        assert "der Termin" in page.locator("#card-main").inner_text()

        # 4. Seed real backward-compatible v1 history & verify ML Inspector + Queue Reordering
        backup = _legacy_v1_backup_with_due_cards()
        page.evaluate("(data) => localStorage.setItem('wortzeit:v1', JSON.stringify(data))", backup)
        page.reload(wait_until="networkidle")

        # ML model must rank starter-3 ("die Wohnung") #1 ahead of earlier-due starter-1 ("der Termin")
        page.locator("#ml-inspector summary").click()
        assert page.locator("#ml-inspector").evaluate("el => el.open") is True
        prob_text = page.locator("#ml-prob-value").inner_text()
        assert "%" in prob_text
        assert page.locator("#ml-status-code").inner_text() == "in_range"
        assert page.locator("#ml-contributions .ml-contrib-row").count() == 7
        assert page.locator("#forgetting-curve-svg path").count() >= 2
        queue_rows = page.locator("#ml-queue-body tr")
        assert queue_rows.count() == 3
        first_row_text = queue_rows.nth(0).inner_text()
        assert "die Wohnung" in first_row_text
        assert "↑ +2" in first_row_text

        # 5. Deck search with umlaut helper (ü) + Add custom word with umlaut helper (ä)
        page.locator('nav a[data-page="deck"]').click()
        assert page.locator("#deck").is_visible()
        page.locator('#search-umlauts [data-char="ü"]').click()
        assert page.locator("#search").input_value() == "ü"
        assert page.locator("#word-list li").count() > 0

        page.locator("#add-word").click()
        assert page.locator("#word-dialog").is_visible()
        de_input = page.locator('#word-form input[name="de"]')
        de_input.fill("der B")
        page.locator('#word-umlauts [data-char="ä"]').click()
        de_input.type("cker")
        assert de_input.input_value() == "der Bäcker"
        page.locator('#word-form input[name="ru"]').fill("пекарь")
        page.locator('#word-form select[name="pos"]').select_option("n")
        page.locator("#save-word").click()
        assert not page.locator("#word-dialog").is_visible()
        assert "der Bäcker" in page.locator("#word-list").inner_text()

        # 6. CSV / TSV bulk import + JSON export & import round-trip
        page.locator('nav a[data-page="progress"]').click()
        assert page.locator("#progress").is_visible()
        page.locator("#open-csv-import").click()
        assert page.locator("#csv-dialog").is_visible()
        sample_csv = (
            "de,ru,pos,detail,example\n"
            "der Zug,поезд,n,die Züge,Der Zug kommt pünktlich.\n"
            "die Brücke,мост,n,die Brücken,\n"
            "der Termin,назначенная встреча / приём,n,,\n"
        )
        page.locator("#csv-text").fill(sample_csv)
        summary_text = page.locator("#csv-preview-summary").inner_text()
        assert "Готово к импорту: 2" in summary_text
        assert "дублей пропущено: 1" in summary_text
        page.locator("#confirm-csv-import").click()
        assert not page.locator("#csv-dialog").is_visible()
        assert "Импортировано карточек: 2" in page.locator("#notice").inner_text()

        # Export JSON backup and verify valid v1 payload with custom cards
        with page.expect_download() as dl_info:
            page.locator("#export").click()
        dl_path = tmp_path / "exported_backup.json"
        dl_info.value.save_as(str(dl_path))
        exported = json.loads(dl_path.read_text(encoding="utf-8"))
        assert exported["version"] == 1
        custom_terms = {c["de"] for c in exported["customCards"]}
        assert {"der Bäcker", "der Zug", "die Brücke"}.issubset(custom_terms)

        # Import legacy v1 backup (without articleMode) via file input
        legacy_file = tmp_path / "legacy_v1.json"
        legacy_file.write_text(json.dumps(backup), encoding="utf-8")
        page.once("dialog", lambda d: d.accept())
        page.locator("#backup-file").set_input_files(str(legacy_file))
        assert "восстановлены" in page.locator("#notice").inner_text().lower()

        # 7. PWA manifest & Service Worker availability
        resp_manifest = context.request.get(f"{web_server}/manifest.webmanifest")
        assert resp_manifest.status == 200
        assert resp_manifest.json()["short_name"] == "Wortzeit"
        resp_icon = context.request.get(f"{web_server}/icons/icon-192.png")
        assert resp_icon.status == 200
        sw_ready = page.evaluate(
            """async () => {
                if (!('serviceWorker' in navigator)) return false;
                const reg = await navigator.serviceWorker.ready;
                return Boolean(reg && reg.active);
            }"""
        )
        assert sw_ready is True

        browser.close()

    assert errors == [], f"Unexpected browser errors during E2E run: {errors}"
