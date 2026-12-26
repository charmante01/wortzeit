# Wortzeit Web App

Wortzeit is a client-side German vocabulary trainer built with vanilla HTML, CSS, and JavaScript. It runs directly in the browser with no backend server and stores study progress locally on the device.

## Running locally

Open `web/index.html` directly, or start a local static server from the repository root so `localStorage`, Service Worker caching, and offline mode run on a stable origin:

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Then open [http://127.0.0.1:8000/web/](http://127.0.0.1:8000/web/).

## Study controls and features

- **Directions:** Switch between **RU -> DE** and **DE -> RU** at the top of the study screen. Each card tracks a separate review history per translation direction.
- **Reveal, audio & shortcuts:** Click/tap the card or press `Space` to flip. Swipe left, press `ArrowLeft`, or press `1` for missed; swipe right, press `ArrowRight`, or press `2` for remembered. Press `R` to replay German word audio and `I` to toggle the ML Inspector. Each grading button displays the next scheduled interval.
- **Editorial Light & Dark themes:** Switch between the Bauhaus architectural porcelain light theme and the APCA-verified *Berlin Midnight* dark reading theme from the top-bar toggle (stored separately under `wortzeit:theme` without affecting backup exports).
- **Undo & inline editing:** Click **Отменить** or press `Ctrl+Z` to undo the latest review from today. Cards can be edited or marked as already known directly from the study screen.
- **Deck library:** Includes 160 built-in cards (40 starter cards plus 120 level cards split evenly across A1, A2, and B1) with DaF gender color coding (`der` blue, `die` crimson, `das` pine-teal, `pl.` ochre) across the dictionary list, custom cards, and custom study collections.

## Interactive ML Inspector ("Why this card?")

The expandable **Почему эта карточка?** panel below the study card runs the bundled logistic regression model from `web/model-parameters.js` and `web/study.js` live on the current card's history (no mocked numbers):

- **Recall probability and coverage status:** Displays the predicted recall probability `p(recall)`, applicability status (`in_range`, `limited_support`, or `outside_training`), and any active coverage flags (such as cold start, fewer than 3 reviews, rare interval, or uncommon word length / part of speech).
- **Additive log-odds breakdown:** Breaks the prediction into the intercept and per-feature log-odds contributions (`history_correct`, `history_wrong`, `history_accuracy_smoothed`, `history_seen`, elapsed time, word length, and part of speech).
- **Forgetting curve:** Plots the model's predicted recall probability from 1 minute to 30 days on a log-hours axis, marking the card's current elapsed interval. For cold-start cards without history, the panel clearly labels the curve as an illustrative preview rather than an active forecast.
- **Queue preview (ML priority vs. due-date order):** Shows all currently due cards side by side, comparing the active interleaved ML order against plain due-date order with rank shifts (`↑` / `↓`), `p(recall)`, and queue mode (`ML` vs. `Дата`).

## Article practice, umlaut helper, and bulk CSV/TSV import

- **Article practice mode (`der / die / das`):** Toggle the article switch in the study toolbar to drill grammatical gender on nouns. Articles are detected automatically from card text (`der`, `die`, `das`, including plural-only entries marked with `мн. ч.`) without changing the underlying card schema. To avoid spoiling gender before recall, unrevealed card fronts stay strictly neutral monochrome; DaF gender accents (`der`, `die`, `das`, `pl.`) and explicit text tags appear only after answering or flipping.
- **German character helper (`ä ö ü ß`):** One-click character insertion buttons sit beneath the library search box and inside the add/edit card dialog (`ä ö ü ß Ä Ö Ü`) so users without a German keyboard layout can search and author cards quickly.
- **Bulk CSV / TSV import:** Available in both **Мои слова** and **Прогресс**. Accepts pasted rows or `.csv` / `.tsv` files with comma, semicolon, or tab delimiters, optional headers (`de, ru, pos, detail, example`), quoted fields, UTF-8 BOM, Russian or English part-of-speech aliases, live preview, and automatic deduplication against existing cards.

## Queue scheduling and model synchronization

By default, a daily session includes up to 10 reviews, with up to 6 new cards. Both limits are configurable under **Лимиты занятия**. Consecutive correct answers schedule the next review at 1, 3, 7, 14, and 30 days; missed answers reset the card to tomorrow and re-queue it later in the current session.

When due cards are ready, `web/study.js` evaluates each card against the training coverage bounds stored in `web/model-parameters.js`. Cards with `in_range` status are prioritized by lowest predicted `p(recall)`, while cards with limited or no training support remain ordered by due date. The session alternates between both queues.

`web/model-parameters.js` mirrors [`../model.json`](../model.json). After updating `model.json`, regenerate and verify the browser bundle from the repository root:

```sh
python web/sync_model.py
python web/sync_model.py --check
```

No training dataset is required to run the web app.

## Pronunciation and audio

After flipping a card (or directly on the German front), you can play the German word and example sentence separately:

- **Starter audio:** All 40 starter cards ship with 80 bundled WAV files in `web/audio/`, generated locally with Piper 2023.11.14-2 using the Thorsten (`de_DE`) voice. See [`audio/NOTICE.txt`](audio/NOTICE.txt) and the [Thorsten voice model card](https://huggingface.co/rhasspy/piper-voices/blob/v1.0.0/de/de_DE/thorsten/low/MODEL_CARD). `generate_audio.py` reproduces the bundled clips.
- **Additional words:** On click, the app looks up the German headword on German Wiktionary and plays a supported Wikimedia Commons recording with author, license, and source attribution. Translations, examples, and review history are never sent in that request. When no recording is available, it falls back to the browser's German speech synthesis voice.

## Offline PWA support

Wortzeit ships with a Web App Manifest (`manifest.webmanifest`), app icons (`icons/icon.svg`, `icons/icon-192.png`, `icons/icon-512.png`), and a Service Worker (`sw.js`) registered on `http:` / `https:` origins:

- Precaches the application shell, built-in decks, model parameters, and all 80 bundled starter audio files for offline sessions.
- Uses cache-first serving for same-origin static assets and passes external Wiktionary/Wikimedia lookups directly to the network without caching third-party media.
- Displays the current online/offline status in the sidebar without interrupting local `localStorage` persistence.

## Progress storage and JSON backup

Cards, edits, custom collections, settings, and review logs are saved under `localStorage` key `wortzeit:v1`. A word appears in **Изученные слова** after three consecutive correct reviews on different days.

Use **Скачать копию** and **Загрузить копию** under **Прогресс** to transfer progress across devices or origins. The `version: 1` JSON backup format stays backward compatible with older exports (for example, backups created before `articleMode` was added load seamlessly with `articleMode: false`).

## Hosting on Netlify

To deploy via Git, set the publish directory to `web` and leave the build command empty. No application server or build step is required.
