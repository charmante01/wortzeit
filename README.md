# Wortzeit

**[Try Wortzeit online](https://trywortzeit.netlify.app)**

Wortzeit is a German vocabulary trainer for Russian speakers powered by an in-browser recall-probability model. It prioritizes due words by estimated forgetting risk, exposes live model explanations directly in the UI, and runs offline as a Progressive Web App with zero backend required.

## Screenshots

![Wortzeit desktop light Google Material 3 Expressive study view with DaF gender reveal, interactive forgetting-curve scrubber, and Gemini Iris ML Studio](docs/screenshots/desktop.png)

![Wortzeit desktop Gemini Midnight dark theme with live ML Inspector and interactive forgetting-curve scrubber](docs/screenshots/desktop-dark.png)

<img src="docs/screenshots/mobile.png" alt="Wortzeit mobile study view with neutral-front German article practice mode (der / die / das)" width="320">

## Key features

- **Interactive ML Studio ("Why this card?") & Standalone Showcase:** Expandable panel (`I` shortcut) on the study screen running the real coefficients from `web/model-parameters.js` and `web/study.js` to display `p(recall)`, coverage applicability (`in_range` / `limited_support` / `outside_training`), SHAP-style bookend additive log-odds contributions, an **interactive log-time (`1m` to `30d`) SVG forgetting-curve scrubber**, and a **LineUp SVG slopegraph + table** comparing **ML priority vs. due-date order**. A fast native-scroll standalone page (`web/showcase.html`) also lets visitors flip a live demo card, inspect Duolingo benchmark metrics, and experiment with a full `Study.explain()` recall-curve playground.
- **Google Material 3 Expressive UX & Zero-Dependency Spring Physics:** Tonal Daylight (`#F0F4F9` / Google Cobalt `#0B57D0` / Gemini Iris `#5B38B5`) and WCAG-verified *Gemini Midnight* dark themes paired with `Roboto Flex` + `Source Serif 4`, a custom vanilla JS damped harmonic oscillator engine (`web/motion.js`) driving shared-element gliding pills, elastic swipe snap-back, ripple state layers, geometric celebration bursts, and an `IntersectionObserver`-gated 2.5D explanation band (with full `prefers-reduced-motion` support). Includes 160 built-in cards (40 starter + 120 A1/A2/B1), RU -> DE and DE -> RU directions, no-spoiler DaF gender highlighting (`der` / `die` / `das`), optional article drill, `ä ö ü ß` character buttons, keyboard shortcuts (`Space`, `1`/`2`, `R`, `I`, `Ctrl+Z`), custom collections, **bulk CSV/TSV word import**, and backward-compatible JSON backup.
- **Bundled & Wiktionary pronunciation:** 80 local Piper/Thorsten WAV recordings for starter words and examples, on-demand German Wiktionary/Wikimedia audio for other words, and device speech-synthesis fallback.
- **Offline PWA:** Includes `web/manifest.webmanifest`, icons, and a Service Worker (`web/sw.js`) that precaches the app shell and bundled starter audio for offline study.

## Try it locally

Open `web/index.html` directly, or start a static HTTP server from the repository root (recommended for persistent `localStorage` and offline Service Worker caching) and open [http://127.0.0.1:8000/web/](http://127.0.0.1:8000/web/):

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Choose a deck and direction (`RU -> DE` or `DE -> RU`). Tap a card (or press `Space`) to reveal the answer, swipe right / press `2` if you remembered it, or swipe left / press `1` if you missed it. A missed word returns after two other cards, or sooner near the end of the session; only the first attempt counts toward daily accuracy. To host on Netlify, set `web` as the publish directory and leave the build command empty.

## How reviews work

Each word maintains separate histories for `RU -> DE` and `DE -> RU`. A fixed schedule sets due dates at intervals of 1, 3, 7, 14, and 30 days after successive correct answers. For due cards within the model's training coverage (`in_range`), logistic regression estimates recall probability from previous successes, errors, elapsed time, word length, and part of speech, prioritizing lower estimates first. Cards with limited or missing history remain ordered by due date, and the session interleaves both queues.

## Model evaluation

The experiment used German learning traces from Duolingo, split chronologically into 1,162,072 training, 145,264 validation, and 145,261 test sessions. Each session records the fraction of attempts a learner answered correctly for one word. The table reports held-out test errors (lower is better).

| Model | Log loss | Mean absolute error | Root mean squared error |
| --- | ---: | ---: | ---: |
| Training-set mean | 0.335 | 0.179 | 0.277 |
| Logistic regression | **0.328** | 0.175 | **0.274** |
| Half-life regression | 0.595 | **0.132** | 0.299 |

Logistic regression achieved the lowest log loss of these models. It overestimated recall by about 14 percentage points for gaps under a minute. Whether its queue ordering improves real-world word retention in Wortzeit remains an open question.

## Explore the project

- [Web app, ML Inspector, PWA & usage guide](web/README.md)
- [Model walkthrough](model_walkthrough.ipynb) and [Python prediction demo](demo.py) — run `python demo.py` with the Python standard library
- [Half-life regression comparison](hlr-comparison/HLR_vs_logistic.ipynb) and [test metrics](hlr-comparison/results/test_metrics.csv)
- [Model audit, calibration plots, and slice error analysis](evaluation/README.md)

## Credits

Burr Settles and Brendan Meeder released the [Duolingo Spaced Repetition Dataset](https://doi.org/10.7910/DVN/N8XJME) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project filters German learning events and creates chronological splits. The comparison uses the authors' [half-life regression implementation](hlr-comparison/source/) under its included MIT license. Bundled German speech was generated with Piper and the Thorsten voice ([audio credits](web/audio/NOTICE.txt)).

## Research data

The 45 MB prepared dataset is kept outside this repository. The browser app, ML Inspector, and Python prediction demo run directly from the bundled model parameters (`model.json` and `web/model-parameters.js`). Re-running the training and audit notebooks requires `hlr-comparison/data/german_events.csv.gz` matching the SHA-256 checksum in `hlr-comparison/provenance.json`.

## Testing

Unit, parameter-sync, static-link, and headless Playwright browser E2E checks run automatically in GitHub Actions CI:

```sh
python demo.py
python web/sync_model.py --check
node --test tests/web.test.mjs
pytest -v
```

`tests/test_e2e.py` launches headless Chromium via Playwright to verify session flow, undo, direction switching, the live ML Inspector and queue preview, article practice mode, umlaut input helpers, CSV/TSV import, legacy JSON backup compatibility, and Service Worker registration.

## License

Code in this repository is licensed under the [MIT License](LICENSE). Third-party dataset and audio attributions are listed in the Credits section above and in [web/audio/NOTICE.txt](web/audio/NOTICE.txt).
