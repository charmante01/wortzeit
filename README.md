# Wortzeit

**[Try Wortzeit online](https://trywortzeit.netlify.app)**

Wortzeit is a German vocabulary trainer for Russian speakers powered by an in-browser recall-probability model (`v3`). It prioritizes due words by estimated forgetting risk, exposes live model explanations directly in the UI, and runs offline as a Progressive Web App with zero backend required.

## Screenshots

![Wortzeit desktop light Google Material 3 Expressive study view with DaF gender reveal, interactive forgetting-curve scrubber, and Gemini Iris ML Studio](docs/screenshots/desktop.png)

![Wortzeit desktop Gemini Midnight dark theme with live ML Inspector and interactive forgetting-curve scrubber](docs/screenshots/desktop-dark.png)

<img src="docs/screenshots/mobile.png" alt="Wortzeit mobile study view with neutral-front German article practice mode (der / die / das)" width="320">

## Key features

- **Interactive ML Studio ("Why this card?") & Standalone Showcase:** Expandable panel (`I` shortcut) on the study screen running the real coefficients from `web/model-parameters.js` and `web/study.js` to display `p(recall)`, coverage applicability (`in_range` / `limited_support` / `outside_training`), SHAP-style bookend additive log-odds contributions, an **interactive log-time (`1m` to `30d`) SVG forgetting-curve scrubber**, and a **LineUp SVG slopegraph + table** comparing **ML priority vs. due-date order**. A fast native-scroll standalone page (`web/showcase.html`) also lets visitors flip a live demo card, inspect Duolingo benchmark metrics, and experiment with a full `Study.explain()` recall-curve playground.
- **Google Material 3 Expressive UX & Zero-Dependency Spring Physics:** Tonal Daylight (`#F0F4F9` / Google Cobalt `#0B57D0` / Gemini Iris `#5B38B5`) and WCAG-verified *Gemini Midnight* dark themes paired with `Roboto Flex` + `Source Serif 4`, a custom vanilla JS damped harmonic oscillator engine (`web/motion.js`) driving shared-element gliding pills, elastic swipe snap-back, ripple state layers, geometric celebration bursts, and an `IntersectionObserver`-gated 2.5D explanation band (with full `prefers-reduced-motion` support). Includes 160 built-in cards (40 starter + 120 A1/A2/B1), RU -> DE and DE -> RU directions, no-spoiler DaF gender highlighting (`der` / `die` / `das`), optional article drill, `ä ö ü ß` character buttons, keyboard shortcuts (`Space`, `1`/`2`, `R`, `I`, `Ctrl+Z`), custom collections, **bulk CSV/TSV word import**, and backward-compatible JSON backup.
- **Bundled & Wiktionary pronunciation:** 80 local Piper/Thorsten WAV recordings for starter words and examples, on-demand German Wiktionary/Wikimedia audio for other words, and device speech-synthesis fallback.
- **Offline PWA:** Includes `web/manifest.webmanifest`, icons, and a Service Worker (`web/sw.js`) that precaches the app shell (`index.html` and `showcase.html`) and bundled starter audio for offline study.

## Try it locally

Open `web/index.html` directly, or start a static HTTP server from the repository root (recommended for persistent `localStorage` and offline Service Worker caching) and open [http://127.0.0.1:8000/web/](http://127.0.0.1:8000/web/):

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Choose a deck and direction (`RU -> DE` or `DE -> RU`). Tap a card (or press `Space`) to reveal the answer, swipe right / press `2` if you remembered it, or swipe left / press `1` if you missed it. A missed word returns after two other cards, or sooner near the end of the session; only the first attempt counts toward daily accuracy. To host on Netlify, set `web` as the publish directory and leave the build command empty.

## How reviews work

Each word has a separate history for each translation direction. A fixed schedule sets due dates at intervals of 1, 3, 7, 14 and 30 days after successive correct answers. For due cards with enough history (`in_range`), a compact piecewise-monotonic logistic model (`v3`, 116 scalar weights, `9.7 KB` in `web/model-parameters.js`) estimates expected recall from elapsed time, past successes/errors, word length, part of speech, and their interactions. Lower estimates get priority. Cards with limited data enter the queue by due date, and the session interleaves both queues.

## Model & offline queue evaluation

The experiment used German learning traces from Duolingo, split chronologically into `1,162,072` training, `145,264` validation and `145,261` test sessions (verified via archive and split SHA-256 checksums). All feature choices, regularization and post-calibration were selected strictly on `train`/`validation` before a single locked run on the held-out `test` split (noting that `test` was previously scored in earlier project iterations; see [the full research report](evaluation/RESEARCH_REPORT.md)).

### Probability quality & short-interval calibration (held-out test)

| Model | Browser portable | Size (KB) | Log loss ↓ | RMSE ↓ | `< 1 min` bias | `< 1 min` log loss ↓ | Pooled AUROC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training-set mean | Yes | 0.03 | 0.3353 | 0.2767 | +12.70 pp | 0.6103 | 0.5000 |
| Half-life regression (raw, 3.7k lexemes) | No | 220.9 | 0.5951 | 0.2987 | +23.48 pp | 2.1634 | 0.5623 |
| Half-life regression (Platt calibrated) | No | 221.0 | 0.3335 | 0.2761 | +14.86 pp | 0.6445 | 0.5624 |
| Logistic regression `v1` (previous, 31p) | Yes | 2.62 | 0.3281 | 0.2741 | +14.05 pp | 0.6167 | 0.6135 |
| Compact monotonic `v3` (global `>= 0s`, 112p) | Yes | 10.87 | 0.3276 | 0.2739 | +12.50 pp | 0.6061 | 0.6166 |
| **`v3` Compact PWL (selected, monotonic `>= 3m`, 116p)** | **Yes** | **11.40** | **0.3268** | **0.2736** | **+0.73 pp** | **0.4940** | **0.6184** |
| `HistGradientBoosting` (browser features) | No | 2,320.4 | 0.3266 | 0.2735 | -1.82 pp | 0.5400 | 0.6188 |
| `LightGBM` (`max_bin=1023`, browser features) | No | 1,018.9 | 0.3263 | 0.2734 | -1.12 pp | 0.5014 | 0.6202 |
| `LightGBM` (+ 5-fold OOF lexeme ceiling) | No | 1,052.6 | 0.3218 | 0.2717 | -1.57 pp | 0.4985 | 0.6455 |

Diagnosing the earlier `+14.05 pp` overconfidence on `< 1 min` intervals showed a reproducible non-monotonic recall dip at `30–90 s` (`69–78%` recall vs. `92–93%` at `2–5 min`), driven by aborted/retried lessons in Duolingo. Even globally monotonic `LightGBM` (`+13.43 pp`) stays miscalibrated there. Keeping monotonicity strictly enforced for `>= 3 min` (covering 100% of spaced-repetition review intervals) while fitting piecewise-linear short intervals and major-POS interactions cuts `< 1 min` bias to **`+0.73 pp`**, improves test log loss by **`-0.00136`** (95% user-cluster CI `[-0.00183, -0.00090]`), and closes **75%** of the gap to `1,019 KB` `LightGBM` at ~90× smaller weight.

![Calibration reliability, interval bias, and fine elapsed-time recall curve on test](evaluation/results/calibration_comparison.png)

### Offline queue / ranking evaluation (held-out test daily unique-word queues, top-10 cap)

To evaluate queue ordering offline without arbitrary tie bias, we deduplicated each `(user_id, utc_day)` to each word's first encounter and evaluated constrained days (`n > 10`, `2,218` user-days with forgetting events) using exact tie-averaged metrics and 2,000-replicate user-cluster bootstrap CIs:

| Queue Policy | Within-day AUROC (95% CI) | PR-AUC | Precision@10 | Recall@10 | NDCG@10 | Caught errors@10 (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Elapsed time (`delta`, due-order) | 0.4887 `[0.482, 0.495]` | 0.3428 | 16.56% | 35.37% | 0.2671 | 25.19% `[23.9%, 26.6%]` |
| Random order | 0.5000 `[0.500, 0.500]` | 0.3493 | 17.50% | 37.03% | 0.2844 | 26.62% `[25.5%, 27.9%]` |
| Historical error rate (raw) | 0.5379 `[0.531, 0.545]` | 0.3860 | 20.40% | 42.03% | 0.3421 | 31.03% `[29.7%, 32.5%]` |
| Logistic regression `v1` | 0.5446 `[0.537, 0.553]` | 0.3858 | 20.84% | 43.37% | 0.3502 | 31.70% `[30.4%, 33.2%]` |
| **`v3` Compact PWL (selected)** | **0.5467** `[0.539, 0.555]` | **0.3883** | **20.74%** | **42.99%** | **0.3515** | **31.55%** `[30.2%, 33.1%]` |
| `LightGBM` (browser features) | 0.5475 `[0.540, 0.556]` | 0.3888 | 21.11% | 43.65% | 0.3552 | 32.11% `[30.8%, 33.6%]` |
| `LightGBM` (+ lexeme ceiling) | 0.5951 `[0.587, 0.603]` | 0.4196 | 23.15% | 47.78% | 0.3940 | 35.21% `[33.8%, 36.8%]` |

Within a learner's day, `v3` catches **`+6.36 pp`** (`+25.2%` relative) more forgotten words in the top-10 daily slots than elapsed-time due-order and **`+4.93 pp`** (`+18.5%` relative) more than random ordering, with consistent gains across multi-day due-like intervals (`delta >= 1 day`, `33.36%` vs. `26.17%`), single-attempt reviews (`32.29%` vs. `25.46%`), and simultaneous sessions (`55.07%` vs. `49.55%`). Offline ranking measures risk prioritization on Duolingo logs; proving causal retention gains in Wortzeit still requires live user review data.

![Forgetting capture curve vs daily queue limit and top-10 comparison on test](evaluation/results/queue_capture_curve.png)

## Explore the project

- [Web app, ML Studio, Showcase, PWA & usage guide](web/README.md)
- [Offline queue evaluation, short-interval calibration & model trade-offs report](evaluation/RESEARCH_REPORT.md)
- [Model walkthrough](model_walkthrough.ipynb) and [Python prediction demo](demo.py) — run `python demo.py` with the Python standard library
- [Half-life regression comparison](hlr-comparison/HLR_vs_logistic.ipynb) and [test metrics](hlr-comparison/results/test_metrics.csv)
- [Earlier model audit, calibration plots, and slice error analysis](evaluation/README.md)

## Credits

Burr Settles and Brendan Meeder released the [Duolingo Spaced Repetition Dataset](https://doi.org/10.7910/DVN/N8XJME) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project filters German learning events and creates chronological splits. The comparison uses the authors' [half-life regression implementation](hlr-comparison/source/) under its included MIT license. Bundled German speech was generated with Piper and the Thorsten voice ([audio credits](web/audio/NOTICE.txt)).

## Research data

The 45 MB prepared dataset is kept outside this repository. The browser app, ML Studio, showcase, and Python prediction demo run directly from the bundled model parameters (`model.json` and `web/model-parameters.js`). Re-running the research scripts (`evaluation/research_benchmark.py`) or notebooks requires `german_events.csv.gz` (passed via `--data` or placed at `hlr-comparison/data/german_events.csv.gz`), verified automatically against the SHA-256 checksum in `hlr-comparison/provenance.json`.

## Testing

Unit, parameter-sync, static-link, and headless Playwright browser E2E checks run automatically in GitHub Actions CI:

```sh
python demo.py
python web/sync_model.py --check
node --test tests/web.test.mjs
pytest -v
```

`tests/test_e2e.py` launches headless Chromium via Playwright to verify session flow, undo, direction switching, the live ML Studio (curve scrubber + LineUp slopegraph + queue preview), article practice mode, umlaut input helpers, CSV/TSV import, legacy JSON backup compatibility, Service Worker registration, and the standalone `web/showcase.html` playground.

## License

Code in this repository is licensed under the [MIT License](LICENSE). Third-party dataset and audio attributions are listed in the Credits section above and in [web/audio/NOTICE.txt](web/audio/NOTICE.txt).
