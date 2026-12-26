# Wortzeit

**[Try Wortzeit online](https://trywortzeit.netlify.app)**

Wortzeit is a German vocabulary trainer for Russian speakers. It uses a learner’s review history to decide which due words to practise first. The app runs in the browser and saves progress on the device.

## Screenshots

![Wortzeit desktop study view with translation, example sentence and pronunciation controls](docs/screenshots/desktop.png)

<img src="docs/screenshots/mobile.png" alt="Wortzeit mobile study view" width="320">

## Try it locally

Open `web/index.html` directly, or run the following from the repository root and open [the study page](http://localhost:8000/web/).

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Choose a deck and a direction (Russian → German or German → Russian). Tap a card to reveal the answer. Swipe right if you remembered it or left if you missed it. A missed word comes back after two other cards, or sooner at the end of the session. Only the first attempt counts toward daily accuracy.

The app includes 160 cards, pronunciation, custom collections, undo and JSON backup. The 40 starter cards have bundled word and sentence audio. Other words use German Wiktionary recordings when available, with device speech synthesis as a fallback. To host the app on Netlify, use `web` as the publish directory and leave the build command empty.

## How reviews work

Each word has a separate history for each translation direction. A fixed schedule sets due dates at intervals of 1, 3, 7, 14 and 30 days after successive correct answers. For due cards with enough history, logistic regression estimates the expected fraction of correct attempts from previous successes, errors, elapsed time, word length and part of speech. Lower estimates get priority. Cards with limited data enter the queue by due date.

## Model evaluation

The experiment used German learning traces from Duolingo, split chronologically into 1,162,072 training, 145,264 validation and 145,261 test sessions. Each session records how many attempts a learner answered correctly for one word. The table reports errors on the held-out test sessions. Lower values are better.

| Model | Log loss | Mean absolute error | Root mean squared error |
| --- | ---: | ---: | ---: |
| Training-set mean | 0.335 | 0.179 | 0.277 |
| Logistic regression | **0.328** | 0.175 | **0.274** |
| Half-life regression | 0.595 | **0.132** | 0.299 |

Logistic regression had the lowest log loss of these models. It overestimated recall by about 14 percentage points for gaps under a minute. Whether its queue ordering helps learners retain more words in Wortzeit remains an open question.

## Explore the project

- [Browser app and usage guide](web/README.md)
- [Model walkthrough](model_walkthrough.ipynb) and [Python prediction demo](demo.py) — run `python demo.py` with the standard library
- [Half-life regression comparison](hlr-comparison/HLR_vs_logistic.ipynb) and [test metrics](hlr-comparison/results/test_metrics.csv)
- [Model audit, calibration plots and error analysis](evaluation/README.md)

## Credits

Burr Settles and Brendan Meeder released the [Duolingo Spaced Repetition Dataset](https://doi.org/10.7910/DVN/N8XJME) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project filters German learning events and creates chronological splits. The comparison uses the authors’ [half-life regression implementation](hlr-comparison/source/) under its included MIT license. The bundled German speech was generated with Piper and the Thorsten voice. [Audio credits](web/audio/NOTICE.txt)


## Research data

The 45 MB prepared dataset is available in the original local research package. It is currently absent from this repository. The browser app and Python prediction demo run with the bundled model parameters. Re-running the research notebooks requires `hlr-comparison/data/german_events.csv.gz`, matching the SHA-256 in `hlr-comparison/provenance.json`.

## Testing

```sh
python demo.py
python web/sync_model.py --check
pytest -v
node --test tests/web.test.mjs
```

## License

Code in this repository is licensed under the [MIT License](LICENSE). Third-party dataset and audio attributions are listed in the Credits section above and in [web/audio/NOTICE.txt](web/audio/NOTICE.txt).
