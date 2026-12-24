# Overnight report

Written before the merge, when everything was still local. The branches were later approved for merging.

| Repository | Branch | State |
| --- | --- | --- |
| Cat Image Detector | `feat/browser-inference-and-eval` | committed |
| Personal-Website | `feat/catmeme-mirror-demo` | committed; your untracked `.claude/skills/` is as you left it, apart from new test evidence in its ignored `evidence/` folder |

## In short

- **The website demo works.** In Chrome and Edge, with your `demo.mp4` played as the webcam, all five cats appear and the camera turns off on every way out. **It has not been tried with a live webcam or on a real phone.**
- **One of your recordings is mislabelled.** Session 33 says `shocked` but your mouth is shut for all 117 frames. Training on it makes your neutral face read as shocked. Your current model avoided it by luck. This was the biggest finding for accuracy.
- **HaGRID did not improve accuracy on your webcam.** It did fix what happens when a visitor shows a hand that isn't one of the gestures.
- **Recommendation:** use the new model on the website. Your original stays the default in `run.py`, and nothing was overwritten.

## Model performance

10 repeated splits. Whole recordings are held out, and all rows below are scored on the same held-out webcam recordings.

| Model | Accuracy | Macro F1 | Difference in macro F1 |
| --- | --- | --- | --- |
| Original recipe, session 33 left in training | 0.926 ± 0.033 | 0.893 ± 0.051 | -0.037 ± 0.032 |
| **Original recipe, session 33 removed** | 0.944 ± 0.026 | 0.931 ± 0.032 | reference |
| **Same, plus HaGRID (the website model)** | 0.944 ± 0.025 | 0.931 ± 0.029 | +0.001 ± 0.009 |
| Logistic regression | 0.921 ± 0.031 | 0.907 ± 0.037 | -0.024 ± 0.013 |
| Logistic regression plus HaGRID | 0.927 ± 0.027 | 0.911 ± 0.033 | -0.020 ± 0.011 |

F1 per class:

| | 33 left in | 33 removed | plus HaGRID | logistic + HaGRID |
| --- | --- | --- | --- | --- |
| scuba | 0.972 | 0.971 | 0.972 | 0.957 |
| shocked | 0.717 | 0.797 | 0.784 | 0.739 |
| thumbsup | 0.984 | 0.982 | 0.990 | 0.984 |
| tongue | 0.938 | 0.935 | 0.931 | 0.910 |
| smile | 0.992 | 0.993 | 0.991 | 0.992 |
| other | 0.757 | 0.906 | 0.920 | 0.883 |

`shocked` is the weak class and gets confused with `tongue`: MediaPipe has no "tongue out" signal. Precision, recall and confusion matrices are in `reports/evaluation.md`.

**The old 0.91.** `train.py` still reproduces it (0.906). It is one split, with the best epoch picked on the same recordings it reports. Before removing session 33, 10 splits gave macro F1 0.871 ± 0.042.

### Hands and strangers

These are HaGRID people the model never trained on, not webcam recordings.

| | Shipped `.pt` | Website model's recipe |
| --- | --- | --- |
| Stranger's thumbs-up gets the thumbs-up cat | 55% | 97% |
| Another hand shape wrongly gets a cat | 78% | 3% |

On your own held-out neutral face with a stranger's hand shape added, wrong cats fall from 75% (your recipe without HaGRID) to 4%, so the model is not just recognising HaGRID photos.

### `demo.mp4`, a recording outside the training data

777 frames, labelled by eye before running any model.

| | Per frame | As shown, after smoothing |
| --- | --- | --- |
| Shipped `.pt` | 0.949 | 0.931 |
| Website model | 0.977 | 0.920 |

One minute of one person, so treat these two as equal.

**What this does not show:** every webcam recording is of you, in what looks like very few sittings. There is no measurement of `shocked`, `tongue` or `scuba` on anyone else.

## HaGRID

- **Licence:** the authors' variant of CC BY-SA 4.0. Sharing needs attribution and the same licence for adapted material, and it grants no privacy rights in the people pictured. Whether that reaches model weights is unsettled, so `model.json` is offered under the same licence. The terms ship in `catmeme/NOTICE.txt`.
- **Fetched:** 1,919 images, 222 MB, out of a 128 GB archive.
- **Kept:** 698 rows for training, 721 for stress tests, from different people. Dropped 453 without a detectable face and 47 without a hand.
- Details in `docs/hagrid.md`.

## Browser version

Webcam → MediaPipe face and hand models (WebAssembly) → the same 117 features → a few dense layers in plain JavaScript → cat. No server.

| Same pictures through Python and Chrome | Same class | Time per frame |
| --- | --- | --- |
| CPU, 77 photos with a face | 77 / 77 | 138 ms |
| CPU, webcam video | 377 / 380 | 97 ms |
| GPU, webcam video (the default) | 377 / 380 | 39 ms |
| GPU, single photos | 70 / 74 | 56 ms |

The GPU is less exact on a cold single photo, and also missed a face or found an extra one in 7 of 106. Once tracking settles on a held photo it shows the same cat as the CPU for 82 of 90. Timings are from an RTX 3060 laptop.

- **Size:** 23 MB, about 13 MB if the host compresses. The classifier is 129 KB of it. Loads only after the click.
- **Privacy:** no request left the page in any test except the site's existing Google Fonts. The newest MediaPipe web releases (1.0 and up) send usage metrics to Google, so I pinned 0.10.35, which does not.
- **Browsers:** Chrome and Edge tested. Firefox and Safari are not.

## Checks run

- Refactored `run.py` shows exactly what the original did on all 1,135 replayed frames.
- 6 Python tests, 3 JavaScript tests, and the parity test above.
- 20 end-to-end checks each in Chrome and Edge, and the phone layout in an emulated viewport: blocked camera, no camera, busy camera, failed download and retry, cancelling, leaving the page.
- Your site's own `verify-site` journeys pass on desktop and mobile.
- A fresh clone of both repositories rebuilds a byte-identical bundle.

## Run it

Website, from `Personal-Website`:

```bash
python -m http.server 5173
```

Open <http://localhost:5173/#/mirror>. The camera needs `localhost` or https.

Desktop app, from `Cat Image Detector`:

```bash
pip install -r reqs.txt
python run.py                          # original model
python run.py --model web/model.json   # website model
```

## Send a new model to the website

From `Cat Image Detector`:

```bash
python export_model.py --recipe mlp --hagrid     # drop --hagrid to train without it
python tests/make_fixtures.py
python build_web.py --install ../Personal-Website/catmeme
```

Then commit `catmeme/` in the website. `python build_web.py --check ../Personal-Website/catmeme` fails if that copy was edited or is stale.

## Please try by hand

1. The live page with your webcam: all five faces, and a thumbs-up with each hand.
2. A real iPhone and Android phone: permission prompt, speed, rotating mid-session.
3. Firefox and Safari.
4. Someone who isn't you, especially `shocked`, `tongue` and `scuba`.
5. Switching browser tabs while it runs (that test was simulated).

## Open issues

- The page freezes for about 35 ms per frame while the model runs, longer on slow phones. Moving it to a web worker would fix that.
- The project card now quotes the website model: 0.94 accuracy and 0.93 macro F1 on held-out recordings.
- `demo.mp4` and `data/samples.csv` were already public in git. I left them.
- Files outside the repositories: `~/.cache/catmeme-mirror` holds the HaGRID photos and a copy of your webcam footage. Delete it whenever you like.
- `/pstack:poteto-mode` can only be started by you typing it, so I could not load it and followed your brief directly. The decision log is `docs/decisions.md`.

## Next steps

1. Try the page, then merge the CatMeme branch before the website one.
2. Record more: other people, other days, `other` with your hands visible, thumbs-ups with both hands, and extra `shocked` and `tongue`. This matters more than any model change.
