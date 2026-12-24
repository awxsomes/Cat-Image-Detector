"""Compare recipes on identical held-out webcam recordings.

    python evaluate.py               # writes reports/evaluation.{json,md}
    python evaluate.py --repeats 20
    python evaluate.py --as-recorded # keep the mislabelled recording, see config.py

Protocol
--------
* The unit that gets held out is a recording, never a frame. Fragments shorter
  than 20 frames are glued to the neighbouring recording of the same label, so a
  restarted burst cannot sit on both sides of a split.
* Every recipe sees exactly the same splits. HaGRID rows only ever join the
  training side, and nothing is chosen by looking at held-out scores.
* HaGRID's test subjects and the "other hand" probe are stress tests. They
  measure situations the webcam recordings do not contain, and are reported
  separately from the webcam score.
"""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")      # parallelism is per split

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import config
from classifier import RECIPES, fit, load_checkpoint
from hagrid import DEFAULT_CACHE
from train import load_data, session_split

CLASSES = config.EXPRESSIONS
OTHER = CLASSES.index(config.OTHER_CLASS)
THUMBS = CLASSES.index("thumbsup")
SMILE = CLASSES.index("smile")
MOUTH_SMILE = [44, 45]          # blendshapes mouthSmileLeft, mouthSmileRight
IS_LEFT = config.N_BLENDSHAPES + 1
MIN_FRAMES = 20


def recordings(labels, sessions):
    """Session ids with short fragments merged into a neighbour."""
    merged = sessions.copy()
    ids = sorted(set(sessions))
    label_of = {s: labels[sessions == s][0] for s in ids}
    for i, s in enumerate(ids):
        if (sessions == s).sum() >= MIN_FRAMES:
            continue
        same = [t for t in ids if t != s and label_of[t] == label_of[s]
                and (sessions == t).sum() >= MIN_FRAMES]
        merged[sessions == s] = min(same, key=lambda t: abs(t - s))
    return merged


@lru_cache
def load_webcam(as_recorded=False):
    X, labels, sessions = load_data(config.DATA_CSV, () if as_recorded else config.EXCLUDED_SESSIONS)
    y = np.array([CLASSES.index(l) for l in labels])
    return X, y, labels, recordings(labels, sessions)


@lru_cache
def load_hagrid(path):
    rows = list(csv.DictReader(open(path, newline="")))
    X = np.array([[float(r[f"f{i}"]) for i in range(117)] for r in rows], np.float32)
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    return X, y, split


def fires(p):
    """What the app would show: a class index, or OTHER for the default image."""
    top = p.argmax(1)
    return np.where(p.max(1) >= config.CONF_THRESHOLD, top, OTHER)


def stress(model, Xh, yh):
    shown = fires(model.predict_proba(Xh))
    thumbs, neg, left = yh == THUMBS, yh == OTHER, Xh[:, IS_LEFT] == 1
    # The same strangers with the hand taken away, split by whether MediaPipe
    # itself says they are smiling. Catches a model that has merely learned
    # "looks like a HaGRID photo, so show nothing".
    faces = Xh.copy()
    faces[:, config.N_BLENDSHAPES:] = 0
    face_shown, smile = fires(model.predict_proba(faces)), Xh[:, MOUTH_SMILE].mean(1)
    return {
        "thumbs_shown": float((shown[thumbs] == THUMBS).mean()),
        "thumbs_shown_left": float((shown[thumbs & left] == THUMBS).mean()),
        "thumbs_shown_right": float((shown[thumbs & ~left] == THUMBS).mean()),
        "false_fire": float((shown[neg] != OTHER).mean()),
        "stranger_smile_shown": float((face_shown[smile > 0.6] == SMILE).mean()),
        "stranger_calm_fire": float((face_shown[smile < 0.1] != OTHER).mean()),
    }


def run(job):
    recipe, source, seed, hagrid_path, as_recorded = job
    X, y, labels, groups = load_webcam(as_recorded)
    tr, te = session_split(labels, groups, 0.25, seed)
    assert not set(groups[tr]) & set(groups[te])
    Xh, yh, split = load_hagrid(hagrid_path)
    Xtr, ytr = X[tr], y[tr]
    if source == "webcam+mislabelled":
        # same splits and same held-out recordings, with the excluded recordings
        # put back on the training side: isolates what the bad labels cost
        Xall, yall, _, raw = load_webcam(True)
        bad = np.isin(raw, sorted(config.EXCLUDED_SESSIONS))
        Xtr, ytr = np.concatenate([Xtr, Xall[bad]]), np.concatenate([ytr, yall[bad]])
    if source == "webcam+hagrid":
        Xtr = np.concatenate([Xtr, Xh[split == "train"]])
        ytr = np.concatenate([ytr, yh[split == "train"]])
    model = fit(recipe, Xtr, ytr, CLASSES, seed)

    pred = model.predict_proba(X[te]).argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y[te], pred, labels=range(len(CLASSES)), zero_division=0)

    # a held-out thumbs up made with the other hand: the pose features are
    # already mirrored to one canonical form, so only the handedness flag changes
    other_hand = X[te][(y[te] == THUMBS) & (X[te][:, 52] == 1)].copy()
    other_hand[:, IS_LEFT] = 1 - other_hand[:, IS_LEFT]

    # held-out neutral webcam faces, given hand shapes from HaGRID's test people:
    # the situation "other" was never recorded in
    calm = X[te][(y[te] == OTHER) & (X[te][:, 52] == 0)]
    hands = Xh[(split == "test") & (yh == OTHER)][:, config.N_BLENDSHAPES:]
    rng = np.random.default_rng(seed)
    mixed = np.concatenate([calm[rng.integers(len(calm), size=len(hands))][:, :config.N_BLENDSHAPES], hands], 1)
    return {
        "recipe": recipe, "source": source, "seed": seed,
        "held_out": sorted(int(g) for g in set(groups[te])),
        "accuracy": float((pred == y[te]).mean()), "macro_f1": float(f.mean()),
        "precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(),
        "confusion": confusion_matrix(y[te], pred, labels=range(len(CLASSES))).tolist(),
        "webcam_other_hand": float((fires(model.predict_proba(other_hand)) == THUMBS).mean()),
        "webcam_face_false_fire": float((fires(model.predict_proba(mixed)) != OTHER).mean()),
        "webcam_calm_fire": float((fires(model.predict_proba(calm)) != OTHER).mean()),
        **stress(model, Xh[split == "test"], yh[split == "test"]),
    }


def ms(rows, key):
    v = np.array([r[key] for r in rows])
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def report(results, shipped, meta):
    variants = list(dict.fromkeys((r["recipe"], r["source"]) for r in results))
    by = {v: sorted((r for r in results if (r["recipe"], r["source"]) == v), key=lambda r: r["seed"])
          for v in variants}
    base = by["mlp", "webcam"]
    out = ["# Evaluation", "", "Generated by `python evaluate.py`. Do not edit by hand.", "",
           f"{meta['repeats']} repeated splits, about 25% of recordings per class held out each time. "
           f"{meta['frames']} webcam frames from {meta['recordings']} recordings of one person. "
           f"{meta['hagrid_train']} HaGRID training rows, {meta['hagrid_test']} HaGRID stress rows from different people. "
           f"Excluded recordings: {meta['excluded'] or 'none'}.",
           "", "## Held-out webcam recordings", "",
           "Mean ± standard deviation across splits. The paired column is the per-split difference in macro F1 "
           "from the original recipe (mlp, webcam), and how many splits it won. webcam+mislabelled puts the "
           "excluded recordings back into the training side only.", "",
           "| recipe | training data | accuracy | macro F1 | paired Δ macro F1 | better / worse |",
           "| --- | --- | --- | --- | --- | --- |"]
    for v in variants:
        d = np.array([a["macro_f1"] - b["macro_f1"] for a, b in zip(by[v], base)])
        out.append(f"| {v[0]} | {v[1]} | {ms(by[v], 'accuracy')} | {ms(by[v], 'macro_f1')} | "
                   f"{d.mean():+.3f} ± {d.std(ddof=1):.3f} | {(d > 0).sum()} / {(d < 0).sum()} |")
    out += ["", "## Stress tests (not webcam recordings)", "",
            "Uses the app's rule: a cat only appears at confidence ≥ "
            f"{config.CONF_THRESHOLD}, otherwise the default image does.", "",
            "* thumbs shown: HaGRID test subjects giving a thumbs up who get the thumbs-up cat (higher is better)",
            "* false fire: HaGRID test subjects making some other hand shape who get any cat (lower is better). "
            "Some of these people are smiling, so zero is not attainable.",
            "* webcam, other hand: held-out webcam thumbs-ups with the handedness flag flipped (higher is better)", "",
            "| recipe | training data | thumbs shown | left hand | right hand | false fire | webcam, other hand |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    s = shipped
    out.append(f"| shipped `expression_model.pt` | webcam | {s['thumbs_shown']:.3f} | {s['thumbs_shown_left']:.3f} | "
               f"{s['thumbs_shown_right']:.3f} | {s['false_fire']:.3f} | n/a |")
    for v in variants:
        out.append(f"| {v[0]} | {v[1]} | " + " | ".join(ms(by[v], k) for k in (
            "thumbs_shown", "thumbs_shown_left", "thumbs_shown_right", "false_fire", "webcam_other_hand")) + " |")
    out += ["", "### Is it the hands, or does the model just recognise HaGRID photos?", "",
            "* my face + stranger's hand: held-out neutral webcam faces combined with those other hand shapes; share that get any cat (lower is better)",
            "* my face, no hand: the same webcam faces untouched (lower is better)",
            "* stranger smiling: HaGRID test people MediaPipe scores as clearly smiling, hand features removed; share that get the smile cat (higher is better)",
            "* stranger calm: the same for people who are not smiling; share that get any cat (lower is better)", "",
            "| recipe | training data | my face + stranger's hand | my face, no hand | stranger smiling | stranger calm |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| shipped `expression_model.pt` | webcam | n/a | n/a | {s['stranger_smile_shown']:.3f} | {s['stranger_calm_fire']:.3f} |"]
    for v in variants:
        out.append(f"| {v[0]} | {v[1]} | " + " | ".join(ms(by[v], k) for k in (
            "webcam_face_false_fire", "webcam_calm_fire", "stranger_smile_shown", "stranger_calm_fire")) + " |")
    out += ["", "## Per class, held-out webcam recordings", ""]
    for v in variants:
        out += [f"### {v[0]}, {v[1]}", "", "| class | precision | recall | F1 | F1 range |", "| --- | --- | --- | --- | --- |"]
        for i, c in enumerate(CLASSES):
            p, r, f = (np.array([x[k][i] for x in by[v]]) for k in ("precision", "recall", "f1"))
            out.append(f"| {c} | {p.mean():.3f} | {r.mean():.3f} | {f.mean():.3f} ± {f.std(ddof=1):.3f} | {f.min():.2f} to {f.max():.2f} |")
        cm = np.sum([x["confusion"] for x in by[v]], axis=0)
        out += ["", "Confusion, frames summed over splits (rows are the truth):", "",
                "| | " + " | ".join(CLASSES) + " |", "| --- " * (len(CLASSES) + 1) + "|"]
        out += [f"| **{c}** | " + " | ".join(map(str, cm[i])) + " |" for i, c in enumerate(CLASSES)]
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8, help="about 1 GB of memory each")
    ap.add_argument("--as-recorded", action="store_true",
                    help="keep the recordings config.EXCLUDED_SESSIONS drops")
    ap.add_argument("--hagrid", type=Path, default=DEFAULT_CACHE / "features.csv")
    args = ap.parse_args()

    variants = [(r, s) for s in ("webcam", "webcam+hagrid") for r in RECIPES]
    if not args.as_recorded:
        variants.append(("mlp", "webcam+mislabelled"))
    jobs = [(r, s, seed, args.hagrid, args.as_recorded) for r, s in variants for seed in range(args.repeats)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, jobs))
    X, _, _, groups = load_webcam(args.as_recorded)
    Xh, yh, split = load_hagrid(args.hagrid)
    shipped = stress(load_checkpoint(), Xh[split == "test"], yh[split == "test"])
    meta = {"repeats": args.repeats, "excluded": [] if args.as_recorded else sorted(config.EXCLUDED_SESSIONS), "frames": len(X), "recordings": len(set(groups)),
            "hagrid_train": int((split == "train").sum()), "hagrid_test": int((split == "test").sum())}
    Path("reports").mkdir(exist_ok=True)
    name = "evaluation_as_recorded" if args.as_recorded else "evaluation"
    Path(f"reports/{name}.json").write_text(json.dumps(
        {"meta": meta, "shipped_stress": shipped, "runs": results}, indent=1), encoding="utf-8")
    text = report(results, shipped, meta)
    Path(f"reports/{name}.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")       # Windows consoles default to cp1252
    print(text.split("## Per class")[0])


if __name__ == "__main__":
    main()
