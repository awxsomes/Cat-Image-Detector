"""Expected values for the browser, written by the Python implementation.

    python tests/make_fixtures.py

Uses synthetic hands and rows already in data/samples.csv; no images.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classifier import load_model
from common import hand_features
from decider import Decider
from evaluate import load_webcam


def fixtures():
    rng = np.random.default_rng(0)
    hands = []
    for i in range(12):
        points = np.round(rng.uniform([0, 0, -.2], [1, 1, .2], (21, 3)), 6)
        left, aspect = bool(i % 2), [4 / 3, 16 / 9, 3 / 4][i % 3]
        hands.append({"points": points.tolist(), "isLeft": left, "aspect": aspect,
                      "features": hand_features(points, left, aspect).round(6).tolist()})

    X, _, _, _ = load_webcam()
    model = load_model(ROOT / "web" / "model.json")
    rows = X[np.linspace(0, len(X) - 1, 60).astype(int)]
    probs = model.predict_proba(rows)

    # long enough to visit several classes, with a lost face in the middle
    replay = np.concatenate([X[s:s + 14] for s in (100, 1000, 1700, 2100, 2700, 3400)])
    steps = [p.round(9).tolist() for p in model.predict_proba(replay)]
    steps[30:36] = [None] * 6
    decider = Decider(model.classes)
    shown = [decider.update(None if p is None else np.array(p)) for p in steps]
    return {"hands": hands,
            "predictions": [{"features": r.round(6).tolist(), "probs": p.round(9).tolist()}
                            for r, p in zip(rows.astype(float), probs)],
            "decider": {"probs": steps, "shown": shown}}


if __name__ == "__main__":
    path = ROOT / "tests" / "fixtures.json"
    path.write_text(json.dumps(fixtures()) + "\n", encoding="utf-8", newline="\n")
    print(f"{path}: {path.stat().st_size / 1000:.0f} KB")
