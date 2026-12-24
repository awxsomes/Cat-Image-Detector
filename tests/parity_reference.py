"""Run real pictures through the Python pipeline, for tests/parity.mjs to compare.

Writes lossless frames and expected values to the cache folder, outside this
repository, because the pictures show people. Sources: MediaPipe's own sample
photos, HaGRID test photos if hagrid.py has run, and the opening of demo.mp4 as
one continuous video.
"""

import json
import sys
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classifier import load_model
from common import FeatureExtractor
from evaluate_demo import frames
from hagrid import DEFAULT_CACHE, OTHER, THUMBS

OUT = DEFAULT_CACHE.parent / "parity"
SAMPLES = ["portrait.jpg", "thumb_up.jpg", "victory.jpg", "pointing_up.jpg", "fist.jpg", "woman_hands.jpg"]
VIDEO_FRAMES = 380
FRAME_MS = 33


def stills():
    for name in SAMPLES:
        path = OUT / "samples" / name
        if not path.exists():
            r = requests.get(f"https://storage.googleapis.com/mediapipe-assets/{name}", timeout=60)
            r.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
        yield f"mediapipe:{name}", cv2.imread(str(path))
    for gesture in [THUMBS] + OTHER:
        for path in islice(sorted((DEFAULT_CACHE / "images" / gesture).glob("*.jpg")), 40 if gesture == THUMBS else 6):
            yield f"hagrid:{gesture}", cv2.imread(str(path))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model(ROOT / "web" / "model.json")
    reference = {"frameMs": FRAME_MS, "image": [], "video": []}
    for mode, source in (("image", stills()), ("video", (("demo", f) for f in islice(frames(str(ROOT / "demo.mp4")), VIDEO_FRAMES)))):
        extractor = FeatureExtractor(use_hands=True, still_images=mode == "image")
        for i, (name, frame) in enumerate(source):
            feats, _ = extractor.process(frame, i * FRAME_MS)
            file = f"{mode}-{i:04d}.png"
            cv2.imwrite(str(OUT / file), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            reference[mode].append({
                "file": file, "source": name,
                "features": None if feats is None else np.round(feats.astype(float), 7).tolist(),
                "probs": None if feats is None else model.predict_proba(feats)[0].tolist()})
        extractor.close()
    (OUT / "reference.json").write_text(json.dumps(reference))
    print({m: len(reference[m]) for m in ("image", "video")}, "->", OUT)


if __name__ == "__main__":
    import os
    os.chdir(ROOT)
    main()
