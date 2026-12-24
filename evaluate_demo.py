"""Score models on demo.mp4, a webcam run that is not in data/samples.csv.

    python evaluate_demo.py expression_model.pt web/model.json

The video is a screen capture of run.py, so the camera window is cropped out and
unstretched. Segments were labelled by eye from the picture, before running any
model on it, and leave gaps around transitions. One person, one minute: a sanity
check on unseen footage, not a benchmark.
"""

import sys

import cv2
import numpy as np
from sklearn.metrics import f1_score

import config
from classifier import load_model
from common import FeatureExtractor
from decider import DEFAULT, Decider

CROP = (slice(213, 934), slice(190, 946))
SEGMENTS = {
    "thumbsup": [(14, 76), (1092, 1135)],
    "tongue": [(108, 148), (192, 208), (780, 796)],
    "shocked": [(480, 494), (602, 626), (744, 770)],
    "scuba": [(288, 374), (888, 1034)],
    "smile": [(528, 554), (636, 662), (696, 710)],
    "other": [(228, 266), (396, 470), (576, 590), (672, 686), (720, 734), (828, 866), (1044, 1070)],
}


def frames(path="demo.mp4"):
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield cv2.resize(frame[CROP], (640, 480), interpolation=cv2.INTER_AREA)


def main():
    extractor = FeatureExtractor()
    feats = [extractor.process(f, i * 33)[0] for i, f in enumerate(frames())]
    extractor.close()
    truth = {i: c for c, spans in SEGMENTS.items() for a, b in spans for i in range(a, b + 1)}
    y = [truth[i] for i in sorted(truth)]
    print(f"{len(truth)} labelled frames of {len(feats)}, "
          f"{sum(feats[i] is None for i in truth)} without a face\n")
    for path in sys.argv[1:] or [config.MODEL_PATH]:
        model = load_model(path)
        decider = Decider(model.classes)
        raw, shown = [], []
        for f in feats:
            p = None if f is None else model.predict_proba(f)[0]
            raw.append(config.OTHER_CLASS if p is None else model.classes[int(p.argmax())])
            s = decider.update(p)
            shown.append(config.OTHER_CLASS if s == DEFAULT else s)
        print(path)
        for name, seq in (("per frame", raw), ("as shown", shown)):
            pred = [seq[i] for i in sorted(truth)]
            hit = {c: np.mean([p == c for p, t in zip(pred, y) if t == c]) for c in SEGMENTS}
            print(f"  {name:<10} accuracy {np.mean([a == b for a, b in zip(pred, y)]):.3f}  "
                  f"macro F1 {f1_score(y, pred, average='macro', labels=list(SEGMENTS), zero_division=0):.3f}  recall "
                  + "  ".join(f"{c} {v:.2f}" for c, v in hit.items()))


if __name__ == "__main__":
    main()
