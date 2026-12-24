"""Write web/model.json, the one file run.py --model and the browser both load.

    python export_model.py --recipe logreg --hagrid      # fit on every recording
    python export_model.py --checkpoint expression_model.pt

The first form fits on all webcam recordings, so it has no held-out score of its
own. reports/evaluation.md holds the score of the recipe.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

import config
from classifier import RECIPES, fit, load_checkpoint
from evaluate import CLASSES, load_hagrid, load_webcam
from hagrid import DEFAULT_CACHE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recipe", choices=RECIPES)
    ap.add_argument("--hagrid", action="store_true", help="add the HaGRID training rows")
    ap.add_argument("--checkpoint", help="convert an existing train.py checkpoint instead")
    ap.add_argument("--out", default="web/model.json")
    args = ap.parse_args()

    if args.checkpoint:
        model = load_checkpoint(args.checkpoint)
        about = {"checkpoint": Path(args.checkpoint).name, "sha256": sha(args.checkpoint)}
    elif args.recipe:
        X, y, _, _ = load_webcam()
        about = {"recipe": args.recipe, "webcam_rows": len(X)}
        if args.hagrid:
            path = DEFAULT_CACHE / "features.csv"
            Xh, yh, split = load_hagrid(path)
            keep = split == "train"
            X, y = np.concatenate([X, Xh[keep]]), np.concatenate([y, yh[keep]])
            about |= {"hagrid_rows": int(keep.sum()), "hagrid_features_sha256": sha(path),
                      "attribution": "Trained partly on features from HaGRIDv2 (Nuzhdin et al., "
                                     "arXiv:2412.01508), under a variant of CC BY-SA 4.0."}
        model = fit(args.recipe, X, y, CLASSES, seed=0)
    else:
        ap.error("give --recipe or --checkpoint")
    model.save(args.out, **about)
    print(f"{args.out}: {Path(args.out).stat().st_size / 1000:.0f} KB  {about}")


if __name__ == "__main__":
    main()
