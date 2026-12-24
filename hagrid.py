"""Fetch a small, reproducible slice of HaGRIDv2 and turn it into features.

    python hagrid.py                         # default bounded subset
    python hagrid.py --thumbs 800 --other 80 # more images per split

The 512px HaGRIDv2 archive is 128 GB. Nothing here downloads it: the server
supports HTTP range requests, so we read the zip's index and then only the
members we picked. Subjects come from HaGRID's own user-disjoint splits:

    HaGRID val   -> "train" rows, used to augment training
    HaGRID test  -> "test" rows, never trained on, used only as a stress test

Photos show real people, so the cache defaults to a folder outside this
repository (which may be cloud-synced). Only features are read by training.

HaGRIDv2 is by Nuzhdin et al. (arXiv:2412.01508), under a variant of CC BY-SA
4.0. See docs/hagrid.md before redistributing anything derived from it.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import struct
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/"
IMAGES_ZIP = BASE + "hagridv2_512.zip"
ANNOTATIONS_ZIP = BASE + "annotations_with_landmarks/annotations.zip"
IMAGE_ROOT = "HaGRIDv2_dataset_512"

THUMBS = "like"
# Hand clearly visible, but not one of our gestures. "mute" (finger on lips) is
# left out on purpose: it sits too close to "scuba" (pinching the nose).
OTHER = ["dislike", "fist", "palm", "stop", "peace", "ok", "one", "call", "four", "no_gesture"]
SPLITS = {"train": "val", "test": "test"}      # ours -> HaGRID's

DEFAULT_CACHE = Path(os.environ.get("CATMEME_CACHE", Path.home() / ".cache" / "catmeme-mirror")) / "hagrid"


class RemoteFile(io.RawIOBase):
    """Just enough of a seekable file over HTTP ranges for zipfile to read."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.session = requests.Session()
        self.session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16, max_retries=3))
        r = self._get(0, 0)
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, start, end):
        r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
        r.raise_for_status()
        if r.status_code != 206:
            raise IOError(f"{self.url} ignored the range request")
        return r

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        chunk = 8 << 20
        spans = [(a, min(a + chunk, end) - 1) for a in range(self.pos, end, chunk)]
        if len(spans) == 1:
            data = self._get(*spans[0]).content
        else:
            with ThreadPoolExecutor(8) as pool:
                data = b"".join(pool.map(lambda s: self._get(*s).content, spans))
        self.pos = end
        return data


def load_annotations(cache, split, gesture):
    path = cache / "annotations" / split / f"{gesture}.json"
    if not path.exists():
        with zipfile.ZipFile(RemoteFile(ANNOTATIONS_ZIP)) as z:
            data = z.read(f"annotations/{split}/{gesture}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return json.loads(path.read_bytes())


def select(cache, thumbs, other, seed):
    """Deterministic choice of images: one per person, single annotated hand."""
    picked = []
    for ours, theirs in SPLITS.items():
        used_people = set()
        for gesture in [THUMBS] + OTHER:
            notes = load_annotations(cache, theirs, gesture)
            order = sorted(notes, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).digest())
            want = thumbs if gesture == THUMBS else other
            for image_id in order:
                if want == 0:
                    break
                note = notes[image_id]
                # one box only: MediaPipe tracks one hand and must not pick a bystander one
                if note["labels"] != [gesture] or note["user_id"] in used_people:
                    continue
                used_people.add(note["user_id"])
                flip = hashlib.sha256(f"flip:{seed}:{image_id}".encode()).digest()[0] & 1
                picked.append({
                    "image_id": image_id, "gesture": gesture, "split": ours,
                    "hagrid_split": theirs, "user_id": note["user_id"], "mirrored": flip,
                    "label": "thumbsup" if gesture == THUMBS else "other",
                })
                want -= 1
    people = {s: {p["user_id"] for p in picked if p["split"] == s} for s in SPLITS}
    assert not people["train"] & people["test"], "a subject appears in both splits"
    return picked


def download(cache, picked):
    def path(p):
        return cache / "images" / p["gesture"] / f"{p['image_id']}.jpg"

    missing = [p for p in picked if not path(p).exists()]
    if missing:
        print(f"reading the archive index (about 164 MB), then {len(missing)} images", flush=True)
        remote = RemoteFile(IMAGES_ZIP)
        index = zipfile.ZipFile(remote)
        jobs = [(p, index.getinfo(f"{IMAGE_ROOT}/{p['gesture']}/{p['image_id']}.jpg")) for p in missing]

        def fetch(job):
            p, info = job
            # header + data in one request; zipfile would make three
            start = info.header_offset
            blob = remote._get(start, start + 30 + 1024 + info.compress_size).content
            name_len, extra_len = struct.unpack("<HH", blob[26:30])
            body = blob[30 + name_len + extra_len:][:info.compress_size]
            data = zlib.decompress(body, -15) if info.compress_type == zipfile.ZIP_DEFLATED else body
            if zlib.crc32(data) != info.CRC:
                raise IOError(f"corrupt download: {info.filename}")
            path(p).parent.mkdir(parents=True, exist_ok=True)
            tmp = path(p).with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path(p))

        with ThreadPoolExecutor(16) as pool:
            for n, _ in enumerate(pool.map(fetch, jobs), 1):
                if n % 200 == 0:
                    print(f"  {n}/{len(jobs)}", flush=True)
    for p in picked:
        p["path"] = str(path(p))
    return sum(os.path.getsize(p["path"]) for p in picked)


def extract(batch):
    import cv2
    from common import FeatureExtractor
    extractor = FeatureExtractor(use_hands=True, still_images=True)
    out = []
    for p in batch:
        frame = cv2.imread(p["path"])
        if p["mirrored"]:
            frame = cv2.flip(frame, 1)
        feats, hand = extractor.process(frame)
        out.append("no_face" if feats is None else "no_hand" if not hand else feats)
    extractor.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--thumbs", type=int, default=500, help="thumbs-up images per split")
    ap.add_argument("--other", type=int, default=50, help="images per negative gesture per split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = ap.parse_args()

    picked = select(args.cache, args.thumbs, args.other, args.seed)
    size = download(args.cache, picked)
    print(f"{len(picked)} images, {size / 1e6:.0f} MB in {args.cache}")

    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(extract, [picked[i::args.workers] for i in range(args.workers)]))
    results = [None] * len(picked)
    for i, part in enumerate(parts):
        results[i::args.workers] = part

    out = args.cache / "features.csv"
    outcome = Counter()
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        meta = ["label", "split", "gesture", "image_id", "user_id", "mirrored"]
        w.writerow(meta + [f"f{i}" for i in range(117)])
        for p, r in zip(picked, results):
            status = r if isinstance(r, str) else "kept"
            outcome[p["split"], p["gesture"], status] += 1
            if status == "kept":
                w.writerow([p[m] for m in meta] + [f"{v:.6f}" for v in r])

    summary = {
        "source": IMAGES_ZIP, "annotations": ANNOTATIONS_ZIP,
        "license": "variant of CC BY-SA 4.0, https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf",
        "args": {"thumbs": args.thumbs, "other": args.other, "seed": args.seed},
        "image_bytes": size,
        "features_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "counts": {s: {g: {k: outcome[s, g, k] for k in ("kept", "no_face", "no_hand")}
                       for g in [THUMBS] + OTHER} for s in SPLITS},
    }
    (args.cache / "summary.json").write_text(json.dumps(summary, indent=2))
    for s, gestures in summary["counts"].items():
        print(s)
        for g, c in gestures.items():
            print(f"  {g:<11}" + "  ".join(f"{k} {v}" for k, v in c.items()))
    print(f"features -> {out}")


if __name__ == "__main__":
    main()
