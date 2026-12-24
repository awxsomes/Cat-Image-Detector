"""Turn demo.mp4 into a fake webcam for Chrome, for testing a page end to end.

    python tests/fake_camera.py      # prints the path to pass to the site test

The file stays in the cache folder. It is un-mirrored, like a real camera feed.
"""

import os
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_demo import frames
from hagrid import DEFAULT_CACHE

out = DEFAULT_CACHE.parent / "camera.mjpeg"
os.makedirs(out.parent, exist_ok=True)
with open(out, "wb") as f:
    for frame in frames(str(ROOT / "demo.mp4")):
        f.write(cv2.imencode(".jpg", cv2.flip(frame, 1), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
print(out)
