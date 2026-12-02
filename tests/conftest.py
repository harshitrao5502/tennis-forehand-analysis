import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def person_box(i, kind):
    if kind == "near":
        return [100 + 3 * i, 120, 160 + 3 * i, 230]
    return [180 - 2 * i, 20, 200 - 2 * i, 60]


@pytest.fixture
def synthetic_video(tmp_path):
    path = tmp_path / "synthetic_clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(30):
        img = np.full((240, 320, 3), (140, 90, 40), np.uint8)
        b = person_box(i, "near")
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (20, 20, 20), -1)
        f = person_box(i, "far")
        cv2.rectangle(img, (f[0], f[1]), (f[2], f[3]), (0, 220, 220), -1)
        w.write(img)
    w.release()
    return path


class FakeDetector:
    def __init__(self, missing_frames=()):
        self.i = 0
        self.missing = set(missing_frames)

    def __call__(self, frame):
        i = self.i
        self.i += 1
        boxes = [person_box(i, "far")]
        if i not in self.missing:
            boxes.append(person_box(i, "near"))
        return np.array(boxes, np.float32), np.full(len(boxes), 0.9, np.float32)

    def metadata(self):
        return {"backend": "fake", "file": None, "sha256": None, "license": None}


class FakePose:
    name = "fake"

    def estimate(self, frame, box):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        k = np.tile([[cx, cy]], (26, 1)).astype(float)
        s = np.full(26, 0.9)
        s[10] = 0.1
        return k, s

    def metadata(self):
        return {"backend": "fake", "keypoint_set": "halpe26"}
