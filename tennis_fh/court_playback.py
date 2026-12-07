"""Short, on-demand court-only windows for continuous source-video playback.

This service does no person/pose/ball inference and produces no movement
measurements. Mapping the floor is independent of identifying the athlete.
"""

from collections import OrderedDict
import math
from pathlib import Path
import threading

import cv2
import numpy as np

from .court import CourtTracker, mapping_score, white_lines

PLAYBACK_VERSION = "court-playback-0.1"
PLAYBACK_FPS = 5


class CourtPlayback:
    def __init__(self):
        self.lock = threading.RLock()
        self.windows = OrderedDict()
        self.references = OrderedDict()

    def window(self, video, time_s, calibration=None):
        duration, fps = float(video["duration_s"]), float(video["fps"])
        if not math.isfinite(time_s) or not 0 <= time_s <= duration:
            raise ValueError("Choose a court-view time inside the video.")
        path = Path(video["path"])
        stat = path.stat()
        signature = (str(path), stat.st_size, stat.st_mtime_ns)
        manual_key = repr(calibration)
        bucket = min(math.floor(time_s), max(0, math.ceil(duration) - 1))
        key = (signature, manual_key, bucket)
        with self.lock:
            if key in self.windows:
                self.windows.move_to_end(key)
                return self.windows[key]
            gallery_key = (signature, manual_key)
            gallery = self.references.setdefault(gallery_key, [])
            self.references.move_to_end(gallery_key)
            while len(self.references) > 8:
                self.references.popitem(last=False)
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise ValueError("The source video cannot be opened for court playback.")
            tracker = CourtTracker()
            rows = []
            start = round(bucket * fps)
            stop = min(int(video["frame_count"]), round((bucket + 2.2) * fps))
            indices = sorted(set(round(start + i * fps / PLAYBACK_FPS)
                                 for i in range(math.ceil((stop - start) / fps * PLAYBACK_FPS))
                                 if round(start + i * fps / PLAYBACK_FPS) < stop))
            try:
                if calibration and not gallery:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, calibration["frame_index"])
                    ok, reference_frame = cap.read()
                    if ok:
                        gallery.append(self._reference(reference_frame, calibration))
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                next_frame = start
                for fi in indices:
                    while next_frame < fi:
                        if not cap.grab():
                            raise ValueError("Could not decode the court-view interval.")
                        next_frame += 1
                    ok, frame = cap.read()
                    next_frame = fi + 1
                    if not ok:
                        break
                    exact_manual = calibration and fi == calibration["frame_index"]
                    if exact_manual:
                        tracker = CourtTracker(calibration)
                    mapping = tracker.update(frame, fi, fps)
                    if mapping is None or calibration and not rows:
                        recovered = self._recover(frame, gallery)
                        if recovered is not None:
                            tracker.segment += 1
                            tracker.mapping = recovered
                            mapping = {**recovered, "segment": tracker.segment}
                    if mapping is not None and mapping_score(mapping["world_to_image"], white_lines(frame)) < .6:
                        tracker.mapping = None
                        mapping = None
                    if mapping and (not gallery or fi - gallery[-1]["frame_index"] > fps * 3):
                        gallery.append({**self._reference(frame, mapping), "frame_index": fi})
                        if len(gallery) > 6:
                            gallery.pop(1 if calibration else 0)
                    if mapping is not None:
                        mapping = {**mapping, "segment": f"{bucket}:{mapping['segment']}"}
                    rows.append({"time": round(fi / fps, 4), "frame": fi, "court": mapping})
            finally:
                cap.release()
            result = {"version": PLAYBACK_VERSION, "samples": rows, "fps": PLAYBACK_FPS,
                      "start_s": bucket, "end_s": (rows[-1]["time"] if rows else bucket),
                      "scope": "Court graphics only. Player positions and report measurements retain their original evidence limits."}
            self.windows[key] = result
            while len(self.windows) > 64:
                self.windows.popitem(last=False)
            return result

    @staticmethod
    def _reference(frame, mapping):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points, descriptors = cv2.ORB_create(nfeatures=700, edgeThreshold=8).detectAndCompute(gray, white_lines(frame))
        return {"points": points, "descriptors": descriptors, "mapping": mapping,
                "frame_index": mapping.get("frame_index", 0)}

    @staticmethod
    def _recover(frame, gallery):
        if not gallery:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points, descriptors = cv2.ORB_create(nfeatures=700, edgeThreshold=8).detectAndCompute(gray, white_lines(frame))
        if descriptors is None:
            return None
        for reference in reversed(gallery):
            if reference["descriptors"] is None:
                continue
            pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(reference["descriptors"], descriptors, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .7 * pair[1].distance]
            if len(good) < 10:
                continue
            before = np.float32([reference["points"][m.queryIdx].pt for m in good])
            after = np.float32([points[m.trainIdx].pt for m in good])
            motion, inliers = cv2.findHomography(before, after, cv2.RANSAC, 2.5)
            if motion is None or inliers is None or inliers.sum() < 8 or inliers.mean() < .55:
                continue
            matrix = motion @ np.asarray(reference["mapping"]["world_to_image"])
            if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-8:
                continue
            matrix /= matrix[2, 2]
            score = mapping_score(matrix, white_lines(frame))
            if score >= .72:
                return {**reference["mapping"], "world_to_image": matrix.tolist(), "tracking_score": score}
        return None
