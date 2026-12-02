"""Ball candidate detectors. Both return raw, unfiltered-in-time candidates in original frame pixels.

The person detector in tennis_fh/detection.py is deliberately not reused or modified: it hard-codes COCO
class 0 and its own size filter, and changing it would risk changing person tracking.
"""
import cv2
import numpy as np

from ..video_io import sha256_file
from .tiling import letterbox_ratio, make_grid_tiles, merge_duplicates, point_in_regions, tile_boxes_to_frame

COCO_SPORTS_BALL = 32


def yolox_grids(input_size, strides=(8, 16, 32)):
    grids, out_strides = [], []
    for s in strides:
        n = input_size // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack([xv, yv], 2).reshape(-1, 2))
        out_strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(out_strides).astype(np.float32)


def decode_yolox(out, grids, strides, class_id):
    """Decode a raw YOLOX head output (N, 5 + C) into boxes in model-input pixels and objectness x class scores."""
    xy = (out[:, :2] + grids) * strides
    wh = np.exp(out[:, 2:4]) * strides
    scores = out[:, 4] * out[:, 5 + class_id]
    return np.concatenate([xy - wh / 2, xy + wh / 2], 1), scores


class YoloxBallDetector:
    name = "yolox_tiled"
    score_semantics = "YOLOX objectness x COCO 'sports ball' class probability; uncalibrated, not a probability that a tennis ball is present"

    def __init__(self, model_path, input_size=640, tile_size=640, tile_overlap=96, score_threshold=0.05, nms_threshold=0.3,
                 merge_distance_px=12, min_box_px=3, max_box_px=64, top_k=5, class_id=COCO_SPORTS_BALL, exclude_regions=(),
                 license_id=None, source_url=None, session=None):
        self.model_path = None if model_path is None else str(model_path)
        self.input_size = int(input_size)
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.merge_distance_px = float(merge_distance_px)
        self.min_box_px = float(min_box_px)
        self.max_box_px = float(max_box_px)
        self.top_k = int(top_k)
        self.class_id = int(class_id)
        self.exclude_regions = [list(map(float, r)) for r in exclude_regions]
        self.license_id = license_id
        self.source_url = source_url
        if session is None:
            import onnxruntime as ort
            session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self._grids, self._strides = yolox_grids(self.input_size)
        self._tiles_for = {}

    def tiles(self, width, height):
        key = (width, height)
        if key not in self._tiles_for:
            self._tiles_for[key] = make_grid_tiles(width, height, self.tile_size, self.tile_overlap)
        return self._tiles_for[key]

    def _run_tile(self, crop):
        h, w = crop.shape[:2]
        r = letterbox_ratio(w, h, self.input_size)
        nh, nw = int(round(h * r)), int(round(w * r))
        padded = np.full((self.input_size, self.input_size, 3), 114, np.uint8)
        padded[:nh, :nw] = crop if (nh, nw) == (h, w) else cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        out = self.session.run(None, {self.input_name: padded.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        boxes, scores = decode_yolox(out, self._grids, self._strides, self.class_id)
        keep = scores >= self.score_threshold
        return boxes[keep], scores[keep], r

    def detect(self, frame):
        """Return (candidates sorted by score, diagnostics). An empty list means nothing passed the filters."""
        h, w = frame.shape[:2]
        raw, diag = [], {"n_above_threshold": 0, "n_rejected_size": 0, "n_rejected_region": 0}
        for tile in self.tiles(w, h):
            x0, y0, x1, y1 = tile
            boxes, scores, r = self._run_tile(frame[y0:y1, x0:x1])
            if len(boxes) == 0:
                continue
            xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1)
            idx = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.score_threshold, self.nms_threshold)).reshape(-1)
            diag["n_above_threshold"] += len(idx)
            for b, s in zip(tile_boxes_to_frame(boxes[idx], r, tile), scores[idx]):
                b[[0, 2]] = b[[0, 2]].clip(0, w - 1)
                b[[1, 3]] = b[[1, 3]].clip(0, h - 1)
                side = max(b[2] - b[0], b[3] - b[1])
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if not self.min_box_px <= side <= self.max_box_px:
                    diag["n_rejected_size"] += 1
                    continue
                if point_in_regions(cx, cy, self.exclude_regions):
                    diag["n_rejected_region"] += 1
                    continue
                raw.append({"x": round(float(cx), 2), "y": round(float(cy), 2), "bbox_xyxy": [round(float(v), 2) for v in b],
                            "score": round(float(s), 4), "tiles": [list(tile)]})
        merged = merge_duplicates(raw, self.merge_distance_px)
        diag["n_after_merge"] = len(merged)
        return merged[: self.top_k], diag

    def metadata(self):
        return {
            "backend": self.name, "file": None if self.model_path is None else self.model_path.replace("\\", "/").split("/")[-1],
            "sha256": sha256_file(self.model_path) if self.model_path else None, "source_url": self.source_url, "license": self.license_id,
            "class_used": f"COCO class {self.class_id} (sports ball)", "input_size": self.input_size, "tile_size": self.tile_size,
            "tile_overlap": self.tile_overlap, "score_threshold": self.score_threshold, "nms_threshold": self.nms_threshold,
            "merge_distance_px": self.merge_distance_px, "box_side_px_range": [self.min_box_px, self.max_box_px], "top_k": self.top_k,
            "exclude_regions": self.exclude_regions, "score_semantics": self.score_semantics,
        }


class MotionBallDetector:
    """Classical baseline: frame difference AND yellow-green colour mask, then blob size/shape filters. No learned weights."""
    name = "motion"
    score_semantics = "fraction of the blob's bounding box that is ball-coloured; heuristic, not a probability"

    def __init__(self, diff_threshold=20, hsv_lower=(30, 60, 140), hsv_upper=(60, 255, 255), min_area_px=6, max_area_px=500,
                 max_aspect=4.0, top_k=5, exclude_regions=()):
        self.diff_threshold = int(diff_threshold)
        self.hsv_lower = np.array(hsv_lower, np.uint8)
        self.hsv_upper = np.array(hsv_upper, np.uint8)
        self.min_area_px = int(min_area_px)
        self.max_area_px = int(max_area_px)
        self.max_aspect = float(max_aspect)
        self.top_k = int(top_k)
        self.exclude_regions = [list(map(float, r)) for r in exclude_regions]

    def detect(self, frame, prev_frame):
        """Return candidates, or None when there is no previous frame to difference against."""
        if prev_frame is None:
            return None, {"reason": "no previous frame"}
        diff = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)) >= self.diff_threshold
        colour = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), self.hsv_lower, self.hsv_upper) > 0
        mask = cv2.dilate((diff & colour).astype(np.uint8), np.ones((3, 3), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out, diag = [], {"n_blobs": int(n - 1), "n_rejected_shape": 0, "n_rejected_region": 0}
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if not self.min_area_px <= area <= self.max_area_px or max(bw, bh) / max(1, min(bw, bh)) > self.max_aspect:
                diag["n_rejected_shape"] += 1
                continue
            cx, cy = cents[i]
            if point_in_regions(cx, cy, self.exclude_regions):
                diag["n_rejected_region"] += 1
                continue
            score = float(colour[y:y + bh, x:x + bw].mean())
            out.append({"x": round(float(cx), 2), "y": round(float(cy), 2), "bbox_xyxy": [float(x), float(y), float(x + bw), float(y + bh)],
                        "score": round(score, 4), "area_px": int(area)})
        out.sort(key=lambda c: -c["score"])
        return out[: self.top_k], diag

    def metadata(self):
        return {"backend": self.name, "license": "own code (no model weights)", "diff_threshold": self.diff_threshold,
                "hsv_lower": self.hsv_lower.tolist(), "hsv_upper": self.hsv_upper.tolist(), "area_px_range": [self.min_area_px, self.max_area_px],
                "max_aspect": self.max_aspect, "top_k": self.top_k, "exclude_regions": self.exclude_regions, "score_semantics": self.score_semantics}
