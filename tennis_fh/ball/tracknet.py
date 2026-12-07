"""Temporal tennis-ball observations from a local TrackNet ONNX checkpoint."""

import json
from pathlib import Path

import cv2
import numpy as np


class TrackNetBallDetector:
    def __init__(self, path, session=None):
        self.path = Path(path)
        if session is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.session = session
        self.input = session.get_inputs()[0].name
        if list(session.get_inputs()[0].shape) != [1, 9, 360, 640]:
            raise ValueError("This ball tracker expects the documented 3-frame TrackNet tennis model.")

    @staticmethod
    def prepare(frames):
        if len(frames) != 3:
            raise ValueError("Ball tracking needs three consecutive frames.")
        # Matches the checkpoint's BGR current / previous / pre-previous input.
        images = [cv2.resize(frame, (640, 360)) for frame in reversed(frames)]
        return np.concatenate(images, axis=2).transpose(2, 0, 1)[None].astype(np.float32) / 255

    def detect(self, frames):
        labels = self.session.run(None, {self.input: self.prepare(frames)})[0]
        if labels.size != 360 * 640 or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Install the label-output TrackNet model with scripts/setup_ball_model.py.")
        return self.candidates(labels.reshape(360, 640), frames[-1].shape[1], frames[-1].shape[0])

    @staticmethod
    def candidates(labels, width, height):
        mask = (labels >= 128).astype(np.uint8)
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates = []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if not 1 <= area <= 1800 or max(w, h) / max(1, min(w, h)) > 10:
                continue
            yy, xx = np.where(components[y:y + h, x:x + w] == index)
            response = labels[y + yy, x + xx].astype(float)
            cx, cy = np.average(x + xx, weights=response), np.average(y + yy, weights=response)
            candidates.append({"x": round(float(cx) * width / 640, 2), "y": round(float(cy) * height / 360, 2),
                "bbox_xyxy": [float(x) * width / 640, float(y) * height / 360,
                              float(x + w) * width / 640, float(y + h) * height / 360],
                "response_class": int(response.max()), "score": float(response.max() / 255), "area_model_px": int(area)})
        return sorted(candidates, key=lambda c: (-c["response_class"], -c["area_model_px"]))[:5]

    def metadata(self):
        manifest = self.path.with_suffix(".json")
        return {"backend": "tracknet_tennis_3frame", "model": self.path.name,
                "provenance": json.loads(manifest.read_text()) if manifest.is_file() else {},
                "score_semantics": "Predicted heatmap intensity class /255; not a calibrated probability of ball correctness.",
                "input_frames": 3, "device": "cpu", "inferred_hidden_points": False}
