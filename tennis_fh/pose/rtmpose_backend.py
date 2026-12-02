import importlib.metadata
from pathlib import Path

import cv2
import numpy as np

from ..keypoints import KEYPOINT_SETS
from ..video_io import sha256_file
from .base import PoseBackend


class RTMPoseBackend(PoseBackend):
    name = "rtmpose"
    bbox_padding = 1.25

    def __init__(self, model, input_size=(192, 256), device="cpu", keypoint_set="halpe26", color_order="bgr", license_id=None):
        from rtmlib import RTMPose

        self.model_ref = str(model)
        self.input_size = tuple(int(v) for v in input_size)
        self.device = device
        self.keypoint_set = keypoint_set
        self.color_order = color_order
        self.license_id = license_id
        self.model = RTMPose(self.model_ref, model_input_size=self.input_size, backend="onnxruntime", device=device)
        self.onnx_path = self._resolve_onnx_path()
        expected = len(KEYPOINT_SETS[keypoint_set]["names"])
        probe = np.zeros((self.input_size[1], self.input_size[0], 3), np.uint8)
        k, _ = self.model(probe, bboxes=[[0, 0, self.input_size[0], self.input_size[1]]])
        if k.shape[1] != expected:
            raise ValueError(f"Model returns {k.shape[1]} keypoints but keypoint_set {keypoint_set} expects {expected}")

    def _resolve_onnx_path(self):
        p = Path(self.model_ref)
        if p.is_file():
            return p
        try:
            from rtmlib.tools.file import download_checkpoint
            return Path(download_checkpoint(self.model_ref))
        except Exception:
            return None

    def estimate(self, frame, bbox_xyxy):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if self.color_order == "rgb" else frame
        kpts, scores = self.model(img, bboxes=[list(map(float, bbox_xyxy))])
        return kpts[0].astype(np.float64), scores[0].astype(np.float64)

    def metadata(self):
        def ver(pkg):
            try:
                return importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                return None
        return {
            "backend": self.name,
            "model_reference": self.model_ref,
            "onnx_file": None if self.onnx_path is None else self.onnx_path.name,
            "onnx_sha256": None if self.onnx_path is None or not self.onnx_path.is_file() else sha256_file(self.onnx_path),
            "license": self.license_id,
            "keypoint_set": self.keypoint_set,
            "input_size_wh": list(self.input_size),
            "bbox_padding": self.bbox_padding,
            "input_color_order_passed": self.color_order,
            "score_semantics": "SimCC maximum response per keypoint; not a calibrated probability; thresholds are model-specific",
            "device": self.device,
            "runtime": {"rtmlib": ver("rtmlib"), "onnxruntime": ver("onnxruntime")},
        }
