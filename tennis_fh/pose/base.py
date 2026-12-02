class PoseBackend:
    name = "base"
    keypoint_set = None

    def estimate(self, frame, bbox_xyxy):
        raise NotImplementedError

    def metadata(self):
        raise NotImplementedError


def build_pose_backend(cfg_pose):
    if cfg_pose["backend"] == "none":
        return None
    if cfg_pose["backend"] == "rtmpose":
        from .rtmpose_backend import RTMPoseBackend
        try:
            return RTMPoseBackend(
                model=cfg_pose["model"],
                input_size=tuple(cfg_pose["input_size"]),
                device=cfg_pose["device"],
                keypoint_set=cfg_pose["keypoint_set"],
                color_order=cfg_pose["color_order"],
                license_id=cfg_pose.get("model_license"),
            )
        except ImportError as exc:
            raise RuntimeError("rtmlib is not installed. Run: pip install -r requirements-rtmpose.txt") from exc
        except Exception as exc:
            raise RuntimeError(f"Could not load RTMPose model {cfg_pose['model']!r}: {exc}. If the download host is unreachable, download the ONNX zip manually and pass its extracted .onnx path with --pose-model.") from exc
    raise ValueError(f"Unknown pose backend {cfg_pose['backend']}")
