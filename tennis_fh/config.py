import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "video": {"path": None, "start_s": None, "end_s": None, "stride": 1},
    "metadata_file": None,
    "output_dir": "runs",
    "overwrite": False,
    "processing": {"mode": "full"},
    "dataset": {"preferred_surface": None},
    "detector": {
        "backend": "yolox_onnx",
        "model_path": "models/yolox_m.onnx",
        "model_source_url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx",
        "model_license": "Apache-2.0",
        "input_size": 640,
        "score_threshold": 0.3,
        "nms_threshold": 0.45,
        "min_box_height_px": 40,
        "tiles": None,
    },
    "tracker": {
        "iou_match_threshold": 0.2,
        "max_center_jump_ratio": 0.6,
        "max_age_frames": 15,
    },
    "target": {
        "mode": "near",
        "track_id": None,
        "seed_frame": None,
        "seed_box": None,
        "player_selection": None,
        "selection_window_frames": 60,
        "relink_max_gap_frames": 30,
        "relink_max_distance_ratio": 1.5,
        "relink_size_ratio_range": [0.6, 1.6],
        "relink_min_appearance_similarity": 0.5,
    },
    "pose": {
        "backend": "rtmpose",
        "model": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip",
        "model_license": "Apache-2.0",
        "keypoint_set": "halpe26",
        "input_size": [192, 256],
        "device": "cpu",
        "color_order": "bgr",
    },
    "qc": {
        "missing_score_threshold": 0.3,
        "low_score_threshold": 0.5,
        "min_reliable_box_height_px": 120,
        "occlusion_iou_threshold": 0.15,
        "occlusion_low_conf_fraction": 0.3,
        "jump_ratio": 0.5,
        "size_change_ratio": 0.35,
        "appearance_drop_threshold": 0.4,
        "graphic_overlap_min_fraction": 0.02,
    },
    "overlay": {"enabled": True, "width": 1280, "inset": True, "contact_sheet_frames": 12},
}


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path=None, overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    cfg = deep_merge(cfg, overrides or {})
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    if cfg["processing"]["mode"] not in {"fast", "continuous", "full"}:
        raise ValueError("processing.mode must be fast, continuous or full")
    if cfg["video"]["stride"] < 1:
        raise ValueError("video.stride must be >= 1")
    if cfg["target"]["mode"] not in {"near", "far", "track_id", "seed_box", "appearance"}:
        raise ValueError("target.mode must be one of near, far, track_id, seed_box, appearance")
    if cfg["target"]["mode"] == "appearance" and not (cfg["target"].get("player_selection") or {}).get("references"):
        raise ValueError("Select a player reference before appearance tracking.")
    if cfg["target"]["mode"] == "track_id" and cfg["target"]["track_id"] is None:
        raise ValueError("target.track_id is required when target.mode is track_id")
    if cfg["target"]["mode"] == "seed_box" and (cfg["target"]["seed_box"] is None or cfg["target"]["seed_frame"] is None):
        raise ValueError("target.seed_box and target.seed_frame are required when target.mode is seed_box")
    if cfg["pose"]["backend"] not in {"rtmpose", "none"}:
        raise ValueError("pose.backend must be rtmpose or none")
    if cfg["qc"]["missing_score_threshold"] > cfg["qc"]["low_score_threshold"]:
        raise ValueError("qc.missing_score_threshold must not exceed qc.low_score_threshold")


def resolve_path(value, base_dir):
    if value is None:
        return None
    if isinstance(value, str) and value.startswith(("http://", "https://")):
        return value
    p = Path(value)
    return p if p.is_absolute() else Path(base_dir) / p
