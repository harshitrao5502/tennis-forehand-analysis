import copy

import yaml

from ..config import deep_merge

# Provisional forehand windows from visual review of trimmed_without_any_point_1; unconfirmed candidates.
DEFAULT_WINDOWS = [
    {"id": "fh_candidate_1", "frames": [282, 303]},
    {"id": "fh_candidate_2", "frames": [369, 390]},
    {"id": "fh_candidate_3", "frames": [618, 648]},
    {"id": "fh_candidate_4", "frames": [774, 804]},
]

BALL_DEFAULTS = {
    "video": {"path": None},
    "metadata_file": None,
    "output_dir": "runs",
    "frames": {"mode": "review_set", "every_n": 5, "windows": DEFAULT_WINDOWS},
    "yolox": {
        "enabled": True,
        "model_path": "models/yolox_m.onnx",
        "model_source_url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx",
        "model_license": "Apache-2.0",
        "input_size": 640,
        "tile_size": 640,
        "tile_overlap": 96,
        "score_threshold": 0.05,
        "nms_threshold": 0.3,
        "merge_distance_px": 12,
        "min_box_px": 3,
        "max_box_px": 64,
        "top_k": 5,
    },
    "motion": {
        "enabled": True,
        "diff_threshold": 20,
        "hsv_lower": [30, 60, 140],
        "hsv_upper": [60, 255, 255],
        "min_area_px": 6,
        "max_area_px": 500,
        "max_aspect": 4.0,
        "top_k": 5,
    },
    "exclude_graphics_regions": True,
    "review": {"crop_px": 384, "thumb_px": 256, "columns": 6},
    "trajectory": {"backend": "yolox_tiled", "min_score": 0.3, "max_gap_frames": 3, "max_step_px": 220},
    "hits": {"near_wrist_box_heights": 0.75, "min_direction_change_deg": 60, "min_wrist_score": 0.3},
}


def load_ball_config(path=None, overrides=None):
    cfg = copy.deepcopy(BALL_DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    cfg = deep_merge(cfg, overrides or {})
    validate_ball_config(cfg)
    return cfg


def validate_ball_config(cfg):
    if cfg["frames"]["mode"] not in {"review_set", "windows", "all"}:
        raise ValueError("frames.mode must be review_set, windows or all")
    if cfg["frames"]["every_n"] < 1:
        raise ValueError("frames.every_n must be >= 1")
    for w in cfg["frames"]["windows"]:
        a, b = w["frames"]
        if a > b or a < 0:
            raise ValueError(f"window {w['id']} has an invalid frame range {w['frames']}")
    y = cfg["yolox"]
    if y["tile_overlap"] >= y["tile_size"]:
        raise ValueError("yolox.tile_overlap must be smaller than yolox.tile_size")
    if not y["enabled"] and not cfg["motion"]["enabled"]:
        raise ValueError("enable at least one of yolox and motion")


def select_frames(cfg_frames, frame_count):
    """Return {frame_index: [reasons]} for the frames to process. Window frames are always included."""
    sel = {}
    if cfg_frames["mode"] == "all":
        for i in range(frame_count):
            sel.setdefault(i, []).append("all")
    if cfg_frames["mode"] == "review_set":
        for i in range(0, frame_count, cfg_frames["every_n"]):
            sel.setdefault(i, []).append(f"every_{cfg_frames['every_n']}")
    for w in cfg_frames["windows"]:
        a, b = w["frames"]
        for i in range(a, min(b, frame_count - 1) + 1):
            sel.setdefault(i, []).append(w["id"])
    return dict(sorted(sel.items()))


def window_of(frame_index, windows):
    for w in windows:
        if w["frames"][0] <= frame_index <= w["frames"][1]:
            return w["id"]
    return None
