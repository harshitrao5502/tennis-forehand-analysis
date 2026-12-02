import copy

import yaml

SURFACES = {"grass", "clay", "hard", "artificial_turf", "carpet", "unknown"}
VALUE_STATUSES = {"confirmed", "reported", "measured", "visually_inferred", "estimated", "unknown"}
CONSTRAINT_STATUSES = {"confirmed", "uncertain", "not_satisfied", "not_evaluated"}


def unknown(note=None):
    return {"value": None, "status": "unknown", "source": None, "notes": note}


def default_video_metadata(video_id):
    return {
        "video_id": video_id,
        "source": {"reference": None, "reference_status": "unknown", "notes": None},
        "event": unknown(),
        "surface": {"value": "unknown", "status": "unknown", "confidence": None, "source": None, "notes": None},
        "camera": {"view": unknown(), "single_camera": unknown(), "notes": None},
        "players": [],
        "broadcast_graphics_regions": [],
        "constraints": {
            "dominant_hand_right": {"expected": "right", "observed": None, "status": "not_evaluated", "method": None, "reviewed": False},
            "player_height_170_190_cm": {"expected": [170, 190], "observed": None, "status": "not_evaluated", "method": None, "reviewed": False},
            "stance_open": {"expected": "open", "observed": None, "status": "not_evaluated", "method": None, "reviewed": False},
            "professional_source": {"expected": True, "observed": None, "status": "not_evaluated", "method": None, "reviewed": False},
        },
    }


def _merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_video_metadata(path, video_id):
    meta = default_video_metadata(video_id)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        meta = _merge(meta, user)
        meta["video_id"] = user.get("video_id", video_id)
    validate_video_metadata(meta)
    return meta


def validate_video_metadata(meta):
    s = meta["surface"]
    if s["value"] not in SURFACES:
        raise ValueError(f"surface.value must be one of {sorted(SURFACES)}, got {s['value']!r}")
    if s["status"] not in VALUE_STATUSES:
        raise ValueError(f"surface.status must be one of {sorted(VALUE_STATUSES)}")
    if s["value"] == "unknown" and s["status"] != "unknown":
        raise ValueError("surface.value 'unknown' requires surface.status 'unknown'")
    for name, c in meta["constraints"].items():
        if c["status"] not in CONSTRAINT_STATUSES:
            raise ValueError(f"constraints.{name}.status must be one of {sorted(CONSTRAINT_STATUSES)}")
    for g in meta["broadcast_graphics_regions"]:
        b = g.get("bbox_xyxy")
        if not b or len(b) != 4 or b[0] >= b[2] or b[1] >= b[3]:
            raise ValueError(f"broadcast_graphics_regions entry {g.get('label')!r} needs bbox_xyxy [x0, y0, x1, y1] in original pixels")
    for p in meta["players"]:
        h = p.get("height_cm")
        if h and h.get("value") is not None and h.get("status") in (None, "unknown", "estimated", "visually_inferred"):
            raise ValueError(f"player {p.get('player_id')}: height must come from a reliable source with status reported, measured or confirmed")
        if h and h.get("value") is not None and not h.get("source"):
            raise ValueError(f"player {p.get('player_id')}: height requires a source")


def evaluate_surface_policy(surface, preferred_surface):
    value = surface.get("value", "unknown")
    status = surface.get("status", "unknown")
    if preferred_surface is None:
        label = "no_preference"
    elif value == "unknown" or status == "unknown":
        label = "unknown_surface"
    elif value == preferred_surface:
        label = "preferred_match" if status == "confirmed" else "preferred_match_unconfirmed"
    else:
        label = "fallback"
    return {
        "preferred_surface": preferred_surface,
        "video_surface": value,
        "video_surface_status": status,
        "classification": label,
        "is_preferred_match": label == "preferred_match",
    }
