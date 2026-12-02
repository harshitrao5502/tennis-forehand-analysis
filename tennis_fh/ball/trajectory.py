"""Link per-frame ball candidates into trajectory segments. Interpolated points are always marked as such.

Input is ball_raw.json (detector candidates) and, optionally, manual labels, which take precedence over detections.
The output is a new file; ball_raw.json is never modified.
"""
import math

TRAJECTORY_SCHEMA_VERSION = "0.1.0"


FOOT_RADIUS_BOX_HEIGHTS = 0.08
FOOT_JOINTS = ("left_ankle", "right_ankle", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe", "left_heel", "right_heel")


def foot_points_from_pose(pose_raw, min_score=0.3):
    """{frame_index: (box_height, [(x, y), ...])} for the target's foot keypoints, used to skip shoe detections."""
    names = pose_raw["keypoint_schema"]["names"]
    cols = [names.index(j) for j in FOOT_JOINTS if j in names]
    out = {}
    for f in pose_raw["frames"]:
        if f.get("pose") is None or f.get("target") is None:
            continue
        kp = f["pose"]["keypoints"]
        box = f["target"]["bbox_xyxy"]
        out[f["frame_index"]] = (box[3] - box[1], [(kp[c][0], kp[c][1]) for c in cols if kp[c][2] >= min_score])
    return out


def _near_foot(c, foot):
    if foot is None:
        return False
    bh, pts = foot
    return any(math.hypot(c["x"] - x, c["y"] - y) <= FOOT_RADIUS_BOX_HEIGHTS * bh for x, y in pts)


def _observations(ball_raw, backend, min_score, labels=None, foot_points=None, rejected=None):
    """One observation per processed frame: a labelled ball, a detection, or None. Returns {frame_index: obs}."""
    label_by = {l["frame_index"]: l for l in (labels or {}).get("frames", []) if l["visibility"] is not None}
    obs = {}
    for f in ball_raw["frames"]:
        fi = f["frame_index"]
        lab = label_by.get(fi)
        if lab is not None:
            obs[fi] = None if lab["visibility"] != "visible" else {"x": lab["x"], "y": lab["y"], "source": "manual_label", "det_id": None, "score": None}
            continue
        det = f["detections"].get(backend)
        if det is None:
            raise ValueError(f"backend {backend!r} is not in ball_raw.json (have {list(f['detections'])})")
        cands = [c for c in det["candidates"] if c["score"] >= min_score]
        if foot_points is not None:
            shoe = [c for c in cands if _near_foot(c, foot_points.get(fi))]
            for c in shoe:
                rejected.append({"frame_index": fi, "det_id": c["cand_id"], "reason": f"within {FOOT_RADIUS_BOX_HEIGHTS} box heights of a target foot keypoint (likely shoe)"})
            cands = [c for c in cands if c not in shoe]
        obs[fi] = None if not cands else {"x": cands[0]["x"], "y": cands[0]["y"], "source": "detected", "det_id": cands[0]["cand_id"],
                                          "score": cands[0]["score"], "_alts": cands[1:]}
    return obs


def build_trajectory(ball_raw, backend="yolox_tiled", min_score=0.3, max_gap_frames=3, max_step_px=220, labels=None, foot_points=None):
    fps = ball_raw["video"]["fps"]
    rejected = []
    obs = _observations(ball_raw, backend, min_score, labels, foot_points, rejected)
    processed = set(obs)
    segments, current, last = [], [], None
    for fi in sorted(obs):
        o = obs[fi]
        if o is None:
            continue
        if last is not None:
            gap = fi - last[0]
            def step(p):
                return math.hypot(p["x"] - last[1]["x"], p["y"] - last[1]["y"]) / gap
            if gap <= max_gap_frames + 1 and step(o) > max_step_px and o["source"] == "detected":
                alt = next((a for a in o.get("_alts", []) if step(a) <= max_step_px), None)
                if alt is not None:
                    rejected.append({"frame_index": fi, "det_id": o["det_id"], "reason": "top candidate too far from previous point; lower-ranked candidate used"})
                    o = {"x": alt["x"], "y": alt["y"], "source": "detected", "det_id": alt["cand_id"], "score": alt["score"]}
            if gap > max_gap_frames + 1 or step(o) > max_step_px:
                if current:
                    segments.append(current)
                current = []
        current.append((fi, o))
        last = (fi, o)
    if current:
        segments.append(current)

    out_segments = []
    for sid, seg in enumerate(segments):
        pts = []
        for (fa, a), (fb, b) in zip(seg, seg[1:] + [(None, None)]):
            pts.append({"frame_index": fa, "timestamp_s": round(fa / fps, 6), "x": a["x"], "y": a["y"], "kind": a["source"],
                        "det_id": a["det_id"], "score": a["score"], "interpolation": None})
            if fb is None:
                continue
            for fi in range(fa + 1, fb):
                t = (fi - fa) / (fb - fa)
                pts.append({"frame_index": fi, "timestamp_s": round(fi / fps, 6), "x": round(a["x"] + t * (b["x"] - a["x"]), 2),
                            "y": round(a["y"] + t * (b["y"] - a["y"]), 2), "kind": "interpolated", "det_id": None, "score": None,
                            "interpolation": {"method": "linear", "from_frame": fa, "to_frame": fb,
                                              "reason": "no_detection" if fi in processed else "frame_not_processed"}})
        out_segments.append({"segment_id": sid, "first_frame": pts[0]["frame_index"], "last_frame": pts[-1]["frame_index"],
                             "n_points": len(pts), "n_detected": sum(1 for p in pts if p["kind"] == "detected"),
                             "n_manual": sum(1 for p in pts if p["kind"] == "manual_label"),
                             "n_interpolated": sum(1 for p in pts if p["kind"] == "interpolated"), "points": pts})
    return {
        "schema_version": TRAJECTORY_SCHEMA_VERSION, "kind": "ball_trajectory",
        "video_id": ball_raw["video"]["video_id"], "video_sha256": ball_raw["video"]["sha256"], "source_run_id": ball_raw["run"]["run_id"],
        "params": {"backend": backend, "min_score": min_score, "max_gap_frames": max_gap_frames, "max_step_px": max_step_px,
                   "labels_used": labels is not None, "foot_filter": foot_points is not None},
        "point_kinds": {"detected": "top candidate (or a lower-ranked one, see rejected) from ball_raw.json, unverified",
                        "manual_label": "human label from the labels file", "interpolated": "linear in image space between two observed points; NOT observed"},
        "limitations": "image-space linking only; bounces and hits are not modelled, so interpolation across one is wrong by construction; "
                       "the foot filter (if on) also removes a real ball that is next to the target's feet",
        "n_segments": len(out_segments), "segments": out_segments, "rejected": rejected,
    }
