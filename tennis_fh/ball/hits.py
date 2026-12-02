"""Candidate hit intervals for manual review, from a ball trajectory plus the target's wrist keypoints.

A candidate says "the ball changed direction (or disappeared) close to the target's wrist between frames a and b".
It never names a contact frame: at 30 fps the ball moves roughly a metre between frames, contact lasts milliseconds,
and 2D proximity says nothing about depth. A bounce near the player can produce the same signature.
"""
import math

HITS_SCHEMA_VERSION = "0.1.0"
DIRECTION_BASELINE_POINTS = 2  # compare motion over 2 points either side; 1-frame steps of a slow ball are mostly jitter
MIN_MOTION_PX = 8              # ignore direction changes when the ball barely moves in the image
MIN_APPROACH_POINTS = 3        # a track gap only counts after the ball was tracked for at least this many points
MAX_GAP_FRAMES = 10
MERGE_WITHIN_FRAMES = 3
NO_CONTACT_FRAME = ("contact_frame is always null: frames are 33 ms apart, contact lasts a few ms and lies between frames, and image-space "
                    "proximity of ball and wrist does not establish 3D contact")


def _angle(v1, v2):
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    c = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(c))


def _wrist_evidence(point, pose_frame, names, min_wrist_score):
    if pose_frame is None or pose_frame.get("pose") is None or pose_frame.get("target") is None:
        return None
    box = pose_frame["target"]["bbox_xyxy"]
    bh = max(1.0, box[3] - box[1])
    best = None
    for side in ("right_wrist", "left_wrist"):
        x, y, s = pose_frame["pose"]["keypoints"][names.index(side)]
        d = math.hypot(point["x"] - x, point["y"] - y) / bh
        if s >= min_wrist_score and (best is None or d < best["distance_box_heights"]):
            best = {"wrist": side, "distance_box_heights": round(d, 3), "wrist_score": s}
    if best is not None:
        best["ball_height_in_box"] = round((point["y"] - box[1]) / bh, 3)
    return best


def find_hit_candidates(trajectory, pose_raw, windows, near_wrist_box_heights=0.75, min_direction_change_deg=60, min_wrist_score=0.3):
    if trajectory["video_sha256"] != pose_raw["video"]["sha256"]:
        raise ValueError("trajectory and pose_raw.json come from different videos (SHA-256 mismatch)")
    names = pose_raw["keypoint_schema"]["names"]
    pose_by = {f["frame_index"]: f for f in pose_raw["frames"]}
    fps = pose_raw["video"]["fps"]
    raw = []

    def near(p):
        ev = _wrist_evidence(p, pose_by.get(p["frame_index"]), names, min_wrist_score)
        return ev if ev is not None and ev["distance_box_heights"] <= near_wrist_box_heights else None

    segs = trajectory["segments"]
    k = DIRECTION_BASELINE_POINTS
    for seg in segs:
        pts = seg["points"]
        for i in range(k, len(pts) - k):
            a, p, b = pts[i - k], pts[i], pts[i + k]
            v_in, v_out = (p["x"] - a["x"], p["y"] - a["y"]), (b["x"] - p["x"], b["y"] - p["y"])
            if min(math.hypot(*v_in), math.hypot(*v_out)) < MIN_MOTION_PX:
                continue
            ang = _angle(v_in, v_out)
            if ang is None or ang < min_direction_change_deg:
                continue
            ev = near(p) or near(a) or near(b)
            if ev is None:
                continue
            raw.append({"kind": "direction_change_near_wrist", "frame_interval": [a["frame_index"], b["frame_index"]],
                        "direction_change_deg": round(ang, 1), "wrist": ev, "point_kinds": [q["kind"] for q in pts[i - k:i + k + 1]]})
    for j, s1 in enumerate(segs):
        if s1["n_points"] < MIN_APPROACH_POINTS:
            continue
        end = s1["points"][-1]
        nxt = segs[j + 1]["points"][0] if j + 1 < len(segs) else None
        ev = near(end) or (near(nxt) if nxt is not None and nxt["frame_index"] - end["frame_index"] <= MAX_GAP_FRAMES else None)
        if ev is None:
            continue
        if nxt is not None and nxt["frame_index"] - end["frame_index"] <= MAX_GAP_FRAMES:
            raw.append({"kind": "track_gap_near_wrist", "frame_interval": [end["frame_index"], nxt["frame_index"]],
                        "direction_change_deg": None, "wrist": ev, "point_kinds": [end["kind"], nxt["kind"]]})
        else:
            raw.append({"kind": "track_ends_near_wrist", "frame_interval": [end["frame_index"], end["frame_index"] + MAX_GAP_FRAMES],
                        "direction_change_deg": None, "wrist": ev, "point_kinds": [end["kind"]]})

    raw.sort(key=lambda c: c["frame_interval"][0])
    merged = []
    for c in raw:
        if merged and c["frame_interval"][0] <= merged[-1]["frame_interval"][1] + MERGE_WITHIN_FRAMES:
            m = merged[-1]
            m["frame_interval"][1] = max(m["frame_interval"][1], c["frame_interval"][1])
            m["evidence"].append(c)
        else:
            merged.append({"frame_interval": list(c["frame_interval"]), "evidence": [c]})

    out = []
    for k, m in enumerate(merged):
        a, b = m["frame_interval"]
        wid = next((w["id"] for w in windows if not (b < w["frames"][0] or a > w["frames"][1])), None)
        kinds = [pk for e in m["evidence"] for pk in e["point_kinds"]]
        low = [e for e in m["evidence"] if e["wrist"]["ball_height_in_box"] > 0.85]
        out.append({
            "event_id": f"hit_cand_{k:03d}",
            "status": "candidate_unverified",
            "frame_interval": [a, b],
            "time_interval_s": [round(a / fps, 3), round(b / fps, 3)],
            "contact_frame": None,
            "overlaps_window": wid,
            "min_wrist_distance_box_heights": min(e["wrist"]["distance_box_heights"] for e in m["evidence"]),
            "relies_on_interpolated_points": "interpolated" in kinds,
            "possible_bounce": bool(low),
            "evidence": m["evidence"],
        })
    win_status = []
    for w in windows:
        n = sum(1 for c in out if c["overlaps_window"] == w["id"])
        cover = sum(1 for s in segs for p in s["points"] if w["frames"][0] <= p["frame_index"] <= w["frames"][1] and p["kind"] != "interpolated")
        win_status.append({"window_id": w["id"], "frames": w["frames"], "n_candidates": n, "observed_ball_points": cover,
                           "status": "has_candidates" if n else ("no_ball_points" if cover == 0 else "no_evidence_found")})
    return {
        "schema_version": HITS_SCHEMA_VERSION, "kind": "hit_candidates",
        "video_id": pose_raw["video"]["video_id"], "video_sha256": pose_raw["video"]["sha256"],
        "sources": {"trajectory_run_id": trajectory["source_run_id"], "trajectory_params": trajectory["params"], "pose_run_id": pose_raw["run"]["run_id"]},
        "params": {"near_wrist_box_heights": near_wrist_box_heights, "min_direction_change_deg": min_direction_change_deg, "min_wrist_score": min_wrist_score},
        "contact_frame_policy": NO_CONTACT_FRAME,
        "definitions": {
            "direction_change_near_wrist": "image-space ball direction turns by at least min_direction_change_deg at a point within near_wrist_box_heights of a target wrist",
            "direction_change_baseline": f"direction compared over {DIRECTION_BASELINE_POINTS} points either side; skipped when the ball moves < {MIN_MOTION_PX} px",
            "track_gap_near_wrist": f"a track of >= {MIN_APPROACH_POINTS} points ends next to a target wrist and restarts within {MAX_GAP_FRAMES} frames (ball often blurred or hidden at the racket)",
            "track_ends_near_wrist": f"a track of >= {MIN_APPROACH_POINTS} points ends next to a target wrist with no restart within {MAX_GAP_FRAMES} frames; the interval end is a fixed horizon, not an observation",
            "possible_bounce": "the ball was in the bottom 15% of the target box; a bounce near the feet can look like a hit",
            "ball_height_in_box": "0 = top of target box, 1 = bottom",
        },
        "n_candidates": len(out),
        "candidates": out,
        "windows": win_status,
        "manual_review_status": "pending",
    }
