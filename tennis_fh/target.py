from collections import defaultdict

import numpy as np

from .appearance import similarity
from .geometry import center, height, iou


def summarise_tracks(frames):
    tracks = defaultdict(lambda: {"frames": [], "boxes": [], "hists": []})
    for f in frames:
        for d in f["detections"]:
            t = tracks[d["track_id"]]
            t["frames"].append(f["frame_index"])
            t["boxes"].append(d["bbox_xyxy"])
            t["hists"].append(d.get("_hist"))
    out = {}
    for tid, t in tracks.items():
        boxes = np.array(t["boxes"], dtype=np.float32)
        hs = boxes[:, 3] - boxes[:, 1]
        centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
        motion = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()) if len(centers) > 1 else 0.0
        out[tid] = {
            "track_id": tid,
            "first_frame": t["frames"][0],
            "last_frame": t["frames"][-1],
            "n_frames": len(t["frames"]),
            "median_height_px": float(np.median(hs)),
            "median_foot_y": float(np.median(boxes[:, 3])),
            "total_motion_px": motion,
            "frames": t["frames"],
            "boxes": boxes,
            "hists": t["hists"],
        }
    return out


def _reference_hist(track, n=15):
    hs = [h for h in track["hists"][:n] if h is not None]
    return np.mean(hs, axis=0).astype(np.float32) if hs else None


def select_seed_track(tracks, frames, cfg_target, frame_height):
    mode = cfg_target["mode"]
    if mode == "track_id":
        tid = int(cfg_target["track_id"])
        if tid not in tracks:
            raise ValueError(f"track_id {tid} does not exist in this run")
        return tid, {"mode": mode, "reason": "user_specified_track_id"}
    if mode == "seed_box":
        sf = int(cfg_target["seed_frame"])
        seed = cfg_target["seed_box"]
        best, best_iou = None, 0.0
        for f in frames:
            if f["frame_index"] == sf:
                for d in f["detections"]:
                    ov = iou(seed, d["bbox_xyxy"])
                    if ov > best_iou:
                        best, best_iou = d["track_id"], ov
        if best is None or best_iou < 0.3:
            raise ValueError(f"No detection at frame {sf} overlaps seed_box with IoU >= 0.3")
        return best, {"mode": mode, "reason": "seed_box_match", "seed_iou": round(best_iou, 3)}
    window_end = frames[0]["frame_index"] + cfg_target["selection_window_frames"] if frames else 0
    eligible = [t for t in tracks.values() if t["first_frame"] <= window_end and t["n_frames"] >= 5]
    if not eligible:
        raise ValueError("No track is present long enough in the selection window to choose a target")
    moving = [t for t in eligible if t["total_motion_px"] / max(1, t["n_frames"]) > 0.02 * t["median_height_px"]] or eligible
    if mode == "near":
        lower = [t for t in moving if t["median_foot_y"] > 0.5 * frame_height] or moving
        chosen = max(lower, key=lambda t: t["median_height_px"] * min(1.0, t["n_frames"] / 30))
    else:
        upper = [t for t in moving if t["median_foot_y"] <= 0.5 * frame_height] or moving
        chosen = max(upper, key=lambda t: t["total_motion_px"])
    reason = {
        "mode": mode,
        "reason": "largest_moving_track_in_lower_half" if mode == "near" else "most_moving_track_in_upper_half",
        "candidates_considered": len(eligible),
        "requires_manual_confirmation": True,
    }
    return chosen["track_id"], reason


def build_target_chain(tracks, seed_id, cfg_target):
    chain = [{"track_id": seed_id, "link": "seed", "evidence": None}]
    current = tracks[seed_id]
    ref_hist = _reference_hist(current)
    used = {seed_id}
    lo, hi = cfg_target["relink_size_ratio_range"]
    while True:
        last_f = current["last_frame"]
        last_box = current["boxes"][-1]
        last_h = max(1.0, height(last_box))
        best, best_score, best_ev = None, -1.0, None
        for t in tracks.values():
            if t["track_id"] in used or t["first_frame"] <= last_f:
                continue
            gap = t["first_frame"] - last_f
            if gap > cfg_target["relink_max_gap_frames"]:
                continue
            first_box = t["boxes"][0]
            dist = float(np.linalg.norm(center(first_box) - center(last_box)) / last_h)
            size_ratio = height(first_box) / last_h
            sim = similarity(ref_hist, _reference_hist(t))
            if dist > cfg_target["relink_max_distance_ratio"] or not (lo <= size_ratio <= hi):
                continue
            if sim is not None and sim < cfg_target["relink_min_appearance_similarity"]:
                continue
            score = (sim if sim is not None else 0.5) - 0.2 * dist - 0.01 * gap
            if score > best_score:
                best, best_score = t, score
                best_ev = {
                    "gap_frames": int(gap),
                    "center_distance_box_heights": round(dist, 3),
                    "size_ratio": round(float(size_ratio), 3),
                    "appearance_similarity": None if sim is None else round(sim, 3),
                }
        if best is None:
            break
        chain.append({"track_id": best["track_id"], "link": "relinked", "evidence": best_ev})
        used.add(best["track_id"])
        current = best
    for link in chain:
        t = tracks[link["track_id"]]
        link["first_frame"] = int(t["first_frame"])
        link["last_frame"] = int(t["last_frame"])
        link["n_frames"] = int(t["n_frames"])
    return chain, ref_hist
