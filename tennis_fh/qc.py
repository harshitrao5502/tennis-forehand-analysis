import numpy as np

from .appearance import similarity
from .geometry import center, height
from .keypoints import BODY_GROUPS


def _segments(flags, frame_indices, fps):
    segs, start, prev = [], None, None
    for fi, flag in zip(frame_indices, flags):
        if start is not None and prev is not None and fi - prev > max(1, round(fps * .2)):
            segs.append((start, prev))
            start = None
        if flag and start is None:
            start = fi
        if not flag and start is not None:
            segs.append((start, prev))
            start = None
        prev = fi
    if start is not None:
        segs.append((start, prev))
    return [
        {"start_frame": int(a), "end_frame": int(b), "start_s": round(a / fps, 3), "end_s": round(b / fps, 3), "n_frames": int(b - a + 1)}
        for a, b in segs
    ]


def _overlap_fraction(box, region):
    ix = max(0.0, min(box[2], region[2]) - max(box[0], region[0]))
    iy = max(0.0, min(box[3], region[3]) - max(box[1], region[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return float(ix * iy / area) if area > 0 else 0.0


def compute_frame_flags(frames, ref_hist, chain, cfg_qc, image_size, graphics_regions=()):
    w, h = image_size
    relink_frames = {link["first_frame"] for link in chain if link["link"] == "relinked"}
    prev = None
    for f in frames:
        flags = []
        t = f["target"]
        if t is None:
            flags.append("target_missing")
            if f.get("player_identity", {}).get("status") not in {None, "not_visible"}:
                flags.append("identity_uncertain")
            f["_qc_flags"] = flags
            f["_appearance_similarity"] = None
            f["_graphic_overlap"] = None
            continue
        box = t["bbox_xyxy"]
        bh = height(box)
        if bh < cfg_qc["min_reliable_box_height_px"]:
            flags.append("target_too_small")
        if box[0] <= 1 or box[1] <= 1 or box[2] >= w - 2 or box[3] >= h - 2:
            flags.append("box_at_frame_edge")
        g_over = max([_overlap_fraction(box, g["bbox_xyxy"]) for g in graphics_regions] or [0.0])
        f["_graphic_overlap"] = g_over
        if g_over >= cfg_qc["graphic_overlap_min_fraction"]:
            flags.append("occluded_by_broadcast_graphic")
        if any(o["iou"] >= cfg_qc["occlusion_iou_threshold"] for o in f["overlapping_detections"]):
            flags.append("possible_occlusion_overlap")
        pose = f.get("pose")
        if f.get("pose_status") == "skipped_sampling":
            flags.append("pose_not_sampled")
        if pose is not None:
            scores = np.array([k[2] for k in pose["keypoints"]])
            if np.mean(scores < cfg_qc["missing_score_threshold"]) > cfg_qc["occlusion_low_conf_fraction"]:
                flags.append("possible_occlusion_low_confidence")
        sim = similarity(ref_hist, f.get("_hist"))
        f["_appearance_similarity"] = sim
        if sim is not None and sim < cfg_qc["appearance_drop_threshold"]:
            flags.append("possible_identity_switch_appearance")
        if f["frame_index"] in relink_frames:
            flags.append("possible_identity_switch_relink")
        if prev is not None and prev["target"] is not None:
            pb = prev["target"]["bbox_xyxy"]
            gap = max(1, f["frame_index"] - prev["frame_index"])
            jump = np.linalg.norm(center(box) - center(pb)) / max(1.0, height(pb)) / gap
            size_change = abs(bh - height(pb)) / max(1.0, height(pb))
            if jump > cfg_qc["jump_ratio"]:
                flags.append("possible_identity_switch_jump")
            if size_change > cfg_qc["size_change_ratio"]:
                flags.append("abrupt_box_size_change")
        f["_qc_flags"] = flags
        prev = f
    return frames


def build_qc_report(frames, chain, keypoint_names, cfg_qc, fps, pose_ran, pose_status_reason=None):
    n = len(frames)
    idx = [f["frame_index"] for f in frames]
    present = [f["target"] is not None for f in frames]
    flag_counts = {}
    for f in frames:
        for fl in f["_qc_flags"]:
            flag_counts[fl] = flag_counts.get(fl, 0) + 1
    heights = np.array([height(f["target"]["bbox_xyxy"]) for f in frames if f["target"] is not None])
    report = {
        "frames_processed": n,
        "frames_with_target": int(sum(present)),
        "frames_without_target": int(n - sum(present)),
        "target_presence_rate": round(sum(present) / n, 4) if n else None,
        "flag_counts": dict(sorted(flag_counts.items())),
        "flag_rates": {k: round(v / n, 4) for k, v in sorted(flag_counts.items())} if n else {},
        "tracking": {
            "target_chain": chain,
            "n_track_segments": len(chain),
            "relink_events": [c for c in chain if c["link"] == "relinked"],
            "gaps": _segments([not p for p in present], idx, fps),
        },
        "target_size_px": None if heights.size == 0 else {
            "min": round(float(heights.min()), 1),
            "median": round(float(np.median(heights)), 1),
            "max": round(float(heights.max()), 1),
            "frames_below_reliable_threshold": int((heights < cfg_qc["min_reliable_box_height_px"]).sum()),
            "reliable_threshold_px": cfg_qc["min_reliable_box_height_px"],
        },
        "identity_review": {
            "frames_flagged": [
                {"frame_index": f["frame_index"], "timestamp_s": f["timestamp_s"], "flags": [x for x in f["_qc_flags"] if "identity" in x or x == "abrupt_box_size_change"],
                 "appearance_similarity": None if f["_appearance_similarity"] is None else round(f["_appearance_similarity"], 3)}
                for f in frames if any("identity" in x or x == "abrupt_box_size_change" for x in f["_qc_flags"])
            ],
        },
        "pose": {"status": "estimated" if pose_ran else "not_run", "reason": pose_status_reason},
        "thresholds": cfg_qc,
    }
    sims = [f["_appearance_similarity"] for f in frames if f["_appearance_similarity"] is not None]
    report["identity_review"]["appearance_similarity"] = None if not sims else {
        "min": round(float(np.min(sims)), 3), "p05": round(float(np.percentile(sims, 5)), 3), "median": round(float(np.median(sims)), 3)
    }
    occl = [{"frame_index": f["frame_index"], "timestamp_s": f["timestamp_s"], "box_fraction_covered": round(f["_graphic_overlap"], 3)}
            for f in frames if "occluded_by_broadcast_graphic" in f["_qc_flags"]]
    report["broadcast_graphic_occlusion"] = {
        "n_frames": len(occl),
        "segments": _segments(["occluded_by_broadcast_graphic" in f["_qc_flags"] for f in frames], idx, fps),
        "max_box_fraction_covered": max([o["box_fraction_covered"] for o in occl], default=None),
    }
    blocking = {"target_missing", "occluded_by_broadcast_graphic", "target_too_small", "possible_identity_switch_jump", "possible_identity_switch_appearance",
                "possible_identity_switch_relink", "possible_occlusion_low_confidence", "pose_not_sampled"}
    usable = [not (set(f["_qc_flags"]) & blocking) for f in frames]
    report["usable_segments"] = [s for s in _segments(usable, idx, fps) if s["n_frames"] >= 10]
    report["usable_segments_criteria"] = {"excluded_flags": sorted(blocking), "min_length_frames": 10}
    if pose_ran:
        report["pose"].update(_pose_stats(frames, keypoint_names, cfg_qc))
    return report


def _pose_stats(frames, names, cfg_qc):
    posed = [f for f in frames if f.get("pose") is not None]
    if not posed:
        return {"frames_with_pose": 0}
    s = np.array([[k[2] for k in f["pose"]["keypoints"]] for f in posed])
    xy = np.array([[k[:2] for k in f["pose"]["keypoints"]] for f in posed])
    hs = np.array([height(f["target"]["bbox_xyxy"]) for f in posed])
    fi = np.array([f["frame_index"] for f in posed])
    miss = s < cfg_qc["missing_score_threshold"]
    low = (s >= cfg_qc["missing_score_threshold"]) & (s < cfg_qc["low_score_threshold"])
    consec = np.diff(fi) == 1
    good = (s[1:] >= cfg_qc["low_score_threshold"]) & (s[:-1] >= cfg_qc["low_score_threshold"]) & consec[:, None]
    disp = np.linalg.norm(xy[1:] - xy[:-1], axis=2) / hs[:-1, None]
    per_joint = {}
    for j, name in enumerate(names):
        d = disp[good[:, j], j]
        per_joint[name] = {
            "missing_rate": round(float(miss[:, j].mean()), 4),
            "low_confidence_rate": round(float(low[:, j].mean()), 4),
            "median_score": round(float(np.median(s[:, j])), 3),
            "median_frame_displacement_box_heights": None if d.size == 0 else round(float(np.median(d)), 4),
            "p95_frame_displacement_box_heights": None if d.size == 0 else round(float(np.percentile(d, 95)), 4),
        }
    groups = {}
    for g, members in BODY_GROUPS.items():
        cols = [names.index(m) for m in members if m in names]
        if cols:
            groups[g] = {"missing_rate": round(float(miss[:, cols].mean()), 4), "low_confidence_rate": round(float(low[:, cols].mean()), 4)}
    return {
        "frames_with_pose": len(posed),
        "per_joint": per_joint,
        "per_body_group": groups,
        "worst_joints_by_missing_rate": sorted(per_joint, key=lambda k: -per_joint[k]["missing_rate"])[:6],
        "jitter_note": "displacement includes real motion; compare joints within a run rather than reading it as pure noise",
    }
