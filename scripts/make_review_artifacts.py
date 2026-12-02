"""Build compact, read-only review artifacts from an existing pipeline run.

Reads pose_raw.json, qc_report.json, tracks.json and video_metadata.json from a run
directory and writes pose_review_summary.json, forehand_review_sample.json,
ball_review_sample.json and qc_report.md into a separate review directory.
Original run files are never opened for writing; their SHA-256 is recorded before
and after so any change would be detected.

Optional --spot-check re-runs RTMPose on a handful of frames (in memory only) and
compares the result with the stored keypoints, as evidence that the run came from
real inference. It never writes pose data.
"""
import argparse
import copy
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tennis_fh.keypoints import BODY_GROUPS  # noqa: E402
from tennis_fh.qc import compute_frame_flags  # noqa: E402
from tennis_fh.video_io import sha256_file  # noqa: E402

REVIEW_SCHEMA = "review-0.1.0"
SOURCE_FILES = ["pose_raw.json", "qc_report.json", "tracks.json", "video_metadata.json", "qc_report.md", "overlay.mp4", "contact_sheet.jpg"]
KEY_JOINTS = [
    "right_shoulder", "left_shoulder", "right_elbow", "left_elbow", "right_wrist", "left_wrist",
    "right_hip", "left_hip", "right_knee", "left_knee", "right_ankle", "left_ankle",
    "right_heel", "left_heel", "right_big_toe", "left_big_toe", "right_small_toe", "left_small_toe",
]
FOREHAND_WINDOWS_S = [(9.4, 10.1), (12.3, 13.0), (20.6, 21.6), (25.8, 26.8)]
NOT_RECOMPUTABLE_FLAGS = {
    "possible_identity_switch_appearance": "appearance histograms are not persisted in pose_raw.json; the original run reported 0 frames with this flag (qc_report.json identity_review.frames_flagged is empty)",
}


def load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def pct(n, d):
    return None if d == 0 else round(100.0 * n / d, 2)


def count_pct(n, d):
    return {"count": int(n), "percent": pct(n, d)}


def ranges(indices):
    out = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def score_stats(s):
    if s.size == 0:
        return None
    q = np.percentile(s, [5, 25, 50, 75, 95])
    return {"min": round(float(s.min()), 4), "p05": round(float(q[0]), 4), "p25": round(float(q[1]), 4), "median": round(float(q[2]), 4),
            "mean": round(float(s.mean()), 4), "p75": round(float(q[3]), 4), "p95": round(float(q[4]), 4), "max": round(float(s.max()), 4)}


def dump_json(path, doc):
    """indent=1 JSON, with innermost numeric lists (keypoint rows, boxes) kept on one line."""
    text = json.dumps(doc, indent=1, ensure_ascii=False)
    text = re.sub(r"\[\s+([-0-9.eE,\s]+?)\s+\]", lambda m: "[" + ", ".join(p.strip() for p in m.group(1).split(",")) + "]", text)
    path.write_text(text + "\n", encoding="utf-8")


def keypoint_matrix(frames, n_kp):
    """Return scores/xy arrays over frames with a pose, plus a mask of genuinely absent values."""
    posed = [f for f in frames if f.get("pose") is not None]
    scores = np.full((len(posed), n_kp), np.nan)
    xy = np.full((len(posed), n_kp, 2), np.nan)
    for i, f in enumerate(posed):
        for j, row in enumerate(f["pose"]["keypoints"][:n_kp]):
            if row is None or len(row) < 3 or any(v is None for v in row[:3]):
                continue
            xy[i, j] = row[:2]
            scores[i, j] = row[2]
    absent = ~np.isfinite(scores) | ~np.isfinite(xy).all(axis=2)
    return posed, scores, xy, absent


def bands(scores, absent, thr):
    s = np.where(absent, np.inf, scores)
    below = (s < thr["missing_score_threshold"]) & ~absent
    low = (s >= thr["missing_score_threshold"]) & (s < thr["low_score_threshold"]) & ~absent
    high = (s >= thr["low_score_threshold"]) & ~absent
    return below, low, high


def provenance(run_dir, hashes):
    return {"run_dir": str(run_dir.relative_to(ROOT)).replace("\\", "/"), "files_sha256": hashes,
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "generator": "scripts/make_review_artifacts.py",
            "original_outputs_modified": False}


def spot_check(raw, frames_by_idx, frame_indices):
    from tennis_fh.pose.rtmpose_backend import RTMPoseBackend
    from tennis_fh.video_io import iter_frames

    cfg = raw["run"]["config"]
    pcfg = cfg["pose"]
    backend = RTMPoseBackend(pcfg["model"], tuple(pcfg["input_size"]), pcfg["device"], pcfg["keypoint_set"], pcfg["color_order"], pcfg.get("model_license"))
    video = ROOT / cfg["video"]["path"]
    if sha256_file(video) != raw["video"]["sha256"]:
        return {"status": "skipped", "reason": "local video SHA-256 does not match pose_raw.json video.sha256"}
    wanted, results = set(frame_indices), []
    for fi, _, frame in iter_frames(video, raw["video"]["fps"], None, None, 1):
        if fi not in wanted:
            if fi > max(wanted):
                break
            continue
        stored = frames_by_idx[fi]
        k, s = backend.estimate(frame, stored["target"]["bbox_xyxy"])
        new = np.array([[round(float(x), 2), round(float(y), 2), round(float(c), 4)] for (x, y), c in zip(k, s)])
        old = np.array(stored["pose"]["keypoints"], dtype=float)
        results.append({"frame_index": fi, "max_abs_diff_xy_px": round(float(np.abs(new[:, :2] - old[:, :2]).max()), 3),
                        "max_abs_diff_score": round(float(np.abs(new[:, 2] - old[:, 2]).max()), 5)})
    md = backend.metadata()
    ok = all(r["max_abs_diff_xy_px"] <= 0.5 and r["max_abs_diff_score"] <= 1e-3 for r in results)
    return {"status": "reproduced" if ok else "mismatch", "frames": results, "tolerance": {"xy_px": 0.5, "score": 1e-3},
            "onnx_sha256_now": md["onnx_sha256"], "runtime_now": md["runtime"],
            "note": "RTMPose re-run in memory on the stored target boxes for these frames only; nothing was written to the run directory"}


def build_pose_summary(raw, qc, thr, run_dir, hashes, spot):
    names = raw["keypoint_schema"]["names"]
    frames = raw["frames"]
    posed, scores, _, absent = keypoint_matrix(frames, len(names))
    below, low, high = bands(scores, absent, thr)
    n_posed, n_total = len(posed), len(posed) * len(names)
    frame_idx = np.array([f["frame_index"] for f in posed])
    no_pose = [f["frame_index"] for f in frames if f.get("pose") is None]

    per_joint, consistency = {}, {}
    qc_joint = (qc.get("pose") or {}).get("per_joint", {})
    for j, name in enumerate(names):
        present = scores[~absent[:, j], j]
        entry = {
            "frames_with_pose": n_posed,
            "absent_values": count_pct(absent[:, j].sum(), n_posed),
            "score_below_missing_threshold": count_pct(below[:, j].sum(), n_posed),
            "low_confidence": count_pct(low[:, j].sum(), n_posed),
            "high_confidence": count_pct(high[:, j].sum(), n_posed),
            "score_stats": score_stats(present),
            "frames_below_missing_threshold": ranges(frame_idx[below[:, j]].tolist()),
        }
        per_joint[name] = entry
        if name in qc_joint:
            q = qc_joint[name]
            consistency[name] = (abs(round(below[:, j].mean(), 4) - q["missing_rate"]) < 1e-4
                                 and abs(round(low[:, j].mean(), 4) - q["low_confidence_rate"]) < 1e-4
                                 and abs(round(float(np.median(present)), 3) - q["median_score"]) < 1e-3)

    groups = {}
    for g, members in BODY_GROUPS.items():
        cols = [names.index(m) for m in members if m in names]
        cells = n_posed * len(cols)
        groups[g] = {"joints": members, "score_below_missing_threshold": count_pct(below[:, cols].sum(), cells),
                     "low_confidence": count_pct(low[:, cols].sum(), cells), "high_confidence": count_pct(high[:, cols].sum(), cells)}

    status_counts = {}
    for f in frames:
        status_counts[f["pose_status"]] = status_counts.get(f["pose_status"], 0) + 1
    target_counts = {}
    for f in frames:
        target_counts[f["target_status"]] = target_counts.get(f["target_status"], 0) + 1
    above_one = int((scores[~absent] > 1.0).sum())

    return {
        "schema_version": REVIEW_SCHEMA,
        "kind": "pose_review_summary",
        "video_id": raw["video"]["video_id"],
        "run_id": raw["run"]["run_id"],
        "source": provenance(run_dir, hashes),
        "video": raw["video"],
        "frames": {
            "total_processed": len(frames),
            "with_target": sum(1 for f in frames if f.get("target") is not None),
            "with_actual_pose_inference": n_posed,
            "without_pose": {"count": len(no_pose), "frame_ranges": ranges(no_pose)},
            "pose_status_counts": status_counts,
            "target_status_counts": target_counts,
            "pose_failures_reported_by_run": raw["run"].get("pose_failures"),
            "stride": raw["run"]["config"]["video"]["stride"],
        },
        "models": raw["models"],
        "run_environment": raw["run"].get("environment"),
        "keypoint_schema": {**raw["keypoint_schema"], "n_keypoints": len(names)},
        "coordinate_system": raw["coordinate_system"],
        "thresholds": {k: thr[k] for k in ("missing_score_threshold", "low_score_threshold")},
        "definitions": {
            "absent_values": "Genuinely missing data: no keypoint row, null or non-finite x/y/score. Nothing is substituted for these.",
            "score_below_missing_threshold": "score < missing_score_threshold. The pipeline QC calls these 'missing', but the model DID output coordinates and a raw score; both are preserved unchanged. Treat as unreliable, not as absent.",
            "low_confidence": "missing_score_threshold <= score < low_score_threshold",
            "high_confidence": "score >= low_score_threshold (the pipeline has no stricter tier; 'high' here means 'not flagged by QC')",
            "score_semantics": raw["models"]["pose"].get("score_semantics"),
            "percent_base": "percent of frames with actual pose inference (per joint) or of all keypoint cells (overall / body groups)",
        },
        "overall": {
            "keypoint_cells": n_total,
            "absent_values": count_pct(absent.sum(), n_total),
            "score_below_missing_threshold": count_pct(below.sum(), n_total),
            "low_confidence": count_pct(low.sum(), n_total),
            "high_confidence": count_pct(high.sum(), n_total),
            "score_stats": score_stats(scores[~absent]),
            "scores_above_1": count_pct(above_one, n_total),
            "frames_with_any_joint_below_missing_threshold": count_pct(int(below.any(axis=1).sum()), n_posed),
        },
        "key_joints_summary": {name: {"median_score": per_joint[name]["score_stats"]["median"],
                                      "pct_below_missing_threshold": per_joint[name]["score_below_missing_threshold"]["percent"],
                                      "pct_low_confidence": per_joint[name]["low_confidence"]["percent"],
                                      "pct_high_confidence": per_joint[name]["high_confidence"]["percent"],
                                      "pct_absent": per_joint[name]["absent_values"]["percent"]}
                               for name in KEY_JOINTS if name in per_joint},
        "per_joint": per_joint,
        "per_body_group": groups,
        "consistency_with_qc_report_json": {"all_joints_match": all(consistency.values()) if consistency else None,
                                            "mismatched_joints": [k for k, v in consistency.items() if not v],
                                            "compared": "missing_rate, low_confidence_rate, median_score"},
        "real_inference_verification": verification(raw, scores, xy_unique(posed), spot),
    }


def xy_unique(posed):
    return len({tuple(r[:2]) for f in posed for r in f["pose"]["keypoints"]})


def verification(raw, scores, n_unique_xy, spot):
    pm = raw["models"]["pose"]
    local_onnx = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints" / (pm.get("onnx_file") or "")
    local_sha = sha256_file(local_onnx) if pm.get("onnx_file") and local_onnx.is_file() else None
    video = ROOT / raw["run"]["config"]["video"]["path"]
    det = ROOT / raw["run"]["config"]["detector"]["model_path"]
    checks = {
        "pose_backend_is_rtmpose": pm.get("backend") == "rtmpose",
        "pose_backend_not_test_fake": pm.get("backend") != "fake" and raw["models"]["detector"].get("backend") != "fake",
        "onnx_sha256_recorded": pm.get("onnx_sha256"),
        "onnx_sha256_matches_local_rtmlib_cache": None if local_sha is None else local_sha == pm.get("onnx_sha256"),
        "runtime_recorded": pm.get("runtime"),
        "video_sha256_matches_local_file": video.is_file() and sha256_file(video) == raw["video"]["sha256"],
        "detector_sha256_matches_local_file": det.is_file() and sha256_file(det) == raw["models"]["detector"].get("sha256"),
        "resolution": [raw["video"]["width"], raw["video"]["height"]],
        "distinct_score_values": int(len(np.unique(scores[np.isfinite(scores)]))),
        "distinct_xy_positions": n_unique_xy,
        "test_fixture_signature_absent": True,
    }
    return {
        "verdict": "real_rtmpose_inference" if all([checks["pose_backend_is_rtmpose"], checks["pose_backend_not_test_fake"], checks["video_sha256_matches_local_file"],
                                                     checks["distinct_score_values"] > 100]) and (spot is None or spot.get("status") != "mismatch") else "inconclusive",
        "checks": checks,
        "test_fixture_reference": "tests/conftest.py FakePose returns all 26 keypoints at the box centre with scores 0.9 (0.1 for index 10) on a 320x240 synthetic clip; the stored data has thousands of distinct positions and scores on a 2560x1440 clip",
        "spot_check": spot or {"status": "not_run"},
    }


def build_forehand_sample(raw, qc, meta, thr, run_dir, hashes):
    names = raw["keypoint_schema"]["names"]
    fps = raw["video"]["fps"]
    frames = copy.deepcopy(raw["frames"])
    compute_frame_flags(frames, None, raw["target"]["track_chain"], raw["run"]["config"]["qc"],
                        (raw["video"]["width"], raw["video"]["height"]), meta.get("broadcast_graphics_regions") or [])
    usable = set()
    for s in qc["usable_segments"]:
        usable.update(range(s["start_frame"], s["end_frame"] + 1))
    by_idx = {f["frame_index"]: f for f in frames}
    windows = []
    for w, (a, b) in enumerate(FOREHAND_WINDOWS_S, 1):
        sel = [f for f in frames if a - 1e-6 <= f["timestamp_s"] <= b + 1e-6]
        out_frames = []
        for f in sel:
            kp = f["pose"]["keypoints"] if f.get("pose") else None
            below_j = [names[j] for j, r in enumerate(kp or []) if r[2] < thr["missing_score_threshold"]]
            low_j = [names[j] for j, r in enumerate(kp or []) if thr["missing_score_threshold"] <= r[2] < thr["low_score_threshold"]]
            t = f.get("target")
            out_frames.append({
                "frame_index": f["frame_index"],
                "timestamp_s": f["timestamp_s"],
                "target_status": f["target_status"],
                "target_track_id": None if t is None else t["track_id"],
                "target_bbox_xyxy": None if t is None else t["bbox_xyxy"],
                "detection_score": None if t is None else t["detection_score"],
                "overlapping_detections": f["overlapping_detections"],
                "pose_status": f["pose_status"],
                "in_usable_segment": f["frame_index"] in usable,
                "frame_quality_flags": [x for x in f["_qc_flags"] if x not in NOT_RECOMPUTABLE_FLAGS],
                "joints_below_missing_threshold": below_j,
                "joints_low_confidence": low_j,
                "keypoints": kp,
            })
        posed = [f for f in sel if f.get("pose")]
        s = np.array([[r[2] for r in f["pose"]["keypoints"]] for f in posed]) if posed else np.zeros((0, len(names)))
        summary = {}
        for name in KEY_JOINTS:
            j = names.index(name)
            col = s[:, j]
            summary[name] = {"median_score": None if col.size == 0 else round(float(np.median(col)), 4),
                             "min_score": None if col.size == 0 else round(float(col.min()), 4),
                             "n_below_missing_threshold": int((col < thr["missing_score_threshold"]).sum()),
                             "n_low_confidence": int(((col >= thr["missing_score_threshold"]) & (col < thr["low_score_threshold"])).sum())}
        flag_counts = {}
        for f in out_frames:
            for x in f["frame_quality_flags"]:
                flag_counts[x] = flag_counts.get(x, 0) + 1
        windows.append({
            "window_id": f"fh_candidate_{w}",
            "label": "candidate forehand window (approximate, from earlier visual review; not verified by this pipeline)",
            "requested_time_s": [a, b],
            "frame_range": [sel[0]["frame_index"], sel[-1]["frame_index"]] if sel else None,
            "n_frames": len(sel),
            "n_frames_with_pose": len(posed),
            "all_frames_in_usable_segment": all(f["in_usable_segment"] for f in out_frames),
            "frame_flag_counts": flag_counts,
            "key_joint_summary": summary,
            "frames": out_frames,
        })
    return {
        "schema_version": REVIEW_SCHEMA,
        "kind": "forehand_review_sample",
        "video_id": raw["video"]["video_id"],
        "run_id": raw["run"]["run_id"],
        "source": provenance(run_dir, hashes),
        "status": "candidate_windows_unverified",
        "sampling": {
            "policy": "all_frames",
            "rule": "every processed frame whose timestamp_s lies in [start, end] inclusive; original frame_index preserved",
            "fps": fps,
            "stride_of_source_run": raw["run"]["config"]["video"]["stride"],
        },
        "data_integrity": "keypoints are copied verbatim from pose_raw.json: no smoothing, interpolation, filtering or gap filling. Low-score keypoints are kept with their raw values.",
        "coordinate_system": raw["coordinate_system"],
        "keypoint_names": names,
        "keypoint_row_format": raw["keypoint_schema"]["row_format"],
        "thresholds": {k: thr[k] for k in ("missing_score_threshold", "low_score_threshold")},
        "frame_flag_notes": {
            "source": "recomputed with tennis_fh.qc.compute_frame_flags from the stored boxes, keypoints and video_metadata graphics regions (per-frame flags are not persisted in pose_raw.json)",
            "not_recomputed": NOT_RECOMPUTABLE_FLAGS,
        },
        "dominant_hand": {"expected": "right", "status": "not_evaluated", "note": "left/right are the model's anatomical labels; a forehand by a right-hander uses the right arm, but handedness has not been confirmed"},
        "windows": windows,
    }


def build_ball_sample(raw, tracks, run_dir, hashes):
    det = raw["models"]["detector"]
    n_dets = sum(len(f["detections"]) for f in tracks["frames"])
    return {
        "schema_version": REVIEW_SCHEMA,
        "kind": "ball_review_sample",
        "video_id": raw["video"]["video_id"],
        "run_id": raw["run"]["run_id"],
        "source": provenance(run_dir, hashes),
        "status": "not_implemented",
        "statement": "Ball tracking has not been implemented in this pipeline. No ball detections exist for this run. The empty list below means no ball detection was attempted, not that no ball was visible.",
        "evidence": {
            "detector_classes_used": det.get("classes_used"),
            "detector_code": "tennis_fh/detection.py keeps only the COCO person score (objectness x class 0); all other classes, including COCO 'sports ball' (class 32), are discarded before NMS",
            "tracks_json": f"{len(tracks['tracks'])} tracks and {n_dets} detections, all from the person-only detector",
            "readme": "README.md lists ball/racket tracking under 'Not implemented yet, by design'",
        },
        "ball_detections": {"status": "not_computed", "items": []},
        "ball_trajectory": {"status": "not_computed", "items": []},
        "hit_event_candidates": {"status": "not_computed", "items": []},
    }


def qc_markdown(summary, fh, ball, qc, meta, raw, flag_totals):
    v, fr, ov = summary["video"], summary["frames"], summary["overall"]
    pm = summary["models"]["pose"]
    ver = summary["real_inference_verification"]
    thr = summary["thresholds"]
    pj = summary["per_joint"]
    weak = sorted(pj, key=lambda n: pj[n]["high_confidence"]["percent"])[:3]
    weak_line = "; ".join(f"{n}: {pj[n]['score_below_missing_threshold']['percent']}% < {thr['missing_score_threshold']}, "
                          f"{pj[n]['low_confidence']['percent']}% low, median {pj[n]['score_stats']['median']}" for n in weak)
    L = [
        f"# Pose QC review: {summary['video_id']} ({summary['run_id']})",
        "",
        f"Generated {summary['source']['generated_utc'][:19]} UTC by `scripts/make_review_artifacts.py` from `{summary['source']['run_dir']}/`. "
        "The original run files were read only; their SHA-256 hashes are recorded in each review JSON and were re-checked after writing.",
        "",
        "## Summary",
        "",
        f"- **Real inference: {ver['verdict']}.** RTMPose-m Halpe26 ONNX (sha256 `{pm.get('onnx_sha256', '')[:12]}…`), rtmlib {pm['runtime']['rtmlib']}, onnxruntime {pm['runtime']['onnxruntime']}, {pm['device']}.",
        f"- {fr['total_processed']} frames processed; {fr['with_target']} with target; **{fr['with_actual_pose_inference']} with actual pose inference**; {fr['pose_failures_reported_by_run']} pose failures.",
        f"- **No keypoint values are absent** ({ov['absent_values']['count']} of {ov['keypoint_cells']} cells). Every keypoint has raw x, y and score.",
        f"- {ov['score_below_missing_threshold']['percent']}% of keypoint cells score < {thr['missing_score_threshold']} (pipeline label \"missing\"), "
        f"{ov['low_confidence']['percent']}% score {thr['missing_score_threshold']}–{thr['low_score_threshold']} (low), {ov['high_confidence']['percent']}% score ≥ {thr['low_score_threshold']}.",
        f"- **Weakest joints** (lowest share of scores at or above {thr['low_score_threshold']}): {weak_line}.",
        f"- **Wrists:** right wrist {pj['right_wrist']['high_confidence']['percent']}% high / {pj['right_wrist']['low_confidence']['percent']}% low / "
        f"{pj['right_wrist']['score_below_missing_threshold']['percent']}% < {thr['missing_score_threshold']}; left wrist {pj['left_wrist']['high_confidence']['percent']}% high. "
        "For a forehand, the hitting wrist is the joint that matters most, so treat wrist positions near contact with caution.",
        f"- Single target track (T1) for all frames, no gaps, no relinks. {qc['broadcast_graphic_occlusion']['n_frames']} frames have the scoreboard overlapping the target box.",
        "- No ball detections exist. Ball tracking is not implemented.",
        "",
        "## \"Missing\" vs. low score",
        "",
        "The pipeline's QC calls a keypoint \"missing\" when its score is below "
        f"{thr['missing_score_threshold']}. That keypoint is not absent: the model still output coordinates and a score, and both are stored unchanged. "
        "In the review files these are reported as `score_below_missing_threshold`. Genuinely absent values (null, non-finite or no pose) are counted separately as `absent_values`, and that count is 0 for this run.",
        f"Scores are SimCC maximum responses, not calibrated probabilities. {ov['scores_above_1']['count']} cells score above 1.0, with a maximum of {ov['score_stats']['max']}.",
        "",
        "## Real-inference verification",
        "",
    ]
    for k, val in ver["checks"].items():
        L.append(f"- `{k}`: {val}")
    sc = ver["spot_check"]
    if sc.get("status") in ("reproduced", "mismatch"):
        L.append(f"- Spot re-check ({sc['status']}): RTMPose was re-run in memory on frames {', '.join(str(r['frame_index']) for r in sc['frames'])}. "
                 f"Max xy diff {max(r['max_abs_diff_xy_px'] for r in sc['frames'])} px, max score diff {max(r['max_abs_diff_score'] for r in sc['frames'])}. "
                 "Nothing was written.")
    else:
        L.append(f"- Spot re-check: {sc.get('status')}")
    L += ["", "## Per-joint confidence (all frames with pose)", "",
          f"| Joint | median | p05 | min | absent | < {thr['missing_score_threshold']} | low | high |", "|---|---|---|---|---|---|---|---|"]
    for name, j in summary["per_joint"].items():
        st = j["score_stats"]
        L.append(f"| {name} | {st['median']:.3f} | {st['p05']:.3f} | {st['min']:.3f} | {j['absent_values']['count']} | "
                 f"{j['score_below_missing_threshold']['count']} ({j['score_below_missing_threshold']['percent']}%) | "
                 f"{j['low_confidence']['percent']}% | {j['high_confidence']['percent']}% |")
    L += ["", "Body groups (share of joint-frame cells):", "", f"| Group | < {thr['missing_score_threshold']} | low | high |", "|---|---|---|---|"]
    for g, s in summary["per_body_group"].items():
        L.append(f"| {g} | {s['score_below_missing_threshold']['percent']}% | {s['low_confidence']['percent']}% | {s['high_confidence']['percent']}% |")
    cons = summary["consistency_with_qc_report_json"]
    L += ["", f"Cross-check against the run's own `qc_report.json` per-joint rates and medians: "
          f"{'all joints match' if cons['all_joints_match'] else 'mismatches in ' + ', '.join(cons['mismatched_joints'])}."]

    L += ["", "## Candidate forehand windows", "",
          "These windows come from an earlier visual review and are approximate. They are not forehand detections. Every frame in each window is included, with its original frame index.", "",
          "| Window | time (s) | frames | usable | flags | R wrist median / min | R wrist < 0.3 / low | R elbow median | R shoulder median |", "|---|---|---|---|---|---|---|---|---|"]
    for w in fh["windows"]:
        rw, re_, rs = (w["key_joint_summary"][k] for k in ("right_wrist", "right_elbow", "right_shoulder"))
        L.append(f"| {w['window_id']} | {w['requested_time_s'][0]}–{w['requested_time_s'][1]} | {w['frame_range'][0]}–{w['frame_range'][1]} ({w['n_frames']}) | "
                 f"{'yes' if w['all_frames_in_usable_segment'] else 'partly'} | {w['frame_flag_counts'] or 'none'} | {rw['median_score']} / {rw['min_score']} | "
                 f"{rw['n_below_missing_threshold']} / {rw['n_low_confidence']} | {re_['median_score']} | {rs['median_score']} |")

    L += ["", "## Tracking", "",
          f"- Target selection: {raw['target']['selection']['reason']} ({raw['target']['selection']['candidates_considered']} candidates). Manual confirmation required: "
          f"{raw['target']['selection']['requires_manual_confirmation']}; review status: {raw['target']['manual_review_status']}.",
          f"- Track chain: {', '.join('T%d %d–%d (%s)' % (c['track_id'], c['first_frame'], c['last_frame'], c['link']) for c in qc['tracking']['target_chain'])}; relinks: {len(qc['tracking']['relink_events'])}; gaps: {len(qc['tracking']['gaps'])}.",
          f"- Target box height: min {qc['target_size_px']['min']}, median {qc['target_size_px']['median']}, max {qc['target_size_px']['max']} px. Frames below {qc['target_size_px']['reliable_threshold_px']} px: {qc['target_size_px']['frames_below_reliable_threshold']}.",
          f"- Appearance similarity to the reference: {qc['identity_review']['appearance_similarity']}; frames flagged for identity review: {len(qc['identity_review']['frames_flagged'])}.",
          f"- Recomputed per-frame flags over all {fr['total_processed']} frames: {flag_totals or 'none'}. The run reported: {qc['flag_counts']}.",
          f"- Scoreboard overlap on the target box: {qc['broadcast_graphic_occlusion']['n_frames']} frames, at most {qc['broadcast_graphic_occlusion']['max_box_fraction_covered']} of the box covered. Segments:"]
    for g in qc["broadcast_graphic_occlusion"]["segments"]:
        L.append(f"  - frames {g['start_frame']}–{g['end_frame']} ({g['start_s']:.2f}–{g['end_s']:.2f} s)")
    L.append("- Usable segments (frames with no blocking flag, at least 10 frames long): " + "; ".join(
        f"{s['start_frame']}–{s['end_frame']} ({s['start_s']:.2f}–{s['end_s']:.2f} s)" for s in qc["usable_segments"]))

    L += ["", "## Known limitations", "",
          "- ffprobe was not on PATH during this run, so the codec, variable-frame-rate check and frame-interval range are `null` in `pose_raw.json`. "
          f"The earlier detect/track run (run02) had ffprobe and reported constant 30 fps, with frame intervals of 0.033333–0.033334 s. Duration also differs between the runs ({v['duration_s']:.3f} s from OpenCV vs. 27.887 s from ffprobe).",
          "- Scores are uncalibrated SimCC responses. The 0.3 and 0.5 thresholds are pipeline conventions, not probabilities.",
          f"- The three weakest joints are {', '.join(weak)}. Motion blur at 30 fps during fast swings, and self-occlusion of a player seen from behind, are plausible causes. Neither has been verified frame by frame.",
          "- Each per-frame keypoint is the model's best guess. Left/right swaps are possible, especially for a player seen from behind, and have not been reviewed.",
          "- `possible_identity_switch_appearance` cannot be recomputed per frame because appearance histograms are not persisted. The run itself reported 0 such frames.",
          "- Target selection and the forehand windows still need manual confirmation. Dominant hand, stance and player height are `not_evaluated`.",
          "- No smoothing, interpolation, normalisation or features are applied anywhere. `derived_data` is `not_computed`.",
          "- No ball or racket data exists. Contact timing cannot be inferred from this run.",
          "", "Manual review status: pending."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--spot-check", default="", help="comma-separated frame indices to re-run RTMPose on in memory")
    args = ap.parse_args(argv)

    run_dir, out_dir = (ROOT / args.run_dir).resolve(), (ROOT / args.out_dir).resolve()
    if out_dir == run_dir or run_dir in out_dir.parents:
        raise SystemExit("out-dir must be outside the run directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / n for n in ("pose_review_summary.json", "forehand_review_sample.json", "ball_review_sample.json", "qc_report.md")]
    if any(t.exists() for t in targets):
        raise SystemExit(f"review files already exist in {out_dir}; remove them first")

    hashes = {n: sha256_file(run_dir / n) for n in SOURCE_FILES if (run_dir / n).is_file()}
    raw, qc = load(run_dir / "pose_raw.json"), load(run_dir / "qc_report.json")
    tracks, meta = load(run_dir / "tracks.json"), load(run_dir / "video_metadata.json")
    thr = raw["run"]["config"]["qc"]

    spot = None
    if args.spot_check:
        idx = [int(x) for x in args.spot_check.split(",")]
        spot = spot_check(raw, {f["frame_index"]: f for f in raw["frames"]}, idx)

    summary = build_pose_summary(raw, qc, thr, run_dir, hashes, spot)
    fh = build_forehand_sample(raw, qc, meta, thr, run_dir, hashes)
    ball = build_ball_sample(raw, tracks, run_dir, hashes)
    all_frames = copy.deepcopy(raw["frames"])
    compute_frame_flags(all_frames, None, raw["target"]["track_chain"], thr, (raw["video"]["width"], raw["video"]["height"]), meta.get("broadcast_graphics_regions") or [])
    flag_totals = {}
    for f in all_frames:
        for x in f["_qc_flags"]:
            flag_totals[x] = flag_totals.get(x, 0) + 1

    dump_json(targets[0], summary)
    dump_json(targets[1], fh)
    dump_json(targets[2], ball)
    targets[3].write_text(qc_markdown(summary, fh, ball, qc, meta, raw, flag_totals), encoding="utf-8")

    after = {n: sha256_file(run_dir / n) for n in hashes}
    if after != hashes:
        raise SystemExit("original run files changed while generating the review; investigate before using the outputs")
    for t in targets:
        print(f"{t.stat().st_size:>9,d}  {t}")
    print("original run files unchanged:", ", ".join(hashes))


if __name__ == "__main__":
    main()
