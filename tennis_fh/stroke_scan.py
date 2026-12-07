"""Automatic, bounded stroke overview using cached people and crop poses.

This pass estimates stroke-like movements; it does not verify racket contact.
It preserves source pose data and does not need the slow ball model.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

from .court import NET_Y, locate_person
from .geometry import iou
from .identity import clothing_descriptor, clothing_similarity
from .keypoints import HALPE26_NAMES
from .processing import build_plan
from .strokes import build_stroke_report
from .video_io import sha256_file

SCAN_VERSION = "stroke-scan-0.1"


def images(path, indices):
    cap = cv2.VideoCapture(str(path))
    position = 0
    try:
        for index in indices:
            if index < position or index - position > 90:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            else:
                for _ in range(index - position):
                    cap.grab()
            ok, image = cap.read()
            position = index + 1
            if not ok:
                raise ValueError("The source video ended during the stroke overview.")
            yield index, image
    finally:
        cap.release()


def recover_targets(rows, references):
    """Use accepted identities as anchors; allow image continuity without a court.

    Court measurement availability is not itself an identity requirement.
    Ambiguous reacquisition still abstains, including similarly dressed people.
    """
    anchors = [r["target"]["descriptor"] for r in rows if r.get("target") and r["target"].get("descriptor")]
    gallery = [r["descriptor"] for r in references if r.get("descriptor")]
    if anchors:
        gallery += [anchors[i] for i in np.linspace(0, len(anchors) - 1, min(12, len(anchors))).astype(int)]
    previous = None
    recovered = 0
    for row in rows:
        if row.get("target"):
            previous = row
            continue
        ranked = []
        for candidate in row["people"]:
            box = candidate["box"]
            if box[3] - box[1] < 48:
                continue
            score = max((clothing_similarity(candidate.get("descriptor"), ref) or 0 for ref in gallery), default=0)
            continuous = False
            if previous and previous["scene"] == row["scene"] and 0 < row["time"] - previous["time"] <= .35:
                old = previous["target"]["box"]
                h = old[3] - old[1]
                shift = math.dist([(old[0] + old[2]) / 2, (old[1] + old[3]) / 2],
                                  [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) / max(1, h)
                continuous = .55 <= (box[3] - box[1]) / max(1, h) <= 1.8 and (iou(old, box) >= .08 or shift <= .6)
            ranked.append((score + (.25 if continuous else 0), score, continuous, candidate))
        ranked.sort(key=lambda r: r[0], reverse=True)
        if not ranked:
            continue
        _, score, continuous, candidate = ranked[0]
        separation = ranked[0][0] - ranked[1][0] if len(ranked) > 1 else score
        if separation >= .12 and ((continuous and score >= .32) or score >= .65):
            row["target"] = {**candidate, "origin": "appearance_and_image_continuity" if continuous else "appearance_reacquired"}
            previous = row
            recovered += 1
    return recovered


def _pose_sample(row, hand):
    points = row.get("keypoints")
    target = row.get("target")
    if not points or not target or hand not in {"left", "right"}:
        return None
    box = target["box"]
    h = box[3] - box[1]
    if h < 48:
        return None
    def joint(name):
        p = points[HALPE26_NAMES.index(name)]
        return p if len(p) >= 3 and p[2] >= .5 and all(math.isfinite(v) for v in p[:3]) else None
    left, right, elbow, wrist = [joint(name) for name in ["left_shoulder", "right_shoulder", hand + "_elbow", hand + "_wrist"]]
    if any(p is None for p in [left, right, elbow, wrist]):
        return None
    shoulder = np.mean([left[:2], right[:2]], axis=0)
    if not .035 <= math.dist(elbow[:2], wrist[:2]) / h <= .65:
        return None
    w = (np.array(wrist[:2]) - shoulder) / h
    e = (np.array(elbow[:2]) - shoulder) / h
    axis = (np.array(right[:2]) - left[:2]) / h
    if np.linalg.norm(axis) < .035:
        return None
    side = float(np.dot(w, axis / np.linalg.norm(axis))) * (1 if hand == "right" else -1)
    head = joint("head") or joint("nose")
    return {"row": row, "time": row["time"], "w": w, "e": e, "side": side, "height": h,
            "overhead": bool(head and wrist[1] < head[1] and elbow[1] < shoulder[1]), "speed": 0.0}


def swing_candidates(rows, hand):
    """Temporal stroke-like actions, with confidence gates and duplicate suppression."""
    samples = [s for row in rows if (s := _pose_sample(row, hand)) is not None]
    for i, sample in enumerate(samples):
        group = [s for s in samples[max(0, i - 1):i + 2] if abs(s["time"] - sample["time"]) <= .16 and s["row"]["scene"] == sample["row"]["scene"]]
        sample["smooth"] = np.median([s["w"] for s in group], axis=0)
    for a, b in zip(samples, samples[1:]):
        dt = b["time"] - a["time"]
        if 0 < dt <= .22 and a["row"]["scene"] == b["row"]["scene"] and .7 < b["height"] / a["height"] < 1.4:
            b["speed"] = float(np.linalg.norm(b["smooth"] - a["smooth"]) / dt)
    peaks = []
    for sample in samples:
        if sample["speed"] < .85:
            continue
        group = [s for s in samples if abs(s["time"] - sample["time"]) <= .4 and s["row"]["scene"] == sample["row"]["scene"]]
        if len(group) < 5 or group[-1]["time"] - group[0]["time"] < .38:
            continue
        if any(b["time"] - a["time"] > .22 for a, b in zip(group, group[1:])):
            continue
        travel = sum(float(np.linalg.norm(b["smooth"] - a["smooth"])) for a, b in zip(group, group[1:]))
        elbow_range = float(np.linalg.norm(np.ptp([s["e"] for s in group], axis=0)))
        wrist_range = float(np.linalg.norm(np.ptp([s["smooth"] for s in group], axis=0)))
        if travel < .32 or wrist_range < .22 or elbow_range < .07:
            continue
        peaks.append((sample, group, travel, wrist_range))
    chosen = []
    for proposal in sorted(peaks, key=lambda r: r[0]["speed"], reverse=True):
        world = proposal[0]["row"]["target"].get("world")
        separation = .55 if world and abs(world[1] - NET_Y) <= 4 else 1.35
        if not any(abs(proposal[0]["time"] - other[0]["time"]) < separation and proposal[0]["row"]["scene"] == other[0]["row"]["scene"] for other in chosen):
            chosen.append(proposal)
    result = []
    for sample, group, travel, wrist_range in sorted(chosen, key=lambda r: r[0]["time"]):
        before = [s for s in group if s["time"] <= sample["time"] - .05]
        side = statistics.median(s["side"] for s in (before[:3] or group[:2]))
        overhead = sum(s["overhead"] for s in group) >= 2
        world = sample["row"]["target"].get("world")
        kind = "unknown"
        reason = "The preparation side is ambiguous in the visible pose sequence."
        if overhead:
            if result and sample["time"] - result[-1]["time"] < 8 and result[-1]["suggested_type"] in {"forehand", "backhand", "volley"}:
                kind, reason = "smash", "Overhead swing during ongoing play; a serve or other overhead action can still look similar."
            else:
                reason = "An isolated overhead action may be a serve; it is not forced into the smash count."
        elif world and abs(world[1] - NET_Y) <= 4 and wrist_range < .45:
            kind, reason = "volley", "Compact near-net swing estimate. A bounce is not verified, so a half-volley or other action can look similar."
        elif abs(side) >= .055:
            kind = "forehand" if side > 0 else "backhand"
            reason = "The preparation wrist lies on the playing-hand side." if side > 0 else "The preparation wrist crosses to the opposite side of the body."
        result.append({"id": f"swing_{sample['row']['frame']}", "frame": sample["row"]["frame"], "time": sample["time"],
                       "origin": "pose_swing_candidate", "suggested_type": kind, "reason": reason,
                       "evidence": [f"A continuous arm sequence spans {group[-1]['time'] - group[0]['time']:.2f}s.",
                                    f"The wrist moves {travel:.2f} body heights relative to the shoulders; elbow movement also passes the screen.",
                                    "Pose-based stroke estimate; ball/racket contact and an incoming bounce are not verified."],
                       "speed_body_heights_s": round(sample["speed"], 3)})
    return result, len(samples)


def pose_backend(path):
    # This CLI is a separate process. Bound only its newly created sessions.
    import onnxruntime as ort
    from .pose.rtmpose_backend import RTMPoseBackend
    original = ort.InferenceSession
    def bounded(*args, **kwargs):
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
        kwargs.setdefault("sess_options", options)
        return original(*args, **kwargs)
    ort.InferenceSession = bounded
    try:
        return RTMPoseBackend(path)
    finally:
        ort.InferenceSession = original


def scan(video, run, output, pose_model, hand="right", estimator=None):
    run, output = Path(run), Path(output)
    raw = json.loads((run / "pose_raw.json").read_text())
    if raw["video"]["sha256"] != sha256_file(video):
        raise ValueError("The stroke source and selected-player report do not match.")
    selection = raw.get("run", {}).get("config", {}).get("target", {}).get("player_selection")
    if not selection or not selection.get("references"):
        raise ValueError("A confirmed selected player is required for the automatic stroke overview.")
    tracks = {r["frame_index"]: r["detections"] for r in json.loads((run / "tracks.json").read_text())["frames"]}
    source = {r["frame_index"]: r for r in raw["frames"] if r.get("sample_kind", "movement") != "overview"}
    # Reuse dense movement windows rather than interpreting sparse snapshots as swings.
    indices = sorted(source)
    if len(indices) > 2400:
        _, dense, _ = build_plan(raw["video"], "fast", indices[0] / raw["video"]["fps"],
                                min(raw["video"]["duration_s"], (indices[-1] + 1) / raw["video"]["fps"]),
                                [r["frame_index"] for r in selection["references"]])
        indices = sorted(set(indices) & dense)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    rows, scene, previous = [], 0, None
    for fi, image in images(video, indices):
        f = source[fi]
        small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (96, 54))
        if previous is not None and np.abs(small.astype(float) - previous.astype(float)).mean() > 35:
            scene += 1
        previous = small
        people = [{"box": d["bbox_xyxy"], "track_id": d["track_id"], "descriptor": clothing_descriptor(image, d["bbox_xyxy"]),
                   "world": locate_person(d["bbox_xyxy"], f.get("court"))} for d in tracks.get(fi, [])]
        old = f.get("target")
        target = None
        if old:
            target = next((d for d in people if iou(d["box"], old["bbox_xyxy"]) >= .8), None)
            if target:
                target = {**target, "origin": "saved_selected_identity"}
        rows.append({"frame": fi, "time": f["timestamp_s"], "scene": scene, "target": target, "people": people,
                     "keypoints": (f.get("pose") or {}).get("keypoints") if target else None, "court": f.get("court")})
    recovered = recover_targets(rows, selection["references"])
    by_frame = {r["frame"]: r for r in rows}
    needed = [r["frame"] for r in rows if r.get("target") and not r.get("keypoints") and r["target"]["box"][3] - r["target"]["box"][1] >= 48]
    calls, reused = 0, sum(bool(r.get("keypoints")) for r in rows)
    if needed:
        estimator = estimator or pose_backend(pose_model)
        for fi, image in images(video, needed):
            row = by_frame[fi]
            points, scores = estimator.estimate(image, row["target"]["box"])
            row["keypoints"] = [[float(x), float(y), float(score)] for (x, y), score in zip(points, scores)]
            calls += 1
            if calls % 10 == 0 or calls == len(needed):
                elapsed = time.monotonic() - started
                print("PROGRESS " + json.dumps({"processed": calls, "total": len(needed), "stage": "Recognising stroke movements",
                      "elapsed_s": round(elapsed, 1), "eta_s": round(elapsed / calls * (len(needed) - calls))}), flush=True)
    candidates, usable = swing_candidates(rows, hand)
    observed = sum(b["time"] - a["time"] for a, b in zip(rows, rows[1:]) if a.get("target") and b.get("target") and a["scene"] == b["scene"] and 0 < b["time"] - a["time"] <= .22)
    result = {"schema_version": SCAN_VERSION, "source_sha256": raw["video"]["sha256"], "fps": raw["video"]["fps"],
              "start_s": rows[0]["time"] if rows else 0, "end_s": min(raw["video"]["duration_s"], rows[-1]["time"] + 1 / raw["video"]["fps"]) if rows else 0,
              "pose_swing_candidates": candidates, "frames": [{k: v for k, v in r.items() if k != "people"} for r in rows],
              "coverage": {"source_samples": len(rows), "selected_player_samples": sum(bool(r.get("target")) for r in rows),
                           "arm_samples": usable, "continuous_seconds": round(observed, 2), "recovered_player_samples": recovered,
                           "new_pose_calls": calls, "reused_pose_samples": reused},
              "source_processing": raw.get("run", {}).get("performance", {}).get("processing", {}), "elapsed_s": round(time.monotonic() - started, 2)}
    result["stroke_analysis"] = build_stroke_report(result, hand)
    (output / "stroke_analysis.json").write_text(json.dumps(result, allow_nan=False))
    print("Automatic stroke overview ready", flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    for key in ["video", "run", "output", "pose-model"]:
        p.add_argument("--" + key, required=True)
    p.add_argument("--hand", choices=["right", "left"], default="right")
    a = p.parse_args()
    scan(a.video, a.run, a.output, a.pose_model, a.hand)


if __name__ == "__main__":
    main()
