"""Derived near-player travel, ball-supported hit candidates and court overlay.

Run separately from pose inference so saved reports can be enriched without
changing original pose outputs or their annotated videos.
"""

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import statistics

import cv2
import numpy as np

from .ball.detectors import MotionBallDetector, YoloxBallDetector
from .ball.hits import find_hit_candidates
from .ball.trajectory import build_trajectory, foot_points_from_pose
from .court import COURT_LENGTH, DOUBLES_WIDTH, NET_Y, ZONES, CourtTracker, locate_person, mapping_from_points, project, zone_at
from .movement import extract_movement
from .coaching import build_coaching
from .ratings import build_ratings
from .overlay import OverlayWriter, draw_pose
from .video_io import sha256_file

SPATIAL_VERSION = "spatial-0.3"


def player_court_coordinates(world, matrix):
    """Orient each end as the selected player's half, with the net at the top."""
    if world[1] < NET_Y:
        rotate = np.array([[-1, 0, 0], [0, -1, COURT_LENGTH], [0, 0, 1]], float)
        return [-float(world[0]), COURT_LENGTH - float(world[1])], (np.asarray(matrix) @ rotate).tolist(), "far"
    return [float(world[0]), float(world[1])], np.asarray(matrix).tolist(), "near"


def ground_anchor(rec, names):
    """Require both confident ankles; use their midpoint, never a box as feet."""
    points = (rec.get("pose") or {}).get("keypoints", [])
    ankles = [points[names.index(name)] for name in ["left_ankle", "right_ankle"] if name in names and names.index(name) < len(points)]
    if len(ankles) != 2 or min(p[2] for p in ankles) < .5:
        return None
    if not all(math.isfinite(v) for p in ankles for v in p[:3]):
        return None
    return [sum(p[i] for p in ankles) / 2 for i in [0, 1]]


def summarise_travel(samples, duration):
    """Distance only within continuous mapped segments; no bridging missing data."""
    seconds = {z["id"]: 0.0 for z in ZONES}
    distance = lateral = longitudinal = mapped_seconds = 0.0
    rejected = 0
    cells = set()
    for row in samples:
        if row.get("world") is not None:
            x, y = row["world"]
            if -DOUBLES_WIDTH / 2 <= x <= DOUBLES_WIDTH / 2 and NET_Y <= y <= COURT_LENGTH + 6:
                cells.add((int((x + DOUBLES_WIDTH / 2) / (DOUBLES_WIDTH / 6)), min(7, int((y - NET_Y) / ((COURT_LENGTH + 6 - NET_Y) / 8)))))
    for a, b in zip(samples, samples[1:]):
        elapsed = b["time"] - a["time"]
        if a.get("world") is None or b.get("world") is None or a["segment"] != b["segment"] or not 0 < elapsed <= .25:
            continue
        step = math.dist(a["world"], b["world"])
        if step / elapsed > 8:
            rejected += 1
            continue
        mapped_seconds += elapsed
        if a["zone"] in seconds:
            seconds[a["zone"]] += elapsed
        # A small deadband suppresses ankle jitter; total can undercount travel.
        if step >= .04:
            distance += step
            lateral += abs(b["world"][0] - a["world"][0])
            longitudinal += abs(b["world"][1] - a["world"][1])
    status = "estimated" if mapped_seconds >= 1 else "needs_calibration"
    return {"status": status, "distance_m": round(distance, 1) if status == "estimated" else None,
            "lateral_m": round(lateral, 1) if status == "estimated" else None,
            "longitudinal_m": round(longitudinal, 1) if status == "estimated" else None,
            "mapped_seconds": round(mapped_seconds, 2), "coverage": round(min(1, mapped_seconds / max(.001, duration)), 3),
            "zone_seconds": {k: round(v, 2) for k, v in seconds.items()}, "visited_cells": len(cells),
            "rejected_jumps": rejected, "zones": ZONES,
            "method": "Confident ankle midpoint projected through a tracked court-plane homography, sampled at about 10 Hz with a 3-sample median. Distance sums continuous steps of 0.04m or more; steps >8m/s, gaps >0.25s and mapping resets are excluded.",
            "limitations": "Approximate ground-plane travel, not precision speed or optimal recovery. Jumping feet, camera motion, incorrect calibration and tracking jitter affect results. Automatic fits are estimates: inspect the painted lines. No movement is bridged across missing segments. Zones describe foot position, not shot success."}


def _text(img, label, point, scale=.5, color=(240, 245, 240)):
    cv2.putText(img, label, point, cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 26, 22), 3, cv2.LINE_AA)
    cv2.putText(img, label, point, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_zones(img, matrix):
    layer = img.copy()
    h, w = img.shape[:2]
    labels = []
    for zone in ZONES:
        world = [[-DOUBLES_WIDTH / 2, zone["start"]], [DOUBLES_WIDTH / 2, zone["start"]],
                 [DOUBLES_WIDTH / 2, zone["end"]], [-DOUBLES_WIDTH / 2, zone["end"]]]
        homogeneous = np.c_[world, np.ones(4)] @ np.asarray(matrix).T
        if np.any(homogeneous[:, 2] <= 1e-5):
            continue
        polygon = project(world, matrix)
        if not np.isfinite(polygon).all():
            continue
        polygon = np.clip(polygon, -4 * max(h, w), 4 * max(h, w)).astype(np.int32)
        cv2.fillConvexPoly(layer, polygon, zone["color"])
        visible_area, visible = cv2.intersectConvexConvex(polygon.astype(np.float32), np.float32([[3, 8], [w - 3, 8], [w - 3, h - 38], [3, h - 38]]))
        if visible_area > 1 and visible is not None:
            visible = visible.reshape(-1, 2)
            if np.ptp(visible[:, 1]) >= max(9, w / 70):
                labels.append((zone["label"], visible.mean(axis=0)))
    cv2.addWeighted(layer, .22, img, .78, 0, dst=img)
    for label, center in labels:
        _text(img, label, (max(3, int(center[0]) - 25), int(center[1])), max(.35, w / 1800))


def render_enhanced(frame, rec, sample, recent, report, candidate_count, skeleton):
    img = frame.copy()
    matrix = sample.get("matrix") if sample else None
    if matrix is not None:
        draw_zones(img, matrix)
        if sample.get("zone_end") == "both":
            flipped = np.asarray(matrix) @ np.array([[-1, 0, 0], [0, -1, COURT_LENGTH], [0, 0, 1]])
            draw_zones(img, flipped)
        # Keep the player readable over the floor tint.
        box = (rec.get("target") or {}).get("bbox_xyxy")
        if box:
            x0, y0, x1, y1 = map(int, box)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
            img[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
    if rec.get("pose"):
        draw_pose(img, rec["pose"]["keypoints"], skeleton, {"missing_score_threshold": .3, "low_score_threshold": .5}, thickness=max(1, img.shape[1] // 600))
    # World path is reprojected into the current camera view; image-space paths
    # stop on camera/court discontinuity and are labelled separately in the UI.
    trail = [row for row in recent if sample and row.get("world") and row["segment"] == sample["segment"]]
    if matrix is not None and len(trail) >= 2:
        for a, b in zip(trail, trail[1:]):
            elapsed = b["time"] - a["time"]
            if not 0 < elapsed <= .25 or math.dist(a["world"], b["world"]) / elapsed > 8:
                continue
            pixels = project([a["world"], b["world"]], matrix)
            if np.isfinite(pixels).all():
                cv2.polylines(img, [np.clip(pixels, -10000, 10000).astype(np.int32)], False, (240, 240, 100), 2, cv2.LINE_AA)
    if sample and sample.get("image"):
        cv2.circle(img, tuple(map(int, sample["image"])), 5, (255, 230, 70), -1, cv2.LINE_AA)
    h, w = img.shape[:2]
    scale = min(960 / w, 960 / h, 1.5)
    out = cv2.resize(img, (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2))
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 64), (22, 40, 33), -1)
    font = max(.34, min(.54, w / 1100))
    zone = sample.get("zone", "unmapped") if sample else "unmapped"
    _text(out, f"SELECTED PLAYER | {rec['timestamp_s']:.2f}s | {zone.upper()}", (10, 22), font)
    _text(out, f"Ball-supported hit candidates: {candidate_count} (unverified)", (10, 46), font)
    cv2.rectangle(out, (0, h - 52), (w, h), (22, 40, 33), -1)
    score = report["ratings"]["score"]
    _text(out, f"Experimental movement score: {score if score is not None else 'N/A'}/10", (10, h - 31), font)
    _text(out, "Position zones only" if matrix is not None else "Court uncalibrated - zones / metres unavailable", (10, h - 11), font)
    if sample and sample.get("world") and matrix is not None:
        mw, mh = min(112, w // 4), min(185, h // 4)
        mx, my = w - mw - 8, 76
        cv2.rectangle(out, (mx, my), (mx + mw, my + mh), (35, 60, 47), -1)
        def mini(point):
            return (int(mx + (point[0] + DOUBLES_WIDTH / 2) / DOUBLES_WIDTH * mw), int(my + (point[1] - NET_Y) / (COURT_LENGTH + 6 - NET_Y) * mh))
        for zone_row in ZONES:
            p, q = mini([-DOUBLES_WIDTH / 2, zone_row["start"]]), mini([DOUBLES_WIDTH / 2, zone_row["end"]])
            cv2.rectangle(out, p, q, zone_row["color"], -1)
        cv2.rectangle(out, (mx, my), (mx + mw, my + mh), (230, 240, 225), 1)
        for row in trail:
            px, py = mini(row["world"])
            if mx <= px <= mx + mw and my <= py <= my + mh:
                cv2.circle(out, (px, py), 1, (240, 240, 240), -1)
        px, py = mini(sample["world"])
        if mx <= px <= mx + mw and my <= py <= my + mh:
            cv2.circle(out, (px, py), 4, (20, 30, 20), -1)
    return out


def analyse(video_path, run_directory, output_directory, model_path=None, calibration=None):
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    raw = json.loads((Path(run_directory) / "pose_raw.json").read_text())
    if sha256_file(video_path) != raw["video"]["sha256"]:
        raise ValueError("The source video changed since pose analysis. Reanalyse the current video before generating court playback.")
    qc = json.loads((Path(run_directory) / "qc_report.json").read_text())
    saved = Path(run_directory) / "feedback.json"
    feedback = json.loads(saved.read_text()) if saved.is_file() else {}
    records = {row["frame_index"]: row for row in raw["frames"]}
    tracks_file = Path(run_directory) / "tracks.json"
    if tracks_file.is_file():
        for row in json.loads(tracks_file.read_text()).get("frames", []):
            if row["frame_index"] in records:
                records[row["frame_index"]]["all_detections"] = row["detections"]
    if not records:
        raise ValueError("This analysis has no pose frames to annotate.")
    first, last = min(records), max(records)
    names = raw["keypoint_schema"]["names"]
    fps = raw["video"]["fps"]
    duration = (last - first + 1) / fps
    manual = mapping_from_points(**calibration) if calibration else None
    tracker = CourtTracker(manual)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("The original video cannot be opened.")
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    motion = MotionBallDetector(max_area_px=180, max_aspect=2.5)
    semantic = None
    if model_path and Path(model_path).is_file():
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        semantic = YoloxBallDetector(model_path, score_threshold=.15, top_k=3, session=session)
    tiles = len(semantic.tiles(raw["video"]["width"], raw["video"]["height"])) if semantic else 1
    model_stride = max(1, math.ceil((last - first + 1) * tiles / 120))
    ball_frames, semantic_points, samples = [], [], []
    foot_points = foot_points_from_pose(raw, .5)
    previous = None
    usable = set()
    for segment in qc.get("usable_segments", []):
        usable.update(range(segment["start_frame"], segment["end_frame"] + 1))
    all_samples = {}
    last_end, last_court_segment = None, None
    sample_stride = max(1, round(fps / 10))
    print("Mapping court and checking ball observations", flush=True)
    try:
        for fi in range(first, last + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Video ended before the saved pose analysis.")
            if fi == first:
                cv2.imwrite(str(output / "calibration.jpg"), frame)
            rec = records.get(fi, {})
            boxes = [row["bbox_xyxy"] for row in rec.get("all_detections", [])]
            if rec.get("target"):
                boxes.append(rec["target"]["bbox_xyxy"])
            mapping = tracker.update(frame, fi, fps, boxes)
            if mapping is None or mapping["segment"] != last_court_segment:
                last_end = None
            last_court_segment = mapping["segment"] if mapping else None
            anchor = ground_anchor(rec, names) if fi in usable else None
            world = None
            oriented_matrix = mapping["world_to_image"] if mapping else None
            court_end = "unknown"
            box_position = locate_person(rec["target"]["bbox_xyxy"], mapping) if mapping and rec.get("target") else None
            if box_position is not None:
                last_end = "far" if box_position[1] < NET_Y else "near"
            if mapping and last_end == "far":
                oriented_matrix = (np.asarray(mapping["world_to_image"]) @ np.array([[-1, 0, 0], [0, -1, COURT_LENGTH], [0, 0, 1]])).tolist()
            if mapping and anchor:
                try:
                    xy = project([anchor], np.linalg.inv(mapping["world_to_image"]))[0]
                    if np.isfinite(xy).all() and abs(xy[0]) <= 10 and -9 <= xy[1] <= COURT_LENGTH + 9:
                        world, oriented_matrix, court_end = player_court_coordinates(xy, mapping["world_to_image"])
                except np.linalg.LinAlgError:
                    pass
            sample = {"frame": fi, "time": round(fi / fps, 4), "image": anchor, "world": world,
                      "segment": mapping["segment"] * 2 + int(court_end == "far") if mapping else -1,
                      "court_end": court_end, "zone_end": last_end or "both", "mapping_source": mapping["source"] if mapping else None,
                      "zone": zone_at(*world) if world else "unmapped", "matrix": oriented_matrix if mapping else None}
            all_samples[fi] = sample
            if (fi - first) % sample_stride == 0:
                samples.append(sample)
            candidates, _ = motion.detect(frame, previous)
            model_candidates = []
            if semantic and (fi - first) % model_stride == 0:
                model_candidates, _ = semantic.detect(frame)
            clean = []
            for cand in (model_candidates or []) + (candidates or []):
                # Reject shoes for every visible person, not just the target.
                if any(box[0] - 4 <= cand["x"] <= box[2] + 4 and box[1] + .82 * (box[3] - box[1]) <= cand["y"] <= box[3] + 6 for box in boxes):
                    continue
                item = {**cand, "cand_id": f"ball_{fi}_{len(clean)}"}
                clean.append(item)
                if cand in model_candidates:
                    semantic_points.append((fi, cand["x"], cand["y"]))
            ball_frames.append({"frame_index": fi, "detections": {"combined": {"candidates": clean}}})
            previous = frame
            if (fi - first) % max(1, int(fps * 3)) == 0:
                print(f"Court / ball pass {fi - first + 1}/{last - first + 1} frames", flush=True)
    finally:
        cap.release()
    # A one-frame line coincidence must never paint a court into the video.
    # Require at least two seconds of continuous automatic mapping, and reject
    # segments whose mapped feet repeatedly jump at implausible speeds.
    segment_rows = {}
    for row in all_samples.values():
        if row["matrix"] is not None:
            segment_rows.setdefault(row["segment"], []).append(row)
    accepted_segments, rejected_movement = set(), set()
    for segment_id, rows in segment_rows.items():
        manual_segment = rows[0]["mapping_source"] == "manual"
        visible = [row for row in samples if row["segment"] == segment_id and row["world"]]
        jumps = sum(math.dist(a["world"], b["world"]) / max(.001, b["time"] - a["time"]) > 8
                    for a, b in zip(visible, visible[1:]) if b["time"] - a["time"] <= .25)
        if manual_segment or len(rows) / fps >= .4:
            accepted_segments.add(segment_id)
        if jumps / max(1, len(visible) - 1) > .1:
            rejected_movement.add(segment_id)
    for row in all_samples.values():
        if row["segment"] not in accepted_segments:
            row.update(matrix=None, world=None, zone="unmapped")
        elif row["segment"] in rejected_movement:
            row.update(world=None, zone="unmapped")
    # Samples share the same row objects as all_samples.
    # Smooth derived world positions without crossing missing frames or mappings.
    for i, row in enumerate(samples):
        neighbors = samples[max(0, i - 1):i + 2]
        if row["world"] and all(n["world"] and n["segment"] == row["segment"] for n in neighbors):
            row["world"] = [statistics.median(n["world"][axis] for n in neighbors) for axis in [0, 1]]
            row["zone"] = zone_at(*row["world"])
    court = summarise_travel(samples, duration)
    court["mapped_view_seconds"] = round(sum(row["matrix"] is not None for row in all_samples.values()) / fps, 2)
    court["graphics_status"] = "mapped" if court["mapped_view_seconds"] else "unavailable"
    court["calibration"] = "manual" if manual else "automatic_estimate" if court["status"] == "estimated" else "unavailable"
    trajectory = build_trajectory({"video": raw["video"], "run": raw["run"], "frames": ball_frames}, backend="combined", min_score=.15,
                                  max_gap_frames=2, max_step_px=max(25, raw["video"]["width"] * .12), foot_points=foot_points)
    # A motion-only yellow blob is insufficient evidence for a tennis ball.
    supported = []
    for segment in trajectory["segments"]:
        detected = [p for p in segment["points"] if p["kind"] == "detected"]
        if len(detected) >= 3 and any(abs(fi - p["frame_index"]) <= 1 and math.hypot(x - p["x"], y - p["y"]) < 15 for fi, x, y in semantic_points for p in detected):
            supported.append(segment)
    trajectory["segments"] = supported
    hits = find_hit_candidates(trajectory, raw, [], near_wrist_box_heights=.4, min_wrist_score=.5)
    candidates = [row for row in hits["candidates"] if not row["possible_bounce"] and not row["relies_on_interpolated_points"]]
    for row in candidates:
        row["time_interval_s"][1] = min(row["time_interval_s"][1], last / fps)
        row["time"] = round(sum(row["time_interval_s"]) / 2, 3)
    movement = extract_movement(raw, qc, feedback.get("handedness", "right"))
    coaching = build_coaching(movement, len(raw["frames"]), feedback.get("camera_view", "unknown"))
    report = {"schema_version": SPATIAL_VERSION, "video_sha256": raw["video"]["sha256"], "source_run": str(Path(run_directory).name),
              "duration_s": duration, "start_s": first / fps, "court": court,
              "path": [{k: v for k, v in row.items() if k != "matrix"} for row in samples],
              "hits": {"candidate_count": len(candidates), "verified_count": None, "candidates": candidates,
                       "swing_like_bursts": len(movement["arm_events"]), "semantic_observations": len(semantic_points),
                       "supported_ball_frames": sum(s["n_detected"] for s in supported), "model_stride": model_stride,
                       "model_available": semantic is not None,
                       "status": "candidates_for_review" if candidates else "insufficient_ball_evidence",
                       "method": "Yellow-green motion candidates plus sampled COCO sports-ball detections; short trajectories require ≥3 observed points and a sports-ball detection. Wrist proximity and a direction change or track gap propose a hit interval. Foot-region blobs, possible bounces and candidates relying on interpolated points are excluded.",
                       "limitations": "Counts are unverified candidate contacts, not total balls hit. Missed tiny/blurred balls and false positives are possible. Sports-ball responses are not calibrated probabilities. Arm bursts are counted separately and are not shots. Winners, errors, volleys and outcomes need verified labels."},
              "artifacts": {"video": "spatial_overlay.mp4", "calibration": "calibration.jpg"},
              "how_it_works": ["Follow the saved selected-player identity. Legacy reports retain their original court-side target.", "Map visible feet to court coordinates using painted court lines or your four marked calibration points; track camera movement and stop at discontinuities.", "Summarise the visible path, estimated travel and time in positional zones.", "Check ball candidates against short trajectories and the target's wrists; list possible hits for playback review.", "Apply the published experimental movement rubrics; leave unsupported categories unscored."],
              "limits": ["Selected-player runs use experimental clothing association across ends; uncertain identity frames are excluded. Legacy court-side runs still require the target to stay on that side.", "The court map is oriented to the selected player's half on each end. Travel does not bridge an end change or a lost mapping.", "FINISH / ATTACK / NEUTRAL / DEFEND are positional training bands, not automatically recognised shot tactics.", "Court distance is approximate; only mapped intervals contribute. Airborne ball image positions are never projected as ball landing locations."]}
    report["ratings"] = build_ratings(movement, coaching, len(raw["frames"]), feedback.get("camera_view", "unknown"), report)
    (output / "ball_trajectory.json").write_text(json.dumps(trajectory, allow_nan=False))
    print("Rendering court zones, movement trail and experimental score", flush=True)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    writer = None
    sample_frames = [row["frame"] for row in samples]
    try:
        for fi in range(first, last + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Could not decode the complete enhanced video.")
            rec = records.get(fi, {"frame_index": fi, "timestamp_s": fi / fps})
            recent = samples[max(0, bisect_left(sample_frames, fi - int(fps * 5))):bisect_left(sample_frames, fi + 1)]
            n_hits = sum(c["time"] <= fi / fps for c in candidates)
            image = render_enhanced(frame, rec, all_samples[fi], recent, report, n_hits, raw["keypoint_schema"].get("skeleton", []))
            if writer is None:
                writer = OverlayWriter(output / "spatial_overlay.mp4", fps, (image.shape[1], image.shape[0]))
            writer.write(image)
            if fi == first:
                cv2.imwrite(str(output / "preview.jpg"), image)
    finally:
        cap.release()
        if writer:
            writer.close()
    (output / "spatial_analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Enhanced analysis ready", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model")
    parser.add_argument("--calibration")
    args = parser.parse_args()
    calibration = json.loads(Path(args.calibration).read_text()) if args.calibration else None
    analyse(args.video, args.run, args.output, args.model, calibration)


if __name__ == "__main__":
    main()
