"""Bounded rally review: temporal ball observations and two-player context."""
import argparse
from bisect import bisect_left
from collections import deque
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .ball.tracknet import TrackNetBallDetector
from .court import COURT_LENGTH, NET_Y, CourtTracker, detect_court, locate_person
from .detection import YoloxPersonDetector
from .export import to_jsonable
from .identity import associate_player, clothing_descriptor
from .overlay import OverlayWriter
from .shot_events import build_events
from .spatial import draw_zones
from .tracking import IouTracker
from .video_io import probe_video, sha256_file

SHOT_VERSION = "shot-review-0.1"
MAX_SECONDS = 20
MAX_FRAMES = 1200


def validate_interval(start, end, video):
    if not all(math.isfinite(v) for v in [start, end]) or not 0 <= start < end <= float(video["duration_s"]) + .001:
        raise ValueError("Choose a non-empty rally interval inside the video.")
    if end - start > MAX_SECONDS + .001 or (end - start) * video["fps"] > MAX_FRAMES:
        raise ValueError("Shot review supports up to 20 seconds and 1,200 source frames at a time.")


def _ball_observation(candidates, previous, frame, scene, width):
    if not candidates:
        return None
    recent = [r for r in previous if frame - r["frame"] <= 3 and r["scene"] == scene]
    if recent:
        last = recent[-1]
        dt = frame - last["frame"]
        if len(recent) >= 2:
            a, b = recent[-2:]
            step = max(1, b["frame"] - a["frame"])
            prediction = [b[k] + (b[k] - a[k]) / step * dt for k in ["x", "y"]]
        else:
            prediction = [last["x"], last["y"]]
        ranked = sorted(candidates, key=lambda r: math.dist([r["x"], r["y"]], prediction))
        chosen = ranked[0]
        if math.dist([chosen["x"], chosen["y"]], [last["x"], last["y"]]) > width * .25 * dt:
            return None
        if len(ranked) > 1 and math.dist([ranked[1]["x"], ranked[1]["y"]], prediction) - math.dist([chosen["x"], chosen["y"]], prediction) < 3:
            return None
    else:
        if len(candidates) > 1 and candidates[0]["response_class"] - candidates[1]["response_class"] < 12:
            return None
        chosen = candidates[0]
    return {**chosen, "frame": frame, "scene": scene, "origin": "detected"}


def attach_players(rows, people, targets):
    contexts = []
    for frame in people:
        selected = targets.get(frame["frame_index"])
        target, opponent = None, None
        if selected:
            target = {"box": selected["bbox_xyxy"], "world": selected.get("_court_position"), "track_id": selected["track_id"], "origin": "detected"}
            if target["world"]:
                others = [d for d in frame["detections"] if d is not selected and d.get("_court_position") and
                          abs(d["_court_position"][0]) <= 5.6 and (d["_court_position"][1] < NET_Y) != (target["world"][1] < NET_Y)]
                # With multiple people at the other end, do not silently call
                # a coach or ball person the opponent.
                if len(others) == 1:
                    d = others[0]
                    opponent = {"box": d["bbox_xyxy"], "world": d["_court_position"], "track_id": d["track_id"], "origin": "detected"}
        contexts.append({"time": frame["timestamp_s"], "target": target, "opponent": opponent, "scene": frame["scene"]})
    times = [r["time"] for r in contexts]
    for row in rows:
        index = bisect_left(times, row["time"])
        exact = contexts[index] if index < len(contexts) and abs(times[index] - row["time"]) < .001 else None
        for key in ["target", "opponent"]:
            actor = None
            if exact and exact["scene"] == row["scene"]:
                actor = exact[key]
            elif 0 < index < len(contexts):
                a, b = contexts[index - 1], contexts[index]
                if a[key] and b[key] and a["scene"] == b["scene"] == row["scene"] and b["time"] - a["time"] <= .25 and a[key]["track_id"] == b[key]["track_id"]:
                    mix = (row["time"] - a["time"]) / (b["time"] - a["time"])
                    box = [x * (1 - mix) + y * mix for x, y in zip(a[key]["box"], b[key]["box"])]
                    actor = {"box": box, "world": locate_person(box, row.get("court")), "track_id": a[key]["track_id"], "origin": "interpolated_between_detections"}
            elif index and row["time"] - contexts[index - 1]["time"] <= .14 and contexts[index - 1]["scene"] == row["scene"]:
                source = contexts[index - 1][key]
                actor = {**source, "origin": "recent_detection"} if source else None
            row[key] = actor
    return contexts


def analyse(video_path, run_directory, output, start, end, ball_model, person_model=None, selection=None,
            render=True, ball_detector=None, person_detector=None):
    video = probe_video(video_path)
    validate_interval(start, end, video)
    run_directory, output = Path(run_directory), Path(output)
    raw = json.loads((run_directory / "pose_raw.json").read_text())
    if raw["video"]["sha256"] != sha256_file(video_path):
        raise ValueError("The saved report and rally video do not match.")
    selection = selection or raw.get("run", {}).get("config", {}).get("target", {}).get("player_selection")
    if not selection or not selection.get("references") or selection.get("video_sha256") != raw["video"]["sha256"]:
        raise ValueError("Confirm the selected player for this video before reviewing shot outcomes.")
    output.mkdir(parents=True, exist_ok=False)
    detector = ball_detector or TrackNetBallDetector(ball_model)
    if person_detector is None:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(person_model), sess_options=options, providers=["CPUExecutionProvider"])
        person_detector = YoloxPersonDetector(person_model, score_threshold=.25, min_box_height_px=24, session=session)
    cached = {}
    tracks_path = run_directory / "tracks.json"
    if tracks_path.is_file():
        cached = {r["frame_index"]: r["detections"] for r in json.loads(tracks_path.read_text()).get("frames", [])}
    fps = video["fps"]
    first, stop = round(start * fps), min(video["frame_count"], round(end * fps))
    count, started = stop - first, time.monotonic()
    if count <= 0:
        raise ValueError("This interval contains no source frames.")
    phase_start = {}
    def progress(done, stage):
        elapsed = time.monotonic() - started
        rendering = done > count
        completed = done - count if rendering else done
        phase_start.setdefault(stage, time.monotonic() if rendering else started)
        phase_elapsed = time.monotonic() - phase_start[stage]
        print("PROGRESS " + json.dumps({"processed": completed, "total": count, "stage": stage,
              "elapsed_s": round(elapsed, 1), "eta_s": round(phase_elapsed / completed * (count - completed)) if completed >= 20 else None}), flush=True)
    cap = cv2.VideoCapture(str(video_path))
    recent_frames, previous_balls = deque(maxlen=3), deque(maxlen=3)
    court_tracker, person_tracker = CourtTracker(), IouTracker()
    person_stride = max(1, round(fps / 8))
    reference_indices = {r["frame_index"] for r in selection["references"]}
    rows, people = [], []
    reference_context = []
    for ref in selection["references"]:
        fi = ref["frame_index"]
        if first <= fi < stop:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, image = cap.read()
        if not ok:
            continue
        mapping = detect_court(image)
        references = cached.get(fi) or [{"bbox_xyxy": ref["box"], "detection_score": 1.0, "track_id": -1}]
        detections = [{"track_id": -100 - index, "bbox_xyxy": r["bbox_xyxy"], "detection_score": r["detection_score"],
                       "_clothing": clothing_descriptor(image, r["bbox_xyxy"]), "_court_position": locate_person(r["bbox_xyxy"], mapping)}
                      for index, r in enumerate(references)]
        reference_context.append({"frame_index": fi, "timestamp_s": fi / fps, "detections": detections,
                                  "court": mapping, "scene": -1, "sample_kind": "reference"})
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, first - 2))
    scene = segment = calls = reused = 0
    previous_small, previous_ball, last_boxes = None, None, []
    try:
        for fi in range(max(0, first - 2), stop):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("The rally video ended before the requested interval.")
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54))
            if previous_small is not None and np.abs(small.astype(float) - previous_small.astype(float)).mean() > 40:
                scene += 1
                recent_frames.clear()
                previous_balls.clear()
                previous_ball = None
                court_tracker = CourtTracker()
            previous_small = small
            recent_frames.append(frame)
            if fi < first:
                continue
            do_people = (fi - first) % person_stride == 0 or fi in reference_indices
            if do_people:
                if fi in cached:
                    boxes = [r["bbox_xyxy"] for r in cached[fi]]
                    scores = [r["detection_score"] for r in cached[fi]]
                    reused += 1
                else:
                    boxes, scores = person_detector(frame)
                    calls += 1
                last_boxes = boxes
            court = court_tracker.update(frame, fi, fps, last_boxes)
            row = {"frame": fi, "time": round(fi / fps, 5), "scene": scene, "court": court, "ball": None}
            if len(recent_frames) == 3:
                candidates = detector.detect(list(recent_frames))
                ball = _ball_observation(candidates, previous_balls, fi, scene, frame.shape[1])
                if ball:
                    if previous_ball is None or fi - previous_ball["frame"] > 2 or previous_ball["scene"] != scene:
                        segment += 1
                    ball["segment"] = segment
                    previous_ball = ball
                    previous_balls.append(ball)
                    row["ball"] = ball
            if do_people:
                ids = person_tracker.update(boxes, fi)
                detections = [{"track_id": int(tid), "bbox_xyxy": [float(v) for v in box], "detection_score": float(score),
                    "_clothing": clothing_descriptor(frame, box), "_court_position": locate_person(box, court)}
                    for tid, box, score in zip(ids, boxes, scores)]
                people.append({"frame_index": fi, "timestamp_s": fi / fps, "detections": detections, "court": court,
                               "scene": scene, "sample_kind": "movement"})
            rows.append(row)
            if len(rows) % 10 == 0 or fi == stop - 1:
                progress(len(rows), "Tracking the ball and on-court players")
    finally:
        cap.release()
    targets, _, _, identity = associate_player(sorted(people + reference_context, key=lambda r: r["frame_index"]), selection, fps)
    identity["reference_context_frames"] = len(reference_context)
    contexts = attach_players(rows, people, targets)
    findings = build_events(rows)
    result = {"schema_version": SHOT_VERSION, "source_run": run_directory.name, "source_sha256": raw["video"]["sha256"],
        "start_s": first / fps, "end_s": stop / fps, "fps": fps, "source_frames": count,
        "ball_model": detector.metadata(), "identity": identity,
        "coverage": {"ball_frames": sum(r["ball"] is not None for r in rows), "source_frames": count,
                     "player_samples": len(contexts), "selected_player_samples": sum(r["target"] is not None for r in contexts),
                     "opponent_samples": sum(r["opponent"] is not None for r in contexts), "person_model_calls": calls,
                     "cached_person_samples": reused},
        **findings, "frames": rows, "observations_scope": "Only this short interval. Ball locations are model observations; no invisible ball path is filled in. Boxes may interpolate between identified detector samples.",
        "outcome_scope": "Automatic outcomes are review candidates, not line calls or complete error totals. A projected position is used for an out hypothesis only at a possible bounce. A lost ball track is never itself a miss.",
        "cause_scope": "Movement and opponent position provide context and possible contributing factors. Grip, racket face, spin, exact contact, forced/unforced errors and the actual cause are not established.",
        "artifacts": {"video": "tracked_rally.mp4" if render else None}, "elapsed_s": None}
    if render:
        render_rally(video_path, output / "tracked_rally.mp4", rows, findings["events"], fps, progress, count)
    result["elapsed_s"] = round(time.monotonic() - started, 2)
    (output / "shot_analysis.json").write_text(json.dumps(to_jsonable(result), allow_nan=False), encoding="utf-8")
    print("Shot review ready: " + str(output), flush=True)
    return result


def render_rally(video_path, path, rows, events, fps, progress, count):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, rows[0]["frame"])
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = OverlayWriter(path, fps, (width, height))
    trail = deque(maxlen=8)
    try:
        for index, row in enumerate(rows):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Could not render the tracked rally.")
            if row.get("court"):
                matrix = np.asarray(row["court"]["world_to_image"])
                world = (row.get("target") or {}).get("world")
                if world and world[1] < NET_Y:
                    matrix = matrix @ np.array([[-1, 0, 0], [0, -1, COURT_LENGTH], [0, 0, 1]])
                draw_zones(frame, matrix)
            for key, color in [("target", (100, 240, 130)), ("opponent", (240, 170, 80))]:
                actor = row.get(key)
                if actor:
                    x0, y0, x1, y1 = map(int, actor["box"])
                    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
                    cv2.putText(frame, "selected" if key == "target" else "opponent context", (x0, max(38, y0 - 5)), 0, .4, color, 1, cv2.LINE_AA)
            ball = row.get("ball")
            if ball:
                if trail and (trail[-1]["segment"] != ball["segment"] or ball["frame"] - trail[-1]["frame"] != 1):
                    trail.clear()
                trail.append(ball)
                points = np.int32([[p["x"], p["y"]] for p in trail])
                if len(points) > 1:
                    cv2.polylines(frame, [points], False, (0, 235, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, (round(ball["x"]), round(ball["y"])), 4, (0, 235, 255), 2)
            else:
                trail.clear()
            cv2.rectangle(frame, (0, 0), (width, 30), (22, 40, 33), -1)
            label = f"BALL + OPPONENT CONTEXT | {row['time']:.2f}s | outcomes need review"
            cv2.putText(frame, label, (8, 20), 0, max(.3, width / 1550), (240, 245, 240), 1, cv2.LINE_AA)
            writer.write(frame)
            if index % 15 == 0 or index == count - 1:
                progress(count + index + 1, "Preparing tracked rally playback")
    finally:
        cap.release()
        writer.close()


def main():
    parser = argparse.ArgumentParser()
    for name in ["video", "run", "output", "ball-model", "person-model"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--start", required=True, type=float)
    parser.add_argument("--end", required=True, type=float)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    analyse(args.video, args.run, args.output, args.start, args.end, args.ball_model, args.person_model,
            json.loads(Path(args.selection).read_text()), not args.no_render)


if __name__ == "__main__":
    main()
