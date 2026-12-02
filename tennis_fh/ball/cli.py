import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from ..export import OutputExistsError, check_writable, write_json
from .config import load_ball_config
from .labels import evaluate, evaluation_markdown, init_labels, load_json


def _hits_markdown(doc):
    L = [f"# Hit candidates ({doc['sources']['trajectory_run_id']}, pose {doc['sources']['pose_run_id']})", "",
         "Candidates for manual review only. " + doc["contact_frame_policy"] + ".", "",
         "| id | frames | time (s) | window | min wrist dist (box h) | evidence | interpolated? | possible bounce |", "|---|---|---|---|---|---|---|---|"]
    for c in doc["candidates"]:
        L.append(f"| {c['event_id']} | {c['frame_interval'][0]}–{c['frame_interval'][1]} | {c['time_interval_s'][0]}–{c['time_interval_s'][1]} | "
                 f"{c['overlaps_window'] or '-'} | {c['min_wrist_distance_box_heights']} | {', '.join(sorted({e['kind'] for e in c['evidence']}))} | "
                 f"{c['relies_on_interpolated_points']} | {c['possible_bounce']} |")
    L += ["", "Provisional forehand windows:", ""]
    for w in doc["windows"]:
        L.append(f"- {w['window_id']} (frames {w['frames'][0]}–{w['frames'][1]}): {w['status']}, {w['n_candidates']} candidates, {w['observed_ball_points']} observed ball points")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tennis_fh.ball", description="Ball candidate detection, labelling and review")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect", help="run ball detectors and write ball_raw.json into a new run directory")
    d.add_argument("--config", default=None)
    d.add_argument("--video", default=None)
    d.add_argument("--metadata", default=None)
    d.add_argument("--output-dir", default=None)
    d.add_argument("--run-id", default=None)
    d.add_argument("--frames", choices=["review_set", "windows", "all"], default=None)
    d.add_argument("--every-n", type=int, default=None)
    d.add_argument("--no-yolox", action="store_true")
    d.add_argument("--no-motion", action="store_true")

    li = sub.add_parser("labels-init", help="create a label template from a ball run (refuses to overwrite)")
    li.add_argument("--ball-run", required=True)
    li.add_argument("--out", required=True)
    li.add_argument("--suggest-backend", default="yolox_tiled")

    an = sub.add_parser("annotate", help="label frames in an OpenCV window")
    an.add_argument("--labels", required=True)
    an.add_argument("--annotator", required=True)
    an.add_argument("--video", default=None)
    an.add_argument("--max-width", type=int, default=1600)

    ev = sub.add_parser("evaluate", help="score detections against labels")
    ev.add_argument("--ball-run", required=True)
    ev.add_argument("--labels", required=True)
    ev.add_argument("--tolerance-px", type=float, default=8.0)

    tr = sub.add_parser("trajectory", help="link detections into ball_trajectory.json (separate file)")
    tr.add_argument("--ball-run", required=True)
    tr.add_argument("--config", default=None)
    tr.add_argument("--labels", default=None, help="use manual labels where present (they override detections)")
    tr.add_argument("--pose-run", default=None, help="skip candidates on the target's foot keypoints (likely yellow shoes)")
    tr.add_argument("--name", default="ball_trajectory")

    hi = sub.add_parser("hits", help="candidate hit intervals from a trajectory and a pose run")
    hi.add_argument("--ball-run", required=True)
    hi.add_argument("--pose-run", required=True)
    hi.add_argument("--config", default=None)
    hi.add_argument("--trajectory", default="ball_trajectory")
    hi.add_argument("--name", default="hit_candidates")

    vr = sub.add_parser("video-review", help="render annotated review videos from stored ball outputs (no re-detection)")
    vr.add_argument("--ball-run", required=True)
    vr.add_argument("--trajectory", default="ball_trajectory")
    vr.add_argument("--hits", default="hit_candidates")
    vr.add_argument("--out-name", default="video_review", help="new subdirectory of the ball run; refused if it exists and is not empty")
    vr.add_argument("--pad-frames", type=int, default=10, help="context frames before and after each window")
    vr.add_argument("--codec", choices=["avc1", "mp4v"], default="avc1")
    vr.add_argument("--no-full-clip", action="store_true")

    a = ap.parse_args(argv)
    try:
        return _dispatch(a)
    except OutputExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _dispatch(a):
    if a.cmd == "detect":
        from .pipeline import run_ball_detection
        o = {"video": {}, "frames": {}, "yolox": {}, "motion": {}}
        if a.video: o["video"]["path"] = a.video
        if a.metadata: o["metadata_file"] = a.metadata
        if a.output_dir: o["output_dir"] = a.output_dir
        if a.frames: o["frames"]["mode"] = a.frames
        if a.every_n: o["frames"]["every_n"] = a.every_n
        if a.no_yolox: o["yolox"]["enabled"] = False
        if a.no_motion: o["motion"]["enabled"] = False
        run_ball_detection(load_ball_config(a.config, o), base_dir=Path.cwd(), run_id=a.run_id)
    elif a.cmd == "labels-init":
        run = Path(a.ball_run)
        raw = load_json(run / "ball_raw.json")
        video = raw["run"]["config"]["video"]["path"]
        print(init_labels(raw, run / "ball_raw.json", Path(a.out), video, a.suggest_backend))
    elif a.cmd == "annotate":
        from .annotate import annotate
        done, total = annotate(a.labels, a.annotator, a.max_width, a.video)
        print(f"labelled {done}/{total} frames -> {a.labels}")
    elif a.cmd == "evaluate":
        run = Path(a.ball_run)
        raw, labels = load_json(run / "ball_raw.json"), load_json(a.labels)
        if labels["video"]["sha256"] != raw["video"]["sha256"]:
            raise ValueError("labels and ball_raw.json come from different videos (SHA-256 mismatch)")
        res = evaluate(raw, labels, a.tolerance_px)
        res["labels_file"] = str(a.labels)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = run / "evaluations"
        out.mkdir(exist_ok=True)
        write_json(out / f"ball_eval_{stamp}.json", res)
        check_writable(out / f"ball_eval_{stamp}.md").write_text(evaluation_markdown(res, a.labels, raw), encoding="utf-8")
        print(evaluation_markdown(res, a.labels, raw))
    elif a.cmd == "trajectory":
        from .trajectory import build_trajectory
        run = Path(a.ball_run)
        cfg = load_ball_config(a.config)["trajectory"]
        raw = load_json(run / "ball_raw.json")
        labels = load_json(a.labels) if a.labels else None
        if labels is not None and labels["video"]["sha256"] != raw["video"]["sha256"]:
            raise ValueError("labels and ball_raw.json come from different videos (SHA-256 mismatch)")
        feet = None
        if a.pose_run:
            from .trajectory import foot_points_from_pose
            pose = load_json(Path(a.pose_run) / "pose_raw.json")
            if pose["video"]["sha256"] != raw["video"]["sha256"]:
                raise ValueError("pose run and ball_raw.json come from different videos (SHA-256 mismatch)")
            feet = foot_points_from_pose(pose)
        doc = build_trajectory(raw, cfg["backend"], cfg["min_score"], cfg["max_gap_frames"], cfg["max_step_px"], labels, feet)
        p = write_json(run / f"{a.name}.json", doc)
        print(f"{p}: {doc['n_segments']} segments, "
              f"{sum(s['n_detected'] for s in doc['segments'])} detected / {sum(s['n_manual'] for s in doc['segments'])} manual / "
              f"{sum(s['n_interpolated'] for s in doc['segments'])} interpolated points")
    elif a.cmd == "hits":
        from .hits import find_hit_candidates
        run = Path(a.ball_run)
        cfg = load_ball_config(a.config)
        raw = load_json(run / "ball_raw.json")
        traj = load_json(run / f"{a.trajectory}.json")
        with open(Path(a.pose_run) / "pose_raw.json", "r", encoding="utf-8") as fh:
            pose = json.load(fh)
        h = cfg["hits"]
        doc = find_hit_candidates(traj, pose, raw["frame_selection"]["windows"], h["near_wrist_box_heights"], h["min_direction_change_deg"], h["min_wrist_score"])
        write_json(run / f"{a.name}.json", doc)
        check_writable(run / f"{a.name}.md").write_text(_hits_markdown(doc), encoding="utf-8")
        print(_hits_markdown(doc))
    elif a.cmd == "video-review":
        from .video_review import render_review_videos
        out_dir, outputs = render_review_videos(a.ball_run, a.trajectory, a.hits, a.out_name, a.pad_frames, a.codec, full_clip=not a.no_full_clip)
        for o in outputs:
            print(f"{'OK ' if o['verified'] else 'BAD'} {out_dir / o['file']}  {o['width']}x{o['height']} {o['fps']} fps "
                  f"{o['decoded_frames']} frames {o['duration_s']} s {o['codec_written']} {o['size_bytes']:,} bytes")
        if not all(o["verified"] for o in outputs):
            raise RuntimeError("some videos failed verification; see manifest.json")
    return 0
