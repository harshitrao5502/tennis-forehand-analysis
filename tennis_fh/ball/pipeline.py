import datetime as dt
import time
from pathlib import Path

import cv2
import numpy as np

from .. import __version__
from ..config import resolve_path
from ..export import check_writable, prepare_run_dir, write_json
from ..metadata import load_video_metadata
from ..overlay import _text
from ..pipeline import environment, log, slug
from ..video_io import iter_frames, probe_video, sha256_file
from .config import select_frames, window_of
from .detectors import MotionBallDetector, YoloxBallDetector

BALL_SCHEMA_VERSION = "0.1.0"
YOLOX_COLOR = (0, 0, 255)
MOTION_COLOR = (255, 255, 0)

STATUS_DEFINITIONS = {
    "detected": "at least one candidate passed the backend's filters; candidates are unverified and may not be the ball",
    "no_detection": "the backend ran on this frame and produced no candidate; this does not mean the ball was absent",
    "not_evaluable": "the backend could not run on this frame (motion: no previous frame to difference against)",
    "not_run": "the backend is disabled in this run",
}


def build_ball_detectors(cfg, base_dir, exclude_regions):
    yolox = motion = None
    y = cfg["yolox"]
    if y["enabled"]:
        path = resolve_path(y["model_path"], base_dir)
        if not Path(path).is_file():
            raise FileNotFoundError(f"YOLOX weights not found at {path}. See README for the download command.")
        yolox = YoloxBallDetector(path, y["input_size"], y["tile_size"], y["tile_overlap"], y["score_threshold"], y["nms_threshold"],
                                  y["merge_distance_px"], y["min_box_px"], y["max_box_px"], y["top_k"], exclude_regions=exclude_regions,
                                  license_id=y["model_license"], source_url=y["model_source_url"])
    m = cfg["motion"]
    if m["enabled"]:
        motion = MotionBallDetector(m["diff_threshold"], m["hsv_lower"], m["hsv_upper"], m["min_area_px"], m["max_area_px"],
                                    m["max_aspect"], m["top_k"], exclude_regions=exclude_regions)
    return yolox, motion


def _result(cands, diag, short, fi):
    if cands is None:
        return {"status": "not_evaluable", "best": None, "candidates": [], "diagnostics": diag}
    for rank, c in enumerate(cands):
        c["cand_id"] = f"{fi:05d}-{short}{rank}"
    return {"status": "detected" if cands else "no_detection", "best": cands[0] if cands else None, "candidates": cands, "diagnostics": diag}


def _review_cell(frame, rec, centre, crop_px, thumb_px):
    h, w = frame.shape[:2]
    x0 = int(min(max(0, centre[0] - crop_px / 2), max(0, w - crop_px)))
    y0 = int(min(max(0, centre[1] - crop_px / 2), max(0, h - crop_px)))
    crop = frame[y0:y0 + crop_px, x0:x0 + crop_px].copy()
    k = thumb_px / crop_px
    img = cv2.resize(crop, (thumb_px, thumb_px), interpolation=cv2.INTER_CUBIC)
    for name, color in (("motion", MOTION_COLOR), ("yolox_tiled", YOLOX_COLOR)):
        for rank, c in enumerate(rec["detections"].get(name, {}).get("candidates", [])):
            p = (int((c["x"] - x0) * k), int((c["y"] - y0) * k))
            if name == "yolox_tiled":
                cv2.circle(img, p, 9 if rank == 0 else 6, color, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(img, (p[0] - 7, p[1] - 7), (p[0] + 7, p[1] + 7), color, 1)
    y_best = rec["detections"].get("yolox_tiled", {}).get("best")
    _text(img, f"f{rec['frame_index']}", (4, 16), 0.45)
    _text(img, "Y " + (f"{y_best['score']:.2f}" if y_best else "-"), (4, thumb_px - 8), 0.4, (120, 120, 255))
    _text(img, f"crop x{x0} y{y0}", (thumb_px - 110, thumb_px - 8), 0.35)
    return img


def _write_sheet(cells, path, cols, thumb_px):
    rows = (len(cells) + cols - 1) // cols
    sheet = np.zeros((rows * thumb_px, cols * thumb_px, 3), np.uint8)
    for i, img in enumerate(cells):
        r, c = divmod(i, cols)
        sheet[r * thumb_px:(r + 1) * thumb_px, c * thumb_px:(c + 1) * thumb_px] = img
    cv2.imwrite(str(check_writable(path)), sheet)


def run_ball_detection(cfg, base_dir=".", run_id=None, yolox=None, motion=None):
    base_dir = Path(base_dir)
    video_path = resolve_path(cfg["video"]["path"], base_dir)
    if video_path is None:
        raise ValueError("No video path provided. Set video.path in the ball config or pass --video.")
    info = probe_video(video_path)
    meta = load_video_metadata(resolve_path(cfg["metadata_file"], base_dir), slug(Path(video_path).stem))
    video_id = meta["video_id"]
    regions = [g["bbox_xyxy"] for g in meta.get("broadcast_graphics_regions") or []] if cfg["exclude_graphics_regions"] else []
    if yolox is None and motion is None:
        yolox, motion = build_ball_detectors(cfg, base_dir, regions)

    run_id = run_id or "ball_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = prepare_run_dir(resolve_path(cfg["output_dir"], base_dir) / video_id / run_id, False)
    selected = select_frames(cfg["frames"], info["frame_count"])
    windows = cfg["frames"]["windows"]
    log(f"ball detection on {info['filename']}: {len(selected)} of {info['frame_count']} frames -> {run_dir}")
    video_sha = sha256_file(video_path)

    rv = cfg["review"]
    frames, cells, last_centre, timing = [], {w["id"]: [] for w in windows}, {}, {"yolox_tiled": 0.0, "motion": 0.0}
    prev, t0 = None, time.time()
    for fi, ts, frame in iter_frames(video_path, info["fps"]):
        if fi in selected:
            dets = {}
            if yolox is not None:
                t = time.time()
                c, d = yolox.detect(frame)
                timing["yolox_tiled"] += time.time() - t
                dets["yolox_tiled"] = _result(c, d, "y", fi)
            if motion is not None:
                t = time.time()
                c, d = motion.detect(frame, prev)
                timing["motion"] += time.time() - t
                dets["motion"] = _result(c, d, "m", fi)
            wid = window_of(fi, windows)
            rec = {"frame_index": fi, "timestamp_s": round(ts, 6), "candidate_window": wid, "selection_reasons": selected[fi], "detections": dets}
            frames.append(rec)
            if wid is not None:
                best = next((dets[k]["best"] for k in ("yolox_tiled", "motion") if k in dets and dets[k]["best"]), None)
                centre = (best["x"], best["y"]) if best else last_centre.get(wid, (frame.shape[1] / 2, frame.shape[0] / 2))
                last_centre[wid] = centre
                cells[wid].append(_review_cell(frame, rec, centre, rv["crop_px"], rv["thumb_px"]))
            if len(frames) % 25 == 0:
                log(f"ball detection: {len(frames)}/{len(selected)} frames, {time.time() - t0:.0f}s")
        prev = frame
    if not frames:
        raise RuntimeError("No selected frames were read from the video")

    backends = {}
    if yolox is not None:
        backends["yolox_tiled"] = yolox.metadata()
    if motion is not None:
        backends["motion"] = motion.metadata()
    doc = {
        "schema_version": BALL_SCHEMA_VERSION,
        "kind": "ball_raw",
        "video": {"video_id": video_id, "sha256": video_sha, **info},
        "run": {"run_id": run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "pipeline_version": __version__,
                "config": cfg, "environment": environment(), "timing_s": {k: round(v, 1) for k, v in timing.items() if k in backends}},
        "backends": backends,
        "frame_selection": {"mode": cfg["frames"]["mode"], "every_n": cfg["frames"]["every_n"], "windows": windows,
                            "windows_status": "provisional forehand windows; unconfirmed candidates",
                            "n_frames_processed": len(frames), "n_frames_in_video": info["frame_count"],
                            "note": "frames not listed here were not processed; absence from this file says nothing about the ball"},
        "coordinate_system": {"space": "image_pixels", "origin": "top_left", "x_axis": "right", "y_axis": "down", "units": "px",
                              "reference_resolution": [info["width"], info["height"]],
                              "notes": "x, y are candidate box centres in original frame pixels; no temporal filtering, smoothing or interpolation"},
        "status_definitions": STATUS_DEFINITIONS,
        "derived_data": {"trajectory": {"status": "not_computed"}, "hit_candidates": {"status": "not_computed"}},
        "frames": frames,
    }
    write_json(run_dir / "ball_raw.json", doc)
    review_dir = run_dir / "review"
    review_dir.mkdir()
    for w in windows:
        if cells[w["id"]]:
            _write_sheet(cells[w["id"]], review_dir / f"{w['id']}_f{w['frames'][0]}-{w['frames'][1]}.jpg", rv["columns"], rv["thumb_px"])
    (run_dir / "ball_summary.md").write_text(summary_markdown(doc), encoding="utf-8")
    log(f"done: {run_dir}")
    return run_dir


def summary_markdown(doc):
    L = [f"# Ball candidates: {doc['video']['video_id']} ({doc['run']['run_id']})", "",
         f"Processed {doc['frame_selection']['n_frames_processed']} of {doc['frame_selection']['n_frames_in_video']} frames "
         f"(mode `{doc['frame_selection']['mode']}`). Candidates are unverified. Check them against `review/*.jpg` "
         "(red circle: YOLOX, larger = top candidate; cyan square: motion) or label them with `python -m tennis_fh.ball annotate`.", "",
         "Timing (s): " + ", ".join(f"{k} {v}" for k, v in doc["run"]["timing_s"].items()), "",
         "| Scope | frames | " + " | ".join(f"{b} detected | {b} best score median" for b in doc["backends"]) + " |",
         "|---|---|" + "---|---|" * len(doc["backends"])]
    scopes = [("all processed", lambda f: True)] + [(w["id"], lambda f, w=w: f["candidate_window"] == w["id"]) for w in doc["frame_selection"]["windows"]]
    for name, pred in scopes:
        fr = [f for f in doc["frames"] if pred(f)]
        row = [name, str(len(fr))]
        for b in doc["backends"]:
            best = [f["detections"][b]["best"]["score"] for f in fr if f["detections"][b]["best"]]
            row += [f"{len(best)} ({100 * len(best) / max(1, len(fr)):.0f}%)", f"{np.median(best):.2f}" if best else "-"]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "Not established by this file: that any candidate is the ball, ball trajectory, bounces, or racket-ball contact."]
    return "\n".join(L) + "\n"
