import datetime as dt
import importlib.metadata
import platform
import re
import time
from pathlib import Path

import numpy as np

from . import SCHEMA_VERSION, __version__
from .appearance import appearance_histogram
from .config import resolve_path
from .detection import YoloxPersonDetector
from .export import check_writable, prepare_run_dir, write_json
from .geometry import iou
from .keypoints import KEYPOINT_SETS
from .metadata import evaluate_surface_policy, load_video_metadata
from .overlay import OverlayWriter, contact_sheet, render_frame
from .pose import build_pose_backend
from .qc import build_qc_report, compute_frame_flags
from .report import qc_markdown
from .target import build_target_chain, select_seed_track, summarise_tracks
from .tracking import IouTracker
from .video_io import iter_frames, probe_video, sha256_file


def _ver(pkg):
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: _ver(p) for p in ["numpy", "opencv-python", "onnxruntime", "rtmlib", "jsonschema", "PyYAML"]},
    }


def log(msg):
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cfg, base_dir=".", run_id=None, detector=None, pose_backend=None):
    base_dir = Path(base_dir)
    video_path = resolve_path(cfg["video"]["path"], base_dir)
    if video_path is None:
        raise ValueError("No video path provided. Set video.path in the config or pass --video.")
    info = probe_video(video_path)
    video_id = slug(Path(video_path).stem)
    meta = load_video_metadata(resolve_path(cfg["metadata_file"], base_dir), video_id)
    video_id = meta["video_id"]
    dcfg = cfg["detector"]
    det_path = resolve_path(dcfg["model_path"], base_dir)
    if detector is None:
        if not Path(det_path).is_file():
            raise FileNotFoundError(f"Detector weights not found at {det_path}. See README for the download command.")
        detector = YoloxPersonDetector(det_path, dcfg["input_size"], dcfg["score_threshold"], dcfg["nms_threshold"], dcfg["min_box_height_px"], dcfg["tiles"])
    tcfg = cfg["tracker"]
    tracker = IouTracker(tcfg["iou_match_threshold"], tcfg["max_center_jump_ratio"], tcfg["max_age_frames"])
    if pose_backend is None:
        pose_backend = build_pose_backend(cfg["pose"])
    kp_set = cfg["pose"]["keypoint_set"]
    names, skeleton = KEYPOINT_SETS[kp_set]["names"], KEYPOINT_SETS[kp_set]["skeleton"]

    run_id = run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = prepare_run_dir(resolve_path(cfg["output_dir"], base_dir) / video_id / run_id, cfg["overwrite"])
    log(f"video {info['filename']} {info['width']}x{info['height']} @ {info['fps']:.3f} fps, {info['frame_count']} frames -> {run_dir}")
    video_sha = sha256_file(video_path)

    vcfg = cfg["video"]
    frames = []
    t0 = time.time()
    for fi, ts, frame in iter_frames(video_path, info["fps"], vcfg["start_s"], vcfg["end_s"], vcfg["stride"]):
        if frame.shape[1] != info["width"] or frame.shape[0] != info["height"]:
            raise RuntimeError(f"Frame {fi} has size {frame.shape[1]}x{frame.shape[0]}, expected {info['width']}x{info['height']}")
        boxes, scores = detector(frame)
        ids = tracker.update(boxes, fi)
        dets = [{"track_id": int(tid), "bbox_xyxy": [round(float(v), 2) for v in b], "detection_score": round(float(s), 4), "_hist": appearance_histogram(frame, b)}
                for b, s, tid in zip(boxes, scores, ids)]
        frames.append({"frame_index": fi, "timestamp_s": round(ts, 6), "detections": dets})
        if len(frames) % 100 == 0:
            log(f"pass 1 (detect+track): {len(frames)} frames, {time.time() - t0:.0f}s")
    if not frames:
        raise RuntimeError("No frames were read from the video")
    log(f"pass 1 done: {len(frames)} frames in {time.time() - t0:.0f}s")

    tracks = summarise_tracks(frames)
    seed_id, selection = select_seed_track(tracks, frames, cfg["target"], info["height"])
    chain, ref_hist = build_target_chain(tracks, seed_id, cfg["target"])
    chain_ranges = [(c["track_id"], c["first_frame"], c["last_frame"]) for c in chain]
    log(f"target seed track {seed_id}; chain {[c['track_id'] for c in chain]}")

    records = []
    overlay = None
    if cfg["overlay"]["enabled"]:
        out_h = int(round(info["height"] * cfg["overlay"]["width"] / info["width"]))
        overlay = OverlayWriter(check_writable(run_dir / "overlay.mp4"), info["fps"] / vcfg["stride"], (cfg["overlay"]["width"], out_h))
    n_sheet = cfg["overlay"]["contact_sheet_frames"]
    by_index = {f["frame_index"]: f for f in frames}
    pose_failures = 0
    present_idx = []
    for f in frames:
        tgt = None
        for d in f["detections"]:
            if any(d["track_id"] == tid and a <= f["frame_index"] <= b for tid, a, b in chain_ranges):
                tgt = d
                break
        if tgt is not None:
            present_idx.append(f["frame_index"])
    sheet_idx = set(np.array(present_idx)[np.linspace(0, len(present_idx) - 1, min(n_sheet, len(present_idx))).astype(int)].tolist()) if present_idx else set()
    sheet_samples = []
    t1 = time.time()
    for fi, ts, frame in iter_frames(video_path, info["fps"], vcfg["start_s"], vcfg["end_s"], vcfg["stride"]):
        f = by_index[fi]
        tgt = next((d for d in f["detections"] if any(d["track_id"] == tid and a <= fi <= b for tid, a, b in chain_ranges)), None)
        rec = {
            "frame_index": fi,
            "timestamp_s": f["timestamp_s"],
            "target_status": "detected" if tgt else "not_detected",
            "target": None if tgt is None else {k: tgt[k] for k in ("track_id", "bbox_xyxy", "detection_score")},
            "overlapping_detections": [] if tgt is None else [
                {"track_id": d["track_id"], "iou": round(iou(tgt["bbox_xyxy"], d["bbox_xyxy"]), 4)}
                for d in f["detections"] if d is not tgt and iou(tgt["bbox_xyxy"], d["bbox_xyxy"]) > 0
            ],
            "pose_status": "not_run" if pose_backend is None else ("skipped_no_target" if tgt is None else "estimated"),
            "pose": None,
            "all_detections": f["detections"],
            "_hist": None if tgt is None else tgt["_hist"],
        }
        if pose_backend is not None and tgt is not None:
            try:
                k, s = pose_backend.estimate(frame, tgt["bbox_xyxy"])
                rec["pose"] = {"keypoints": [[round(float(x), 2), round(float(y), 2), round(float(c), 4)] for (x, y), c in zip(k, s)]}
            except Exception as exc:
                rec["pose_status"] = "failed"
                rec["pose_error"] = repr(exc)
                pose_failures += 1
        records.append(rec)
        if len(records) % 100 == 0:
            log(f"pass 2 (pose+overlay): {len(records)} frames, {time.time() - t1:.0f}s")

    compute_frame_flags(records, ref_hist, chain, cfg["qc"], (info["width"], info["height"]), meta["broadcast_graphics_regions"])
    if overlay is not None:
        rec_map = {r["frame_index"]: r for r in records}
        for fi, ts, frame in iter_frames(video_path, info["fps"], vcfg["start_s"], vcfg["end_s"], vcfg["stride"]):
            rec = rec_map[fi]
            overlay.write(render_frame(frame, rec, skeleton, cfg["qc"], cfg["overlay"]))
            if fi in sheet_idx:
                sheet_samples.append((frame.copy(), rec))
        overlay.close()
        contact_sheet(sheet_samples, skeleton, cfg["qc"], check_writable(run_dir / "contact_sheet.jpg"))
    log(f"pass 2 done in {time.time() - t1:.0f}s")

    pose_ran = pose_backend is not None
    pose_reason = None if pose_ran else cfg["pose"].get("not_run_reason") or "pose.backend set to none"
    det_meta = getattr(detector, "metadata", lambda: None)() or {
        "backend": "yolox_onnx", "file": Path(det_path).name, "sha256": sha256_file(det_path) if Path(det_path).is_file() else None,
        "source_url": dcfg["model_source_url"], "license": dcfg["model_license"], "classes_used": ["person (COCO class 0)"],
        "input_size": dcfg["input_size"], "score_threshold": dcfg["score_threshold"], "nms_threshold": dcfg["nms_threshold"],
        "min_box_height_px": dcfg["min_box_height_px"], "tiles": dcfg["tiles"],
    }
    pose_meta = {"status": "estimated", **pose_backend.metadata()} if pose_ran else {
        "status": "not_run", "reason": pose_reason, "configured_backend": cfg["pose"]["model"], "configured_keypoint_set": kp_set}
    video_block = {"video_id": video_id, "sha256": video_sha, **info}
    run_block = {"run_id": run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "pipeline_version": __version__,
                 "config": cfg, "environment": environment(), "pose_failures": pose_failures}
    raw = {
        "schema_version": SCHEMA_VERSION,
        "kind": "pose_raw",
        "video": video_block,
        "run": run_block,
        "models": {"detector": det_meta, "pose": pose_meta},
        "keypoint_schema": {"name": kp_set, "names": names, "skeleton": skeleton, "row_format": ["x", "y", "score"]},
        "coordinate_system": {"space": "image_pixels", "origin": "top_left", "x_axis": "right", "y_axis": "down", "units": "px",
                              "reference_resolution": [info["width"], info["height"]], "notes": "raw model output mapped to original frame pixels; no smoothing, interpolation or filtering"},
        "target": {"selection": selection, "seed_track_id": seed_id, "track_chain": chain, "manual_review_status": "pending"},
        "derived_data": {"normalized_coordinates": {"status": "not_computed", "location": None}, "features": {"status": "not_computed", "location": None}},
        "frames": [{k: v for k, v in r.items() if k not in ("all_detections",)} for r in records],
    }
    write_json(run_dir / "pose_raw.json", raw, schema_name="pose_raw.schema.json")
    tracks_doc = {
        "schema_version": SCHEMA_VERSION, "kind": "tracks", "video_id": video_id, "run_id": run_id,
        "tracks": [{k: v for k, v in t.items() if k not in ("frames", "boxes", "hists")} for t in tracks.values()],
        "frames": [{"frame_index": f["frame_index"], "timestamp_s": f["timestamp_s"], "detections": f["detections"]} for f in frames],
    }
    write_json(run_dir / "tracks.json", tracks_doc)
    meta_doc = {"schema_version": SCHEMA_VERSION, "kind": "video_metadata", **meta,
                "surface_policy": evaluate_surface_policy(meta["surface"], cfg["dataset"]["preferred_surface"]),
                "technical": {k: info[k] for k in ("filename", "width", "height", "fps", "frame_count", "duration_s", "codec", "variable_frame_rate", "frame_interval_s")},
                "file_sha256": video_sha}
    write_json(run_dir / "video_metadata.json", meta_doc, schema_name="video_metadata.schema.json")
    qc = build_qc_report(records, chain, names, cfg["qc"], info["fps"], pose_ran, pose_reason)
    qc_doc = {"schema_version": SCHEMA_VERSION, "kind": "qc_report", "video_id": video_id, "run_id": run_id, **qc}
    write_json(run_dir / "qc_report.json", qc_doc)
    md = check_writable(run_dir / "qc_report.md")
    md.write_text(qc_markdown(qc_doc, meta_doc, raw), encoding="utf-8")
    log(f"done: {run_dir}")
    return run_dir

