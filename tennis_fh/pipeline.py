import datetime as dt
import importlib.metadata
import platform
import re
import time
import json
from pathlib import Path

import numpy as np

from . import SCHEMA_VERSION, __version__
from .appearance import appearance_histogram
from .identity import associate_player, clothing_descriptor
from .config import resolve_path
from .detection import YoloxPersonDetector
from .export import check_writable, prepare_run_dir, write_json
from .geometry import iou
from .keypoints import KEYPOINT_SETS
from .metadata import evaluate_surface_policy, load_video_metadata
from .overlay import OverlayWriter, contact_sheet, render_frame
from .pose import build_pose_backend
from .processing import build_plan
from .court import CourtTracker, locate_person, project, TEMPLATE_POINTS
from .qc import build_qc_report, compute_frame_flags
from .report import qc_markdown
from .target import build_target_chain, select_seed_track, summarise_tracks
from .tracking import IouTracker
from .video_io import iter_frames, iter_selected_frames, probe_video, sha256_file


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
    run_started = time.monotonic()
    base_dir = Path(base_dir)
    video_path = resolve_path(cfg["video"]["path"], base_dir)
    if video_path is None:
        raise ValueError("No video path provided. Set video.path in the config or pass --video.")
    info = probe_video(video_path)
    video_sha = sha256_file(video_path)
    cache_raw, cache_frames = None, None
    reuse = cfg.get("processing", {}).get("reuse_run")
    if reuse:
        source_run = Path(resolve_path(reuse, base_dir))
        cache_raw = json.loads((source_run / "pose_raw.json").read_text())
        if cache_raw["video"]["sha256"] != video_sha:
            raise ValueError("Saved detections belong to a different source video.")
        cache_frames = {f["frame_index"]: f for f in json.loads((source_run / "tracks.json").read_text())["frames"]}
    video_id = slug(Path(video_path).stem)
    meta = load_video_metadata(resolve_path(cfg["metadata_file"], base_dir), video_id)
    video_id = meta["video_id"]
    dcfg = cfg["detector"]
    det_path = resolve_path(dcfg["model_path"], base_dir)
    if detector is None and cache_frames is None:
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
    if cfg["target"]["mode"] == "appearance" and cfg["target"]["player_selection"].get("video_sha256") != video_sha:
        raise ValueError("Player references belong to a different source video. Select the player again.")

    vcfg = cfg["video"]
    indices, movement_frames, plan = build_plan(info, cfg["processing"]["mode"], vcfg["start_s"] or 0, vcfg["end_s"],
        [r["frame_index"] for r in (cfg["target"].get("player_selection") or {}).get("references", [])], vcfg["stride"])
    if cache_frames is not None:
        start_frame = round((vcfg["start_s"] or 0) * info["fps"])
        end_frame = round((vcfg["end_s"] if vcfg["end_s"] is not None else info["duration_s"]) * info["fps"])
        indices = sorted(fi for fi in cache_frames if start_frame <= fi < end_frame)
        if not indices or cfg["processing"]["mode"] == "fast" and len(indices) > 2400:
            raise ValueError("Saved detection sampling is incompatible with this fast update.")
        old_kinds = {f["frame_index"]: f.get("sample_kind", "movement") for f in cache_raw["frames"]}
        movement_frames = {fi for fi in indices if old_kinds.get(fi) == "movement"}
        plan = {**cache_raw.get("frame_selection", plan), "planned_frames": len(indices), "planned_pose_frames": len(movement_frames),
                "reused_detection_samples": len(indices), "court_analysis": True}
    if plan["mode"] == "fast" and cfg["overlay"]["enabled"]:
        raise ValueError("Fast overview uses source playback. Disable overlay, or choose continuous/full analysis to render a video.")
    progress_total = len(indices) + len(movement_frames)
    progress_start = time.monotonic()
    def progress(done, stage):
        elapsed = time.monotonic() - progress_start
        print("PROGRESS " + json.dumps({"processed": done, "total": progress_total, "stage": stage,
              "elapsed_s": round(elapsed, 1), "eta_s": round(elapsed / done * (progress_total - done)) if done >= 20 else None}), flush=True)
    log(f"Work plan: {len(indices)} detection samples, up to {len(movement_frames)} pose samples; {plan['scope']}")
    frames = []
    court_segment, previous_court, previous_court_frame = 0, None, -10000
    court_tracker = CourtTracker()
    t0 = time.time()
    for fi, ts, frame in iter_selected_frames(video_path, info["fps"], indices):
        if frame.shape[1] != info["width"] or frame.shape[0] != info["height"]:
            raise RuntimeError(f"Frame {fi} has size {frame.shape[1]}x{frame.shape[0]}, expected {info['width']}x{info['height']}")
        if cache_frames is not None:
            cached = cache_frames[fi]["detections"]
            boxes = [d["bbox_xyxy"] for d in cached]
            scores = [d["detection_score"] for d in cached]
            ids = [d["track_id"] for d in cached]
        else:
            boxes, scores = detector(frame)
            ids = tracker.update(boxes, fi)
        if fi - previous_court_frame > info["fps"] * .35:
            court_tracker = CourtTracker()
        court = court_tracker.update(frame, fi, info["fps"], boxes) if cfg["target"]["mode"] == "appearance" else None
        if court:
            changed = previous_court is None or fi - previous_court_frame > info["fps"] * .35
            if previous_court is not None:
                changed = changed or np.median(np.linalg.norm(project(TEMPLATE_POINTS, court["world_to_image"]) - project(TEMPLATE_POINTS, previous_court["world_to_image"]), axis=1)) > info["width"] * .08
            if changed:
                court_segment += 1
            court.update(segment=court_segment)
        previous_court, previous_court_frame = court, fi
        dets = [{"track_id": int(tid), "bbox_xyxy": [round(float(v), 2) for v in b], "detection_score": round(float(s), 4), "_hist": appearance_histogram(frame, b),
                 "_clothing": clothing_descriptor(frame, b) if cfg["target"]["mode"] == "appearance" else None,
                 "_court_position": locate_person(b, court)}
                for b, s, tid in zip(boxes, scores, ids)]
        frames.append({"frame_index": fi, "timestamp_s": round(ts, 6), "detections": dets,
                       "court": court,
                       "sample_kind": "movement" if fi in movement_frames else "overview"})
        if len(frames) % 25 == 0 or len(frames) == len(indices):
            progress(len(frames), "Finding your selected player")
        if len(frames) % 100 == 0:
            log(f"pass 1 (detect+track): {len(frames)} frames, {time.time() - t0:.0f}s")
    if not frames:
        raise RuntimeError("No frames were read from the video")
    log(f"pass 1 done: {len(frames)} frames in {time.time() - t0:.0f}s")

    tracks = summarise_tracks(frames)
    identity_decisions, identity_report = {}, None
    if cfg["target"]["mode"] == "appearance":
        player = cfg["target"]["player_selection"]
        if player.get("video_sha256") != video_sha:
            raise ValueError("Player references belong to a different version of the source video. Select the player again.")
        targets, identity_decisions, chain, identity_report = associate_player(frames, player, info["fps"])
        identity_report.update(sampling_scope=plan["scope"], coverage_unit="sampled_frames" if plan["mode"] != "full" else "frames")
        if plan["mode"] == "fast":
            identity_report["limits"] += " Sparse overview matches are independent clothing snapshots; identity between sampled moments is unobserved."
        if not targets:
            raise ValueError("The selected player could not be matched. Choose a clearer reference or add another view of the same player.")
        seed_id = next(iter(targets.values()))["track_id"]
        ref_hist = None  # Clothing matching already checks every detection; the old torso histogram is not this identity rubric.
        selection = {"mode": "appearance", "reason": "user_selected_clothing_references", "description": player.get("description", ""),
                     "reference_frames": identity_report["reference_frames"], "confirmed_by_user": True}
    else:
        seed_id, selection = select_seed_track(tracks, frames, cfg["target"], info["height"])
        chain, ref_hist = build_target_chain(tracks, seed_id, cfg["target"])
        targets = {f["frame_index"]: d for f in frames for d in f["detections"] if any(
            d["track_id"] == link["track_id"] and link["first_frame"] <= f["frame_index"] <= link["last_frame"] for link in chain)}
    log(f"target seed track {seed_id}; chain {[c['track_id'] for c in chain]}")
    for sample in frames:
        for detection in sample["detections"]:
            detection.pop("_clothing", None)

    records = []
    overlay = None
    if cfg["overlay"]["enabled"]:
        out_h = int(round(info["height"] * cfg["overlay"]["width"] / info["width"]))
        overlay = OverlayWriter(check_writable(run_dir / "overlay.mp4"), plan["movement_fps"], (cfg["overlay"]["width"], out_h))
    n_sheet = cfg["overlay"]["contact_sheet_frames"]
    by_index = {f["frame_index"]: f for f in frames}
    pose_failures = 0
    present_idx = list(targets)
    sheet_idx = set(np.array(present_idx)[np.linspace(0, len(present_idx) - 1, min(n_sheet, len(present_idx))).astype(int)].tolist()) if present_idx else set()
    sheet_samples = []
    t1 = time.time()
    for fi in indices:
        f = by_index[fi]
        tgt = targets.get(fi)
        small_court_target = tgt is not None and f.get("court") is not None and tgt["bbox_xyxy"][3] - tgt["bbox_xyxy"][1] < cfg["qc"]["min_reliable_box_height_px"]
        rec = {
            "frame_index": fi,
            "timestamp_s": f["timestamp_s"],
            "target_status": "detected" if tgt else "not_detected",
            "target": None if tgt is None else {k: tgt[k] for k in ("track_id", "bbox_xyxy", "detection_score")},
            "overlapping_detections": [] if tgt is None else [
                {"track_id": d["track_id"], "iou": round(iou(tgt["bbox_xyxy"], d["bbox_xyxy"]), 4)}
                for d in f["detections"] if d is not tgt and iou(tgt["bbox_xyxy"], d["bbox_xyxy"]) > 0
            ],
            "pose_status": "not_run" if pose_backend is None else ("skipped_no_target" if tgt is None else "skipped_sampling" if fi not in movement_frames else "skipped_small_target" if small_court_target else "estimated"),
            "sample_kind": f["sample_kind"],
            "pose": None,
            "all_detections": f["detections"],
            "_hist": None if tgt is None else tgt["_hist"],
        }
        if identity_report is not None:
            rec["player_identity"] = identity_decisions[fi]
            rec["court"] = f.get("court")
            if tgt is not None and tgt.get("_court_position") is not None:
                rec["target"]["court_position"] = tgt["_court_position"]
        records.append(rec)
    rec_map = {r["frame_index"]: r for r in records}
    pose_indices = [fi for fi in indices if rec_map[fi]["pose_status"] == "estimated"] if pose_backend is not None else []
    progress_total = len(indices) + len(pose_indices)
    for count, (fi, ts, frame) in enumerate(iter_selected_frames(video_path, info["fps"], pose_indices), 1):
        rec = rec_map[fi]
        tgt = targets[fi]
        if pose_backend is not None:
            try:
                k, s = pose_backend.estimate(frame, tgt["bbox_xyxy"])
                rec["pose"] = {"keypoints": [[round(float(x), 2), round(float(y), 2), round(float(c), 4)] for (x, y), c in zip(k, s)]}
            except Exception as exc:
                rec["pose_status"] = "failed"
                rec["pose_error"] = repr(exc)
                pose_failures += 1
        if count % 25 == 0 or count == len(pose_indices):
            progress(len(indices) + count, "Measuring sampled body movement")
        if count % 100 == 0:
            log(f"pass 2 (pose+overlay): {count} frames, {time.time() - t1:.0f}s")

    compute_frame_flags(records, ref_hist, chain, cfg["qc"], (info["width"], info["height"]), meta["broadcast_graphics_regions"])
    if overlay is not None:
        rec_map = {r["frame_index"]: r for r in records}
        for fi, ts, frame in iter_selected_frames(video_path, info["fps"], indices):
            rec = rec_map[fi]
            overlay.write(render_frame(frame, rec, skeleton, cfg["qc"], cfg["overlay"]))
            if fi in sheet_idx:
                sheet_samples.append((frame.copy(), rec))
        overlay.close()
        contact_sheet(sheet_samples, skeleton, cfg["qc"], check_writable(run_dir / "contact_sheet.jpg"))
    log(f"pass 2 done in {time.time() - t1:.0f}s")

    pose_ran = pose_backend is not None and bool(pose_indices)
    pose_reason = None if pose_ran else cfg["pose"].get("not_run_reason") or ("Court movement was analysed; selected boxes were too small for reliable joint detail." if pose_backend is not None else "pose.backend set to none")
    det_meta = (cache_raw["models"]["detector"] if cache_raw is not None else getattr(detector, "metadata", lambda: None)()) or {
        "backend": "yolox_onnx", "file": Path(det_path).name, "sha256": sha256_file(det_path) if Path(det_path).is_file() else None,
        "source_url": dcfg["model_source_url"], "license": dcfg["model_license"], "classes_used": ["person (COCO class 0)"],
        "input_size": dcfg["input_size"], "score_threshold": dcfg["score_threshold"], "nms_threshold": dcfg["nms_threshold"],
        "min_box_height_px": dcfg["min_box_height_px"], "tiles": dcfg["tiles"],
    }
    pose_meta = {"status": "estimated", **pose_backend.metadata()} if pose_ran else {
        "status": "not_run", "reason": pose_reason, "configured_backend": cfg["pose"]["model"], "configured_keypoint_set": kp_set}
    video_block = {"video_id": video_id, "sha256": video_sha, **info}
    run_block = {"run_id": run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "pipeline_version": __version__,
                 "config": cfg, "environment": environment(), "pose_failures": pose_failures,
                 "performance": {"elapsed_s": round(time.monotonic() - run_started, 2), "detection_samples": len(indices),
                                 "detector_calls": 0 if cache_frames is not None else len(indices),
                                 "pose_calls": len(pose_indices)}}
    raw = {
        "schema_version": SCHEMA_VERSION,
        "kind": "pose_raw",
        "video": video_block,
        "run": run_block,
        "models": {"detector": det_meta, "pose": pose_meta},
        "keypoint_schema": {"name": kp_set, "names": names, "skeleton": skeleton, "row_format": ["x", "y", "score"]},
        "coordinate_system": {"space": "image_pixels", "origin": "top_left", "x_axis": "right", "y_axis": "down", "units": "px",
                              "reference_resolution": [info["width"], info["height"]], "notes": "raw model output mapped to original frame pixels; no smoothing, interpolation or filtering"},
        "target": {"selection": selection, "seed_track_id": seed_id, "track_chain": chain, "manual_review_status": "pending",
                   "identity": identity_report},
        "derived_data": {"normalized_coordinates": {"status": "not_computed", "location": None}, "features": {"status": "not_computed", "location": None}},
        "frame_selection": plan,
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
    progress(progress_total, "Analysis measurements complete")
    log(f"done: {run_dir}")
    return run_dir

