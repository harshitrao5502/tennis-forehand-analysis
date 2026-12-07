"""Local CourtLab dashboard. Run with python -m tennis_fh.dashboard."""

import argparse
import copy
import datetime as dt
import html
import hashlib
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlencode, urlparse
from urllib.request import urlopen
import uuid
import zipfile

from .video_io import probe_video
from .metadata import SURFACES, default_video_metadata
from .pipeline import slug
from .feedback import FEEDBACK_VERSION, build_feedback
from .geometry import iou
from .processing import build_plan
from .court import ZONES, mapping_from_points
from .court_playback import CourtPlayback
from .shot_events import LABELS, MISSES, OUTCOMES, context_for_event
from .shot_review import validate_interval
from .strokes import STROKE_TYPES, build_stroke_report
from .stroke_scan import SCAN_VERSION

ASSETS = Path(__file__).with_name("dashboard_assets")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
MAX_UPLOAD = 512 * 1024 * 1024


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def ffmpeg_binary():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def youtube_id(value):
    value = str(value).strip()
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    if host in {"youtu.be", "www.youtu.be"}:
        candidate = parsed.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        candidate = parse_qs(parsed.query).get("v", [""])[0]
        if not candidate and parsed.path.startswith(("/shorts/", "/embed/", "/live/")):
            candidate = parsed.path.split("/")[2]
    else:
        candidate = value
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ValueError("Enter a valid YouTube video URL.")
    return candidate


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.directory = self.root / ".dashboard"
        self.directory.mkdir(exist_ok=True)
        (self.directory / "media").mkdir(exist_ok=True)
        self.court_playback = CourtPlayback()
        self.path = self.directory / "workspace.json"
        self.lock = threading.RLock()
        self.data = read_json(self.path, {"videos": [], "sources": [], "clips": [], "jobs": [], "reviews": {}})
        self.data.setdefault("profiles", [])
        self.data.setdefault("enhancements", {})
        self.data.setdefault("hit_reviews", {})
        self.api_key = os.environ.get("YOUTUBE_API_KEY", "")
        self.binary_directory = self.directory / "bin"
        self.binary_directory.mkdir(exist_ok=True)
        binary = ffmpeg_binary()
        if binary and os.name != "nt":
            link = self.binary_directory / "ffmpeg"
            if link.is_symlink() and str(link.readlink()) != binary:
                link.unlink()
            if not link.exists():
                link.symlink_to(binary)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="courtlab")
        self.short_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="courtlab-short-clips")
        self.preview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="courtlab-preview")
        self.shot_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="courtlab-shots")
        self.stroke_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="courtlab-strokes")
        self.processes = {}
        for job in self.data["jobs"]:
            if job["status"] in {"queued", "running"}:
                job.update(status="interrupted", message="Dashboard restarted. Create a new job to try again.")
        self.save()

    def save(self):
        with self.lock:
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.data, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(self.path)

    def item(self, collection, identifier):
        with self.lock:
            for row in self.data[collection]:
                if row["id"] == identifier:
                    return copy.deepcopy(row)
        raise ValueError(f"{collection.rstrip('s').capitalize()} not found.")

    def create_profile(self, name, handedness="right"):
        if not isinstance(name, str):
            raise ValueError("Enter the player's name.")
        name = " ".join(name.split())
        if not name or len(name) > 80:
            raise ValueError("Player names must be between 1 and 80 characters.")
        if handedness not in {"right", "left"}:
            raise ValueError("Choose a right-handed or left-handed player.")
        profile = {"id": uuid.uuid4().hex, "name": name, "handedness": handedness, "created_at": now()}
        with self.lock:
            self.data["profiles"].append(profile)
            self.save()
        return profile

    def assign_video(self, identifier, profile_id):
        profile = self.item("profiles", profile_id)
        with self.lock:
            video = self.item("videos", identifier)
            if video.get("profile_id") and video["profile_id"] != profile["id"]:
                raise ValueError("This video already belongs to another player profile.")
            if any(job["video_id"] == identifier and job["status"] in {"queued", "running"} for job in self.data["jobs"]):
                raise ValueError("Wait for this video's analysis to finish before assigning it.")
            next(row for row in self.data["videos"] if row["id"] == identifier)["profile_id"] = profile["id"]
            for job in self.data["jobs"]:
                if job["video_id"] == identifier:
                    job["profile_id"] = profile["id"]
            for clip in self.data["clips"]:
                if clip["video_id"] == identifier:
                    clip["profile_id"] = profile["id"]
            self.save()
        return {"ok": True, "profile_id": profile["id"]}

    def add_video(self, path, title=None, source_id=None, owned=False, surface="unknown", profile_id=None):
        path = Path(path).expanduser().resolve()
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError("Choose an MP4, MOV, M4V, AVI, MKV or WebM video.")
        if surface not in SURFACES:
            raise ValueError("Choose a supported court surface.")
        if profile_id:
            self.item("profiles", profile_id)
        info = probe_video(path)
        if not info["frame_count"] or not info["fps"]:
            raise ValueError("This video has no decodable frames.")
        if source_id:
            self.item("sources", source_id)
        row = {"id": uuid.uuid4().hex, "title": str(title or path.stem)[:180], "path": str(path),
               "filename": path.name, "created_at": now(), "source_id": source_id, "owned": owned,
               "size_bytes": path.stat().st_size, "surface": surface, "profile_id": profile_id,
               "surface_status": "reported" if surface != "unknown" else "unknown", **info}
        with self.lock:
            self.data["videos"].insert(0, row)
            self.save()
        return row

    def runs(self):
        result = []
        runs_root = self.root / "runs"
        for kind, filename in [("pose", "pose_raw.json"), ("ball", "ball_raw.json")]:
            for path in sorted(runs_root.glob(f"*/*/{filename}"), reverse=True):
                raw = read_json(path)
                directory = path.parent
                qc = read_json(directory / "qc_report.json", {})
                hits = read_json(directory / "hit_candidates.json", {})
                selection = raw.get("frame_selection", {})
                video = raw.get("video", {})
                metadata = self.run_metadata(directory, raw)
                rel = directory.relative_to(runs_root).as_posix()
                result.append({"id": rel, "name": directory.name, "kind": kind,
                               "video_id": video.get("video_id"), "filename": video.get("filename"),
                               "created_at": raw.get("run", {}).get("created_utc"),
                               "frames": qc.get("frames_processed", selection.get("n_frames_processed", len(raw.get("frames", [])))),
                               "duration": video.get("duration_s", 0), "fps": video.get("fps", 0),
                               "width": video.get("width", 0), "height": video.get("height", 0),
                               "presence": qc.get("target_presence_rate"),
                               "segments": len(qc.get("usable_segments", [])), "candidates": hits.get("n_candidates", 0),
                               "overlay": (directory / "overlay.mp4").is_file(),
                               "surface": metadata.get("surface", {"value": "unknown", "status": "unknown"}),
                               "files": [{"name": f.name, "size": f.stat().st_size} for f in directory.iterdir()
                                         if f.is_file() and f.suffix in {".json", ".md", ".mp4", ".jpg"}],
                               "review": self.data["reviews"].get(rel, {"status": "pending", "notes": ""})})
        return sorted(result, key=lambda r: r.get("created_at") or "", reverse=True)

    def run_directory(self, identifier):
        root = (self.root / "runs").resolve()
        path = (root / identifier).resolve()
        if not path.is_relative_to(root) or len(path.relative_to(root).parts) != 2 or not path.is_dir():
            raise ValueError("Analysis run not found.")
        return path

    def run_metadata(self, directory, raw=None):
        path = directory / "video_metadata.json"
        if not path.is_file() and raw:
            configured = raw.get("run", {}).get("config", {}).get("metadata_file")
            if configured:
                candidate = (self.root / configured).resolve()
                if candidate.is_relative_to(self.root) and candidate.suffix == ".json" and candidate.is_file():
                    return read_json(candidate, {})
        if not path.is_file():
            path = next(directory.parent.glob("*/video_metadata.json"), path)
        return read_json(path, {})

    def state(self):
        with self.lock:
            data = copy.deepcopy(self.data)
        for video in data["videos"]:
            video["available"] = Path(video.pop("path")).is_file()
            if video.get("player_selection"):
                for reference in video["player_selection"]["references"]:
                    reference.pop("descriptor", None)
                    reference.pop("negative_descriptors", None)
        for clip in data["clips"]:
            clip["available"] = Path(clip.pop("path")).is_file()
        for job in data["jobs"]:
            if job.get("player_selection"):
                for reference in job["player_selection"]["references"]:
                    reference.pop("descriptor", None)
                    reference.pop("negative_descriptors", None)
        runs = self.runs()
        return {**data, "runs": runs, "system": {
            "detector": (self.root / "models/yolox_m.onnx").is_file(),
            "pose": (self.root / "models/rtmpose-halpe26.onnx").is_file(),
            "ball_tracker": self.ball_model().is_file(),
            "ffmpeg": bool(ffmpeg_binary()), "youtube": bool(self.api_key),
            "disk_free_bytes": shutil.disk_usage(self.root).free, "max_upload_bytes": MAX_UPLOAD,
            "python": sys.version.split()[0], "workspace": self.root.name,
        }}

    def detail(self, identifier):
        directory = self.run_directory(identifier)
        qc = read_json(directory / "qc_report.json", {})
        hits = read_json(directory / "hit_candidates.json", {})
        pose = read_json(directory / "pose_raw.json", {})
        frames = pose.get("frames", [])
        step = max(1, math.ceil(len(frames) / (180 if (directory / "overlay.mp4").is_file() else 5000)))
        samples = [{"frame": f["frame_index"], "time": f["timestamp_s"], "target": f.get("target"),
                    "court": f.get("court"),
                    "keypoints": (f.get("pose") or {}).get("keypoints"), "status": f.get("pose_status")}
                   for f in frames[::step]]
        source = self.source_video(identifier)
        processing = pose.get("frame_selection", {})
        can_enhance = source is not None and not (processing.get("mode") == "fast" and processing.get("source_seconds", 0) > 120)
        return {"qc": qc, "hits": hits, "video": pose.get("video", {}), "samples": samples,
                "source_video_id": source["id"] if source else None, "processing": processing,
                "court_playback": source is not None, "court_zones": ZONES,
                "enhanced": self.enhancement_directory(identifier) is not None,
                "can_enhance": can_enhance,
                "metadata": self.run_metadata(directory),
                "skeleton": pose.get("keypoint_schema", {}).get("skeleton", []),
                "review": self.data["reviews"].get(identifier, {"status": "pending", "notes": ""})}

    def court_window(self, identifier, time_s):
        self.run_directory(identifier)
        video = self.source_video(identifier)
        if video is None:
            raise ValueError("Original source video is unavailable.")
        with self.lock:
            calibration = copy.deepcopy(self.data.get("court_calibrations", {}).get(identifier))
        return self.court_playback.window(video, time_s, calibration)

    def calibrate_court(self, body):
        identifier = body.get("run")
        self.run_directory(identifier)
        video = self.source_video(identifier)
        if video is None:
            raise ValueError("Original source video is unavailable.")
        frame = int(body.get("frame_index", 0))
        if not 0 <= frame < video["frame_count"]:
            raise ValueError("Choose a calibration frame inside the source video.")
        mapping = mapping_from_points(body.get("points"), body.get("preset", "full"), frame)
        mapping["input"] = {"points": body["points"], "preset": body.get("preset", "full"), "frame_index": frame}
        with self.lock:
            self.data.setdefault("court_calibrations", {})[identifier] = mapping
            self.save()
        return {"saved": True, "frame_index": frame}

    def feedback(self, identifier, handedness=None, camera_view=None):
        directory = self.run_directory(identifier)
        saved = read_json(directory / "feedback.json", {})
        enhanced_directory = self.enhancement_directory(identifier)
        spatial_path = enhanced_directory / "spatial_analysis.json" if enhanced_directory else None
        spatial_stat = spatial_path.stat() if spatial_path else None
        if saved.get("schema_version") == FEEDBACK_VERSION and handedness is None and camera_view is None and spatial_path is None:
            report = saved
        else:
            raw_path, qc_path = directory / "pose_raw.json", directory / "qc_report.json"
            if not raw_path.is_file():
                if not saved:
                    raise ValueError("This report needs a player pose analysis.")
                report = saved
            else:
                hand = handedness or saved.get("handedness", "right")
                view = camera_view or saved.get("camera_view", "unknown")
                raw_stat = raw_path.stat()
                qc_stat = qc_path.stat() if qc_path.is_file() else None
                key = hashlib.sha256(json.dumps([identifier, FEEDBACK_VERSION, hand, view,
                                                raw_stat.st_mtime_ns, raw_stat.st_size,
                                                qc_stat.st_mtime_ns if qc_stat else None,
                                                qc_stat.st_size if qc_stat else None,
                                                str(spatial_path), spatial_stat.st_mtime_ns if spatial_stat else None]).encode()).hexdigest()
                cache = self.directory / "derived_reports"
                cache.mkdir(exist_ok=True)
                cached_path = cache / (key + ".json")
                report = read_json(cached_path)
                if report is None:
                    report = build_feedback(read_json(raw_path), read_json(qc_path, {}), hand, view,
                                            read_json(spatial_path) if spatial_path else None)
                    temporary = cache / (key + "_" + uuid.uuid4().hex + ".tmp")
                    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                    temporary.replace(cached_path)
        with self.lock:
            if report.get("spatial"):
                review = copy.deepcopy(self.data["hit_reviews"].get(identifier, {}))
                hits = report["spatial"]["hits"]
                for candidate in hits["candidates"]:
                    key = ":".join(map(str, candidate["frame_interval"]))
                    candidate["review_status"] = review.get(key, "unreviewed")
                    candidate["review_key"] = key
                hits["rejected_count"] = sum(c["review_status"] == "rejected" for c in hits["candidates"])
                hits["reviewed_count"] = sum(c["review_status"] != "unreviewed" for c in hits["candidates"])
                hits["verified_count"] = sum(c["review_status"] == "confirmed" for c in hits["candidates"]) if hits["reviewed_count"] else None
            job = next((row for row in self.data["jobs"] if row.get("result_run") == identifier and row["kind"] == "pose"), None)
            if job and job.get("profile_id"):
                profile = self.item("profiles", job["profile_id"])
                report["player"] = {"id": profile["id"], "name": profile["name"]}
                report["session"] = {"recorded_on": job.get("recorded_on"), "analyzed_at": job["created_at"]}
        report["shot_analysis"] = self.shot_analysis(identifier)
        report["shot_history"] = copy.deepcopy(self.data.get("shot_analyses", {}).get(identifier, []))
        report["stroke_job"] = self.ensure_stroke_scan(identifier)
        report["stroke_overview"] = self.stroke_overview(identifier)
        return report

    def ensure_stroke_scan(self, run, retry=False):
        """Automatically backfill saved reports; failures require an explicit retry."""
        with self.lock:
            previous = next((j for j in self.data["jobs"] if j.get("kind") == "strokes" and j.get("source_run") == run and j.get("scan_version") == SCAN_VERSION), None)
            if previous and (not retry or previous["status"] in {"queued", "running", "completed"}):
                return copy.deepcopy(previous)
            source = next((j for j in self.data["jobs"] if j.get("kind") == "pose" and j.get("result_run") == run and j["status"] == "completed"), None)
            if not source or not (source.get("player_selection") or {}).get("references"):
                return None
            directory = self.run_directory(run)
            model = self.root / "models/rtmpose-halpe26.onnx"
            if not model.is_file() or not (directory / "tracks.json").is_file() or not (directory / "pose_raw.json").is_file():
                return None
            # Small read-only fixtures and old unselected runs do not start jobs.
            raw_header = read_json(directory / "pose_raw.json", {})
            if not raw_header.get("run", {}).get("config", {}).get("target", {}).get("player_selection", {}).get("references"):
                return None
            video = self.source_video(run)
            if video is None:
                return None
            job = {"id": uuid.uuid4().hex, "kind": "strokes", "source_run": run, "video_id": video["id"],
                   "profile_id": source.get("profile_id"), "title": video["title"], "handedness": source.get("handedness", "right"),
                   "scan_version": SCAN_VERSION, "status": "queued", "created_at": now(), "logs": [],
                   "message": "Automatically preparing shot counts"}
            self.data["jobs"].insert(0, job)
            self.save()
        self.stroke_executor.submit(self.execute_job, copy.deepcopy(job), video)
        return copy.deepcopy(job)

    def stroke_overview(self, run, identifier=None):
        job = next((j for j in self.data["jobs"] if j.get("kind") == "strokes" and j.get("source_run") == run
                    and j["status"] == "completed" and (j["id"] == identifier if identifier else j.get("scan_version") == SCAN_VERSION)), None)
        if not job:
            return None
        result = read_json(self.directory / "stroke_scans" / job["id"] / "stroke_analysis.json")
        if not result:
            return None
        with self.lock:
            reviews = copy.deepcopy(self.data.get("stroke_reviews", {}).get(job["id"], {}))
        result.update(id=job["id"], stroke_analysis=build_stroke_report(result, job["handedness"], reviews))
        return result

    def ball_model(self):
        cpu = self.root / "models/tracknet_tennis_int8.onnx"
        return cpu if cpu.is_file() and cpu.with_suffix(".json").is_file() else self.root / "models/tracknet_tennis.onnx"

    def create_shot_analysis(self, body):
        identifier = body.get("run", "")
        directory = self.run_directory(identifier)
        video = self.source_video(identifier)
        if video is None:
            raise ValueError("The original video is needed for shot review.")
        if not self.ball_model().is_file():
            raise ValueError("The local tennis-ball model needs setup before shot review.")
        start, end = float(body.get("start", 0)), float(body.get("end", 0))
        validate_interval(start, end, video)
        original = next((j for j in self.data["jobs"] if j.get("result_run") == identifier and j["kind"] == "pose"), None)
        selection = copy.deepcopy(original.get("player_selection")) if original else None
        if not selection:
            selection = read_json(directory / "pose_raw.json", {}).get("run", {}).get("config", {}).get("target", {}).get("player_selection")
        if not selection or not selection.get("references"):
            raise ValueError("Select the player before attributing shot outcomes to their profile.")
        with self.lock:
            if any(j["kind"] == "shots" and j.get("source_run") == identifier and j["status"] in {"queued", "running"} for j in self.data["jobs"]):
                raise ValueError("A rally review for this report is already running.")
            job = {"id": uuid.uuid4().hex, "kind": "shots", "source_run": identifier, "video_id": video["id"],
                   "profile_id": (original or {}).get("profile_id", video.get("profile_id")), "title": video["title"], "status": "queued", "created_at": now(),
                   "message": "Preparing a short rally review", "logs": [], "start": start, "end": end,
                   "player_selection": selection, "render_video": body.get("render_video", True) is not False}
            self.data["jobs"].insert(0, job)
            self.save()
        self.shot_executor.submit(self.execute_job, copy.deepcopy(job), video)
        return job

    def shot_directory(self, identifier):
        job = self.item("jobs", identifier)
        if job["kind"] != "shots" or job["status"] != "completed":
            raise ValueError("Choose a completed rally review.")
        root = (self.directory / "shot_reviews").resolve()
        path = (root / job["id"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Rally review unavailable.")
        return path

    def shot_analysis(self, run, identifier=None):
        history = self.data.get("shot_analyses", {}).get(run, [])
        if not history:
            return None
        entry = next((r for r in history if r["id"] == identifier), None) if identifier else history[-1]
        if entry is None:
            raise ValueError("That rally review does not belong to this report.")
        result = read_json(self.shot_directory(entry["id"]) / "shot_analysis.json")
        if result is None:
            raise ValueError("Rally observations are unavailable.")
        result["id"] = entry["id"]
        with self.lock:
            reviews = copy.deepcopy(self.data.get("shot_reviews", {}).get(entry["id"], {}))
        for key, review in reviews.items():
            if review.get("manual"):
                context = context_for_event(result["frames"], review["time"])
                result["events"].append({"id": key, "time": review["time"], "frame": round(review["time"] * result["fps"]),
                    "start_s": max(result["start_s"], review["time"] - 2), "end_s": min(result["end_s"], review["time"] + 1),
                    "title": "Outcome marked by you", "suggested_outcome": "unknown", "actor": review.get("actor", "selected"),
                    "status": "user_marked", "evidence": ["You marked this outcome in playback; it was not automatically detected."],
                    "ambiguity": "Confirming an outcome does not establish its cause.", **context})
        for event in result["events"]:
            review = reviews.get(event["id"], {})
            event.update(review_status=review.get("status", "unreviewed"), reviewed_outcome=review.get("outcome"), review_note=review.get("note", ""))
        result["events"].sort(key=lambda r: r["time"])
        result["reviewed_counts"] = {kind: sum(e["review_status"] == "confirmed" and e["reviewed_outcome"] == kind and e["actor"] == "selected" for e in result["events"]) for kind in sorted(OUTCOMES - {"unknown"})}
        result["automatic_miss_candidates"] = sum(e["status"] == "candidate" and e["suggested_outcome"] in MISSES for e in result["events"])
        source = next((j for j in self.data["jobs"] if j.get("result_run") == run and j["kind"] == "pose"), {})
        handedness = source.get("handedness")
        if handedness not in {"left", "right"}:
            handedness = read_json(self.run_directory(run) / "feedback.json", {}).get("handedness", "unknown")
        with self.lock:
            stroke_reviews = copy.deepcopy(self.data.get("stroke_reviews", {}).get(entry["id"], {}))
        result["stroke_analysis"] = build_stroke_report(result, handedness, stroke_reviews)
        return result

    def review_stroke(self, body):
        identifier = body.get("job")
        job = self.item("jobs", identifier)
        result = self.stroke_overview(job.get("source_run"), identifier) if job.get("kind") == "strokes" else self.shot_analysis(job.get("source_run"), identifier)
        if result is None:
            raise ValueError("Analyse a rally before reviewing strokes.")
        status, kind = body.get("status", "confirmed"), body.get("stroke_type", "unknown")
        if status not in {"confirmed", "rejected", "unreviewed"} or kind not in {*STROKE_TYPES, "unknown"}:
            raise ValueError("Choose forehand, backhand, volley or smash and a valid review status.")
        if status == "confirmed" and kind == "unknown":
            raise ValueError("Choose one of the four strokes before confirming it.")
        review = {"status": status, "stroke_type": kind, "note": str(body.get("note", ""))[:1000], "updated_at": now()}
        if body.get("manual"):
            time_s = float(body.get("time", -1))
            if not math.isfinite(time_s) or not result["start_s"] <= time_s < result["end_s"]:
                raise ValueError("Mark a stroke inside the analysed rally interval.")
            if any(abs(s["time"] - time_s) <= .25 for s in result["stroke_analysis"]["strokes"]):
                raise ValueError("A shot is already marked near this time. Review its card to avoid counting it twice.")
            key = "manual_stroke_" + uuid.uuid4().hex[:12]
            review.update(manual=True, time=time_s)
        else:
            key = body.get("stroke")
            if key not in {s["id"] for s in result["stroke_analysis"]["strokes"]}:
                raise ValueError("Choose a selected-player stroke in this rally.")
        with self.lock:
            existing = self.data.setdefault("stroke_reviews", {}).setdefault(identifier, {}).get(key, {})
            self.data["stroke_reviews"][identifier][key] = {**existing, **review}
            self.save()
        return {"saved": True, "stroke": key}

    def review_shot(self, body):
        identifier = body.get("job")
        job = self.item("jobs", identifier)
        result = self.shot_analysis(job.get("source_run"), identifier)
        if result is None:
            raise ValueError("Analyse a rally before reviewing outcomes.")
        status = body.get("status", "confirmed")
        outcome = body.get("outcome", "unknown")
        if status not in {"confirmed", "rejected", "unreviewed"} or outcome not in OUTCOMES:
            raise ValueError("Choose a valid review status and shot outcome.")
        if status == "confirmed" and outcome == "unknown":
            raise ValueError("Choose an observed outcome before confirming it.")
        review = {"status": status, "outcome": outcome, "note": str(body.get("note", ""))[:1000], "updated_at": now()}
        if body.get("manual"):
            time_s = float(body.get("time", -1))
            if not math.isfinite(time_s) or not result["start_s"] <= time_s < result["end_s"]:
                raise ValueError("Mark an outcome inside the analysed rally interval.")
            actor = body.get("actor", "selected")
            if actor not in {"selected", "opponent", "unknown"}:
                raise ValueError("Choose which player the outcome belongs to.")
            key = "manual_" + uuid.uuid4().hex[:12]
            review.update(manual=True, time=time_s, actor=actor)
        else:
            key = body.get("event")
            if key not in {e["id"] for e in result["events"]}:
                raise ValueError("Choose an event in this rally review.")
        with self.lock:
            existing = self.data.setdefault("shot_reviews", {}).setdefault(identifier, {}).get(key, {})
            self.data["shot_reviews"][identifier][key] = {**existing, **review}
            self.save()
        return {"saved": True, "event": key}

    def review_hit(self, body):
        identifier = body.get("run", "")
        directory = self.enhancement_directory(identifier)
        if directory is None:
            raise ValueError("Generate ball analysis before reviewing contacts.")
        analysis = read_json(directory / "spatial_analysis.json")
        keys = {":".join(map(str, row["frame_interval"])) for row in analysis["hits"]["candidates"]}
        key, status = body.get("key"), body.get("status")
        if key not in keys or status not in {"confirmed", "rejected", "unreviewed"}:
            raise ValueError("Choose a saved candidate and a valid review status.")
        with self.lock:
            self.data["hit_reviews"].setdefault(identifier, {})[key] = status
            self.save()
        return {"ok": True}

    def enhancement_directory(self, identifier):
        with self.lock:
            row = self.data["enhancements"].get(identifier)
        if not row:
            return None
        root = (self.directory / "enhanced").resolve()
        path = (self.directory / row["directory"]).resolve()
        if not path.is_relative_to(root) or not (path / "spatial_analysis.json").is_file():
            return None
        return path

    def source_video(self, identifier):
        with self.lock:
            job = next((row for row in self.data["jobs"] if row.get("result_run") == identifier and row["kind"] == "pose"), None)
            if not job:
                return None
            video = next((row for row in self.data["videos"] + self.data["clips"] if row["id"] == job["video_id"]), None)
            return copy.deepcopy(video) if video and Path(video["path"]).is_file() else None

    def create_enhancement(self, body):
        identifier = body.get("run", "")
        directory = self.run_directory(identifier)
        processing = read_json(directory / "pose_raw.json", {}).get("frame_selection", {})
        if processing.get("mode") == "fast" and processing.get("source_seconds", 0) > 120:
            raise ValueError("Fast overview has sparse samples. Analyse a selected moment in detail for court zones and ball candidates.")
        video = self.source_video(identifier)
        if video is None:
            raise ValueError("The original source video is needed to generate court playback.")
        calibration = body.get("calibration")
        if calibration is None:
            calibration = copy.deepcopy(self.data.get("court_calibrations", {}).get(identifier, {}).get("input"))
        if calibration is not None:
            if not isinstance(calibration, dict):
                raise ValueError("Calibration must contain four points, a preset and a frame index.")
            from .court import mapping_from_points
            raw = read_json(directory / "pose_raw.json")
            frame_index = int(calibration.get("frame_index", 0))
            if frame_index not in {f["frame_index"] for f in raw["frames"]}:
                raise ValueError("Choose a frame in the saved analysis.")
            mapping_from_points(calibration.get("points"), calibration.get("preset", "full"), frame_index)
            calibration = {"points": calibration["points"], "preset": calibration.get("preset", "full"), "frame_index": frame_index}
        with self.lock:
            if any(row["status"] in {"queued", "running"} and row.get("source_run") == identifier for row in self.data["jobs"]):
                raise ValueError("Court analysis for this report is already queued or running.")
            job = {"id": uuid.uuid4().hex, "kind": "enhance", "source_run": identifier, "title": video["title"],
                   "video_id": video["id"], "profile_id": video.get("profile_id"), "status": "queued", "created_at": now(),
                   "message": "Waiting to generate court playback", "logs": [], "calibration": calibration}
            self.data["jobs"].insert(0, job)
            self.save()
        self.executor.submit(self.execute_job, copy.deepcopy(job), video)
        return job

    def run_process(self, identifier, command):
        environment = {**os.environ, "PYTHONUNBUFFERED": "1",
                       "TENNIS_FH_CACHE_DIR": str(self.directory / "hash_cache"),
                       "PATH": str(self.binary_directory) + os.pathsep + os.environ.get("PATH", "")}
        with self.lock:
            if self.item("jobs", identifier)["status"] == "cancelled":
                return False
            process = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1, env=environment)
            self.processes[identifier] = process
        logs = self.item("jobs", identifier).get("logs", [])
        for line in process.stdout:
            if line.strip():
                if line.startswith("PROGRESS "):
                    progress = json.loads(line[len("PROGRESS "):])
                    self.update_job(identifier, progress=progress, message=progress["stage"])
                    continue
                logs = (logs + [line.strip()])[-100:]
                self.update_job(identifier, logs=logs, message=line.strip()[-240:])
        code = process.wait()
        if self.item("jobs", identifier)["status"] == "cancelled":
            return False
        if code:
            raise RuntimeError(logs[-1] if logs else f"Process exited with status {code}.")
        return True

    def enhance(self, job, video, identifier):
        output = self.directory / "enhanced" / job["id"]
        output.parent.mkdir(exist_ok=True)
        command = [sys.executable, "-u", "-m", "tennis_fh.spatial", "--video", video["path"],
                   "--run", str(self.run_directory(identifier)), "--output", str(output),
                   "--model", str(self.root / "models/yolox_m.onnx")]
        if job.get("calibration"):
            calibration = self.directory / ("calibration_" + job["id"] + ".json")
            calibration.write_text(json.dumps(job["calibration"]))
            command += ["--calibration", str(calibration)]
        if not self.run_process(job["id"], command):
            return False
        analysis = read_json(output / "spatial_analysis.json")
        if not analysis or probe_video(output / "spatial_overlay.mp4")["frame_count"] < 1:
            raise RuntimeError("Court playback did not produce valid artifacts.")
        with self.lock:
            if self.item("jobs", job["id"])["status"] == "cancelled":
                return False
            self.data["enhancements"][identifier] = {"directory": output.relative_to(self.directory).as_posix(), "created_at": now()}
            self.save()
        return True

    def update_job(self, identifier, **values):
        with self.lock:
            job = next(j for j in self.data["jobs"] if j["id"] == identifier)
            job.update(values)
            self.save()

    def create_player_preview(self, body):
        video = self.item("videos", body.get("video_id"))
        frame_index = int(body.get("frame_index", 0))
        if not 0 <= frame_index < video["frame_count"]:
            raise ValueError("Choose a moment inside the video.")
        if not Path(video["path"]).is_file() or not (self.root / "models/yolox_m.onnx").is_file():
            raise ValueError("The source video and person-detection model are needed for a preview.")
        with self.lock:
            existing = next((row for row in self.data["jobs"] if row["kind"] == "players" and row["video_id"] == video["id"]
                             and row["status"] in {"queued", "running"}), None)
            if existing:
                return copy.deepcopy(existing)
            job = {"id": uuid.uuid4().hex, "kind": "players", "title": video["title"], "video_id": video["id"],
                   "profile_id": video.get("profile_id"), "frame_index": frame_index, "status": "queued",
                   "created_at": now(), "message": "Waiting to find players", "logs": []}
            self.data["jobs"].insert(0, job)
            self.save()
        self.preview_executor.submit(self.execute_job, copy.deepcopy(job), video)
        return job

    def player_preview(self, identifier, public=True, description=""):
        if not re.fullmatch(r"[0-9a-f]{32}", str(identifier)):
            raise ValueError("Player preview not found.")
        job = self.item("jobs", identifier)
        if job["kind"] != "players" or job["status"] != "completed":
            raise ValueError("This player preview is not ready.")
        directory = self.directory / "player_previews" / identifier
        result = read_json(directory / "players.json")
        if result is None:
            raise ValueError("Player preview is unavailable.")
        if public:
            from .identity import hint_score, color_hint
            for candidate in result["candidates"]:
                candidate["hint_score"] = hint_score(candidate["descriptor"], description)
                candidate.pop("descriptor", None)
            result.update(id=identifier, video_id=job["video_id"], color_hints=color_hint(description))
        return result

    def bind_player_profile(self, identifier, profile_id):
        self.item("profiles", profile_id)
        with self.lock:
            video = self.item("videos", identifier)
            if video.get("profile_id") != profile_id:
                existing = next((row for row in self.data["videos"] if row["path"] == video["path"] and row.get("profile_id") == profile_id), None)
                if existing:
                    video = copy.deepcopy(existing)
                else:
                    video.pop("player_selection", None)
                    video.update(id=uuid.uuid4().hex, profile_id=profile_id, created_at=now(),
                                 shared_source_id=video.get("shared_source_id", identifier))
                    self.data["videos"].insert(0, video)
                    self.save()
        return {"video_id": video["id"], "profile_id": profile_id}

    def select_player(self, body):
        import cv2
        from .identity import clothing_descriptor
        from .video_io import sha256_file
        video = self.item("videos", body.get("video_id"))
        preview_id = body.get("preview_id")
        preview = self.player_preview(preview_id, public=False)
        job = self.item("jobs", preview_id)
        source = self.item("videos", job["video_id"])
        if source["path"] != video["path"]:
            raise ValueError("Choose a player from this video's preview.")
        if sha256_file(video["path"], cache_dir=self.directory / "hash_cache") != preview["video_sha256"]:
            raise ValueError("The source video changed. Generate a new player preview.")
        if any(row["video_id"] == video["id"] and row["status"] in {"queued", "running"} and row["kind"] == "pose" for row in self.data["jobs"]):
            raise ValueError("Wait for the running analysis before changing the selected player.")
        candidate = next((row for row in preview["candidates"] if row["id"] == body.get("candidate_id")), None)
        if candidate:
            box, descriptor = candidate["box"], candidate["descriptor"]
        else:
            box = body.get("box")
            if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
                raise ValueError("Choose a detected player or draw a box around one full player.")
            x0, y0, x1, y1 = box
            if not 0 <= x0 < x1 <= preview["width"] or not 0 <= y0 < y1 <= preview["height"] or x1 - x0 < 8 or y1 - y0 < 24:
                raise ValueError("Draw a clear full-body box inside the image (at least 8×24 pixels).")
            cap = cv2.VideoCapture(video["path"])
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, preview["frame_index"])
                ok, frame = cap.read()
            finally:
                cap.release()
            descriptor = clothing_descriptor(frame, box) if ok else None
            if descriptor is None:
                raise ValueError("This crop is too small to describe the clothing. Choose a clearer frame.")
        reference = {"frame_index": preview["frame_index"], "box": box, "descriptor": descriptor,
                     "negative_descriptors": [row["descriptor"] for row in preview["candidates"] if row is not candidate and
                                              iou(row["box"], box) < .3],
                     "preview_id": preview_id, "candidate_id": candidate["id"] if candidate else None}
        description = str(body.get("description", "")).strip()[:300]
        with self.lock:
            current = next(row for row in self.data["videos"] if row["id"] == video["id"])
            previous = current.get("player_selection") or {}
            references = list(previous.get("references", [])) if body.get("append") and previous.get("video_sha256") == preview["video_sha256"] else []
            references = [r for r in references if r["frame_index"] != reference["frame_index"]]
            if len(references) >= 12:
                raise ValueError("Use up to 12 reference views per player/video.")
            references.append(reference)
            current["player_selection"] = {"mode": "appearance", "video_sha256": preview["video_sha256"],
                                           "description": description, "references": references, "updated_at": now()}
            self.save()
        return {"ok": True, "reference_frames": [r["frame_index"] for r in references]}

    def create_job(self, body):
        kind = body.get("kind", "pose")
        if kind not in {"pose", "ball", "trim"}:
            raise ValueError("Choose pose analysis, ball candidates or trim.")
        collection = "clips" if body.get("input_type") == "clip" else "videos"
        video = self.item(collection, body.get("video_id"))
        profile_id = video.get("profile_id")
        if kind == "pose" and not profile_id:
            raise ValueError("Assign this video to a player profile before analyzing it.")
        profile = self.item("profiles", profile_id) if profile_id else None
        if not Path(video["path"]).is_file():
            raise ValueError("The source video is no longer available. Import it again.")
        duration = float(video.get("duration_s") or 0)
        start = float(body.get("start", 0))
        end = float(body.get("end", duration))
        if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= duration + 0.05:
            raise ValueError("Clip bounds must be within the video, with the end after the start.")
        stride = int(body.get("stride", 1))
        if not 1 <= stride <= 120:
            raise ValueError("Frame stride must be between 1 and 120.")
        target = body.get("target", "near")
        if target not in {"near", "far", "appearance"}:
            raise ValueError("Select a player or choose the near/far clip mode.")
        if kind == "pose" and target == "far":
            raise ValueError("Upload a video with your player nearest the camera. This dashboard analyzes the near player.")
        if target == "appearance" and (kind != "pose" or not (video.get("player_selection") or {}).get("references")):
            raise ValueError("Select and confirm a player from the video before analysing the match.")
        handedness = body.get("handedness", profile["handedness"] if profile else "right")
        camera_view = body.get("camera_view", "unknown")
        recorded_on = body.get("recorded_on") or now().split("T")[0]
        try:
            recorded_on = dt.date.fromisoformat(recorded_on).isoformat()
        except (ValueError, TypeError):
            raise ValueError("Enter a valid recording date (YYYY-MM-DD).") from None
        if handedness not in {"right", "left"} or camera_view not in {"unknown", "side", "baseline", "front"}:
            raise ValueError("Choose a valid playing hand and camera view.")
        if kind == "trim" and not ffmpeg_binary():
            raise ValueError("Install requirements-dashboard.txt to enable trimming.")
        if kind != "trim" and not (self.root / "models/yolox_m.onnx").is_file():
            raise ValueError("Detector model is missing. Follow the README setup steps.")
        if kind == "pose" and not (self.root / "models/rtmpose-halpe26.onnx").is_file():
            raise ValueError("Place the Halpe26 pose model at models/rtmpose-halpe26.onnx.")
        processing_mode = body.get("processing_mode", "fast" if target == "appearance" else "full")
        _, _, processing_plan = build_plan(video, processing_mode, start, end,
            [r["frame_index"] for r in (video.get("player_selection") or {}).get("references", [])], stride)
        render_video = body.get("render_video", processing_mode != "fast" and end - start <= 120) in {True, 1, "1", "true"}
        if processing_mode == "fast" and render_video:
            raise ValueError("Fast overview uses original-video playback. Choose Continuous or Every frame to generate a rendered video.")
        job = {"id": uuid.uuid4().hex, "kind": kind, "title": str(body.get("title") or video["title"])[:180],
               "input_title": video["title"], "video_id": video["id"], "created_at": now(), "status": "queued",
               "message": "Waiting for the previous job", "logs": [], "start": start, "end": end,
               "stride": stride, "target": target, "handedness": handedness, "camera_view": camera_view,
               "profile_id": profile_id, "recorded_on": recorded_on}
        job.update(processing_mode=processing_mode, processing_plan=processing_plan, render_video=render_video)
        job["queue_lane"] = "short" if kind == "pose" and end - start <= 60 else "standard"
        if target == "appearance":
            job["player_selection"] = copy.deepcopy(video["player_selection"])
            # Person detections are independent of the selected player's identity.
            # Reuse only an exact source and compatible sampling; rerun association
            # and feedback for the currently confirmed references/profile.
            source_hash = video["player_selection"].get("video_sha256")
            for old in self.data["jobs"]:
                if (old.get("kind") != "pose" or old.get("status") != "completed" or not old.get("result_run")
                        or (old.get("player_selection") or {}).get("video_sha256") != source_hash
                        or not source_hash or old.get("processing_mode") != processing_mode
                        or abs(old.get("start", -1) - start) > .001 or abs(old.get("end", -1) - end) > .001
                        or old.get("stride") != stride):
                    continue
                raw = read_json(self.run_directory(old["result_run"]) / "pose_raw.json", {})
                if raw.get("video", {}).get("sha256") != source_hash:
                    continue
                indices = {f["frame_index"] for f in raw.get("frames", [])}
                if (len(indices) == processing_plan["planned_frames"] and
                        all(r["frame_index"] in indices for r in video["player_selection"]["references"]) and
                        (self.run_directory(old["result_run"]) / "tracks.json").is_file()):
                    job.update(reuse_run=old["result_run"], reused_detection_samples=len(indices))
                    break
        if body.get("reanalyse_run"):
            source_run = body["reanalyse_run"]
            directory = self.run_directory(source_run)
            previous = next((row for row in self.data["jobs"] if row.get("result_run") == source_run and row["kind"] == "pose"), None)
            if not previous or previous["video_id"] != video["id"] or previous.get("profile_id") != profile_id:
                raise ValueError("Choose a saved analysis for this video and player profile.")
            if previous.get("player_selection"):
                job["player_selection"] = copy.deepcopy(previous["player_selection"])
            job.update(reuse_run=source_run, supersedes_run=source_run)
        with self.lock:
            if collection == "videos":
                next(row for row in self.data["videos"] if row["id"] == video["id"])["recorded_on"] = recorded_on
            self.data["jobs"].insert(0, job)
            self.save()
        executor = self.short_executor if job["queue_lane"] == "short" else self.executor
        executor.submit(self.execute_job, copy.deepcopy(job), video)
        return job

    def update_match(self, identifier):
        self.run_directory(identifier)
        previous = next((row for row in self.data["jobs"] if row.get("result_run") == identifier and row["kind"] == "pose"), None)
        if previous is None:
            raise ValueError("The original video and player selection are needed for this update.")
        if previous.get("replacement_job_id"):
            replacement = self.item("jobs", previous["replacement_job_id"])
            if replacement["status"] in {"queued", "running", "completed"}:
                return replacement
        body = {key: previous[key] for key in ["video_id", "start", "end", "handedness", "camera_view", "recorded_on", "target"] if key in previous}
        body.update(kind="pose", processing_mode="fast", render_video=False, reanalyse_run=identifier)
        job = self.create_job(body)
        self.update_job(previous["id"], replacement_job_id=job["id"])
        return job

    def restart_fast(self, identifier):
        previous = self.item("jobs", identifier)
        if previous["kind"] != "pose":
            raise ValueError("Only a player analysis can be restarted in Fast overview.")
        if previous.get("replacement_job_id"):
            return self.item("jobs", previous["replacement_job_id"])
        if previous["status"] in {"queued", "running"}:
            self.cancel(identifier)
        body = {key: previous[key] for key in ["video_id", "start", "end", "handedness", "camera_view", "recorded_on", "target"] if key in previous}
        body.update(processing_mode="fast", render_video=False, kind="pose")
        replacement = self.create_job(body)
        self.update_job(identifier, replacement_job_id=replacement["id"])
        return replacement

    def execute_job(self, job, video):
        identifier = job["id"]
        with self.lock:
            if self.item("jobs", identifier)["status"] == "cancelled":
                return
            self.update_job(identifier, status="running", message="Preparing video", started_at=now())
        output = None
        try:
            if job["kind"] == "strokes":
                directory = self.directory / "stroke_scans" / identifier
                command = [sys.executable, "-u", "-m", "tennis_fh.stroke_scan", "--video", video["path"],
                           "--run", str(self.run_directory(job["source_run"])), "--output", str(directory),
                           "--pose-model", str(self.root / "models/rtmpose-halpe26.onnx"), "--hand", job["handedness"]]
                if self.run_process(identifier, command):
                    result = read_json(directory / "stroke_analysis.json")
                    if not result or result.get("schema_version") != SCAN_VERSION:
                        raise ValueError("Automatic shot counts did not produce valid results.")
                    with self.lock:
                        if self.item("jobs", identifier)["status"] != "cancelled":
                            self.update_job(identifier, status="completed", result_run=job["source_run"], message="Automatic shot counts ready", finished_at=now())
                return
            if job["kind"] == "shots":
                directory = self.directory / "shot_reviews" / identifier
                directory.parent.mkdir(exist_ok=True)
                selection_path = directory.parent / (identifier + "_selection.json")
                selection_path.write_text(json.dumps(job["player_selection"]))
                command = [sys.executable, "-u", "-m", "tennis_fh.shot_review", "--video", video["path"],
                           "--run", str(self.run_directory(job["source_run"])), "--output", str(directory),
                           "--start", str(job["start"]), "--end", str(job["end"]), "--selection", str(selection_path),
                           "--ball-model", str(self.ball_model()), "--person-model", str(self.root / "models/yolox_m.onnx")]
                if not job.get("render_video", True):
                    command.append("--no-render")
                if not self.run_process(identifier, command):
                    return
                analysis = read_json(directory / "shot_analysis.json")
                if not analysis or analysis.get("source_frames", 0) < 1:
                    raise ValueError("The rally review did not produce valid observations.")
                with self.lock:
                    if self.item("jobs", identifier)["status"] == "cancelled":
                        return
                    self.data.setdefault("shot_analyses", {}).setdefault(job["source_run"], []).append(
                        {"id": identifier, "start_s": analysis["start_s"], "end_s": analysis["end_s"], "created_at": now()})
                    self.update_job(identifier, status="completed", result_run=job["source_run"], message="Rally review ready", finished_at=now())
                return
            if job["kind"] == "players":
                preview = self.directory / "player_previews" / identifier
                preview.parent.mkdir(exist_ok=True)
                command = [sys.executable, "-u", "-m", "tennis_fh.identity", "--video", video["path"],
                           "--model", str(self.root / "models/yolox_m.onnx"), "--output", str(preview), "--frame", str(job["frame_index"])]
                if self.run_process(identifier, command):
                    self.update_job(identifier, status="completed", result_preview=identifier, message="Choose your player", finished_at=now())
                return
            if job["kind"] == "enhance":
                if self.enhance(job, video, job["source_run"]):
                    self.update_job(identifier, status="completed", result_run=job["source_run"], message="Court playback ready", finished_at=now())
                return
            if job["kind"] == "trim":
                output = self.directory / "media" / f"clip_{identifier}.mp4"
                command = [ffmpeg_binary(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                           "-ss", str(job["start"]), "-i", video["path"], "-t", str(job["end"] - job["start"]),
                           "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
            else:
                run_id = f"dashboard_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{identifier[:6]}"
                config_path = self.job_configuration(job, video)
                command = [sys.executable, "-u", "-m", "tennis_fh" + (".ball" if job["kind"] == "ball" else "")]
                if job["kind"] == "ball":
                    command += ["detect", "--frames", "review_set", "--every-n", str(job["stride"])]
                else:
                    command += ["--stride", str(job["stride"]), "--target", job["target"],
                                "--start", str(job["start"]), "--end", str(job["end"]),
                                "--pose-model", str(self.root / "models/rtmpose-halpe26.onnx")]
                command += ["--config", str(config_path), "--video", video["path"],
                            "--output-dir", str(self.root / "runs"), "--run-id", run_id]
                if job["kind"] == "ball":
                    # Ball CLI has no temporal bounds. Trim first for an interval-specific ball run.
                    if job["start"] != 0 or abs(job["end"] - float(video.get("duration_s", 0))) > 0.05:
                        raise ValueError("Create a trimmed clip first for ball analysis of an interval.")
                self.update_job(identifier, run_id=run_id)
            if not self.run_process(identifier, command):
                if output:
                    output.unlink(missing_ok=True)
                return
            if not output:
                video_id = slug(video["title"]) + "_" + video["id"][:6]
                run_directory = self.root / "runs" / video_id / run_id
                result_run = run_directory.relative_to(self.root / "runs").as_posix()
                if job["kind"] == "pose":
                    self.update_job(identifier, message="Building your movement feedback", source_run=result_run)
                    report = build_feedback(read_json(run_directory / "pose_raw.json"),
                                            read_json(run_directory / "qc_report.json", {}),
                                            job["handedness"], job["camera_view"])
                    profile = self.item("profiles", job["profile_id"])
                    report["player"] = {"id": profile["id"], "name": profile["name"]}
                    report["session"] = {"recorded_on": job["recorded_on"], "analyzed_at": job["created_at"]}
                    (run_directory / "feedback.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                    if job.get("render_video", True):
                        try:
                            if not self.enhance(job, video, result_run):
                                return
                        except Exception as exc:
                            # Preserve a successful pose report if optional enrichment fails.
                            self.update_job(identifier, enhancement_warning=str(exc)[-300:])
            with self.lock:
                if self.item("jobs", identifier)["status"] == "cancelled":
                    if output:
                        output.unlink(missing_ok=True)
                    return
                if output:
                    info = probe_video(output)
                    if info["frame_count"] < 1:
                        raise RuntimeError("The selected interval did not produce any frames.")
                    clip = {"id": identifier, "video_id": video.get("video_id", video["id"]),
                            "title": job["title"], "path": str(output), "created_at": now(),
                            "start": job["start"], "end": job["end"], "status": "unreviewed", "notes": "",
                            "source_id": video.get("source_id"), "size_bytes": output.stat().st_size, **info}
                    clip.update(surface=video.get("surface", "unknown"), surface_status=video.get("surface_status", "unknown"),
                                profile_id=video.get("profile_id"))
                    self.data["clips"].insert(0, clip)
                else:
                    self.update_job(identifier, result_run=result_run)
                self.update_job(identifier, status="completed", message="Clip saved" if output else "Analysis complete", finished_at=now())
            if job["kind"] == "pose":
                try:
                    self.ensure_stroke_scan(result_run)
                except Exception as exc:
                    self.update_job(identifier, stroke_warning=str(exc)[-300:])
        except Exception as exc:
            if output:
                output.unlink(missing_ok=True)
            if self.item("jobs", identifier)["status"] != "cancelled":
                self.update_job(identifier, status="failed", message=str(exc)[-500:], finished_at=now())
        finally:
            with self.lock:
                self.processes.pop(identifier, None)

    def job_configuration(self, job, video):
        directory = self.directory / "job_configs"
        directory.mkdir(exist_ok=True)
        metadata = default_video_metadata(slug(video["title"]) + "_" + video["id"][:6])
        surface = video.get("surface", "unknown")
        metadata["surface"].update(value=surface, status=video.get("surface_status", "unknown"),
                                   source="CourtLab user label" if surface != "unknown" else None)
        if video.get("source_id"):
            source = self.item("sources", video["source_id"])
            metadata["source"].update(reference=source["url"], reference_status="reported")
        metadata_path = directory / (job["id"] + "_metadata.json")
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        config = {"metadata_file": str(metadata_path)}
        config["processing"] = {"mode": job.get("processing_mode", "full")}
        if job.get("reuse_run"):
            config["processing"]["reuse_run"] = str(self.run_directory(job["reuse_run"]))
        config["overlay"] = {"enabled": job.get("render_video", True)}
        if job.get("target") == "appearance":
            config["target"] = {"mode": "appearance", "player_selection": job["player_selection"]}
            config["detector"] = {"min_box_height_px": 24}
        if job["kind"] == "ball":
            # The CLI defaults include provisional windows from the original reference clip.
            # Never apply those intervals to unrelated imported videos.
            config["frames"] = {"windows": []}
        config_path = directory / (job["id"] + ".json")
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return config_path

    def cancel(self, identifier):
        with self.lock:
            job = self.item("jobs", identifier)
            if job["status"] not in {"queued", "running"}:
                raise ValueError("This job has already finished.")
            self.update_job(identifier, status="cancelled", message="Cancelled", finished_at=now())
            process = self.processes.get(identifier)
            if process:
                process.terminate()
                threading.Thread(target=self._reap, args=(process,), daemon=True).start()

    @staticmethod
    def _reap(process):
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()

    def youtube_search(self, query):
        if not self.api_key:
            raise ValueError("Add your YouTube Data API key in Settings to search. You can save a video link without a key.")
        if not str(query).strip():
            raise ValueError("Enter a search term.")
        params = {"part": "snippet", "type": "video", "maxResults": 12,
                  "q": str(query)[:200], "key": self.api_key, "videoDefinition": "high"}
        try:
            with urlopen("https://www.googleapis.com/youtube/v3/search?" + urlencode(params), timeout=20) as response:
                data = json.load(response)
        except HTTPError as exc:
            # Never include the request URL: it contains the API key.
            try:
                reason = json.loads(exc.read()).get("error", {}).get("errors", [{}])[0].get("reason", "request_failed")
            except (ValueError, IndexError):
                reason = "request_failed"
            raise ValueError(f"YouTube rejected the search ({reason}). Check the key and API quota.") from None
        except (URLError, TimeoutError):
            raise ValueError("YouTube is unreachable. Check your network connection and try again.") from None
        return [{"youtube_id": row["id"]["videoId"], "title": html.unescape(row["snippet"]["title"]),
                 "channel": html.unescape(row["snippet"]["channelTitle"]),
                 "thumbnail": f"https://i.ytimg.com/vi/{row['id']['videoId']}/hqdefault.jpg"}
                for row in data.get("items", []) if row.get("id", {}).get("videoId")]


class Handler(BaseHTTPRequestHandler):
    server_version = "CourtLab/1.0"

    @property
    def workspace(self):
        return self.server.workspace

    def log_message(self, fmt, *args):
        # Avoid logging query strings (they can contain source identifiers).
        if args and " /api/state " in str(args[0]):
            return
        super().log_message(fmt, *args)

    def json(self, value, status=200):
        raw = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def local_request(self):
        allowed = {f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}"}
        if self.headers.get("Host", "") not in allowed:
            return False
        origin = self.headers.get("Origin")
        return not origin or origin in {"http://" + host for host in allowed}

    def do_GET(self):
        if not self.local_request():
            return self.json({"error": "This dashboard accepts same-origin local requests only."}, 403)
        try:
            self.get()
        except (ValueError, FileNotFoundError) as exc:
            self.json({"error": str(exc)}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self.json({"error": "The request could not be completed. Check the dashboard terminal."}, 500)
            raise

    def get(self):
        parsed = urlparse(self.path)
        path, query = unquote(parsed.path), parse_qs(parsed.query)
        if path == "/api/state":
            return self.json(self.workspace.state())
        if path == "/api/processing-plan":
            video = self.workspace.item("videos", query.get("video", [""])[0])
            _, _, plan = build_plan(video, query.get("mode", ["fast"])[0],
                float(query.get("start", ["0"])[0]), float(query.get("end", [str(video["duration_s"])])[0]),
                [r["frame_index"] for r in (video.get("player_selection") or {}).get("references", [])])
            return self.json(plan)
        if path == "/api/run":
            return self.json(self.workspace.detail(query.get("id", [""])[0]))
        if path == "/api/shot-analysis":
            identifier = query.get("run", [""])[0]
            self.workspace.run_directory(identifier)
            return self.json(self.workspace.shot_analysis(identifier, query.get("job", [None])[0]))
        if path == "/api/stroke-analysis":
            identifier = query.get("run", [""])[0]
            self.workspace.run_directory(identifier)
            return self.json(self.workspace.stroke_overview(identifier))
        if path == "/api/shot-artifact":
            directory = self.workspace.shot_directory(query.get("job", [""])[0])
            name = query.get("file", [""])[0]
            if name not in {"tracked_rally.mp4", "shot_analysis.json"}:
                raise ValueError("Rally artifact not found.")
            return self.file(directory / name, download=query.get("download") == ["1"] or name.endswith(".json"))
        if path == "/api/court-overlay":
            return self.json(self.workspace.court_window(query.get("run", [""])[0], float(query.get("time", ["0"])[0])))
        if path == "/api/player-preview":
            return self.json(self.workspace.player_preview(query.get("id", [""])[0], description=query.get("description", [""])[0]))
        if path == "/api/player-image":
            identifier = query.get("preview", [""])[0]
            self.workspace.player_preview(identifier)
            name = query.get("file", [""])[0]
            if not re.fullmatch(r"frame\.jpg|player_[0-7]\.jpg", name):
                raise ValueError("Player image not found.")
            return self.file(self.workspace.directory / "player_previews" / identifier / name)
        if path == "/api/feedback":
            return self.json(self.workspace.feedback(query.get("id", [""])[0],
                                                     query.get("hand", [None])[0], query.get("view", [None])[0]))
        if path == "/api/youtube/search":
            try:
                return self.json({"results": self.workspace.youtube_search(query.get("q", [""])[0])})
            except ValueError as exc:
                return self.json({"error": str(exc)}, 400)
        if path == "/api/export":
            return self.export(query.get("run", [""])[0])
        if path == "/api/calibration-frame":
            import cv2
            identifier = query.get("run", [""])[0]
            video = self.workspace.source_video(identifier)
            if video is None:
                raise ValueError("Original source video is unavailable.")
            frame_index = int(query.get("frame", ["0"])[0])
            if not 0 <= frame_index < video["frame_count"]:
                raise ValueError("Frame is outside the video.")
            cap = cv2.VideoCapture(video["path"])
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
            finally:
                cap.release()
            if not ok:
                raise ValueError("Could not decode the calibration frame.")
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("Could not encode the calibration frame.")
            raw = encoded.tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/api/enhanced-artifact":
            identifier = query.get("run", [""])[0]
            self.workspace.run_directory(identifier)
            directory = self.workspace.enhancement_directory(identifier)
            name = query.get("file", [""])[0]
            if directory is None or name not in {"spatial_overlay.mp4", "spatial_analysis.json", "calibration.jpg", "preview.jpg", "ball_trajectory.json"}:
                raise ValueError("Enhanced artifact unavailable.")
            return self.file(directory / name, download=query.get("download") == ["1"] or name.endswith(".json"))
        if path.startswith("/media/"):
            identifier = path.rsplit("/", 1)[-1]
            rows = self.workspace.data["videos"] + self.workspace.data["clips"]
            row = next((r for r in rows if r["id"] == identifier), None)
            if not row:
                raise ValueError("Video not found.")
            return self.file(Path(row["path"]))
        if path == "/api/artifact":
            directory = self.workspace.run_directory(query.get("run", [""])[0])
            name = query.get("file", [""])[0]
            if Path(name).name != name or Path(name).suffix not in {".json", ".md", ".mp4", ".jpg"}:
                raise ValueError("Artifact not found.")
            return self.file(directory / name, download=Path(name).suffix in {".json", ".md"})
        assets = {"/": "index.html", "/analysis.js": "analysis.js", "/court-overlay.js": "court-overlay.js", "/analysis.css": "analysis.css", "/favicon.svg": "favicon.svg"}
        if path in assets:
            return self.file(ASSETS / assets[path])
        raise ValueError("Page not found.")

    def file(self, path, download=False):
        if not path.is_file():
            raise ValueError("File unavailable. Original footage and rendered videos are not included in the repository.")
        size = path.stat().st_size
        start, end, partial = 0, size - 1, False
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if not match or not any(match.groups()):
                return self.range_error(size)
            left, right = match.groups()
            start = int(left) if left else max(0, size - int(right))
            end = min(size - 1, int(right)) if left and right else size - 1
            if start > end or start >= size:
                return self.range_error(size)
            partial = True
        self.send_response(206 if partial else 200)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: https://i.ytimg.com; media-src 'self' blob:; frame-src https://www.youtube-nocookie.com; object-src 'none'; base-uri 'self'; frame-ancestors 'none'")
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        with path.open("rb") as fh:
            fh.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = fh.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def range_error(self, size):
        self.send_response(416)
        self.send_header("Content-Range", f"bytes */{size}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def export(self, identifier):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            with self.workspace.lock:
                records = copy.deepcopy(self.workspace.data)
            records.pop("jobs", None)
            for row in records["videos"] + records["clips"]:
                row.pop("path", None)
            archive.writestr("workspace.json", json.dumps(records, indent=2))
            if identifier:
                directories = [self.workspace.run_directory(identifier)]
            else:
                directories = [self.workspace.run_directory(run["id"]) for run in self.workspace.runs()]
            for directory in directories:
                for path in directory.iterdir():
                    if path.is_file() and path.suffix in {".json", ".md"}:
                        archive.write(path, "runs/" + path.relative_to(self.workspace.root / "runs").as_posix())
        raw = buffer.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", 'attachment; filename="courtlab-export.zip"')
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if not self.local_request():
            return self.json({"error": "Only the local dashboard may make changes."}, 403)
        try:
            path = urlparse(self.path).path
            if path == "/api/upload":
                return self.upload()
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.json({"error": "Expected JSON."}, 415)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Request body is missing or too large.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object.")
            return self.post(path, body)
        except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
            self.json({"error": str(exc)}, 400)

    def post(self, path, body):
        ws = self.workspace
        if path == "/api/profiles":
            return self.json(ws.create_profile(body.get("name", ""), body.get("handedness", "right")), 201)
        if path == "/api/assign-video":
            return self.json(ws.assign_video(body.get("video_id"), body.get("profile_id")))
        if path == "/api/import":
            return self.json(ws.add_video(body.get("path", ""), body.get("title"), body.get("source_id"),
                                          surface=body.get("surface", "unknown"), profile_id=body.get("profile_id")), 201)
        if path == "/api/sources":
            video_id = youtube_id(body.get("url") or body.get("youtube_id", ""))
            with ws.lock:
                existing = next((s for s in ws.data["sources"] if s["youtube_id"] == video_id), None)
                if existing:
                    return self.json(existing)
                source = {"id": uuid.uuid4().hex, "youtube_id": video_id, "title": str(body.get("title") or "YouTube · " + video_id)[:180],
                          "channel": str(body.get("channel") or "Saved link")[:180], "created_at": now(),
                          "url": "https://www.youtube.com/watch?v=" + video_id,
                          "thumbnail": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"}
                ws.data["sources"].insert(0, source)
                ws.save()
            return self.json(source, 201)
        if path == "/api/settings":
            key = str(body.get("youtube_key", "")).strip()
            if len(key) > 256:
                raise ValueError("API key is too long.")
            ws.api_key = key
            return self.json({"youtube": bool(key)})
        if path == "/api/jobs":
            return self.json(ws.create_job(body), 201)
        if path == "/api/restart-fast":
            return self.json(ws.restart_fast(body.get("id")), 201)
        if path == "/api/update-match":
            return self.json(ws.update_match(body.get("run")), 201)
        if path == "/api/shot-analysis":
            return self.json(ws.create_shot_analysis(body), 201)
        if path == "/api/shot-review":
            return self.json(ws.review_shot(body))
        if path == "/api/stroke-review":
            return self.json(ws.review_stroke(body))
        if path == "/api/stroke-scan":
            return self.json(ws.ensure_stroke_scan(body.get("run"), retry=True), 201)
        if path == "/api/court-calibration":
            return self.json(ws.calibrate_court(body))
        if path == "/api/player-preview":
            return self.json(ws.create_player_preview(body), 201)
        if path == "/api/select-player":
            return self.json(ws.select_player(body))
        if path == "/api/player-profile":
            return self.json(ws.bind_player_profile(body.get("video_id"), body.get("profile_id")))
        if path == "/api/enhance":
            return self.json(ws.create_enhancement(body), 201)
        if path == "/api/hit-review":
            return self.json(ws.review_hit(body))
        if path == "/api/cancel":
            ws.cancel(body.get("id"))
            return self.json({"ok": True})
        if path == "/api/review":
            status = body.get("status", "pending")
            if status not in {"pending", "approved", "rejected"}:
                raise ValueError("Unknown review status.")
            identifier = body.get("id", "")
            review = {"status": status, "notes": str(body.get("notes", ""))[:5000], "updated_at": now()}
            with ws.lock:
                if body.get("type") == "clip":
                    ws.item("clips", identifier)
                    next(c for c in ws.data["clips"] if c["id"] == identifier).update(review)
                else:
                    ws.run_directory(identifier)
                    ws.data["reviews"][identifier] = review
                ws.save()
            return self.json(review)
        return self.json({"error": "Unknown action."}, 404)

    def upload(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_UPLOAD:
            raise ValueError("Uploads must be under 512 MB. Import a local path for larger files.")
        if shutil.disk_usage(self.workspace.root).free < length + 50 * 1024 * 1024:
            raise ValueError("There is not enough free disk space for this upload. Import its local path instead.")
        name = Path(unquote(self.headers.get("X-Filename", "video.mp4"))).name
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            raise ValueError("Unsupported video format.")
        destination = self.workspace.directory / "media" / (uuid.uuid4().hex + suffix)
        try:
            with destination.open("xb") as target:
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("Upload was interrupted.")
                    target.write(chunk)
                    remaining -= len(chunk)
            title = unquote(self.headers.get("X-Title", "")) or Path(name).stem
            row = self.workspace.add_video(destination, title, self.headers.get("X-Source") or None, owned=True,
                                           surface=self.headers.get("X-Surface", "unknown"),
                                           profile_id=self.headers.get("X-Profile") or None)
            return self.json(row, 201)
        except Exception:
            destination.unlink(missing_ok=True)
            raise


def make_server(root, port=8765):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.workspace = Workspace(root)
    return server


def main():
    parser = argparse.ArgumentParser(description="CourtLab local tennis analysis dashboard")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    server = make_server(args.root, args.port)
    print(f"\nCourtLab is ready at http://localhost:{server.server_port}\nPress Ctrl+C to stop.\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in list(server.workspace.data["jobs"]):
            if job["status"] in {"queued", "running"}:
                server.workspace.cancel(job["id"])
        server.workspace.executor.shutdown(wait=True, cancel_futures=True)
        server.workspace.short_executor.shutdown(wait=True, cancel_futures=True)
        server.workspace.preview_executor.shutdown(wait=True, cancel_futures=True)
        server.workspace.shot_executor.shutdown(wait=True, cancel_futures=True)
        server.workspace.stroke_executor.shutdown(wait=True, cancel_futures=True)
        server.server_close()


if __name__ == "__main__":
    main()
