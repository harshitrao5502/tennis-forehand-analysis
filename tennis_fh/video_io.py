import hashlib
import json
import shutil
import subprocess
import os
import uuid
from fractions import Fraction
from pathlib import Path

import cv2


def sha256_file(path, chunk=1 << 20, cache_dir=None):
    cache_directory = cache_dir or os.environ.get("TENNIS_FH_CACHE_DIR")
    cache_path = None
    signature = None
    if cache_directory:
        stat = Path(path).stat()
        signature = [str(Path(path).resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        cache_path = Path(cache_directory) / (hashlib.sha256(json.dumps(signature).encode()).hexdigest() + ".json")
        try:
            cached = json.loads(cache_path.read_text())
            if cached["signature"] == signature:
                return cached["sha256"]
        except (OSError, ValueError, KeyError):
            pass
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    result = h.hexdigest()
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Only cache a digest if the source stayed unchanged while hashing.
        stat = Path(path).stat()
        after = [str(Path(path).resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        if signature == after:
            temporary = cache_path.with_suffix(f".{uuid.uuid4().hex}.tmp")
            temporary.write_text(json.dumps({"signature": signature, "sha256": result}))
            temporary.replace(cache_path)
    return result


def _run_ffprobe(args):
    if shutil.which("ffprobe") is None:
        return None
    out = subprocess.run(["ffprobe", "-v", "error", *args], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def probe_video(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {path}")
    info = {
        "filename": path.name,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "codec": None,
        "duration_s": None,
        "fps_source": "opencv",
        "variable_frame_rate": None,
        "frame_interval_s": None,
    }
    cap.release()
    raw = _run_ffprobe([
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,r_frame_rate,nb_frames:format=duration",
        "-of", "json", str(path),
    ])
    if raw:
        probe = json.loads(raw)
        if probe.get("streams"):
            s = probe["streams"][0]
            info["codec"] = s.get("codec_name")
            r = s.get("r_frame_rate")
            if r and r != "0/0":
                info["fps"] = float(Fraction(r))
                info["fps_source"] = "ffprobe_r_frame_rate"
            if str(s.get("nb_frames", "")).isdigit():
                info["frame_count"] = int(s["nb_frames"])
        dur = probe.get("format", {}).get("duration")
        info["duration_s"] = float(dur) if dur else None
    times_raw = _run_ffprobe(["-read_intervals", "0%+10", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)])
    info["frame_interval_scope"] = "first_10_seconds_sample"
    if times_raw:
        times = sorted(float(x) for x in times_raw.split() if x.strip() not in ("", "N/A"))
        if len(times) > 2 and info["fps"] > 0:
            diffs = [b - a for a, b in zip(times, times[1:])]
            lo, hi = min(diffs), max(diffs)
            info["frame_interval_s"] = {"min": round(lo, 6), "max": round(hi, 6)}
            info["variable_frame_rate"] = (hi - lo) > 0.25 / info["fps"]
    if info["duration_s"] is None and info["fps"] > 0:
        info["duration_s"] = info["frame_count"] / info["fps"]
    return info


def iter_frames(path, fps, start_s=None, end_s=None, stride=1):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {path}")
    start_idx = int(round(start_s * fps)) if start_s else 0
    end_idx = int(round(end_s * fps)) if end_s is not None else None
    if start_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    idx = start_idx
    try:
        while end_idx is None or idx < end_idx:
            if (idx - start_idx) % stride == 0:
                ok, frame = cap.read()
            else:
                ok, frame = cap.grab(), None
            if not ok:
                break
            if (idx - start_idx) % stride == 0:
                yield idx, idx / fps, frame
            idx += 1
    finally:
        cap.release()


def iter_selected_frames(path, fps, indices):
    """Seek over long gaps; only convert requested frames to BGR pixels."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {path}")
    next_frame = 0
    try:
        for index in indices:
            if index < next_frame or index - next_frame > max(12, int(fps / 2)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                next_frame = index
            while next_frame < index:
                if not cap.grab():
                    raise RuntimeError(f"Could not skip to source frame {index}.")
                next_frame += 1
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not decode requested source frame {index}.")
            next_frame = index + 1
            yield index, index / fps, frame
    finally:
        cap.release()
