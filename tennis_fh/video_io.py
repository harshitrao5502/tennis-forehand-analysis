import hashlib
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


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
    times_raw = _run_ffprobe(["-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)])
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
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - start_idx) % stride == 0:
                yield idx, idx / fps, frame
            idx += 1
    finally:
        cap.release()
