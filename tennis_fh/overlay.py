import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

GOOD = (80, 220, 80)
LOW = (0, 165, 255)
MISS = (60, 60, 230)
TARGET = (255, 200, 0)
OTHER = (170, 170, 170)


def _kp_color(score, cfg_qc):
    if score < cfg_qc["missing_score_threshold"]:
        return MISS
    if score < cfg_qc["low_score_threshold"]:
        return LOW
    return GOOD


def draw_pose(img, keypoints, skeleton, cfg_qc, scale=1.0, offset=(0, 0), thickness=2):
    ox, oy = offset
    pts = [(int((k[0] - ox) * scale), int((k[1] - oy) * scale), k[2]) for k in keypoints]
    for a, b in skeleton:
        pa, pb = pts[a], pts[b]
        s = min(pa[2], pb[2])
        if s < cfg_qc["missing_score_threshold"]:
            continue
        cv2.line(img, pa[:2], pb[:2], _kp_color(s, cfg_qc), thickness, cv2.LINE_AA)
    for x, y, s in pts:
        if s < cfg_qc["missing_score_threshold"]:
            cv2.drawMarker(img, (x, y), MISS, cv2.MARKER_TILTED_CROSS, 6 + 2 * thickness, 1)
        else:
            cv2.circle(img, (x, y), thickness + 1, _kp_color(s, cfg_qc), -1, cv2.LINE_AA)


def _text(img, txt, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def target_crop(frame, box, pad=0.25):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    side = max(w, h) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax0, ay0 = int(cx - side / 2), int(cy - side / 2)
    s = int(side)
    canvas = np.zeros((s, s, 3), np.uint8)
    fx0, fy0 = max(0, ax0), max(0, ay0)
    fx1, fy1 = min(frame.shape[1], ax0 + s), min(frame.shape[0], ay0 + s)
    if fx1 > fx0 and fy1 > fy0:
        canvas[fy0 - ay0:fy1 - ay0, fx0 - ax0:fx1 - ax0] = frame[fy0:fy1, fx0:fx1]
    return canvas, (ax0, ay0)


def render_frame(frame, rec, skeleton, cfg_qc, cfg_overlay):
    img = frame.copy()
    for d in rec["all_detections"]:
        b = [int(v) for v in d["bbox_xyxy"]]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), OTHER, 2)
        _text(img, str(d["track_id"]), (b[0], b[1] - 6), 0.9, OTHER)
    t = rec["target"]
    if t is not None:
        b = [int(v) for v in t["bbox_xyxy"]]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), TARGET, 4)
        _text(img, f"target T{t['track_id']}", (b[0], b[1] - 12), 1.1, TARGET)
        if rec.get("pose") is not None:
            draw_pose(img, rec["pose"]["keypoints"], skeleton, cfg_qc, thickness=3)
    scale = cfg_overlay["width"] / img.shape[1]
    out = cv2.resize(img, (cfg_overlay["width"], int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    if cfg_overlay.get("inset") and t is not None:
        crop, (ax, ay) = target_crop(frame, t["bbox_xyxy"])
        size = int(out.shape[0] * 0.45)
        k = size / crop.shape[0]
        inset = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
        if rec.get("pose") is not None:
            draw_pose(inset, rec["pose"]["keypoints"], skeleton, cfg_qc, scale=k, offset=(ax, ay), thickness=2)
        y0, x0 = out.shape[0] - size - 10, out.shape[1] - size - 10
        out[y0:y0 + size, x0:x0 + size] = inset
        cv2.rectangle(out, (x0, y0), (x0 + size, y0 + size), TARGET, 2)
    _text(out, f"frame {rec['frame_index']}  t={rec['timestamp_s']:.3f}s  pose={rec['pose_status']}", (10, 24))
    flags = rec.get("_qc_flags", [])
    if flags:
        _text(out, "QC: " + ", ".join(flags), (10, 50), 0.55, (120, 200, 255))
    identity = rec.get("player_identity")
    if identity:
        _text(out, "Selected player: " + identity["status"].replace("_", " "), (10, 75), .5, (180, 230, 255))
    return out


class OverlayWriter:
    def __init__(self, path, fps, size):
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.stem + "_mp4v.mp4")
        self.writer = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.writer.isOpened():
            raise RuntimeError("Could not open overlay video writer")

    def write(self, img):
        self.writer.write(img)

    def close(self):
        self.writer.release()
        if shutil.which("ffmpeg"):
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(self.tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(self.path)])
            if r.returncode == 0:
                self.tmp.unlink()
                return self.path
        self.tmp.rename(self.path)
        return self.path


def contact_sheet(samples, skeleton, cfg_qc, path, cell=300, cols=6):
    if not samples:
        return None
    rows = (len(samples) + cols - 1) // cols
    sheet = np.zeros((rows * (cell + 40), cols * cell, 3), np.uint8)
    for i, (frame, rec) in enumerate(samples):
        crop, (ax, ay) = target_crop(frame, rec["target"]["bbox_xyxy"])
        k = cell / crop.shape[0]
        img = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_CUBIC)
        if rec.get("pose") is not None:
            draw_pose(img, rec["pose"]["keypoints"], skeleton, cfg_qc, scale=k, offset=(ax, ay))
        r, c = divmod(i, cols)
        y, x = r * (cell + 40), c * cell
        sheet[y:y + cell, x:x + cell] = img
        h = rec["target"]["bbox_xyxy"][3] - rec["target"]["bbox_xyxy"][1]
        _text(sheet, f"f{rec['frame_index']} {rec['timestamp_s']:.2f}s T{rec['target']['track_id']} h={h:.0f}px", (x + 4, y + cell + 16), 0.45)
        fl = [f.replace("possible_", "") for f in rec.get("_qc_flags", [])]
        if fl:
            _text(sheet, ",".join(fl)[:48], (x + 4, y + cell + 34), 0.38, (120, 200, 255))
    cv2.imwrite(str(path), sheet)
    return path
