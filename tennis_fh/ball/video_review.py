"""Annotated review videos from stored ball outputs (ball_raw.json, ball_trajectory.json, hit_candidates.json).

Nothing is re-detected and no input is modified. Output videos keep the source resolution and frame rate.
Every marker is unverified detector or linker output; the overlay says so on every frame.
"""
import datetime as dt
import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..export import check_writable, prepare_run_dir, write_json
from ..video_io import iter_frames, sha256_file

RED = (0, 0, 255)          # raw YOLOX candidate
CYAN = (255, 255, 0)       # raw motion candidate
GREEN = (0, 220, 0)        # point accepted into the trajectory by the linker (still unverified)
ORANGE = (0, 165, 255)     # interpolated trajectory point (not observed)
GREY = (170, 170, 170)     # candidate rejected by the trajectory step
YELLOW = (0, 230, 255)     # hit-candidate interval banner
WHITE = (255, 255, 255)

UNVERIFIED_NOTE = "All markers are unverified detector/linker output. No ball position here is human-verified."


def _text(img, txt, org, scale, color=WHITE, thick=2):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _shade(img, x0, y0, x1, y1, alpha=0.55):
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha)).astype(np.uint8)


def dashed_circle(img, centre, radius, color, thickness=3, n_dashes=12):
    """Circle drawn as n_dashes arcs with equal gaps."""
    step = 360.0 / n_dashes
    c = (int(round(centre[0])), int(round(centre[1])))
    for i in range(n_dashes):
        cv2.ellipse(img, c, (radius, radius), 0, i * step, i * step + step / 2, color, thickness, cv2.LINE_AA)


def dashed_line(img, p0, p1, color, thickness=2, dash_px=12):
    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(1, int(length // dash_px))
    for i in range(0, n, 2):
        a, b = i / n, min(1.0, (i + 1) / n)
        q0 = (int(p0[0] + a * (p1[0] - p0[0])), int(p0[1] + a * (p1[1] - p0[1])))
        q1 = (int(p0[0] + b * (p1[0] - p0[0])), int(p0[1] + b * (p1[1] - p0[1])))
        cv2.line(img, q0, q1, color, thickness, cv2.LINE_AA)


def _diamond(img, c, r, color, thickness=2):
    x, y = int(round(c[0])), int(round(c[1]))
    pts = np.array([[x, y - r], [x + r, y], [x, y + r], [x - r, y]], np.int32)
    cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)


def build_index(ball_raw, trajectory, hits):
    raw_by = {f["frame_index"]: f for f in ball_raw["frames"]}
    traj_by, seg_points = {}, {}
    for seg in trajectory["segments"]:
        seg_points[seg["segment_id"]] = seg["points"]
        for i, p in enumerate(seg["points"]):
            traj_by[p["frame_index"]] = (seg["segment_id"], i, p)
    rejected = {}
    for r in trajectory.get("rejected", []):
        rejected.setdefault(r["frame_index"], {})[r["det_id"]] = r["reason"]
    intervals = [] if hits is None else [(c["event_id"], c["frame_interval"]) for c in hits["candidates"]]
    return {"raw": raw_by, "traj": traj_by, "segments": seg_points, "rejected": rejected, "hits": intervals,
            "windows": ball_raw["frame_selection"]["windows"], "backend": trajectory["params"]["backend"]}


def _focus_point(fi, idx):
    t = idx["traj"].get(fi)
    if t is not None:
        return t[2]["x"], t[2]["y"]
    rec = idx["raw"].get(fi)
    if rec:
        for b in ("yolox_tiled", "motion"):
            best = rec["detections"].get(b, {}).get("best")
            if best:
                return best["x"], best["y"]
    return None


def render_frame(frame, fi, ts, idx, total_frames, trail_frames=20, window_context=None):
    img = frame.copy()
    h, w = img.shape[:2]
    s = w / 2560.0
    rec = idx["raw"].get(fi)
    rejected = idx["rejected"].get(fi, {})

    # trajectory trail: earlier points of the same segment only (never future points, never across segments)
    t = idx["traj"].get(fi)
    if t is not None:
        sid, i, _ = t
        pts = idx["segments"][sid]
        lo = i
        while lo > 0 and fi - pts[lo - 1]["frame_index"] <= trail_frames:
            lo -= 1
        for a, b in zip(pts[lo:i], pts[lo + 1:i + 1]):
            p0, p1 = (a["x"], a["y"]), (b["x"], b["y"])
            if "interpolated" in (a["kind"], b["kind"]):
                dashed_line(img, p0, p1, ORANGE, max(2, int(3 * s)))
            else:
                cv2.line(img, tuple(map(int, p0)), tuple(map(int, p1)), GREEN, max(2, int(3 * s)), cv2.LINE_AA)
        for a in pts[lo:i]:
            cv2.circle(img, (int(a["x"]), int(a["y"])), max(2, int(4 * s)), ORANGE if a["kind"] == "interpolated" else GREEN, -1, cv2.LINE_AA)

    # raw candidates
    if rec is not None:
        for c in rec["detections"].get("motion", {}).get("candidates", []):
            _diamond(img, (c["x"], c["y"]), int(20 * s), CYAN, max(1, int(2 * s)))
            _text(img, f"M{c['score']:.2f}", (int(c["x"] + 24 * s), int(c["y"] + 30 * s)), 0.6 * s, CYAN, 1)
        for c in rec["detections"].get("yolox_tiled", {}).get("candidates", []):
            cv2.circle(img, (int(c["x"]), int(c["y"])), int(22 * s), RED, max(1, int(2 * s)), cv2.LINE_AA)
            _text(img, f"Y{c['score']:.2f}", (int(c["x"] + 26 * s), int(c["y"] - 14 * s)), 0.6 * s, RED, 1)
            if c["cand_id"] in rejected:
                r = int(14 * s)
                cv2.line(img, (int(c["x"]) - r, int(c["y"]) - r), (int(c["x"]) + r, int(c["y"]) + r), GREY, max(2, int(3 * s)), cv2.LINE_AA)
                cv2.line(img, (int(c["x"]) - r, int(c["y"]) + r), (int(c["x"]) + r, int(c["y"]) - r), GREY, max(2, int(3 * s)), cv2.LINE_AA)
                _text(img, "rejected", (int(c["x"] + 26 * s), int(c["y"] + 8 * s)), 0.55 * s, GREY, 1)

    # trajectory point on this frame
    traj_line = "trajectory: no point on this frame"
    if t is not None:
        p = t[2]
        r = int(34 * s)
        if p["kind"] == "interpolated":
            dashed_circle(img, (p["x"], p["y"]), r, ORANGE, max(2, int(3 * s)))
            _text(img, "interpolated (not observed)", (int(p["x"] - 120 * s), int(p["y"] + r + 26 * s)), 0.6 * s, ORANGE, 1)
            traj_line = (f"trajectory: INTERPOLATED point, segment {t[0]} (linear {p['interpolation']['from_frame']}->{p['interpolation']['to_frame']}, "
                         f"{p['interpolation']['reason']})")
        else:
            cv2.circle(img, (int(p["x"]), int(p["y"])), r, GREEN, max(2, int(3 * s)), cv2.LINE_AA)
            _text(img, "trajectory (unverified)", (int(p["x"] - 110 * s), int(p["y"] + r + 26 * s)), 0.6 * s, GREEN, 1)
            traj_line = f"trajectory: linked {p['kind']} point {p['det_id'] or ''}, segment {t[0]} (unverified)"

    focus = _focus_point(fi, idx)
    annotated = img.copy()
    if focus is not None:
        _inset(img, annotated, focus, s)

    # header panel
    wid = next((w_["id"] for w_ in idx["windows"] if w_["frames"][0] <= fi <= w_["frames"][1]), None)
    lines = [(f"frame {fi} / {total_frames - 1}   t = {ts:.3f} s   window: {wid or '-'}"
              + (" (provisional, unconfirmed)" if wid else "") + (f"   [{window_context}]" if window_context else ""), WHITE)]
    if rec is None:
        lines.append(("NOT PROCESSED by ball detection (no detection attempted on this frame)", GREY))
    else:
        for b, label, color in (("yolox_tiled", "YOLOX tiled", RED), ("motion", "Motion", CYAN)):
            d = rec["detections"].get(b)
            if d is None:
                continue
            best = d["best"]
            lines.append((f"{label}: {d['status']}" + (f", {len(d['candidates'])} cand, best score {best['score']:.2f}" if best else ""), color))
    lines.append((traj_line, GREEN if t is not None and t[2]["kind"] != "interpolated" else (ORANGE if t is not None else GREY)))
    for eid, (a, b) in idx["hits"]:
        if a <= fi <= b:
            lines.append((f"inside hit-candidate interval {eid}: frames {a}-{b} (contact frame NOT determined)", YELLOW))
    lh = int(40 * s)
    panel_h = lh * len(lines) + int(20 * s)
    _shade(img, 0, 0, int(1500 * s), panel_h)
    for k, (txt, color) in enumerate(lines):
        _text(img, txt, (int(16 * s), int((k + 1) * lh)), 0.9 * s, color, 2)
    _legend(img, s)
    _text(img, UNVERIFIED_NOTE, (int(16 * s), h - int(18 * s)), 0.75 * s, WHITE, 2)
    return img


def _inset(img, annotated, focus, s, zoom=2):
    h, w = img.shape[:2]
    src = int(280 * s)
    if src * zoom > min(w, h) // 2:
        return
    x0 = int(min(max(0, focus[0] - src / 2), w - src))
    y0 = int(min(max(0, focus[1] - src / 2), h - src))
    crop = cv2.resize(annotated[y0:y0 + src, x0:x0 + src], (src * zoom, src * zoom), interpolation=cv2.INTER_NEAREST)
    side = src * zoom
    m = int(20 * s)
    # put the inset in the bottom corner on the side away from the ball, above the footer
    ix = m if focus[0] > w / 2 else w - side - m
    iy = h - side - int(70 * s)
    img[iy:iy + side, ix:ix + side] = crop
    cv2.rectangle(img, (ix, iy), (ix + side, iy + side), WHITE, 2)
    _text(img, f"{zoom}x zoom around x{x0}-{x0 + src}, y{y0}-{y0 + src}", (ix + 8, iy + int(30 * s)), 0.6 * s, WHITE, 1)


def _legend(img, s):
    h, w = img.shape[:2]
    x, y, lh = w - int(620 * s), int(40 * s), int(36 * s)
    _shade(img, x - int(20 * s), 0, w, y + lh * 6)
    r = int(12 * s)
    items = [("raw YOLOX candidate (unverified)", RED, "circle"), ("raw motion candidate (unverified)", CYAN, "diamond"),
             ("trajectory point (linked, unverified)", GREEN, "thick"), ("interpolated point (not observed)", ORANGE, "dashed"),
             ("candidate rejected by trajectory", GREY, "x")]
    for k, (txt, color, kind) in enumerate(items):
        cy = y + k * lh
        c = (x + r, cy - r // 2)
        if kind == "circle":
            cv2.circle(img, c, r, color, 2, cv2.LINE_AA)
        elif kind == "diamond":
            _diamond(img, c, r, color, 2)
        elif kind == "thick":
            cv2.circle(img, c, r, color, 3, cv2.LINE_AA)
        elif kind == "dashed":
            dashed_circle(img, c, r, color, 3, 8)
        else:
            cv2.line(img, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), color, 3)
            cv2.line(img, (c[0] - r, c[1] + r), (c[0] + r, c[1] - r), color, 3)
        _text(img, txt, (x + 3 * r, cy), 0.65 * s, color, 1)


def open_writer(path, fps, size, codec="avc1"):
    """H.264 through Windows Media Foundation when available (plays in browsers and players); otherwise MPEG-4 Part 2."""
    attempts = []
    if codec == "avc1" and hasattr(cv2, "CAP_MSMF"):
        attempts.append(("h264 (avc1, Media Foundation)", cv2.CAP_MSMF, "avc1"))
    attempts.append(("mpeg4 (mp4v)", cv2.CAP_FFMPEG if hasattr(cv2, "CAP_FFMPEG") else 0, "mp4v"))
    for label, api, fcc in attempts:
        wr = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*fcc), fps, size)
        if wr.isOpened():
            return wr, label
        wr.release()
    raise RuntimeError(f"Could not open a video writer for {path}")


def probe_output(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"opens": False}
    n, first_ok, shape = 0, None, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if shape is None:
            shape = fr.shape
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    return {"opens": True, "decoded_frames": n, "width": None if shape is None else shape[1], "height": None if shape is None else shape[0],
            "fps": round(fps, 3), "duration_s": round(n / fps, 3) if fps else None,
            "fourcc": "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)), "size_bytes": Path(path).stat().st_size}


def render_review_videos(ball_run, trajectory_name="ball_trajectory", hits_name="hit_candidates", out_name="video_review",
                         pad_frames=10, codec="avc1", video_path=None, full_clip=True):
    ball_run = Path(ball_run)
    inputs = {"ball_raw.json": ball_run / "ball_raw.json", f"{trajectory_name}.json": ball_run / f"{trajectory_name}.json"}
    hits_path = ball_run / f"{hits_name}.json"
    if hits_path.is_file():
        inputs[f"{hits_name}.json"] = hits_path
    raw = json.loads(inputs["ball_raw.json"].read_text(encoding="utf-8"))
    traj = json.loads(inputs[f"{trajectory_name}.json"].read_text(encoding="utf-8"))
    hits = json.loads(hits_path.read_text(encoding="utf-8")) if hits_path.is_file() else None
    video_path = Path(video_path or raw["run"]["config"]["video"]["path"])
    inputs["video"] = video_path
    before = {k: sha256_file(p) for k, p in inputs.items()}
    if before["video"] != raw["video"]["sha256"]:
        raise ValueError(f"{video_path} does not match the video SHA-256 in ball_raw.json")
    if traj["video_sha256"] != raw["video"]["sha256"] or (hits is not None and hits["video_sha256"] != raw["video"]["sha256"]):
        raise ValueError("trajectory / hit candidates do not belong to this ball_raw.json (video SHA-256 mismatch)")

    out_dir = prepare_run_dir(ball_run / out_name, False)
    idx = build_index(raw, traj, hits)
    fps, w, h = raw["video"]["fps"], raw["video"]["width"], raw["video"]["height"]
    n_total = raw["video"]["frame_count"]
    jobs = []
    for win in idx["windows"]:
        a, b = win["frames"]
        jobs.append({"name": f"{win['id']}_f{a}-{b}.mp4", "range": (max(0, a - pad_frames), min(n_total - 1, b + pad_frames)), "window": (a, b)})
    if full_clip:
        jobs.append({"name": f"full_clip_f0-{n_total - 1}.mp4", "range": (0, n_total - 1), "window": None})
    writers = {}
    for j in jobs:
        wr, label = open_writer(check_writable(out_dir / j["name"]), fps, (w, h), codec)
        writers[j["name"]] = wr
        j["codec"] = label
        j["n_written"] = 0
    last = max(j["range"][1] for j in jobs)
    for fi, ts, frame in iter_frames(video_path, fps):
        if fi > last:
            break
        if frame.shape[1] != w or frame.shape[0] != h:
            raise RuntimeError(f"frame {fi} is {frame.shape[1]}x{frame.shape[0]}, expected {w}x{h}")
        base = None
        for j in jobs:
            if j["range"][0] <= fi <= j["range"][1]:
                ctx = None
                if j["window"] is not None:
                    ctx = "inside window" if j["window"][0] <= fi <= j["window"][1] else "context frame outside window"
                img = render_frame(frame, fi, ts, idx, n_total, window_context=ctx) if ctx or base is None else base
                if ctx is None:
                    base = img
                writers[j["name"]].write(img)
                j["n_written"] += 1
    for wr in writers.values():
        wr.release()

    after = {k: sha256_file(p) for k, p in inputs.items()}
    if after != before:
        raise RuntimeError("an input file changed while rendering; investigate before using the videos")
    outputs = []
    for j in jobs:
        info = probe_output(out_dir / j["name"])
        expected = j["range"][1] - j["range"][0] + 1
        info.update({"file": j["name"], "frame_range": list(j["range"]), "window_frames": j["window"], "codec_written": j["codec"],
                     "frames_written": j["n_written"], "frames_expected": expected,
                     "verified": info.get("opens") and info.get("decoded_frames") == expected and info.get("width") == w
                     and info.get("height") == h and abs(info.get("fps", 0) - fps) < 0.01})
        outputs.append(info)
    write_json(out_dir / "manifest.json", {
        "kind": "ball_video_review", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": {"ball_run": str(ball_run).replace("\\", "/"), "video": str(video_path).replace("\\", "/"), "inputs_sha256": before,
                   "inputs_unchanged": True, "trajectory_params": traj["params"]},
        "video": {"width": w, "height": h, "fps": fps, "frame_count": n_total},
        "pad_frames": pad_frames, "note": UNVERIFIED_NOTE, "outputs": outputs})
    (out_dir / "README.md").write_text(readme(outputs, raw, traj, pad_frames), encoding="utf-8")
    return out_dir, outputs


def readme(outputs, raw, traj, pad_frames):
    rows = "\n".join(f"| `{o['file']}` | {o['frame_range'][0]}–{o['frame_range'][1]} | {o['width']}x{o['height']} | {o['fps']} | {o['decoded_frames']} | "
                     f"{o['duration_s']} s | {o['codec_written']} |" for o in outputs)
    return f"""# Ball tracking review videos ({raw['run']['run_id']})

These videos are rendered from stored outputs only: `ball_raw.json`, `ball_trajectory.json` and `hit_candidates.json` on the original video. No detector was re-run, and no input file was modified (SHA-256 before and after are in `manifest.json`). Resolution and frame rate match the source ({raw['video']['width']}x{raw['video']['height']}, {raw['video']['fps']} fps).

| File | frames | size | fps | frames decoded | duration | codec |
|---|---|---|---|---|---|---|
{rows}

Window videos include {pad_frames} context frames on each side of the window. The header marks each frame as "inside window" or "context frame outside window".

## Overlay key

| Marker | Meaning |
|---|---|
| Thin **red circle** + `Y0.83` | Raw YOLOX tiled candidate (COCO "sports ball") and its score. Unverified, and can be a shoe or other yellow object. |
| **Cyan diamond** + `M0.61` | Raw motion-baseline candidate (frame difference + yellow-green colour). Unverified. |
| Grey **X** + "rejected" | YOLOX candidate that the trajectory step skipped (here: next to the target's foot keypoints, likely a shoe) |
| Thick **green circle** "trajectory (unverified)" | Point the trajectory linker accepted on this frame. "Accepted" means it passed the score, step-size and foot filters. It does **not** mean a human confirmed the ball. |
| **Orange dashed circle** "interpolated (not observed)" | Linear interpolation between two linked points. Nothing was detected at this position. |
| Green line / orange dashed line | Trail of earlier points of the same trajectory segment, up to 20 frames back. Lines are dashed where an endpoint is interpolated. Points are never joined across segments or to future frames. |
| Zoom inset | 2x crop around the trajectory point, or else the best raw candidate. It sits on the side away from the ball. |

Header lines, top left:
- frame number and timestamp, and the provisional window if the frame is in one;
- each backend's status (`detected`, `no_detection`, `not_evaluable`), number of candidates and best score;
- the trajectory status for this frame;
- a yellow line when the frame is inside a hit-candidate interval.

The hit-candidate line names an interval only. **No contact frame is shown or implied anywhere.**

## How to read them

- Frames marked "NOT PROCESSED" were not run through ball detection. The run used `{raw['frame_selection']['mode']}` mode: all window frames plus every {raw['frame_selection']['every_n']}th frame. Missing markers there say nothing about the ball. This is why the full-clip video flickers outside the windows.
- A raw marker without a green circle means the linker did not use it: score below {traj['params']['min_score']}, too far from the previous point, or rejected.
- Red or cyan markers on the near player's shoes are known false positives.
- Step through frame by frame (for example VLC `e`, or mpv `.`): the ball moves many pixels per frame.
- To confirm or correct positions, label the frames with `python -m tennis_fh.ball annotate` (see the main README) and re-run `trajectory --labels`.
"""
