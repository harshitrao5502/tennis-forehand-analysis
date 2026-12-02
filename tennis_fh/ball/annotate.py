"""Minimal OpenCV labelling tool for ball_labels JSON files.

Left click     label the ball as visible at the clicked point (original pixel coordinates are stored)
a              accept the detector suggestion as a visible label
o / n / u      occluded / out_of_frame (not in image) / uncertain
c              clear this frame's label
z              toggle 4x zoom around the suggestion or the last label
d or ->        next frame          p or <-   previous frame
j              jump to the next unlabelled frame
q or Esc       save and quit (the file is also saved after every change)
"""
import cv2

from ..video_io import iter_frames, sha256_file
from .labels import display_to_frame, frame_to_display, load_json, save_json_atomic, set_label

KEYS_NEXT = {ord("d"), 2555904, 83}
KEYS_PREV = {ord("p"), 2424832, 81}


def _load_frames(video_path, fps, wanted):
    out = {}
    last = max(wanted)
    for fi, _, frame in iter_frames(video_path, fps):
        if fi in wanted:
            out[fi] = frame
        if fi >= last:
            break
    return out


def _view(frame_shape, entry, zoom, max_w):
    h, w = frame_shape[:2]
    if zoom:
        cx = entry["x"] if entry["x"] is not None else (entry["suggestion"] or {}).get("x", w / 2)
        cy = entry["y"] if entry["y"] is not None else (entry["suggestion"] or {}).get("y", h / 2)
        side = int(min(w, h, 360))
        x0 = int(min(max(0, cx - side / 2), w - side))
        y0 = int(min(max(0, cy - side / 2), h - side))
        return (x0, y0, min(4.0, max_w / side)), (x0, y0, x0 + side, y0 + side)
    s = min(1.0, max_w / w)
    return (0, 0, s), (0, 0, w, h)


def annotate(labels_path, labeled_by, max_width=1600, video_path=None):
    doc = load_json(labels_path)
    video_path = video_path or doc["video"]["path"]
    if sha256_file(video_path) != doc["video"]["sha256"]:
        raise RuntimeError(f"{video_path} does not match the video SHA-256 recorded in {labels_path}")
    entries = doc["frames"]
    frames = _load_frames(video_path, doc["video"]["fps"], {e["frame_index"] for e in entries})
    i, zoom, state = 0, False, {}
    win = "ball labels"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, px, py, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            x, y = display_to_frame(px, py, state["view"])
            set_label(entries[i], "visible", x, y, labeled_by)
            save_json_atomic(labels_path, doc)

    cv2.setMouseCallback(win, on_mouse)
    while True:
        e = entries[i]
        frame = frames[e["frame_index"]]
        view, (x0, y0, x1, y1) = _view(frame.shape, e, zoom, max_width)
        state["view"] = view
        img = cv2.resize(frame[y0:y1, x0:x1], None, fx=view[2], fy=view[2], interpolation=cv2.INTER_NEAREST if zoom else cv2.INTER_AREA)
        if e["suggestion"]:
            sx, sy = frame_to_display(e["suggestion"]["x"], e["suggestion"]["y"], view)
            cv2.circle(img, (int(sx), int(sy)), 14, (0, 0, 255), 1, cv2.LINE_AA)
        if e["visibility"] == "visible":
            lx, ly = frame_to_display(e["x"], e["y"], view)
            cv2.drawMarker(img, (int(lx), int(ly)), (0, 255, 0), cv2.MARKER_CROSS, 22, 1)
        done = sum(1 for x in entries if x["visibility"] is not None)
        txt = (f"[{i + 1}/{len(entries)}] frame {e['frame_index']} {e['timestamp_s']:.3f}s {e['candidate_window'] or ''} | "
               f"label: {e['visibility']} {'' if e['x'] is None else (e['x'], e['y'])} | labelled {done}/{len(entries)}")
        cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, img)
        k = cv2.waitKeyEx(50)
        if k == -1:
            continue
        ch = k & 0xFF
        if ch in (ord("q"), 27):
            break
        if k in KEYS_NEXT:
            i = min(len(entries) - 1, i + 1)
        elif k in KEYS_PREV:
            i = max(0, i - 1)
        elif ch == ord("z"):
            zoom = not zoom
        elif ch == ord("j"):
            i = next((j for j in range(i + 1, len(entries)) if entries[j]["visibility"] is None), i)
        elif ch == ord("a") and e["suggestion"]:
            set_label(e, "visible", e["suggestion"]["x"], e["suggestion"]["y"], labeled_by, notes="accepted detector suggestion")
        elif ch in (ord("o"), ord("n"), ord("u")):
            set_label(e, {ord("o"): "occluded", ord("n"): "out_of_frame", ord("u"): "uncertain"}[ch], labeled_by=labeled_by)
        elif ch == ord("c"):
            set_label(e, None)
        else:
            continue
        save_json_atomic(labels_path, doc)
    save_json_atomic(labels_path, doc)
    cv2.destroyAllWindows()
    return sum(1 for x in entries if x["visibility"] is not None), len(entries)
