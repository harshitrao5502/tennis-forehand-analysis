"""Manual ball labels: template creation, validated updates and evaluation of detections against labels.

Labels live outside run directories (annotations/<video_id>/...) and are the only place human judgements are stored.
Suggestions copied from a detector are kept in a separate `suggestion` field and never count as a label.
"""
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

from ..export import check_writable

VISIBILITY = ("visible", "occluded", "out_of_frame", "uncertain")
LABEL_SCHEMA_VERSION = "0.1.0"


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json_atomic(path, doc):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
    tmp.replace(path)


def init_labels(ball_raw, ball_raw_path, out_path, video_path, suggest_backend="yolox_tiled"):
    out_path = check_writable(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for f in ball_raw["frames"]:
        best = f["detections"].get(suggest_backend, {}).get("best")
        frames.append({
            "frame_index": f["frame_index"], "timestamp_s": f["timestamp_s"], "candidate_window": f["candidate_window"],
            "visibility": None, "x": None, "y": None, "labeled_by": None, "labeled_utc": None, "notes": None,
            "suggestion": None if best is None else {"backend": suggest_backend, "cand_id": best["cand_id"], "x": best["x"], "y": best["y"], "score": best["score"]},
        })
    doc = {
        "schema_version": LABEL_SCHEMA_VERSION, "kind": "ball_labels",
        "video": {"video_id": ball_raw["video"]["video_id"], "sha256": ball_raw["video"]["sha256"], "path": str(video_path).replace("\\", "/"),
                  "width": ball_raw["video"]["width"], "height": ball_raw["video"]["height"], "fps": ball_raw["video"]["fps"]},
        "source_ball_run": {"path": str(ball_raw_path).replace("\\", "/"), "run_id": ball_raw["run"]["run_id"]},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "label_definitions": {
            "visibility": {"visible": "ball centre is visible; x, y required", "occluded": "ball is in frame but hidden (player, racket, net, graphic)",
                           "out_of_frame": "ball is not in the image", "uncertain": "annotator cannot tell", "null": "not labelled yet"},
            "x_y": "ball centre in original frame pixels (top-left origin); null unless visibility is visible",
            "suggestion": "detector output shown as a hint; NOT a label",
        },
        "frames": frames,
    }
    save_json_atomic(out_path, doc)
    return out_path


def set_label(entry, visibility, x=None, y=None, labeled_by=None, notes=None):
    if visibility is not None and visibility not in VISIBILITY:
        raise ValueError(f"visibility must be one of {VISIBILITY} or None")
    if visibility == "visible":
        if x is None or y is None:
            raise ValueError("a visible label needs x and y")
        x, y = round(float(x), 1), round(float(y), 1)
    else:
        x = y = None
    entry.update({"visibility": visibility, "x": x, "y": y, "labeled_by": None if visibility is None else labeled_by,
                  "labeled_utc": None if visibility is None else dt.datetime.now(dt.timezone.utc).isoformat()})
    if notes is not None:
        entry["notes"] = notes
    return entry


def display_to_frame(px, py, view):
    """Map a click in the display window back to original frame pixels. view = (x0, y0, scale) of the shown region."""
    x0, y0, s = view
    return x0 + px / s, y0 + py / s


def frame_to_display(x, y, view):
    x0, y0, s = view
    return (x - x0) * s, (y - y0) * s


def evaluate(ball_raw, labels, tolerance_px=8.0):
    """Compare each backend's top candidate (and any candidate) against labelled frames."""
    raw_by = {f["frame_index"]: f for f in ball_raw["frames"]}
    labelled = [l for l in labels["frames"] if l["visibility"] is not None and l["frame_index"] in raw_by]
    result = {"tolerance_px": tolerance_px, "n_labelled_frames": len(labelled),
              "label_counts": {v: sum(1 for l in labelled if l["visibility"] == v) for v in VISIBILITY}, "backends": {}}
    for b in ball_raw["backends"]:
        rows = []
        for l in labelled:
            det = raw_by[l["frame_index"]]["detections"][b]
            cands = det["candidates"]
            d_best = d_any = None
            if l["visibility"] == "visible" and cands:
                ds = [math.hypot(c["x"] - l["x"], c["y"] - l["y"]) for c in cands]
                d_best, d_any = ds[0], min(ds)
            rows.append((l, det["status"], d_best, d_any))
        vis = [r for r in rows if r[0]["visibility"] == "visible"]
        neg = [r for r in rows if r[0]["visibility"] in ("occluded", "out_of_frame")]
        tp = sum(1 for r in vis if r[2] is not None and r[2] <= tolerance_px)
        fp_wrong_place = sum(1 for r in vis if r[2] is not None and r[2] > tolerance_px)
        fp_negative = sum(1 for r in neg if r[1] == "detected")
        n_pred = tp + fp_wrong_place + fp_negative
        err = [r[2] for r in vis if r[2] is not None and r[2] <= tolerance_px]
        per_window = {}
        for r in vis:
            w = r[0]["candidate_window"] or "outside_windows"
            pw = per_window.setdefault(w, {"visible": 0, "top1_hits": 0})
            pw["visible"] += 1
            pw["top1_hits"] += int(r[2] is not None and r[2] <= tolerance_px)
        result["backends"][b] = {
            "visible_frames": len(vis),
            "top1_recall": None if not vis else round(tp / len(vis), 3),
            "any_candidate_recall": None if not vis else round(sum(1 for r in vis if r[3] is not None and r[3] <= tolerance_px) / len(vis), 3),
            "top1_precision": None if n_pred == 0 else round(tp / n_pred, 3),
            "top1_wrong_place_on_visible": fp_wrong_place,
            "detections_on_occluded_or_out_of_frame": fp_negative,
            "not_evaluable_frames": sum(1 for r in rows if r[1] == "not_evaluable"),
            "localisation_error_px": None if not err else {"median": round(float(np.median(err)), 2), "p95": round(float(np.percentile(err, 95)), 2)},
            "per_window": per_window,
            "misses": [r[0]["frame_index"] for r in vis if not (r[2] is not None and r[2] <= tolerance_px)],
        }
    return result


def evaluation_markdown(ev, labels_path, ball_raw):
    L = [f"# Ball detection evaluation ({ball_raw['run']['run_id']})", "",
         f"Labels: `{labels_path}`. Labelled frames: {ev['n_labelled_frames']} {ev['label_counts']}. Tolerance: {ev['tolerance_px']} px.", "",
         "| Backend | visible | top-1 recall | any-candidate recall | top-1 precision | wrong place | det. on occluded/out | median / p95 err px |",
         "|---|---|---|---|---|---|---|---|"]
    for b, r in ev["backends"].items():
        e = r["localisation_error_px"]
        err = "-" if e is None else f"{e['median']} / {e['p95']}"
        L.append(f"| {b} | {r['visible_frames']} | {r['top1_recall']} | {r['any_candidate_recall']} | {r['top1_precision']} | "
                 f"{r['top1_wrong_place_on_visible']} | {r['detections_on_occluded_or_out_of_frame']} | {err} |")
    L += ["", "Per window (top-1 hits / visible):", ""]
    for b, r in ev["backends"].items():
        L.append(f"- {b}: " + ", ".join(f"{w} {v['top1_hits']}/{v['visible']}" for w, v in sorted(r["per_window"].items())))
    L += ["", "Metrics are only as good as the labels. Labels marked `uncertain` are excluded from recall and precision."]
    return "\n".join(L) + "\n"
