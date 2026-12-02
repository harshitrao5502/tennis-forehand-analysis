"""Coverage, rejection and trajectory statistics for a ball run (read-only).

usage: python scripts/ball_run_stats.py RUN_DIR [--compare OTHER_RUN_DIR] [--trajectory NAME]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(p):
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def coverage(raw):
    out = {}
    n_video = raw["frame_selection"]["n_frames_in_video"]
    for b in raw["backends"]:
        st = Counter(f["detections"][b]["status"] for f in raw["frames"])
        n_cands = [len(f["detections"][b]["candidates"]) for f in raw["frames"]]
        best = [f["detections"][b]["best"]["score"] for f in raw["frames"] if f["detections"][b]["best"]]
        out[b] = {"frames_processed": len(raw["frames"]), "frames_in_video": n_video, "status_counts": dict(st),
                  "frames_with_candidate_pct": round(100 * st.get("detected", 0) / len(raw["frames"]), 1),
                  "total_candidates": int(sum(n_cands)), "frames_with_2plus_candidates": int(sum(1 for n in n_cands if n >= 2)),
                  "best_score_median": None if not best else round(float(np.median(best)), 3),
                  "frames_best_ge_0.3": int(sum(1 for s in best if s >= 0.3))}
    by_win = {}
    for w in raw["frame_selection"]["windows"]:
        fr = [f for f in raw["frames"] if f["candidate_window"] == w["id"]]
        by_win[w["id"]] = {b: f"{sum(1 for f in fr if f['detections'][b]['status'] == 'detected')}/{len(fr)}" for b in raw["backends"]}
    return out, by_win


def trajectory_stats(traj, raw):
    segs = traj["segments"]
    lengths = np.array([s["last_frame"] - s["first_frame"] + 1 for s in segs]) if segs else np.zeros(0)
    n_det = sum(s["n_detected"] for s in segs)
    n_int = sum(s["n_interpolated"] for s in segs)
    reasons = Counter(r["reason"].split(" (")[0] if "foot" not in r["reason"] else "foot filter (likely shoe)" for r in traj["rejected"])
    fps = raw["video"]["fps"]
    top_rejected = sum(1 for r in traj["rejected"] if r["det_id"].endswith("-y0"))
    linked_frames = {p["frame_index"] for s in segs for p in s["points"] if p["kind"] != "interpolated"}
    yolox_ok = {f["frame_index"] for f in raw["frames"] if any(c["score"] >= traj["params"]["min_score"] for c in f["detections"]["yolox_tiled"]["candidates"])}
    return {
        "n_segments": len(segs),
        "segment_length_frames": None if not len(lengths) else {"min": int(lengths.min()), "median": float(np.median(lengths)), "max": int(lengths.max()),
                                                                "p90": float(np.percentile(lengths, 90))},
        "segments_by_length": {"1 frame": int((lengths == 1).sum()), "2-4": int(((lengths >= 2) & (lengths <= 4)).sum()),
                               "5-14": int(((lengths >= 5) & (lengths <= 14)).sum()), "15-29": int(((lengths >= 15) & (lengths <= 29)).sum()),
                               ">=30": int((lengths >= 30).sum())},
        "longest_segments": [(s["first_frame"], s["last_frame"], round((s["last_frame"] - s["first_frame"] + 1) / fps, 2))
                             for s in sorted(segs, key=lambda s: -(s["last_frame"] - s["first_frame"]))[:5]],
        "points_detected": n_det, "points_interpolated": n_int, "points_manual": sum(s["n_manual"] for s in segs),
        "frames_with_linked_point": len(linked_frames),
        "frames_with_yolox_candidate_above_min_score_but_unlinked": len(yolox_ok - linked_frames),
        "rejected_total": len(traj["rejected"]), "rejected_by_reason": dict(reasons), "rejected_that_were_top_candidate": top_rejected,
    }


def compare(raw, other):
    """Check that detections on frames processed by both runs are identical (deterministic re-inference)."""
    ob = {f["frame_index"]: f for f in other["frames"]}
    shared = [f for f in raw["frames"] if f["frame_index"] in ob]
    res = {}
    for b in raw["backends"]:
        same = sum(1 for f in shared if [(c["x"], c["y"], c["score"]) for c in f["detections"][b]["candidates"]]
                   == [(c["x"], c["y"], c["score"]) for c in ob[f["frame_index"]]["detections"][b]["candidates"]])
        res[b] = f"{same}/{len(shared)} shared frames identical"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--trajectory", default="ball_trajectory")
    a = ap.parse_args()
    run = Path(a.run_dir)
    raw = load(run / "ball_raw.json")
    idx = [f["frame_index"] for f in raw["frames"]]
    report = {"run_id": raw["run"]["run_id"], "frame_mode": raw["frame_selection"]["mode"], "timing_s": raw["run"]["timing_s"],
              "frames_processed": len(idx), "frames_in_video": raw["frame_selection"]["n_frames_in_video"],
              "all_frames_contiguous": idx == list(range(raw["frame_selection"]["n_frames_in_video"]))}
    report["coverage"], report["coverage_by_window"] = coverage(raw)
    tp = run / f"{a.trajectory}.json"
    if tp.is_file():
        report["trajectory"] = trajectory_stats(load(tp), raw)
    if a.compare:
        report["determinism_vs_" + Path(a.compare).name] = compare(raw, load(Path(a.compare) / "ball_raw.json"))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
