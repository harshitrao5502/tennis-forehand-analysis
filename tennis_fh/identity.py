"""User-selected, clothing-based player association across court ends.

These are conservative appearance heuristics, not biometric identification.
Ambiguous detections are excluded rather than attached to a player's profile.
"""

import argparse
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np

from .appearance import similarity
from .geometry import center, height, iou
from .video_io import probe_video, sha256_file

IDENTITY_VERSION = "court-association-0.2"
COLORS = ["black", "white", "gray", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown"]


def clothing_descriptor(frame, box):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = map(float, box)
    bw, bh = x1 - x0, y1 - y0
    if bh < 24 or bw < 8:
        return None
    parts = []
    for a, b in [(.18, .54), (.56, .83)]:
        crop = frame[max(0, round(y0 + bh * a)):min(h, round(y0 + bh * b)),
                     max(0, round(x0 + bw * .2)):min(w, round(x1 - bw * .2))]
        if crop.size < 72:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        hist /= max(1, hist.sum())
        hue, sat, val = [hsv[:, :, i] for i in range(3)]
        labels = np.full(hue.shape, 2, np.int32)
        chroma = (sat >= 65) & (val >= 55)
        labels[(val < 55)] = 0
        labels[(sat < 50) & (val > 180)] = 1
        for index, mask in [(3, (hue < 10) | (hue >= 170)), (4, (hue >= 10) & (hue < 22)),
                            (5, (hue >= 22) & (hue < 37)), (6, (hue >= 37) & (hue < 85)),
                            (7, (hue >= 85) & (hue < 130)), (8, (hue >= 130) & (hue < 155)),
                            (9, (hue >= 155) & (hue < 170))]:
            labels[chroma & mask] = index
        labels[chroma & (hue >= 8) & (hue < 25) & (val < 150)] = 10
        colors = np.bincount(labels.ravel(), minlength=len(COLORS)).astype(float)
        colors /= colors.sum()
        parts.append({"hist": hist.tolist(), "colors": colors.tolist(), "dominant": COLORS[int(colors.argmax())]})
    # Pool the outfit as well as fixed torso/shorts strips: a reaching or bent
    # player does not keep their clothes in the same rectangular subregions.
    core = frame[max(0, round(y0 + .08 * bh)):min(h, round(y1 - .06 * bh)), max(0, round(x0 + .06 * bw)):min(w, round(x1 - .06 * bw))]
    def hs_hist(image):
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_image], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten()
        return hist / max(1, hist.sum())
    pooled = hs_hist(core)
    ring_box = [max(0, round(x0 - bw * .25)), max(0, round(y0)), min(w, round(x1 + bw * .25)), min(h, round(y1))]
    ring = frame[ring_box[1]:ring_box[3], ring_box[0]:ring_box[2]].copy()
    ring_mask = np.ones(ring.shape[:2], np.uint8) * 255
    cv2.rectangle(ring_mask, (max(0, round(x0) - ring_box[0]), 0), (round(x1) - ring_box[0], ring.shape[0]), 0, -1)
    if ring.size and ring_mask.sum():
        ring_hsv = cv2.cvtColor(ring, cv2.COLOR_BGR2HSV)
        background = cv2.calcHist([ring_hsv], [0, 1], ring_mask, [12, 4], [0, 180, 0, 256]).flatten()
        background /= max(1, background.sum())
        foreground = np.maximum(0, pooled - .65 * background)
        if foreground.sum() > .1:
            pooled = foreground / foreground.sum()
    return {"upper": parts[0], "lower": parts[1], "outfit": pooled.tolist()}


def clothing_similarity(a, b):
    if a is None or b is None:
        return None
    values = []
    for part in ["upper", "lower"]:
        hist = similarity(np.asarray(a[part]["hist"], np.float32), np.asarray(b[part]["hist"], np.float32))
        color = similarity(np.asarray(a[part]["colors"], np.float32), np.asarray(b[part]["colors"], np.float32))
        values.append(.6 * hist + .4 * color)
    score = .72 * values[0] + .28 * values[1]
    if a.get("outfit") is not None and b.get("outfit") is not None:
        pooled = similarity(np.asarray(a["outfit"], np.float32), np.asarray(b["outfit"], np.float32))
        score = .65 * score + .35 * pooled
    return float(score)


def color_hint(description):
    """Only explicit basic clothing colours are parsed; arbitrary prose is notes."""
    text = re.sub(r"\bgrey\b", "gray", str(description).lower())
    text = re.sub(r"\bnavy\b", "blue", text)
    result = {}
    for part, words in [("upper", "shirt|top|jersey|t-shirt|tshirt"), ("lower", "shorts|skirt|trousers|pants")]:
        match = re.search(r"\b(" + "|".join(COLORS) + r")\s+(?:\w+\s+)?(?:" + words + r")\b", text)
        if match:
            result[part] = match.group(1)
    return result


def hint_score(descriptor, description):
    hints = color_hint(description)
    if not hints or descriptor is None:
        return None
    return sum(descriptor[part]["colors"][COLORS.index(color)] for part, color in hints.items()) / len(hints)


def associate_player(frames, selection, fps, minimum=.55, margin=.08):
    if sum(bool(frame.get("court")) for frame in frames) >= 3:
        return associate_broadcast_player(frames, selection, fps)
    references = selection["references"]
    refs = [r["descriptor"] for r in references]
    negatives = [d for r in references for d in r.get("negative_descriptors", [])]
    by_frame, decisions, chain = {}, {}, []
    previous, pending, pending_count = None, None, 0
    for frame in frames:
        fi = frame["frame_index"]
        ranked = []
        for det in frame["detections"]:
            descriptor = det.get("_clothing")
            scores = [clothing_similarity(descriptor, ref) for ref in refs]
            scores = [s for s in scores if s is not None]
            if not scores:
                continue
            score = max(scores)
            contrast = max((clothing_similarity(descriptor, other) or 0 for other in negatives), default=0)
            ranked.append((score, contrast, det))
        ranked.sort(key=lambda row: row[0], reverse=True)
        # Explicit user references establish identity on their own frames.
        reference = next((r for r in references if r["frame_index"] == fi), None)
        chosen, status, score, separation = None, "not_visible", None, None
        if reference:
            det = max(frame["detections"], key=lambda d: iou(d["bbox_xyxy"], reference["box"]), default=None)
            if det is not None and iou(det["bbox_xyxy"], reference["box"]) >= .3:
                chosen, status, score = det, "user_reference", 1.0
        if chosen is None and ranked:
            score, contrast, det = ranked[0]
            separation = score - ranked[1][0] if len(ranked) > 1 else score
            if score < minimum:
                status = "appearance_mismatch"
            elif separation < margin or negatives and score - contrast < .05:
                status = "ambiguous_clothing"
            else:
                continuous = previous is not None and fi - previous["frame"] <= max(1, fps * .3) and (
                    iou(previous["box"], det["bbox_xyxy"]) >= .05 or
                    np.linalg.norm(center(previous["box"]) - center(det["bbox_xyxy"])) / max(1, height(previous["box"])) <= 1.0)
                key = det["track_id"]
                pending_count = pending_count + 1 if pending == key else 1
                pending = key
                if frame.get("sample_kind") == "overview" and score >= .75 and separation >= .15 and (not negatives or score - contrast >= .1):
                    chosen, status = det, "appearance_snapshot"
                elif continuous or pending_count >= 3:
                    chosen, status = det, "appearance_matched"
                else:
                    status = "reacquiring"
        if chosen is None:
            if status != "reacquiring":
                pending, pending_count = None, 0
        else:
            by_frame[fi] = chosen
            if not chain or chain[-1]["track_id"] != chosen["track_id"] or fi - chain[-1]["last_frame"] > max(1, fps * .3):
                chain.append({"track_id": chosen["track_id"], "link": "seed" if not chain else "appearance_reidentified",
                              "first_frame": fi, "last_frame": fi, "n_frames": 1,
                              "evidence": {"appearance_similarity": round(score, 3), "method": IDENTITY_VERSION}})
            else:
                chain[-1]["last_frame"] = fi
                chain[-1]["n_frames"] += 1
            previous = {"frame": fi, "box": chosen["bbox_xyxy"]}
        decisions[fi] = {"status": status, "similarity": round(score, 3) if score is not None else None,
                         "candidate_margin": round(separation, 3) if separation is not None else None}
    intervals = []
    for frame in frames:
        fi, status = frame["frame_index"], decisions[frame["frame_index"]]["status"]
        if fi in by_frame:
            continue
        if intervals and intervals[-1]["reason"] == status and fi - intervals[-1]["end_frame"] <= max(1, fps * .3):
            intervals[-1].update(end_frame=fi, end_s=frame["timestamp_s"], n_frames=intervals[-1]["n_frames"] + 1)
        else:
            intervals.append({"start_frame": fi, "end_frame": fi, "start_s": frame["timestamp_s"],
                              "end_s": frame["timestamp_s"], "reason": status, "n_frames": 1})
    return by_frame, decisions, chain, {"version": IDENTITY_VERSION, "mode": "selected_player", "description": selection.get("description", ""),
        "reference_frames": [r["frame_index"] for r in references], "matched_frames": len(by_frame), "total_frames": len(frames),
        "coverage": round(len(by_frame) / max(1, len(frames)), 3), "review_intervals": intervals,
        "thresholds": {"minimum_similarity": minimum, "candidate_margin": margin, "opponent_margin": .05, "reacquire_frames": 3},
        "limits": "Clothing-colour association is experimental. Similar uniforms, outfit changes, replays, occlusion and tiny players can prevent reliable identity matching. Uncertain frames have no target pose and do not contribute to feedback. No identity is inferred from court side or face."}


def associate_broadcast_player(frames, selection, fps):
    """Two-player court association with bounded outfit galleries and continuity.

    A court is required before comparing the playing pair; sideline officials
    are not negative identity templates. Galleries grow only from clear paired
    matches. Identical outfits still need a distinguishing reference.
    """
    references = selection["references"]
    by_index = {f["frame_index"]: f for f in frames}
    positives, negatives = [], []
    for ref in references:
        frame = by_index.get(ref["frame_index"], {})
        match = max(frame.get("detections", []), key=lambda d: iou(ref["box"], d["bbox_xyxy"]), default=None)
        if match is not None and iou(ref["box"], match["bbox_xyxy"]) >= .3:
            positives.append(match.get("_clothing") or ref["descriptor"])
            negatives.extend(d["_clothing"] for d in frame["detections"] if d is not match and d.get("_court_position") and d.get("_clothing"))
        else:
            positives.append(ref["descriptor"])
    base_positive_count = len(positives)
    targets, decisions, chain = {}, {}, []
    previous = None
    successes, court_frames, court_matches, pending = 0, 0, 0, None
    def sim(descriptor, gallery):
        return max((clothing_similarity(descriptor, ref) or 0 for ref in gallery), default=0)
    for frame in frames:
        fi, timestamp = frame["frame_index"], frame["timestamp_s"]
        court = frame.get("court")
        candidates = [d for d in frame["detections"] if d.get("_clothing") is not None and d.get("_court_position") is not None]
        # One athlete per end in singles. Large off-court close-ups are excluded
        # by the court projection and the source-view classification.
        pair = []
        for far in [True, False]:
            side = [d for d in candidates if (d["_court_position"][1] < 11.885) == far]
            if side:
                pair.append(max(side, key=lambda d: height(d["bbox_xyxy"]) * d.get("detection_score", 1)))
        if court:
            court_frames += 1
        chosen, reason, score, separation, pair_margin = None, "non_court_view" if not court else "player_not_detected", None, None, None
        ref = next((r for r in references if r["frame_index"] == fi), None)
        if ref:
            best = max(frame["detections"], key=lambda d: iou(ref["box"], d["bbox_xyxy"]), default=None)
            if best is not None and iou(best["bbox_xyxy"], ref["box"]) >= .3:
                chosen, reason, score = best, "user_reference", 1.0
        ranking = sorted([(sim(d["_clothing"], positives), sim(d["_clothing"], negatives), d) for d in pair], key=lambda row: row[0] - row[1], reverse=True)
        if chosen is None and ranking:
            score, opponent_score, candidate = ranking[0]
            separation = (score - opponent_score) - (ranking[1][0] - ranking[1][1]) if len(ranking) == 2 else score - opponent_score
            if len(ranking) == 2:
                pair_margin = separation / 2
            elapsed = timestamp - previous["time"] if previous else 1000
            position = candidate["_court_position"]
            continuous = previous is not None and 0 < elapsed <= .35 and (position[1] < 11.885) == (previous["position"][1] < 11.885) and math.dist(position, previous["position"]) <= max(.7, elapsed * 9)
            key = candidate["track_id"]
            if score < .28:
                reason = "appearance_mismatch"
            elif len(ranking) == 2 and pair_margin >= .09 and score >= .36:
                chosen, reason = candidate, "court_pair_matched"
            elif continuous and score >= .3 and ((len(ranking) == 1 and score - opponent_score >= .06) or (len(ranking) == 2 and score - opponent_score >= -.05 and separation >= .04)):
                chosen, reason = candidate, "court_continuity_matched"
            elif score >= .56 and score - opponent_score >= .12 and (len(ranking) == 1 or separation >= .12):
                chosen, reason = candidate, "court_outfit_matched"
            else:
                reason = "ambiguous_clothing"
            if chosen is not None:
                successes = successes + 1 if pending == key and elapsed <= .35 else 1
                pending = key
                # Learn pose/scale views only from clearly separated pairs or
                # stable continuation of an already identified athlete.
                if successes >= 3 and score >= .38 and (pair_margin is not None and pair_margin >= .12):
                    if sim(candidate["_clothing"], positives) < .93:
                        positives.append(candidate["_clothing"])
                        if len(positives) > base_positive_count + 12:
                            positives.pop(base_positive_count)
                    if len(ranking) == 2:
                        other = ranking[1][2]["_clothing"]
                        if sim(other, negatives) < .93:
                            negatives.append(other)
                            negatives = negatives[-16:]
        if chosen is not None:
            targets[fi] = chosen
            if chosen.get("_court_position") is not None and court:
                court_matches += 1
                previous = {"time": timestamp, "position": chosen["_court_position"]}
            if not chain or chain[-1]["track_id"] != chosen["track_id"] or fi - chain[-1]["last_frame"] > fps * .35:
                chain.append({"track_id": chosen["track_id"], "link": "seed" if not chain else "appearance_reidentified", "first_frame": fi, "last_frame": fi,
                              "n_frames": 1, "evidence": {"method": IDENTITY_VERSION, "basis": reason}})
            else:
                chain[-1]["last_frame"] = fi
                chain[-1]["n_frames"] += 1
        else:
            successes, pending = 0, None
        decisions[fi] = {"status": reason, "similarity": round(score, 3) if score is not None else None,
                         "candidate_margin": round(separation, 3) if separation is not None else None}
    intervals = []
    for frame in frames:
        fi, reason = frame["frame_index"], decisions[frame["frame_index"]]["status"]
        if fi in targets or reason == "non_court_view":
            continue
        if intervals and intervals[-1]["reason"] == reason and fi - intervals[-1]["end_frame"] <= fps * .35:
            intervals[-1].update(end_frame=fi, end_s=frame["timestamp_s"], n_frames=intervals[-1]["n_frames"] + 1)
        else:
            intervals.append({"start_frame": fi, "end_frame": fi, "start_s": frame["timestamp_s"], "end_s": frame["timestamp_s"], "n_frames": 1, "reason": reason})
    report = {"version": IDENTITY_VERSION, "mode": "broadcast_court", "description": selection.get("description", ""),
              "reference_frames": [r["frame_index"] for r in references], "matched_frames": len(targets), "total_frames": len(frames),
              "coverage": round(len(targets) / max(1, len(frames)), 3), "court_frames": court_frames, "court_matched_frames": court_matches,
              "court_coverage": round(court_matches / max(1, court_frames), 3), "non_court_frames": sum(not bool(f.get("court")) for f in frames),
              "reference_views_learned": max(0, len(positives) - base_positive_count), "review_intervals": intervals,
              "limits": "Identity uses the two on-court athletes, relative outfit differences, motion continuity and bounded automatic reference updates. Close-ups, crowd shots and uncalibrated views do not contribute to court-movement analysis. Similar outfits can remain ambiguous; unobserved intervals are not filled in."}
    return targets, decisions, chain, report


def preview(video_path, model_path, output, frame_index, detector=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    info = probe_video(video_path)
    if not 0 <= frame_index < info["frame_count"]:
        raise ValueError("Choose a frame inside the video.")
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError("This video frame cannot be decoded.")
    if detector is None:
        import onnxruntime as ort
        from .detection import YoloxPersonDetector
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        detector = YoloxPersonDetector(model_path, score_threshold=.25, min_box_height_px=24, session=session)
    boxes, scores = detector(frame)
    from .court import detect_court, locate_person
    mapping = detect_court(frame)
    pairs = list(zip(boxes, scores))
    if mapping:
        on_court = [(box, score, locate_person(box, mapping)) for box, score in pairs]
        chosen_pair = []
        for far in [False, True]:
            group = [(box, score) for box, score, position in on_court if position is not None and (position[1] < 11.885) == far]
            if group:
                chosen_pair.append(max(group, key=lambda row: height(row[0]) * row[1]))
        if chosen_pair:
            pairs = chosen_pair
    candidates = []
    # Show candidates explicitly: officials/spectators may also be detected.
    for box, score in sorted(pairs, key=lambda row: -(row[0][3] - row[0][1]) * row[1])[:8]:
        descriptor = clothing_descriptor(frame, box)
        if descriptor is None:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        name = f"player_{len(candidates)}.jpg"
        cv2.imwrite(str(output / name), frame[max(0, y0):y1, max(0, x0):x1])
        candidates.append({"id": str(len(candidates)), "box": [float(v) for v in box], "score": float(score), "image": name,
                           "colors": {part: descriptor[part]["dominant"] for part in ["upper", "lower"]}, "descriptor": descriptor})
    cv2.imwrite(str(output / "frame.jpg"), frame)
    result = {"version": IDENTITY_VERSION, "frame_index": frame_index, "timestamp_s": frame_index / info["fps"],
              "court_detected": mapping is not None,
              "width": info["width"], "height": info["height"], "video_sha256": sha256_file(video_path), "candidates": candidates}
    (output / "players.json").write_text(json.dumps(result, allow_nan=False))
    print(f"Player preview ready: {len(candidates)} people at {frame_index / info['fps']:.2f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frame", type=int, required=True)
    args = parser.parse_args()
    preview(args.video, args.model, args.output, args.frame)


if __name__ == "__main__":
    main()
