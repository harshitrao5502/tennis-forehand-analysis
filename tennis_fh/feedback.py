"""Evidence-based, image-space movement feedback from existing raw pose outputs.

This derived report does not classify strokes or infer contact, racket motion,
3D rotation, ball speed, or a validated technique score.
"""

import math
import statistics

from .coaching import build_coaching
from .movement import extract_movement, joint_angle
from .ratings import build_ratings
from .broadcast import analyse_broadcast, coaching_from_broadcast, ratings_from_broadcast

FEEDBACK_VERSION = "feedback-0.6.2"


def summary(values):
    if not values:
        return None
    ordered = sorted(values, key=lambda row: row["value"])
    return {"minimum": round(ordered[0]["value"], 1), "maximum": round(ordered[-1]["value"], 1),
            "median": round(statistics.median(row["value"] for row in values), 1),
            "frames": len(values), "minimum_frame": ordered[0]["frame"], "maximum_frame": ordered[-1]["frame"],
            "minimum_time": ordered[0]["time"], "maximum_time": ordered[-1]["time"]}


def build_feedback(raw, qc, handedness="right", camera_view="unknown", spatial=None):
    if handedness not in {"right", "left"}:
        raise ValueError("Playing hand must be right or left.")
    if camera_view not in {"unknown", "side", "baseline", "front"}:
        raise ValueError("Choose a supported camera view.")
    frames = raw.get("frames", [])
    broadcast = analyse_broadcast(raw)
    match_view = broadcast is not None or (raw.get("target", {}).get("selection", {}).get("mode") == "appearance" and
        raw.get("video", {}).get("width", 0) / max(1, raw.get("video", {}).get("height", 0)) > 1.3 and raw.get("video", {}).get("duration_s", 0) > 60)
    movement = extract_movement(raw, qc, handedness)
    series = movement["series"]
    arm_frames = len(series["elbow"])
    pose_frames = movement["pose_frames"]

    measured = {key: summary(value) for key, value in series.items()}
    # A handful of points can be detector noise rather than a visible movement.
    enough = lambda key: measured[key] is not None and measured[key]["frames"] >= 8
    cards, moments = [], []

    def card(key, title, observation, cue, evidence, timestamp=None, limitation=None):
        available = enough(key)
        cards.append({"id": key, "title": title, "status": "measured" if available else "limited",
                      "observation": observation if available else "There are too few clearly visible joint estimates to assess this movement in the clip.",
                      "cue": cue if available else "This joint detail is not resolved in the broadcast. Use court movement and positioning evidence for the match review." if match_view else "Record a closer, steady clip with the player's full body visible, including hands and feet.",
                      "evidence": evidence if available else [], "time": timestamp if available else None,
                      "limitation": limitation or "These are 2D measurements. Camera angle and depth can change their appearance."})

    elbow = measured["elbow"] or {}
    card("elbow", "Hitting-arm extension",
         f"Your {handedness} elbow's visible angle ranges from {elbow.get('minimum', 0):.0f}° to {elbow.get('maximum', 0):.0f}° across the reliable frames.",
         "Compare the most bent and most extended positions in playback. Look at how the arm opens and recovers through the intended stroke; a bent-arm forehand can also be valid.",
         [{"label": "Most bent", "value": elbow.get("minimum"), "unit": "°"},
          {"label": "Most extended", "value": elbow.get("maximum"), "unit": "°"}], elbow.get("maximum_time"),
         "This measures the shoulder–elbow–wrist angle, not racket extension or the instant of ball contact.")
    if enough("elbow"):
        moments += [{"label": "Hitting elbow most bent", "time": elbow["minimum_time"], "frame": elbow["minimum_frame"]},
                    {"label": "Hitting elbow most extended", "time": elbow["maximum_time"], "frame": elbow["maximum_frame"]}]

    knee_key = "right_knee" if len(series["right_knee"]) >= len(series["left_knee"]) else "left_knee"
    knee = measured[knee_key] or {}
    knee_side = knee_key.split("_")[0]
    knee_change = knee.get("maximum", 0) - knee.get("minimum", 0)
    knee_cue = ("There is visible change in knee bend. Review whether the lower-body loading happens before the intended forward swing, rather than adding bend late in the shot."
                if knee_change >= 15 else
                "There is little visible change in knee bend in this segment. If it includes a full stroke, review the preparation and loading phase; the camera view can also hide flexion.")
    card(knee_key, "Lower-body loading",
         f"Your {knee_side} knee's projected angle changes by {knee_change:.0f}°, ranging from {knee.get('minimum', 0):.0f}° to {knee.get('maximum', 0):.0f}°.",
         knee_cue,
         [{"label": "Deepest bend", "value": knee.get("minimum"), "unit": "°"},
          {"label": "Observed range", "value": round(knee_change, 1), "unit": "°"}], knee.get("minimum_time"),
         "A smaller knee angle means more projected bend. This does not measure force, weight transfer, or an ideal stance.")
    if enough(knee_key):
        moments.append({"label": f"Deepest visible {knee_side}-knee bend", "time": knee["minimum_time"], "frame": knee["minimum_frame"]})

    trunk = measured["trunk"] or {}
    card("trunk", "Trunk position",
         f"The line between your hip and shoulder centers sits at a median {trunk.get('median', 0):.0f}° from image vertical, reaching {trunk.get('maximum', 0):.0f}°.",
         "Review the largest lean alongside the actual shot. Check whether it is a controlled reach or recovery, and whether the camera itself is tilted before treating it as a technique issue.",
         [{"label": "Median lean", "value": trunk.get("median"), "unit": "°"},
          {"label": "Largest lean", "value": trunk.get("maximum"), "unit": "°"}], trunk.get("maximum_time"),
         "Image-space lean cannot establish balance, lateral tilt in 3D, or shoulder–hip rotation.")
    if enough("trunk"):
        moments.append({"label": "Largest projected trunk lean", "time": trunk["maximum_time"], "frame": trunk["maximum_frame"]})

    wrist = measured["wrist_height"] or {}
    above = sum(row["value"] > 0 for row in series["wrist_height"])
    above_rate = above / max(1, len(series["wrist_height"]))
    card("wrist_height", "Arm finish & recovery",
         f"Your hitting wrist is above the hitting shoulder in {above_rate:.0%} of the reliable arm frames in this clip.",
         "Use the highlighted high-arm position to review your finish and return to ready position. Keep footage before and after the intended shot so preparation is not mistaken for the follow-through.",
         [{"label": "Wrist above shoulder", "value": round(above_rate * 100), "unit": "%"}], wrist.get("maximum_time"),
         "A high wrist can occur during preparation or recovery too. The model does not identify stroke phases or confirm a follow-through.")

    total = len(frames)
    valid_cards = sum(c["status"] == "measured" for c in cards)
    quality_notes = []
    if arm_frames / max(1, total) < .6:
        quality_notes.append("Fine arm detail is unresolved in much of this broadcast; it is not required for the separate court-movement analysis." if match_view else "The hitting arm is not clear enough in many frames. Treat arm observations as partial and try a closer, unobstructed view.")
    if qc.get("frames_without_target", 0):
        quality_notes.append(f"The target player is missing in {qc['frames_without_target']} processed frames.")
    flagged = qc.get("broadcast_graphic_occlusion", {}).get("n_frames", 0)
    if flagged:
        quality_notes.append(f"Broadcast graphics overlap the player in {flagged} frames; flagged intervals are excluded from movement measurements.")
    if camera_view == "unknown":
        quality_notes.append("Camera view is unspecified. Measurements describe 2D movement and cannot establish a correct 3D technique.")
    if not total:
        quality_notes.append("No pose frames are available for this report.")
    if movement["rejected_temporal_frames"]:
        quality_notes.append(f"{movement['rejected_temporal_frames']} frames with abrupt derived joint or foot-motion changes were excluded from affected measurements. These are tracking/projection warnings, not technique faults.")
    if movement["rejected_geometry"]:
        quality_notes.append(f"{movement['rejected_geometry']} joint measurements with ambiguous limb geometry were excluded.")
    if movement["discontinuities"]:
        quality_notes.append("Movement comparisons stop across abrupt target-size/position changes. Camera changes and detector relinks can both cause them.")
    coaching = build_coaching(movement, total, camera_view)
    if broadcast is not None:
        coaching = coaching_from_broadcast(broadcast, coaching)
        moments += [{"label": "Wide movement and centreward recovery", "time": row["time"], "frame": row["frame"]}
                    for row in broadcast["recoveries"][:4]]
        moments += [{"label": "Forward court entry", "time": row["time"], "frame": row["frame"]}
                    for row in broadcast["approaches"][:3]]
        for label, row in [
            ("Widest observed court position", max(broadcast["positions"], key=lambda p: abs(p["world"][0]))),
            ("Most forward observed court position", min(broadcast["positions"], key=lambda p: p["world"][1])),
        ]:
            moments.append({"label": label, "time": row["time"], "frame": row["frame"]})
    elif match_view:
        for row in coaching["assessments"]:
            if row["id"] == "visibility":
                row.update(title="Broadcast court analysis", decision="Update the match analysis to use court positions and player movement.",
                           finding="This saved report used joint-level screening on a wide match view.",
                           reason="Wide broadcasts support a different type of evidence: player positions, travel and recovery.",
                           drill="Use the existing match footage and the automatic court-analysis update.",
                           next_session_goal="Review the match-view movement findings from this same video.")
        coaching["priorities"] = [next(row for row in coaching["assessments"] if row["id"] == "visibility")] if any(row["id"] == "visibility" for row in coaching["assessments"]) else coaching["priorities"]
    tracking = raw.get("target", {}).get("identity")
    if broadcast is not None and tracking and tracking.get("mode") == "broadcast_court":
        tracking = {**tracking, "court_frames": broadcast["court_view_frames"],
                    "court_matched_frames": broadcast["matched_positions"], "court_coverage": broadcast["court_coverage"]}
    return {
        "schema_version": FEEDBACK_VERSION, "kind": "movement_feedback", "method": "derived_from_court_positions_and_2d_pose" if broadcast else "derived_from_raw_2d_pose",
        "video": raw.get("video", {}), "handedness": handedness, "camera_view": camera_view,
        "summary": {"frames": total, "pose_frames": pose_frames,
                    "target_presence": qc.get("target_presence_rate", 0),
                    "court_presence": broadcast["court_coverage"] if broadcast else None,
                    "reliable_arm_frames": arm_frames, "reliable_arm_rate": arm_frames / max(1, total),
                    "measured_categories": valid_cards,
                    "headline": coaching["priorities"][0]["decision"],
                    "description": f"Court movement from {broadcast['matched_positions']} matched position samples, with {broadcast['continuous_seconds']:.1f}s of continuous movement evidence. Fine joint detail is assessed separately." if broadcast else f"{len(coaching['priorities'])} practice priorities from the available evidence. Stance and movement findings are separated from tactical decisions requiring ball and point context.",
                    "priority_count": len(coaching["priorities"])},
        "cards": cards, "moments": sorted(moments, key=lambda m: m["time"]), "measurements": measured,
        "traces": {key: [{"time": row["time"], "value": round(row["value"], 2)}
                          for row in values[::max(1, math.ceil(len(values) / 180))]]
                   for key, values in series.items() if key in {"elbow", "left_knee", "right_knee"}},
        "coaching": coaching,
        "broadcast": broadcast,
        "match_view": match_view,
        "processing": {**raw.get("frame_selection", {}), "performance": raw.get("run", {}).get("performance", {})},
        "player_tracking": tracking,
        "ratings": ratings_from_broadcast(broadcast) if broadcast else build_ratings(movement, coaching, total, camera_view, spatial),
        "spatial": spatial,
        "screening": {"geometric_measurements_excluded": movement["rejected_geometry"],
                      "temporal_frames_excluded": movement["rejected_temporal_frames"],
                      "discontinuities": movement["discontinuities"]},
        "quality_notes": quality_notes,
        "method_notes": "Joints must meet a raw response threshold of 0.5 in QC-usable intervals, limb-geometry checks and temporal screening. Filtering affects derived evidence only; raw outputs are unchanged. Scores are not calibrated probabilities. Training recommendations are heuristic, evidence-linked practice decisions, not validated diagnoses of technique.",
        "not_assessed": ["Forehand versus backhand classification", "Exact contact and racket-face angle",
                         "Grip, spin, ball speed and shot placement", "3D rotation, force and weight transfer"],
    }
