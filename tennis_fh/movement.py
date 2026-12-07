"""Derived image-space movement evidence; never edits raw pose records.

Thresholds screen ambiguous projections and identify candidate movement windows.
They are engineering heuristics, not validated tennis technique standards.
"""

import math
import statistics
from bisect import bisect_left, bisect_right

from .keypoints import HALPE26_NAMES


def joint_angle(a, b, c):
    u, v = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    length = math.hypot(*u) * math.hypot(*v)
    if length < 1e-8:
        return None
    cosine = max(-1, min(1, (u[0] * v[0] + u[1] * v[1]) / length))
    return math.degrees(math.acos(cosine))


def quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def extract_movement(raw, qc, handedness):
    indices = {name: i for i, name in enumerate(raw.get("keypoint_schema", {}).get("names", HALPE26_NAMES))}
    frames = raw.get("frames", [])
    segments = qc.get("usable_segments")
    angles = {key: [] for key in ["elbow", "left_knee", "right_knee", "trunk", "wrist_height"]}
    body, discontinuities = [], []
    pose_frames = usable_frames = rejected_geometry = 0
    previous_box = None
    segment_index = 0
    if segments is not None:
        segments = sorted(segments, key=lambda row: row["start_frame"])

    def point(points, name):
        index = indices.get(name)
        if index is None or index >= len(points):
            return None
        row = points[index]
        if len(row) < 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in row[:3]) or row[2] < .5:
            return None
        return row

    for frame in frames:
        fi, time = frame["frame_index"], frame["timestamp_s"]
        box = (frame.get("target") or {}).get("bbox_xyxy")
        discontinuous = False
        if box and previous_box:
            old_time, old_box = previous_box
            height, old_height = box[3] - box[1], old_box[3] - old_box[1]
            if 0 < time - old_time <= .15 and old_height > 0 and height > 0:
                scale = height / old_height
                shift = math.dist([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
                                  [(old_box[0] + old_box[2]) / 2, (old_box[1] + old_box[3]) / 2]) / old_height
                if not .7 <= scale <= 1.4 or shift > .8:
                    discontinuities.append({"frame": fi, "time": time})
                    discontinuous = True
        if box:
            previous_box = (time, box)
        points = (frame.get("pose") or {}).get("keypoints")
        if not points:
            continue
        pose_frames += 1
        if segments is not None:
            while segment_index < len(segments) and segments[segment_index]["end_frame"] < fi:
                segment_index += 1
            if segment_index >= len(segments) or fi < segments[segment_index]["start_frame"]:
                continue
        if discontinuous:
            continue
        usable_frames += 1
        height = box[3] - box[1] if box else 0

        def append(key, value):
            if value is not None and math.isfinite(value):
                angles[key].append({"value": value, "frame": fi, "time": time})

        def limb_angle(a, b, c, minimum):
            nonlocal rejected_geometry
            if a is None or b is None or c is None:
                return None
            if height > 0 and not all(max(2, .035 * height) <= math.dist(p[:2], q[:2]) <= .65 * height
                                      for p, q in [(a, b), (b, c)]):
                rejected_geometry += 1
                return None
            value = joint_angle(a, b, c)
            if value is not None and value < minimum:
                rejected_geometry += 1
                return None
            return value

        shoulder, elbow, wrist = [point(points, handedness + "_" + part) for part in ["shoulder", "elbow", "wrist"]]
        arm_angle = limb_angle(shoulder, elbow, wrist, 8)
        append("elbow", arm_angle)
        if arm_angle is not None and height > 0:
            append("wrist_height", (shoulder[1] - wrist[1]) / height)
        for side in ["left", "right"]:
            hip, knee, ankle = [point(points, side + "_" + part) for part in ["hip", "knee", "ankle"]]
            append(side + "_knee", limb_angle(hip, knee, ankle, 25))
        shoulders = [point(points, side + "_shoulder") for side in ["left", "right"]]
        hips = [point(points, side + "_hip") for side in ["left", "right"]]
        ankles = [point(points, side + "_ankle") for side in ["left", "right"]]
        if not all(p is not None for p in shoulders + hips):
            continue
        shoulder_center = [(shoulders[0][i] + shoulders[1][i]) / 2 for i in [0, 1]]
        hip_center = [(hips[0][i] + hips[1][i]) / 2 for i in [0, 1]]
        dx, dy = shoulder_center[0] - hip_center[0], shoulder_center[1] - hip_center[1]
        if math.hypot(dx, dy) > 1e-8:
            append("trunk", math.degrees(math.atan2(abs(dx), abs(dy))))
        if not height > 0 or not all(p is not None for p in ankles) or not .1 <= math.hypot(dx, dy) / height <= .65:
            continue
        relative = lambda p: [(p[0] - hip_center[0]) / height, (p[1] - hip_center[1]) / height]
        body.append({"frame": fi, "time": time, "left": relative(ankles[0]), "right": relative(ankles[1]),
                     "wrist": relative(wrist) if wrist is not None and arm_angle is not None else None,
                     "width": abs(ankles[0][0] - ankles[1][0]) / height,
                     "depth": abs(ankles[0][1] - ankles[1][1]) / height,
                     "shoulder_width": abs(shoulders[0][0] - shoulders[1][0]) / height})

    rejected_temporal = set()
    for key in ["elbow", "left_knee", "right_knee", "trunk"]:
        values = angles[key]
        rejected = set()
        threshold = 90 if key == "elbow" else 70 if "knee" in key else 35
        for a, b in zip(values, values[1:]):
            if 0 < b["time"] - a["time"] <= .15 and abs(b["value"] - a["value"]) > threshold:
                rejected.update([a["frame"], b["frame"]])
        angles[key] = [value for value in values if value["frame"] not in rejected]
        rejected_temporal.update(rejected)
    valid_arm = {value["frame"] for value in angles["elbow"]}
    angles["wrist_height"] = [value for value in angles["wrist_height"] if value["frame"] in valid_arm]
    for row in body:
        if row["frame"] not in valid_arm:
            row["wrist"] = None

    velocities = []
    cut_times = [cut["time"] for cut in discontinuities]
    for a, b in zip(body, body[1:]):
        dt = b["time"] - a["time"]
        if not 0 < dt <= .15 or bisect_right(cut_times, a["time"]) != bisect_right(cut_times, b["time"]):
            continue
        feet = max(math.dist(a[side], b[side]) / dt for side in ["left", "right"])
        arm = math.dist(a["wrist"], b["wrist"]) / dt if a["wrist"] and b["wrist"] else None
        if feet > 6 or arm is not None and arm > 12:
            rejected_temporal.add(b["frame"])
            continue
        velocities.append({**b, "feet_speed": feet, "arm_speed": arm})
    # A short median is used only in this separate derived analysis, not on raw keypoints.
    velocity_times = [row["time"] for row in velocities]
    for row in velocities:
        neighbors = velocities[bisect_left(velocity_times, row["time"] - .08):bisect_right(velocity_times, row["time"] + .08)]
        row["feet_speed_filtered"] = statistics.median(v["feet_speed"] for v in neighbors)
    arm_values = [row for row in velocities if row["arm_speed"] is not None]
    arm_times = [row["time"] for row in arm_values]
    candidates = [row for row in arm_values if row["arm_speed"] >= .8
                  and row["arm_speed"] >= max((other["arm_speed"] for other in
                                               arm_values[bisect_left(arm_times, row["time"] - .25):bisect_right(arm_times, row["time"] + .25)]), default=0)]
    events = []
    event_buckets = {}
    for row in sorted(candidates, key=lambda value: value["arm_speed"], reverse=True):
        bucket = math.floor(row["time"] / .7)
        if any(abs(event["time"] - row["time"]) < .7 for key in [bucket - 1, bucket, bucket + 1] for event in event_buckets.get(key, [])):
            continue
        window = velocities[bisect_left(velocity_times, row["time"] - .2):bisect_right(velocity_times, row["time"] + .1)]
        if len(window) < 3:
            continue
        feet_speed = statistics.median(value["feet_speed_filtered"] for value in window)
        events.append({"frame": row["frame"], "time": row["time"], "foot_repositioning": feet_speed > .8,
                       "feet_speed": round(feet_speed, 3)})
        event_buckets.setdefault(bucket, []).append(events[-1])
    quiet = [row for row in velocities if row["feet_speed_filtered"] < .35
             and (row["arm_speed"] is None or row["arm_speed"] < .8)
             and row["depth"] < .12 and row["shoulder_width"] >= .1]
    return {"series": angles, "body": body, "velocities": velocities, "quiet_base": quiet,
            "arm_events": sorted(events, key=lambda row: row["time"]),
            "pose_frames": pose_frames, "usable_frames": usable_frames,
            "rejected_geometry": rejected_geometry, "rejected_temporal_frames": len(rejected_temporal),
            "discontinuities": discontinuities,
            "active_feet_fraction": sum(row["feet_speed_filtered"] > .55 for row in velocities) / max(1, len(velocities))}
