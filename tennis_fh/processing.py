"""Bounded, reproducible work plans for long local videos."""

import math

MAX_FAST_FRAMES = 2400
MAX_MOVEMENT_FRAMES = 1800
MOVEMENT_FPS = 10
WINDOW_SECONDS = 12


def spaced(start, end, count):
    if count <= 1:
        return [start]
    return [round(start + (end - start) * i / (count - 1)) for i in range(count)]


def build_plan(info, mode="fast", start_s=0, end_s=None, reference_frames=(), stride=1):
    if mode not in {"fast", "continuous", "full"}:
        raise ValueError("Choose Fast overview, Continuous 10 fps, or Every frame.")
    fps = float(info["fps"])
    first = max(0, round(start_s * fps))
    end_s = info["duration_s"] if end_s is None else end_s
    stop = min(info["frame_count"], round(end_s * fps))
    if fps <= 0 or stop <= first:
        raise ValueError("Choose a non-empty video interval.")
    sample_stride = max(1, math.ceil(fps / MOVEMENT_FPS))
    work_budget = MAX_FAST_FRAMES
    windows = []
    if mode == "full":
        indices = list(range(first, stop, stride))
        movement = set(indices)
    elif mode == "continuous" or (stop - first) / fps <= 60:
        indices = list(range(first, stop, sample_stride))
        movement = set(indices)
        windows = [{"start_s": first / fps, "end_s": stop / fps}]
    else:
        work_budget = min(MAX_FAST_FRAMES, max(600, round((stop - first) / fps * 2)))
        movement_budget = min(MAX_MOVEMENT_FRAMES, round(work_budget * .75))
        target_windows = min(15, max(2, int(movement_budget / (WINDOW_SECONDS * fps / sample_stride))))
        centers = [f for f in reference_frames if first <= f < stop][:12]
        for frame in spaced(first, stop - 1, target_windows):
            if len(centers) >= target_windows:
                break
            if not any(abs(frame - value) < WINDOW_SECONDS * fps for value in centers):
                centers.append(frame)
        movement = set()
        for center in sorted(centers):
            a = max(first, min(stop - round(WINDOW_SECONDS * fps), center - round(WINDOW_SECONDS * fps / 2)))
            b = min(stop, a + round(WINDOW_SECONDS * fps))
            window = set(range(a, b, sample_stride))
            if first <= center < stop:
                window.add(center)
            if len(movement | window) > movement_budget:
                continue
            movement.update(window)
            windows.append({"start_s": round(a / fps, 3), "end_s": round(b / fps, 3)})
        overview = set(spaced(first, stop - 1, work_budget - len(movement)))
        indices = sorted(movement | overview)
    # Include manually confirmed frames exactly, even when off the sampling grid.
    for frame in reference_frames:
        if mode == "fast" and first <= frame < stop:
            if frame not in movement and mode == "fast" and len(movement) >= MAX_MOVEMENT_FRAMES:
                continue
            movement.add(frame)
            if frame not in indices:
                indices.append(frame)
    indices.sort()
    if mode == "fast" and len(indices) > work_budget:
        expendable = [frame for frame in indices if frame not in movement]
        remove = set(expendable[:len(indices) - work_budget])
        indices = [frame for frame in indices if frame not in remove]
    intervals = []
    for frame in sorted(movement):
        if intervals and frame - intervals[-1][1] <= sample_stride + 1:
            intervals[-1][1] = frame
        else:
            intervals.append([frame, frame])
    observed_seconds = sum((b - a + 1) / fps for a, b in intervals)
    summary = {"mode": mode, "version": "processing-0.1", "source_frames": stop - first,
               "frame_budget": work_budget if mode == "fast" else None,
               "planned_frames": len(indices), "planned_pose_frames": len(movement),
               "movement_fps": fps / (stride if mode == "full" else sample_stride),
               "movement_seconds": round(observed_seconds, 2), "source_seconds": (stop - first) / fps,
               "movement_intervals": [{"start_s": round(a / fps, 3), "end_s": round((b + 1) / fps, 3)} for a, b in intervals],
               "frame_reduction": round((stop - first) / max(1, len(indices)), 1),
               "scope": "Sampled overview; observations and counts apply only to sampled moments, not whole-match totals." if mode == "fast" else
                        "Continuous frame sampling; events between sampled frames can be missed." if mode == "continuous" else "Every requested frame is analysed."}
    return indices, movement, summary
