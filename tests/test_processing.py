import builtins
from pathlib import Path

import cv2
import pytest

from tennis_fh.processing import MAX_FAST_FRAMES, MAX_MOVEMENT_FRAMES, build_plan
from tennis_fh.qc import _segments
from tennis_fh.video_io import iter_frames, iter_selected_frames, sha256_file


def test_three_hour_plan_has_bounded_work_and_keeps_selected_references():
    info = {"fps": 30, "frame_count": 324000, "duration_s": 10800}
    refs = [0, 54017, 160003, 323999]
    indices, movement, plan = build_plan(info, "fast", reference_frames=refs)
    assert len(indices) <= MAX_FAST_FRAMES
    assert len(movement) <= MAX_MOVEMENT_FRAMES
    assert set(refs) <= set(indices)
    assert indices == sorted(set(indices))
    assert indices[0] == 0 and indices[-1] == 323999
    assert plan["frame_reduction"] >= 135
    assert plan["movement_seconds"] < 190
    assert "not whole-match totals" in plan["scope"]
    assert plan["movement_intervals"][0]["start_s"] == 0
    assert plan["movement_intervals"][-1]["end_s"] > 10790


def test_short_fast_clip_and_continuous_mode_use_ten_fps_or_less():
    info = {"fps": 30, "frame_count": 1800, "duration_s": 60}
    for mode in ["fast", "continuous"]:
        indices, movement, plan = build_plan(info, mode)
        assert len(indices) == len(movement) == 600
        assert plan["movement_fps"] == 10
    every, _, _ = build_plan(info, "full", start_s=5, end_s=6)
    assert every == list(range(150, 180))
    with pytest.raises(ValueError):
        build_plan(info, "invented")


def test_medium_clips_receive_a_smaller_work_budget_than_long_matches():
    info = {"fps": 25, "frame_count": 8280, "duration_s": 331.2}
    indices, movement, plan = build_plan(info, "fast", reference_frames=[0])
    assert len(indices) <= 663
    assert len(movement) < 500
    assert plan["frame_reduction"] > 12


def test_decoder_seeks_to_requested_source_frames_and_preserves_timestamps(synthetic_video):
    all_frames = {fi: img for fi, _, img in iter_frames(synthetic_video, 10)}
    selected = [0, 3, 6, 26, 29]
    results = list(iter_selected_frames(synthetic_video, 10, selected))
    assert [fi for fi, _, _ in results] == selected
    for fi, time, image in results:
        assert time == pytest.approx(fi / 10)
        assert (image == all_frames[fi]).all()
    assert [fi for fi, _, _ in iter_frames(synthetic_video, 10, stride=3)] == list(range(0, 30, 3))


def test_qc_segments_do_not_bridge_unobserved_minutes():
    frames = list(range(0, 30, 3)) + list(range(3000, 3030, 3))
    segments = _segments([True] * len(frames), frames, 30)
    assert len(segments) == 2
    assert segments[0]["end_frame"] == 27
    assert segments[1]["start_frame"] == 3000


def test_hash_cache_avoids_repeat_video_reads_and_invalidates_changes(tmp_path, monkeypatch):
    source, cache = tmp_path / "video.bin", tmp_path / "cache"
    source.write_bytes(b"first video contents")
    first = sha256_file(source, cache_dir=cache)
    original_open = builtins.open
    def guarded(path, *args, **kwargs):
        if Path(path) == source:
            raise AssertionError("Unchanged video should use the cached digest")
        return original_open(path, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(builtins, "open", guarded)
        assert sha256_file(source, cache_dir=cache) == first
    source.write_bytes(b"other video contents")
    assert sha256_file(source, cache_dir=cache) != first
