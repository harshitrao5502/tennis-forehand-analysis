import cv2
import numpy as np
import pytest

from tennis_fh.court import court_segments, detect_court, mapping_from_points, project
from tennis_fh.court_playback import CourtPlayback


def painted_court():
    frame = np.full((360, 640, 3), (65, 100, 65), np.uint8)
    matrix = mapping_from_points([[80, 340], [560, 340], [410, 70], [230, 70]])["world_to_image"]
    for segment in court_segments():
        a, b = project(segment, matrix).astype(int)
        cv2.line(frame, tuple(a), tuple(b), (245, 245, 245), 2)
    return frame


def test_cropped_court_uses_visible_paint_and_rejects_an_unmarked_surface():
    world = np.float32([[0, 0], [4.115, 0], [4.115, 23.77], [0, 23.77]])
    expected = cv2.getPerspectiveTransform(world, np.float32([[225, 116], [350, 111], [558, 268], [225, 282]]))
    frame = np.full((360, 640, 3), (145, 90, 45), np.uint8)
    assert detect_court(frame) is None
    for segment in court_segments():
        a, b = project(segment, expected).astype(int)
        cv2.line(frame, tuple(a), tuple(b), (245, 245, 245), 2)
    fitted = detect_court(frame)
    assert fitted is not None
    assert project([[0, 20], [3, 24]], fitted["world_to_image"]) == pytest.approx(project([[0, 20], [3, 24]], expected), abs=7)


def test_court_playback_is_independent_of_people_and_stops_at_cuts(tmp_path):
    path = tmp_path / "court.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    court = painted_court()
    for index in range(40):
        frame = court if index < 10 or index >= 20 else np.full_like(court, 80)
        writer.write(frame)
    writer.release()
    video = {"path": str(path), "duration_s": 4, "fps": 10, "frame_count": 40}
    playback = CourtPlayback()
    window = playback.window(video, 0)
    assert all(row["court"] for row in window["samples"] if row["time"] < 1)
    assert all(row["court"] is None for row in window["samples"] if 1 <= row["time"] < 2)
    later = playback.window(video, 2.1)
    assert all(row["court"] for row in later["samples"])
    assert playback.window(video, 0) is window
    assert "Player positions" in window["scope"]
    for invalid in [-1, 5, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            playback.window(video, invalid)


def test_service_rectangle_calibration_roundtrips_without_baseline_corners():
    corners = [[225, 205], [470, 196], [390, 130], [225, 133]]
    mapping = mapping_from_points(corners, "right_service", 123)
    assert mapping["frame_index"] == 123
    assert project([[0, 18.285], [4.115, 18.285], [4.115, 5.485], [0, 5.485]], mapping["world_to_image"]) == pytest.approx(np.array(corners), abs=.001)
