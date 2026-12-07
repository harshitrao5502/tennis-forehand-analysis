import cv2
import json
import numpy as np
import pytest

from tennis_fh.court import COURT_LENGTH, NET_Y, CourtTracker, court_segments, detect_court, mapping_from_points, project, zone_at
from tennis_fh.spatial import analyse, draw_zones, ground_anchor, player_court_coordinates, summarise_travel
from tennis_fh.keypoints import HALPE26_NAMES
from tennis_fh.video_io import sha256_file


def test_manual_calibration_roundtrip_and_zone_boundaries():
    corners = [[80, 340], [560, 340], [410, 70], [230, 70]]
    mapping = mapping_from_points(corners)
    matrix = np.array(mapping["world_to_image"])
    court = [[0, 20], [-2, 16], [3, 25]]
    assert project(project(court, matrix), np.linalg.inv(matrix)) == pytest.approx(np.array(court), abs=1e-4)
    assert zone_at(0, NET_Y + .1) == "finish"
    assert zone_at(0, 17) == "attack"
    assert zone_at(0, 20) == "neutral"
    assert zone_at(0, COURT_LENGTH + .1) == "defend"
    assert zone_at(0, 5) == "far_side"
    assert zone_at(20, 20) == "outside"
    for bad in [corners[:3], [[1, 1]] * 4, [[0, 0], [20, 20], [0, 20], [20, 0]]]:
        with pytest.raises(ValueError):
            mapping_from_points(bad)


def test_end_change_mirrors_zones_and_keeps_projection_at_the_selected_player():
    matrix = mapping_from_points([[80, 340], [560, 340], [410, 70], [230, 70]])["world_to_image"]
    far_point = [2, 3]
    oriented, transformed, side = player_court_coordinates(far_point, matrix)
    assert side == "far"
    assert oriented == pytest.approx([-2, COURT_LENGTH - 3])
    assert project([oriented], transformed) == pytest.approx(project([far_point], matrix), abs=1e-4)
    assert zone_at(*oriented) == "neutral"
    near_point, _, side = player_court_coordinates([2, 20], matrix)
    assert near_point == [2, 20] and side == "near"


def test_zone_tint_follows_floor_perspective_and_leaves_sky_unchanged():
    frame = np.full((360, 640, 3), 80, np.uint8)
    matrix = mapping_from_points([[80, 340], [560, 340], [410, 70], [230, 70]])["world_to_image"]
    original = frame.copy()
    draw_zones(frame, matrix)
    assert np.array_equal(frame[:35], original[:35])
    inside = project([[1, 21]], matrix)[0].astype(int)
    assert not np.array_equal(frame[inside[1], inside[0]], original[inside[1], inside[0]])
    assert np.array_equal(frame[180, 0], original[180, 0])


def test_travel_never_bridges_gaps_cuts_or_impossible_jumps():
    samples = [{"time": i / 10, "world": [i / 10, 21], "segment": 1, "zone": "neutral"} for i in range(11)]
    samples += [{"time": 1.1, "world": [8, 21], "segment": 1, "zone": "neutral"},
                {"time": 1.2, "world": [-3, 21], "segment": 2, "zone": "neutral"},
                {"time": 1.3, "world": None, "segment": -1, "zone": "unmapped"},
                {"time": 2, "world": [1, 22], "segment": 3, "zone": "neutral"}]
    result = summarise_travel(samples, 2.1)
    assert result["distance_m"] == 1
    assert result["mapped_seconds"] == 1
    assert result["zone_seconds"]["neutral"] == 1
    assert result["rejected_jumps"] == 1
    assert result["coverage"] < .5
    unavailable = summarise_travel([{"time": 0, "world": None}], 10)
    assert unavailable["distance_m"] is None
    assert unavailable["status"] == "needs_calibration"


def test_ground_anchor_requires_both_confident_feet():
    rec = {"pose": {"keypoints": [[10, 20, .9], [30, 20, .9]]}}
    names = ["left_ankle", "right_ankle"]
    assert ground_anchor(rec, names) == [20, 20]
    rec["pose"]["keypoints"][1][2] = .2
    assert ground_anchor(rec, names) is None
    assert ground_anchor({"target": {"bbox_xyxy": [0, 0, 50, 50]}}, names) is None


def test_no_court_in_blank_or_two_ambiguous_lines():
    frame = np.full((360, 640, 3), (60, 100, 60), np.uint8)
    assert detect_court(frame) is None
    cv2.line(frame, (10, 180), (630, 180), (255, 255, 255), 3)
    cv2.line(frame, (10, 300), (630, 300), (255, 255, 255), 3)
    assert detect_court(frame) is None


def test_automatic_full_court_fit_matches_known_plane():
    frame = np.full((360, 640, 3), (65, 100, 65), np.uint8)
    expected = mapping_from_points([[80, 340], [560, 340], [410, 70], [230, 70]])["world_to_image"]
    for segment in court_segments():
        a, b = project(segment, expected).astype(int)
        cv2.line(frame, tuple(a), tuple(b), (245, 245, 245), 2)
    fitted = detect_court(frame)
    assert fitted is not None
    assert fitted["source"] == "auto_estimated"
    points = [[0, 20], [-2, 14], [2, 24]]
    assert project(points, fitted["world_to_image"]) == pytest.approx(project(points, expected), abs=3)


@pytest.mark.parametrize("corners,colour", [
    ([[150, 330], [490, 330], [385, 70], [255, 70]], (110, 150, 110)),
    ([[170, 243], [470, 243], [360, 173], [280, 173]], (128, 100, 95)),
])
def test_coloured_broadcast_surface_needs_painted_line_evidence(corners, colour):
    matrix = mapping_from_points(corners)["world_to_image"]
    frame = np.full((360, 640, 3), (75, 75, 75), np.uint8)
    polygon = project([[-5.485, 0], [5.485, 0], [5.485, 23.77], [-5.485, 23.77]], matrix).astype(int)
    cv2.fillConvexPoly(frame, polygon, colour)
    # Colour alone must not invent a calibrated court.
    assert detect_court(frame) is None
    for segment in court_segments():
        a, b = project(segment, matrix).astype(int)
        cv2.line(frame, tuple(a), tuple(b), (240, 240, 240), 2)
    fitted = detect_court(frame)
    assert fitted is not None
    assert project([[0, 20]], fitted["world_to_image"]) == pytest.approx(project([[0, 20]], matrix), abs=5)


def test_court_tracking_loses_the_mapping_on_a_cut_to_non_court_footage():
    frame = np.full((360, 640, 3), (65, 100, 65), np.uint8)
    matrix = mapping_from_points([[80, 340], [560, 340], [410, 70], [230, 70]])["world_to_image"]
    for segment in court_segments():
        a, b = project(segment, matrix).astype(int)
        cv2.line(frame, tuple(a), tuple(b), (245, 245, 245), 2)
    tracker = CourtTracker()
    assert tracker.update(frame, 0, 30) is not None
    assert tracker.update(frame, 3, 30) is not None
    assert tracker.update(np.full_like(frame, 90), 6, 30) is None


@pytest.mark.parametrize("hide_last_player", [False, True])
def test_end_to_end_manual_mapping_renders_video_and_preserves_original_pose(tmp_path, hide_last_player):
    corners = [[80, 340], [560, 340], [410, 70], [230, 70]]
    mapping = mapping_from_points(corners)["world_to_image"]
    video = tmp_path / "court.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    rows = []
    for fi in range(25):
        frame = np.full((360, 640, 3), (65, 100, 65), np.uint8)
        for segment in court_segments():
            a, b = project(segment, mapping).astype(int)
            cv2.line(frame, tuple(a), tuple(b), (245, 245, 245), 2)
        feet = project([[-1 + fi * .05, 22]], mapping)[0]
        cv2.circle(frame, tuple(feet.astype(int)), 4, (40, 40, 40), -1)
        points = [[0, 0, 0] for _ in HALPE26_NAMES]
        for side, offset in [("left", -3), ("right", 3)]:
            points[HALPE26_NAMES.index(side + "_ankle")] = [float(feet[0] + offset), float(feet[1]), .9]
        rows.append({"frame_index": fi, "timestamp_s": fi / 10, "pose": {"keypoints": points},
                     "target": {"bbox_xyxy": [float(feet[0] - 10), float(feet[1] - 60), float(feet[0] + 10), float(feet[1] + 2)]}})
        writer.write(frame)
    writer.release()
    if hide_last_player:
        for row in rows[-10:]:
            row.update(target=None, pose=None)
    run = tmp_path / "run"
    run.mkdir()
    raw = {"video": {"sha256": sha256_file(video), "video_id": "synthetic", "fps": 10, "width": 640, "height": 360},
           "run": {"run_id": "test"}, "frames": rows, "keypoint_schema": {"names": HALPE26_NAMES, "skeleton": []}}
    original = json.dumps(raw)
    (run / "pose_raw.json").write_text(original)
    (run / "qc_report.json").write_text(json.dumps({"usable_segments": [{"start_frame": 0, "end_frame": 24}]}))
    output = tmp_path / "derived"
    result = analyse(video, run, output, calibration={"points": corners, "frame_index": 0})
    assert result["court"]["status"] == "estimated"
    assert .5 < result["court"]["coverage"] < .65 if hide_last_player else result["court"]["coverage"] > .8
    assert .6 <= result["court"]["distance_m"] < 1.6
    assert result["hits"]["candidate_count"] == 0
    assert result["hits"]["verified_count"] is None
    assert result["ratings"]["score"] is None
    assert result["court"]["mapped_view_seconds"] > 2
    if hide_last_player:
        assert result["path"][-1]["world"] is None
    assert (run / "pose_raw.json").read_text() == original
    cap = cv2.VideoCapture(str(output / "spatial_overlay.mp4"))
    try:
        assert cap.isOpened()
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 25
        assert cap.get(cv2.CAP_PROP_FPS) == 10
        ok, frame = cap.read()
        assert ok and frame.shape[0] > 300
        if hide_last_player:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 24)
            ok, last = cap.read()
            assert ok
            px = project([[2, 21]], mapping)[0] * (last.shape[1] / 640)
            assert np.linalg.norm(last[int(px[1]), int(px[0])].astype(float) - [65, 100, 65]) > 20
    finally:
        cap.release()
    assert (output / "spatial_analysis.json").is_file()
    assert (output / "calibration.jpg").is_file()
