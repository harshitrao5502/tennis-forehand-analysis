import copy
import math

import pytest

from tennis_fh.feedback import build_feedback, joint_angle
from tennis_fh.keypoints import HALPE26_NAMES


def pose_document(score=.9):
    index = {name: i for i, name in enumerate(HALPE26_NAMES)}
    frames = []
    for frame in range(20):
        points = [[150, 100, score] for _ in HALPE26_NAMES]
        coordinates = {
            "left_shoulder": [120, 70], "right_shoulder": [180, 70],
            "left_elbow": [100, 110], "right_elbow": [200, 110],
            "left_wrist": [90, 140 - frame], "right_wrist": [210 + frame, 140 - frame * 4],
            "left_hip": [125, 160], "right_hip": [175, 160],
            "left_knee": [120, 205], "right_knee": [180 + frame, 205],
            "left_ankle": [115, 260], "right_ankle": [185, 260],
        }
        for name, xy in coordinates.items():
            points[index[name]] = [*xy, score]
        frames.append({"frame_index": frame, "timestamp_s": frame / 10,
                       "target": {"bbox_xyxy": [80, 40, 250, 280]},
                       "pose": {"keypoints": points}, "pose_status": "estimated"})
    raw = {"video": {"fps": 10}, "frames": frames, "keypoint_schema": {"names": HALPE26_NAMES}}
    qc = {"target_presence_rate": 1, "usable_segments": [{"start_frame": 0, "end_frame": 19}]}
    return raw, qc


def test_angles_are_geometrically_defined():
    assert joint_angle([0, 1], [0, 0], [1, 0]) == pytest.approx(90)
    assert joint_angle([-1, 0], [0, 0], [1, 0]) == pytest.approx(180)
    assert joint_angle([0, 0], [0, 0], [1, 0]) is None


def test_feedback_contains_evidence_and_source_timestamps_without_editing_raw():
    raw, qc = pose_document()
    original = copy.deepcopy(raw)
    report = build_feedback(raw, qc, "right", "side")
    assert report["summary"]["measured_categories"] == 4
    assert report["summary"]["reliable_arm_frames"] == 20
    assert all(card["evidence"] for card in report["cards"])
    assert all(moment["time"] == pytest.approx(moment["frame"] / 10) for moment in report["moments"])
    assert raw == original
    assert "score" not in report["summary"]
    assert report["method"] == "derived_from_raw_2d_pose"


def test_low_confidence_does_not_produce_technique_verdicts():
    raw, qc = pose_document(score=.2)
    report = build_feedback(raw, qc)
    assert report["summary"]["measured_categories"] == 0
    assert report["moments"] == []
    assert all(card["status"] == "limited" and not card["evidence"] for card in report["cards"])
    assert report["quality_notes"]


def test_qc_excluded_frames_are_not_used_for_measurements():
    raw, qc = pose_document()
    qc["usable_segments"] = [{"start_frame": 5, "end_frame": 14}]
    report = build_feedback(raw, qc)
    assert report["summary"]["reliable_arm_frames"] == 10
    assert all(5 <= moment["frame"] <= 14 for moment in report["moments"])
    qc["usable_segments"] = []
    assert build_feedback(raw, qc)["summary"]["measured_categories"] == 0


def test_handedness_and_invalid_coordinates():
    raw, qc = pose_document()
    right = HALPE26_NAMES.index("right_wrist")
    for frame in raw["frames"]:
        frame["pose"]["keypoints"][right][0] = math.nan
    assert build_feedback(raw, qc, "right")["cards"][0]["status"] == "limited"
    assert build_feedback(raw, qc, "left")["cards"][0]["status"] == "measured"
    with pytest.raises(ValueError):
        build_feedback(raw, qc, "invalid")


def test_empty_pose_has_no_invented_measurements():
    report = build_feedback({"frames": []}, {})
    assert report["summary"]["frames"] == 0
    assert report["summary"]["reliable_arm_rate"] == 0
    assert report["moments"] == []


def test_temporal_angle_flips_are_screened_in_derived_report_only():
    raw, qc = pose_document()
    for index, frame in enumerate(raw["frames"]):
        frame["timestamp_s"] = index / 30
    wrist = HALPE26_NAMES.index("right_wrist")
    raw["frames"][8]["pose"]["keypoints"][wrist] = [220, 150, .99]
    angle = math.radians(12)
    raw["frames"][9]["pose"]["keypoints"][wrist] = [200 - 20 * math.cos(angle) + 40 * math.sin(angle),
                                                        110 - 20 * math.sin(angle) - 40 * math.cos(angle), .99]
    original = copy.deepcopy(raw)
    report = build_feedback(raw, qc, camera_view="baseline")
    assert report["screening"]["temporal_frames_excluded"] >= 2
    assert all(moment["frame"] not in {8, 9} for moment in report["moments"] if "elbow" in moment["label"])
    assert report["measurements"]["elbow"]["maximum"] < 180
    assert raw == original


def test_decision_report_has_actions_evidence_and_no_unsupported_tactical_grade():
    raw, qc = pose_document()
    report = build_feedback(raw, qc, camera_view="baseline")
    assert report["schema_version"] == "feedback-0.6.2"
    assert report["coaching"]["priorities"]
    assert all(row["decision"] and row["drill"] for row in report["coaching"]["priorities"])
    assert report["coaching"]["tactical_style"]["value"] is None
