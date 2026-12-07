import copy
import math

from tennis_fh.broadcast import analyse_broadcast, ratings_from_broadcast
from tennis_fh.feedback import build_feedback
from tennis_fh.keypoints import HALPE26_NAMES


def match_document():
    frames = []
    for fi in range(500):
        time = fi / 10
        point = [3.5 * math.sin(time * math.pi / 3), 25 + .2 * math.sin(time)]
        frames.append({"frame_index": fi, "timestamp_s": time, "pose": None, "pose_status": "skipped_small_target",
                       "target": {"track_id": 1, "bbox_xyxy": [280, 220, 310, 290], "court_position": point},
                       "court": {"segment": 1, "world_to_image": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "score": 1}})
    raw = {"video": {"fps": 10, "width": 640, "height": 360, "duration_s": 50}, "frames": frames,
           "keypoint_schema": {"names": HALPE26_NAMES, "skeleton": []}, "target": {"selection": {"mode": "appearance"}}}
    return raw, {"usable_segments": [], "target_presence_rate": 1}


def test_wide_match_has_decisions_without_requiring_readable_joints():
    raw, qc = match_document()
    raw["target"]["identity"] = {"mode": "broadcast_court", "court_frames": 250, "court_matched_frames": 250, "court_coverage": 1}
    before = copy.deepcopy(raw)
    report = build_feedback(raw, qc)
    match = report["broadcast"]
    assert match["matched_positions"] == 500
    assert match["continuous_seconds"] > 49
    assert match["travel_m"] > 50
    assert match["median_baseline_depth_m"] > 1
    assert len(match["recoveries"]) >= 3
    assert report["summary"]["reliable_arm_frames"] == 0
    assert report["summary"]["court_presence"] == 1
    assert report["player_tracking"]["court_frames"] == 500
    assert report["player_tracking"]["court_coverage"] == report["summary"]["court_presence"]
    assert "Re-record" not in report["summary"]["headline"]
    assert all("record a closer" not in row["cue"].lower() for row in report["cards"])
    assert {r["id"] for r in report["coaching"]["priorities"]} <= {"court_position", "court_recovery", "court_movement", "playing_nature"}
    assert len(report["ratings"]["categories"]) == 5
    assert any(m["label"] == "Widest observed court position" for m in report["moments"])
    assert raw == before


def test_court_movement_excludes_cuts_missing_identity_and_end_changes():
    raw, _ = match_document()
    for f in raw["frames"][150:200]:
        f["court"] = None
    for f in raw["frames"][200:300]:
        f["target"] = None
    for f in raw["frames"][300:]:
        f["timestamp_s"] += 300
        x, y = f["target"]["court_position"]
        f["target"]["court_position"] = [-x, 23.77 - y]
    result = analyse_broadcast(raw)
    assert result["matched_positions"] == 350
    assert 34 < result["continuous_seconds"] < 35
    assert {p["court_end"] for p in result["positions"]} == {"near", "far"}
    assert result["travel_m"] < 150


def test_descriptive_activity_and_forward_position_do_not_create_a_skill_grade():
    raw, _ = match_document()
    match = analyse_broadcast(raw)
    a = ratings_from_broadcast(match)
    match["activity_fraction"] = 0
    match["zone_seconds"] = {"finish": 100, "attack": 0, "neutral": 0, "defend": 0}
    b = ratings_from_broadcast(match)
    assert a["score"] == b["score"]
    assert "not an overall gameplay" in a["scope"]
    assert next(r for r in a["categories"] if r["id"] == "settling")["kind"] == "descriptive_index"
    assert next(r for r in b["categories"] if r["id"] == "aggression")["score"] == 10


def test_missing_positions_never_become_zero_movement_or_false_scores():
    raw, _ = match_document()
    for frame in raw["frames"]:
        frame["target"] = None
    assert analyse_broadcast(raw) is None
