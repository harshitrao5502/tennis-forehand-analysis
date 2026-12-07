import copy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tennis_fh.ball.tracknet import TrackNetBallDetector
from tennis_fh.identity import clothing_descriptor
from tennis_fh.shot_events import build_events
from tennis_fh.shot_review import analyse, attach_players, validate_interval
from tennis_fh.video_io import sha256_file


def observations(points, count=30, opponent_hit=False):
    frames = np.arange(count)
    times = sorted(points)
    x = np.interp(frames, times, [points[t][0] for t in times])
    y = np.interp(frames, times, [points[t][1] for t in times])
    matrix = [[10, 0, 220], [0, 10, 20], [0, 0, 1]]
    return [{"frame": i, "time": i / 25, "scene": 0, "court": {"world_to_image": matrix, "segment": 1},
             "ball": {"x": float(x[i]), "y": float(y[i]), "segment": 1},
             "target": {"box": [275, 200, 295, 270] if opponent_hit else [200, 200, 240, 270],
                        "world": [6.5, 25] if opponent_hit else [0, 25]},
             "opponent": {"box": [200, 20, 240, 90], "world": [0, 5]} if opponent_hit else None} for i in frames.tolist()]


def test_ball_disappearance_never_becomes_a_net_fault_or_miss():
    rows = observations({0: (220, 180), 4: (220, 230), 8: (230, 160)})
    for row in rows[8:]:
        row["ball"] = None
    result = build_events(rows)
    assert all(e["suggested_outcome"] == "unknown" for e in result["events"])
    assert all(e["cause_status"] == "not_established" for e in result["events"])


def test_out_hypothesis_requires_a_bounce_turn_not_an_airborne_projection():
    points = {0: (220, 180), 4: (220, 230), 8: (250, 60), 12: (280, 80), 16: (310, 20)}
    rows = observations(points, 17)
    before = copy.deepcopy(rows)
    result = build_events(rows)
    wide = [e for e in result["events"] if e["suggested_outcome"] == "wide"]
    assert wide and wide[0]["status"] == "candidate"
    assert "not an automatic line call" in wide[0]["ambiguity"]
    assert rows == before
    straight = observations({0: (220, 180), 4: (220, 230), 16: (320, 50)}, 17)
    assert not any(e["suggested_outcome"] in {"wide", "long"} for e in build_events(straight)["events"])


def test_camera_cut_prevents_linking_a_hit_to_an_outcome_in_another_shot():
    rows = observations({0: (220, 180), 4: (220, 230), 8: (250, 60), 12: (280, 80), 16: (310, 20)}, 17)
    for row in rows[9:]:
        row["scene"] = 1
    assert all(e["suggested_outcome"] == "unknown" for e in build_events(rows)["events"])


def test_ball_track_break_prevents_joining_unrelated_flights_into_a_miss():
    rows = observations({0: (220, 180), 4: (220, 230), 8: (250, 60), 12: (280, 80), 16: (310, 20)}, 17)
    for row in rows[9:]:
        row['ball']['segment'] = 2
    assert all(e['suggested_outcome'] == 'unknown' for e in build_events(rows)['events'])


def test_unreturned_candidate_needs_opponent_hit_and_two_bounce_candidates():
    rows = observations({0: (220, 110), 4: (220, 70), 8: (220, 180), 12: (220, 220),
                         16: (220, 140), 20: (220, 190), 24: (220, 250), 28: (220, 210)}, 29, opponent_hit=True)
    assert any(e["suggested_outcome"] == "unreturned" for e in build_events(rows)["events"])
    cut = copy.deepcopy(rows)
    for row in cut[8:]:
        row['scene'] = 1
    assert not any(e['suggested_outcome'] == 'unreturned' for e in build_events(cut)['events'])
    for row in rows:
        row["opponent"] = None
    assert not any(e["suggested_outcome"] == "unreturned" for e in build_events(rows)["events"])


def test_tracknet_input_order_and_empty_heatmap_do_not_invent_a_ball():
    frames = [np.full((12, 20, 3), n, np.uint8) for n in [30, 60, 90]]
    tensor = TrackNetBallDetector.prepare(frames)
    assert tensor.shape == (1, 9, 360, 640)
    assert tensor[0, 0, 0, 0] == pytest.approx(90 / 255)
    assert tensor[0, 6, 0, 0] == pytest.approx(30 / 255)
    assert TrackNetBallDetector.candidates(np.zeros((360, 640), np.int64), 640, 360) == []
    labels = np.zeros((360, 640), np.int64)
    labels[100:103, 200:203] = 220
    ball = TrackNetBallDetector.candidates(labels, 1280, 720)[0]
    assert ball["x"] == pytest.approx(402)
    assert ball["y"] == pytest.approx(202)


def test_bounded_shot_review_rejects_full_matches_and_nonfinite_times():
    video = {"duration_s": 200, "fps": 30}
    for start, end in [(0, 200), (-1, 10), (10, 2), (float("nan"), 10), (0, float("inf"))]:
        with pytest.raises(ValueError):
            validate_interval(start, end, video)
    validate_interval(20, 26, video)


def test_end_to_end_empty_ball_evidence_stays_unknown_and_preserves_source(synthetic_video, tmp_path):
    info = {"sha256": sha256_file(synthetic_video)}
    run = tmp_path / 'saved'
    run.mkdir()
    original = json.dumps({"video": info, "frames": []})
    (run / 'pose_raw.json').write_text(original)
    cap = cv2.VideoCapture(str(synthetic_video))
    ok, image = cap.read()
    cap.release()
    box = [100, 80, 150, 220]
    selection = {"video_sha256": info['sha256'], "references": [{"frame_index": 0, "box": box,
                 "descriptor": clothing_descriptor(image, box), "negative_descriptors": []}]}
    class Ball:
        def detect(self, frames): return []
        def metadata(self): return {"backend": "test_no_ball"}
    class People:
        def __call__(self, frame): return np.array([box], float), [.9]
    result = analyse(synthetic_video, run, tmp_path / 'derived', 0, 1, None, selection=selection,
                     render=False, ball_detector=Ball(), person_detector=People())
    assert result['coverage']['ball_frames'] == 0
    assert all(e['suggested_outcome'] == 'unknown' for e in result['events'])
    assert (run / 'pose_raw.json').read_text() == original
    assert (tmp_path / 'derived/shot_analysis.json').is_file()
