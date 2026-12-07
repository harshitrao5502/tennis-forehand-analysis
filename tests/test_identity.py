import copy
import json

import cv2
import numpy as np
import pytest

from tennis_fh.identity import associate_player, clothing_descriptor, clothing_similarity, color_hint, hint_score, preview


def person(frame, box, color):
    x0, y0, x1, y1 = box
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1)
    cv2.rectangle(frame, (x0, int(y0 + .55 * (y1 - y0))), (x1, y1), (20, 20, 20), -1)
    return clothing_descriptor(frame, box)


def match_frames(same_clothes=False, disappear=False):
    near, far = [100, 180, 170, 350], [430, 70, 455, 130]
    frames = []
    for i in range(24):
        image = np.full((400, 600, 3), (80, 110, 70), np.uint8)
        red, blue = (10, 10, 230), (230, 50, 10)
        target, opponent = (near, far) if i < 12 else (far, near)
        descriptor = person(image, target, red)
        other = person(image, opponent, red if same_clothes else blue)
        dets = [] if disappear and i >= 12 else [{"track_id": 1 if i < 12 else 2, "bbox_xyxy": target, "_clothing": descriptor}]
        dets.append({"track_id": 2 if i < 12 else 1, "bbox_xyxy": opponent, "_clothing": other})
        frames.append({"frame_index": i, "timestamp_s": i / 10, "detections": dets})
    selection = {"description": "red shirt, black shorts", "references": [{"frame_index": 0, "box": near,
                 "descriptor": frames[0]["detections"][0]["_clothing"], "negative_descriptors": [frames[0]["detections"][1]["_clothing"]]}]}
    return frames, selection


def test_selected_player_survives_end_change_even_when_spatial_track_ids_swap():
    frames, selection = match_frames()
    original = copy.deepcopy(frames)
    targets, decisions, chain, report = associate_player(frames, selection, 10)
    assert targets[0]["track_id"] == 1
    assert targets[11]["track_id"] == 1
    assert targets[14]["track_id"] == 2
    assert all(row["track_id"] == (1 if fi < 12 else 2) for fi, row in targets.items())
    assert decisions[12]["status"] == "reacquiring"
    assert report["review_intervals"]
    assert chain[-1]["link"] == "appearance_reidentified"
    assert frames == original


def test_same_uniforms_abstain_even_if_one_player_is_nearer():
    frames, selection = match_frames(same_clothes=True)
    targets, decisions, _, report = associate_player(frames, selection, 10)
    assert list(targets) == [0]  # Only the explicitly user-confirmed frame.
    assert all(decisions[i]["status"] == "ambiguous_clothing" for i in range(1, 24))
    assert report["coverage"] < .1


def test_disappearance_does_not_silently_attach_opponent_to_profile():
    frames, selection = match_frames(disappear=True)
    targets, decisions, _, _ = associate_player(frames, selection, 10)
    assert all(fi < 12 for fi in targets)
    assert decisions[16]["status"] == "appearance_mismatch"


def test_reference_selected_later_also_matches_earlier_video():
    frames, selection = match_frames()
    reference = selection["references"][0]
    reference.update(frame_index=18, box=frames[18]["detections"][0]["bbox_xyxy"], descriptor=frames[18]["detections"][0]["_clothing"])
    targets, _, _, _ = associate_player(frames, selection, 10)
    assert targets[5]["track_id"] == 1
    assert targets[18]["track_id"] == 2


def test_clothing_hints_are_limited_to_explicit_colours_and_not_auto_confirmation():
    frames, selection = match_frames()
    a, b = [row["_clothing"] for row in frames[0]["detections"]]
    assert clothing_similarity(a, a) == pytest.approx(1)
    assert clothing_similarity(a, b) < .6
    assert hint_score(a, "red shirt, black shorts") > hint_score(b, "red shirt, black shorts")
    assert color_hint("navy shirt, grey shorts") == {"upper": "blue", "lower": "gray"}
    assert color_hint("person with cap at the back") == {}
    assert hint_score(a, "person with cap") is None
    assert clothing_descriptor(np.zeros((30, 30, 3), np.uint8), [0, 0, 5, 15]) is None


def test_preview_exports_images_and_frame_selection(synthetic_video, tmp_path):
    class Detector:
        def __call__(self, frame):
            return np.array([[100, 120, 160, 230], [180, 20, 200, 60]], float), [.9, .9]
    result = preview(synthetic_video, None, tmp_path / "preview", 0, Detector())
    assert len(result["candidates"]) == 2
    assert result["frame_index"] == 0
    for row in result["candidates"]:
        assert (tmp_path / "preview" / row["image"]).is_file()
        assert row["descriptor"]
    assert json.loads((tmp_path / "preview" / "players.json").read_text())["video_sha256"]


def court_frames(same_clothes=False, disappear=False):
    frames, selection = match_frames(same_clothes, disappear)
    for f in frames:
        f["court"] = {"score": 1}
        for det in f["detections"]:
            det["_court_position"] = [0, 25 if det["track_id"] == 1 else -1]
    return frames, selection


def test_court_pair_tracks_end_changes_without_using_sideline_officials_as_identity():
    frames, selection = court_frames()
    official = copy.deepcopy(frames[0]["detections"][0])
    official.update(track_id=99, _court_position=None)
    selection["references"][0]["negative_descriptors"].append(official["_clothing"])
    for frame in frames:
        frame["detections"].append(copy.deepcopy(official))
    targets, _, _, report = associate_player(frames, selection, 10)
    assert report["mode"] == "broadcast_court"
    assert report["court_coverage"] > .9
    assert targets[5]["track_id"] == 1 and targets[18]["track_id"] == 2
    assert all(det["track_id"] != 99 for det in targets.values())


def test_court_pair_abstains_when_uniforms_cannot_distinguish_players():
    frames, selection = court_frames(same_clothes=True)
    targets, _, _, report = associate_player(frames, selection, 10)
    assert list(targets) == [0]
    assert report["court_coverage"] < .1


def test_court_prior_does_not_assign_the_opponent_when_selected_player_disappears():
    frames, selection = court_frames(disappear=True)
    targets, _, _, _ = associate_player(frames, selection, 10)
    assert all(fi < 12 for fi in targets)
