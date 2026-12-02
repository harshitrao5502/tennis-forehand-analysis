import numpy as np
import pytest

from tennis_fh.config import DEFAULTS
from tennis_fh.metadata import evaluate_surface_policy, load_video_metadata, validate_video_metadata, default_video_metadata
from tennis_fh.target import build_target_chain, select_seed_track, summarise_tracks


def make_frames(near_ids):
    frames = []
    hist = np.ones(128, np.float32) / 128
    for i, nid in enumerate(near_ids):
        dets = [{"track_id": 99, "bbox_xyxy": [150, 10, 160, 40], "detection_score": 0.9, "_hist": hist}]
        if nid is not None:
            dets.append({"track_id": nid, "bbox_xyxy": [100 + 2 * i, 120, 140 + 2 * i, 220], "detection_score": 0.9, "_hist": hist})
        frames.append({"frame_index": i, "timestamp_s": i / 30, "detections": dets})
    return frames


def test_near_selection_and_relink_is_recorded():
    frames = make_frames([1] * 20 + [None] * 3 + [5] * 20)
    tracks = summarise_tracks(frames)
    seed, why = select_seed_track(tracks, frames, DEFAULTS["target"], 240)
    assert seed == 1 and why["requires_manual_confirmation"]
    chain, _ = build_target_chain(tracks, seed, DEFAULTS["target"])
    assert [c["track_id"] for c in chain] == [1, 5]
    assert chain[1]["link"] == "relinked" and chain[1]["evidence"]["gap_frames"] == 4


def test_relink_rejected_when_too_far():
    frames = make_frames([1] * 20 + [None] * 3 + [5] * 20)
    for f in frames[23:]:
        f["detections"][-1]["bbox_xyxy"] = [10, 0, 20, 30]
    tracks = summarise_tracks(frames)
    chain, _ = build_target_chain(tracks, 1, DEFAULTS["target"])
    assert [c["track_id"] for c in chain] == [1]


def test_surface_vocabulary_and_unknown_defaults():
    meta = load_video_metadata(None, "v1")
    assert meta["surface"]["value"] == "unknown" and meta["surface"]["status"] == "unknown"
    meta["surface"]["value"] = "turf"
    with pytest.raises(ValueError):
        validate_video_metadata(meta)


def test_height_requires_reliable_source():
    meta = default_video_metadata("v1")
    meta["players"] = [{"player_id": "p1", "height_cm": {"value": 185, "status": "estimated", "source": "video"}}]
    with pytest.raises(ValueError):
        validate_video_metadata(meta)
    meta["players"][0]["height_cm"] = {"value": 185, "status": "reported", "source": None}
    with pytest.raises(ValueError):
        validate_video_metadata(meta)


@pytest.mark.parametrize("surface,status,pref,label", [
    ("hard", "visually_inferred", None, "no_preference"),
    ("grass", "confirmed", "grass", "preferred_match"),
    ("grass", "visually_inferred", "grass", "preferred_match_unconfirmed"),
    ("clay", "confirmed", "grass", "fallback"),
    ("unknown", "unknown", "grass", "unknown_surface"),
])
def test_surface_policy_never_silently_matches(surface, status, pref, label):
    r = evaluate_surface_policy({"value": surface, "status": status}, pref)
    assert r["classification"] == label
    assert r["is_preferred_match"] == (label == "preferred_match")
