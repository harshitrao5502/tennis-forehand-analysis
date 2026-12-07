import copy

import pytest

from tennis_fh.ratings import build_ratings


def evidence():
    movement = {"body": [{"time": i / 5} for i in range(60)], "velocities": [{} for _ in range(50)],
                "quiet_base": [{"width": .2} for _ in range(20)],
                "arm_events": [{"foot_repositioning": i < 1} for i in range(4)],
                "series": {"left_knee": [{"value": 110 + i} for i in range(40)], "right_knee": []},
                "active_feet_fraction": .5}
    coaching = {"assessments": [{"id": key, "decision": "Practise the reset.", "evidence": [{"value": 2}]} for key in ["stance", "agility", "recovery"]]}
    return movement, coaching


def test_overall_uses_only_supported_quality_proxies_not_aggression():
    movement, coaching = evidence()
    original = copy.deepcopy(movement)
    spatial = {"court": {"mapped_seconds": 10, "coverage": .8, "zone_seconds": {"finish": 10}}}
    first = build_ratings(movement, coaching, 60, "baseline", spatial)
    spatial["court"]["zone_seconds"] = {"defend": 10}
    second = build_ratings(movement, coaching, 60, "baseline", spatial)
    rows = {r["id"]: r for r in first["categories"]}
    assert rows["aggression"]["score"] == 10
    assert next(r for r in second["categories"] if r["id"] == "aggression")["score"] == 0
    assert first["score"] == second["score"] == 7.5
    assert rows["coordination"]["score"] == 7.5
    assert rows["recovery"]["score"] == 5
    assert all(rows[key]["score"] is None for key in ["reach", "attack", "defence"])
    assert movement == original


@pytest.mark.parametrize("view", ["side", "unknown"])
def test_insufficient_view_abstains_instead_of_assigning_zero(view):
    movement, coaching = evidence()
    report = build_ratings(movement, coaching, 60, view)
    assert report["score"] is None
    assert report["categories"][0]["score"] is None
    assert report["categories"][0]["status"] == "not_enough_evidence"
    assert all(r["rubric"] and r["limitation"] and r["decision"] for r in report["categories"])


def test_sparse_body_or_short_clip_cannot_create_overall_grade():
    movement, coaching = evidence()
    movement["body"] = movement["body"][:15]
    result = build_ratings(movement, coaching, 200, "baseline")
    assert result["score"] is None
    assert all(r["score"] is None for r in result["categories"] if r["kind"] == "training_quality_proxy")
