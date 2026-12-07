from tennis_fh.coaching import build_coaching


def evidence(width=.2, moving_events=0, event_count=4, active_fraction=.5):
    return {"body": [{} for _ in range(40)], "velocities": [{} for _ in range(40)],
            "quiet_base": [{"time": i / 10, "width": width} for i in range(20)],
            "arm_events": [{"time": 2 + i, "frame": i * 30, "foot_repositioning": i < moving_events}
                           for i in range(event_count)], "active_feet_fraction": active_fraction}


def assessment(report, identifier):
    return next(row for row in report["assessments"] if row["id"] == identifier)


def test_stance_decision_changes_with_repeated_visible_base_evidence():
    narrow = build_coaching(evidence(width=.05), 40, "baseline")
    separated = build_coaching(evidence(width=.2), 40, "baseline")
    assert assessment(narrow, "stance")["status"] == "work_on"
    assert assessment(separated, "stance")["status"] == "maintain"
    assert assessment(narrow, "stance")["decision"] != assessment(separated, "stance")["decision"]
    assert assessment(narrow, "stance")["moments"]
    assert "neutral" in assessment(narrow, "stance")["situational_choice"]
    side_view = build_coaching(evidence(width=.05), 40, "side")
    assert assessment(side_view, "stance")["status"] == "limited"


def test_adjustment_priority_requires_multiple_arm_and_foot_windows():
    overlapping = build_coaching(evidence(moving_events=3), 40, "baseline")
    settled = build_coaching(evidence(moving_events=0), 40, "baseline")
    assert assessment(overlapping, "agility")["status"] == "work_on"
    assert "3 of 4" in assessment(overlapping, "agility")["finding"]
    assert overlapping["priorities"][0]["id"] == "agility"
    assert assessment(settled, "agility")["status"] == "maintain"
    insufficient = build_coaching(evidence(moving_events=2, event_count=2), 40, "baseline")
    assert assessment(insufficient, "agility")["status"] == "limited"


def test_pose_activity_never_becomes_a_tactical_style_or_defence_verdict():
    for fraction in [.01, .95]:
        report = build_coaching(evidence(active_fraction=fraction), 40, "baseline")
        assert report["tactical_style"] == {"status": "not_assessed", "value": None}
        assert assessment(report, "tactics")["status"] == "context_needed"
        assert assessment(report, "playing_nature")["status"] == "context_needed"
        assert report["game_plan_scope"].startswith("General coaching scenarios")
        assert {row["category"] for row in report["game_plan"]} == {"Defend", "Build", "Attack"}
        assert "agility_score" not in report


def test_insufficient_body_visibility_puts_recording_decision_first():
    data = evidence()
    data["body"] = [{}]
    report = build_coaching(data, 100, "baseline")
    assert report["priorities"][0]["status"] == "capture_first"
    assert "Re-record" in report["priorities"][0]["decision"]
    for row in report["assessments"]:
        assert row["decision"] and row["drill"] and row["next_session_goal"] and row["limitation"]
