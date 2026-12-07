"""Transparent experimental training rubrics, never a player-skill model."""

from .movement import quantile

RATING_VERSION = "training-rubric-0.1"


def build_ratings(movement, coaching, frame_count, camera_view, spatial=None):
    rows = []
    coverage = len(movement["body"]) / max(1, frame_count)
    events = movement["arm_events"]
    assessments = {row["id"]: row for row in coaching["assessments"]}

    def add(key, title, value, evidence, rubric, action, limitation, quality=False):
        rows.append({"id": key, "title": title, "score": round(max(0, min(10, value)), 1) if value is not None else None,
                     "kind": "training_quality_proxy" if quality else "descriptive_index",
                     "evidence": evidence, "rubric": rubric, "decision": action, "limitation": limitation,
                     "coverage": round(coverage, 3), "status": "experimental" if value is not None else "not_enough_evidence"})

    quiet = movement["quiet_base"]
    base_ok = camera_view in {"baseline", "front"} and len(quiet) >= 12 and coverage >= .25
    base_rate = sum(row["width"] >= .1 for row in quiet) / max(1, len(quiet))
    add("stance", "Ready-base consistency", 10 * base_rate if base_ok else None,
        f"{len(quiet)} comparable low-motion frames; {base_rate:.0%} meet the spacing screen." if base_ok else "Needs visible feet, comparable quiet positions and a baseline/front view.",
        "10 × fraction of quiet frames with projected ankle spacing ≥0.10 target-body heights. Requires ≥12 frames and ≥25% full-body coverage.",
        assessments["stance"]["decision"], "This screen does not classify hitting stance or prove balance. A wider base is not always better.", True)
    foot_ok = coverage >= .25 and len(events) >= 3 and len(movement["velocities"]) >= 12
    coordinated = sum(not row["foot_repositioning"] for row in events)
    add("coordination", "Footwork coordination", 10 * coordinated / len(events) if foot_ok else None,
        f"{coordinated}/{len(events)} arm bursts without rapid relative-foot overlap.",
        "10 × fraction of arm bursts without median relative-foot speed >0.8 body heights/s in the −0.2 to +0.1s window. Requires ≥3 bursts and ≥25% full-body coverage.",
        assessments["agility"]["decision"], "Running strokes can require overlap. This is not reaction time, measured agility or contact timing.", True)
    recovery = assessments["recovery"]
    resets = recovery["evidence"][0]["value"] if recovery["evidence"] else 0
    add("recovery", "Visible recovery resets", 10 * resets / len(events) if foot_ok else None,
        f"{resets}/{len(events)} arm bursts followed by a sustained quiet-base window." if foot_ok else "Needs ≥3 complete arm/foot movement windows.",
        "10 × fraction of arm bursts followed 0.15–1.5s later by ≥0.15s of comparable quiet-foot frames. Requires ≥3 bursts and ≥25% full-body coverage.",
        recovery["decision"], "A quiet base does not prove correct court recovery or readiness for the opponent's shot.", True)
    knees = max((movement["series"][side + "_knee"] for side in ["left", "right"]), key=len)
    knee_range = quantile([p["value"] for p in knees], .9) - quantile([p["value"] for p in knees], .1) if knees else 0
    add("body_movement", "Lower-body movement", 10 * knee_range / 45 if len(knees) >= 30 else None,
        f"Central 80% of projected knee angles spans {knee_range:.1f}° across {len(knees)} frames.",
        "min(10, 10 × 10th-to-90th-percentile knee-angle range /45°). Requires ≥30 screened knee frames. Describes range, not quality.",
        "Review whether loading happens before the forward action. Increase range only when the shot calls for it.",
        "More bend is not automatically better; projection and shot selection affect this index.")
    velocities = movement["velocities"]
    add("activity", "Foot-movement activity", 10 * movement["active_feet_fraction"] if len(velocities) >= 30 and coverage >= .25 else None,
        f"{movement['active_feet_fraction']:.0%} of comparable foot intervals exceed the activity screen.",
        "10 × fraction of intervals with median relative-foot speed >0.55 body heights/s. Requires ≥30 intervals and ≥25% full-body coverage.",
        "Compare repeated drills of the same length and camera view; aim for purposeful adjustment and recovery.",
        "This is movement frequency, not energy, stamina, fitness, fatigue or effort.")
    court = (spatial or {}).get("court", {})
    mapped_ok = court.get("mapped_seconds", 0) >= 5 and court.get("coverage", 0) >= .3
    zones = court.get("zone_seconds", {})
    seconds = sum(zones.values())
    forward = sum(zones.get(key, 0) * weight for key, weight in [("finish", 1), ("attack", .7), ("neutral", .3)]) / max(seconds, .001)
    add("aggression", "Positional aggression", 10 * forward if mapped_ok and seconds >= 5 else None,
        f"{seconds:.1f}s in near-side zones; weighted forward-position share {forward:.0%}." if mapped_ok else "Needs ≥5 mapped seconds and ≥30% mapped coverage.",
        "10 × time-weighted zone index: FINISH=1, ATTACK=0.7, NEUTRAL=0.3, DEFEND=0. Requires ≥5 zone seconds and ≥30% mapped coverage.",
        "Review forward entries alongside the incoming ball; advance when you have time and a playable short ball.",
        "Measures location, not aggressive intent, shot pressure or successful attacking. A high value is not automatically good.")
    for key, title in [("reach", "Reach & contact timing"), ("attack", "Attacking effectiveness"), ("defence", "Defensive effectiveness")]:
        add(key, title, None, "No verified incoming-ball, contact and shot-outcome labels are available.",
            "Unscored until verified shot context and outcomes are available; position and swing speed cannot substitute for them.",
            "Review full points with the ball and both players visible; verify the shot context and result.",
            "No winner, error, volley or tactical-success judgement is made from pose or court zones alone.")
    quality = [row for row in rows if row["kind"] == "training_quality_proxy" and row["score"] is not None]
    times = [row["time"] for row in movement["body"]]
    duration = max(times) - min(times) if len(times) > 1 else 0
    score = round(sum(row["score"] for row in quality) / 3, 1) if len(quality) == 3 and duration >= 10 else None
    return {"version": RATING_VERSION, "title": "Experimental gameplay score", "score": score,
            "scope": "Movement readiness only; shot quality, tactical effectiveness and match results are excluded.",
            "rubric": "Equal mean of ready-base consistency, footwork coordination and visible recovery resets. All three must be supported, with ≥10 seconds of usable body observations. Descriptive indices are excluded.",
            "categories": rows, "supported_categories": sum(row["score"] is not None for row in rows),
            "notice": "Experimental engineering rubrics, not a validated skill grade. No inference about talent, future potential, psychology or fitness. Compare like-for-like clips; changes in camera, opponent or drill can change scores."}
