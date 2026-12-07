"""Match-view movement evidence from tracked people and a verified court plane.

No joint-angle quality gate is used for box-based court positions. This does
not make the boxes a measurement of stroke mechanics, ball contact or fitness.
"""

from bisect import bisect_left, bisect_right
import math
import statistics

from .court import COURT_LENGTH, NET_Y, SERVICE_NEAR, SINGLES_WIDTH, ZONES, zone_at
from .movement import quantile

BROADCAST_VERSION = "match-movement-0.1"


def analyse_broadcast(raw):
    positions = []
    segment = 0
    previous = None
    court_frames = 0
    for frame in raw.get("frames", []):
        court = frame.get("court")
        if court:
            court_frames += 1
        target = frame.get("target") or {}
        point = target.get("court_position")
        if not court or not point or not all(math.isfinite(v) for v in point):
            previous = None
            continue
        x, y = point
        end = "far" if y < NET_Y else "near"
        world = [-x, COURT_LENGTH - y] if end == "far" else [x, y]
        box = target["bbox_xyxy"]
        current = {"frame": frame["frame_index"], "time": frame["timestamp_s"], "world": world,
                   "image": [(box[0] + box[2]) / 2, box[3]], "court_end": end, "court_segment": court.get("segment", 0)}
        elapsed = current["time"] - previous["time"] if previous else 1000
        if previous is None or not 0 < elapsed <= .25 or end != previous["court_end"] or current["court_segment"] != previous["court_segment"] or math.dist(world, previous["world"]) / elapsed > 8:
            segment += 1
        current["segment"] = segment
        positions.append(current)
        previous = current
    if len(positions) < 12:
        return None
    # Short median affects derived coordinates only, never raw detections.
    smooth = []
    for index, row in enumerate(positions):
        neighbors = [p for p in positions[max(0, index - 1):index + 2] if p["segment"] == row["segment"]]
        world = [statistics.median(p["world"][axis] for p in neighbors) for axis in [0, 1]]
        smooth.append({**row, "world": world, "zone": zone_at(*world)})
    positions = smooth
    zone_seconds = {z["id"]: 0.0 for z in ZONES}
    zone_samples = {z["id"]: 0 for z in ZONES}
    for row in positions:
        if row["zone"] in zone_samples:
            zone_samples[row["zone"]] += 1
    velocities = []
    distance = lateral = longitudinal = seconds = moving_seconds = 0.0
    for a, b in zip(positions, positions[1:]):
        dt = b["time"] - a["time"]
        if b["segment"] != a["segment"] or not 0 < dt <= .25:
            continue
        step = math.dist(a["world"], b["world"])
        speed = step / dt
        if speed > 8:
            continue
        seconds += dt
        if a["zone"] in zone_seconds:
            zone_seconds[a["zone"]] += dt
        if step >= .04:
            distance += step
            lateral += abs(b["world"][0] - a["world"][0])
            longitudinal += abs(b["world"][1] - a["world"][1])
        velocities.append({**b, "speed": speed, "dt": dt})
    for i, row in enumerate(velocities):
        neighbors = [v["speed"] for v in velocities[max(0, i - 1):i + 2] if v["segment"] == row["segment"]]
        row["speed_filtered"] = statistics.median(neighbors)
        if row["speed_filtered"] >= .7:
            moving_seconds += row["dt"]
    grouped = {}
    for row in positions:
        grouped.setdefault(row["segment"], []).append(row)
    recoveries, approaches = [], []
    for group in grouped.values():
        times = [r["time"] for r in group]
        last_peak = -100
        for row in group:
            if abs(row["world"][0]) < 2.25 or row["time"] - last_peak < 2:
                continue
            around = group[bisect_left(times, row["time"] - .5):bisect_right(times, row["time"] + .4)]
            if abs(row["world"][0]) < max(abs(r["world"][0]) for r in around):
                continue
            after = group[bisect_left(times, row["time"] + .2):bisect_right(times, row["time"] + 2)]
            if not after or after[-1]["time"] - row["time"] < 1.8:
                continue
            returned = next((r for r in after if abs(row["world"][0]) - abs(r["world"][0]) >= .8), None)
            recoveries.append({"time": row["time"], "frame": row["frame"], "returned": returned is not None,
                               "delay_s": round(returned["time"] - row["time"], 2) if returned else None})
            last_peak = row["time"]
        last_approach = -100
        for a, b in zip(group, group[1:]):
            if a["world"][1] >= SERVICE_NEAR and b["world"][1] < SERVICE_NEAR and b["time"] - last_approach >= 2:
                following = group[bisect_left(times, b["time"]):bisect_right(times, b["time"] + .6)]
                if following and following[-1]["time"] - b["time"] >= .4 and all(r["world"][1] < SERVICE_NEAR for r in following):
                    approaches.append({"time": b["time"], "frame": b["frame"]})
                    last_approach = b["time"]
    settling = []
    velocity_times = [r["time"] for r in velocities]
    last_burst = -100
    for index, row in enumerate(velocities):
        if row["speed_filtered"] < 1.2 or row["time"] - last_burst < 1.2:
            continue
        before = velocities[max(0, index - 3):index + 1]
        if sum(r["dt"] for r in before if r["speed_filtered"] >= 1.2 and r["segment"] == row["segment"]) < .3:
            continue
        after = [r for r in velocities[bisect_left(velocity_times, row["time"] + .2):bisect_right(velocity_times, row["time"] + 1.2)] if r["segment"] == row["segment"]]
        if not after or after[-1]["time"] - row["time"] < 1:
            continue
        quiet = sum(r["dt"] for r in after if r["speed_filtered"] < .65)
        settling.append({"time": row["time"], "frame": row["frame"], "settled": quiet >= .25})
        last_burst = row["time"]
    depth = statistics.median(r["world"][1] - COURT_LENGTH for r in positions)
    lateral_span = quantile([r["world"][0] for r in positions], .9) - quantile([r["world"][0] for r in positions], .1)
    return {"version": BROADCAST_VERSION, "status": "measured", "positions": positions,
            "position_source": "person_box_floor_projection", "court_view_frames": court_frames,
            "matched_positions": len(positions), "court_coverage": round(len(positions) / max(1, court_frames), 3),
            "continuous_seconds": round(seconds, 2), "travel_m": round(distance, 1), "lateral_m": round(lateral, 1),
            "longitudinal_m": round(longitudinal, 1), "median_baseline_depth_m": round(depth, 1), "lateral_span_m": round(lateral_span, 1),
            "activity_fraction": round(moving_seconds / max(.001, seconds), 3),
            "zone_seconds": {k: round(v, 2) for k, v in zone_seconds.items()}, "zone_samples": zone_samples,
            "recoveries": recoveries, "settling": settling, "approaches": approaches, "zones": ZONES,
            "method": "Painted court lines verify the floor plane. The bottom centre of each accepted player box estimates their position; a short median reduces jitter. Only continuous pairs ≤0.25s apart and ≤8m/s contribute to travel. Camera cuts, end changes and missing identity stop movement comparisons.",
            "limits": "Positions and distances are approximate, affected by box shape, jumping and court calibration. Court views can include time between points; they are not automatically verified rallies. Sampled approaches are positional entries, not confirmed volleys or attacking shots. No joint mechanics, winners, errors, contact timing, fitness or future potential is inferred."}


def coaching_from_broadcast(match, base):
    rows = []
    def add(key, title, status, finding, decision, reason, drill, goal, evidence, moments, limitation):
        rows.append({"id": key, "title": title, "status": status, "confidence": "moderate", "finding": finding,
                     "decision": decision, "reason": reason, "drill": drill, "next_session_goal": goal,
                     "evidence": evidence, "moments": moments, "limitation": limitation})
    depth = match["median_baseline_depth_m"]
    defend = match["zone_samples"]["defend"] / max(1, sum(match["zone_samples"].values()))
    add("court_position", "Baseline position & pressure", "practice",
        f"The typical position is {abs(depth):.1f}m {'behind' if depth >= 0 else 'inside'} the baseline; {defend:.0%} of near-half position samples are behind it.",
        "Look for chances to regain baseline depth after a deep defensive position." if depth >= 1 else "Keep a purposeful baseline position and step in when the incoming ball gives you time.",
        "Deep positioning can give time against pace, but can also leave space for short balls. Position alone does not establish why the player was deep.",
        "Use a deep feed followed by a shorter feed. Play the first with margin, recover and adjust forward for the second.",
        "Compare baseline depth in similar rally situations, together with the incoming ball.",
        [{"label": "Typical baseline depth", "value": abs(depth), "unit": "m"}, {"label": "Behind-baseline samples", "value": round(defend * 100), "unit": "%"}],
        [{"time": min(match["positions"], key=lambda p: abs(p["world"][1] - COURT_LENGTH - depth))["time"], "label": "Review baseline position"}],
        "This is court location, not proof of defensive intent, ball pressure or poor positioning.")
    recoveries = match["recoveries"]
    returned = sum(row["returned"] for row in recoveries)
    enough = len(recoveries) >= 3
    rate = returned / max(1, len(recoveries))
    add("court_recovery", "Recovery after wide movement", "work_on" if enough and rate < .6 else "maintain" if enough else "practice",
        f"{returned} of {len(recoveries)} complete wide-movement windows show at least 0.8m of return toward the court centre within 2s." if enough else "Few complete wide-to-recovery windows are present; the measured travel still shows where the player moved.",
        "Make the recovery direction part of every wide-ball practice repetition.",
        "The next movement matters after a wide reach. Returning toward centre is observable here; the best recovery position still depends on the opponent's options.",
        "Alternate wide and central feeds. Play with margin, then recover to cover the likely reply instead of stopping at the wide position.",
        "Review the highlighted wide movements through the opponent's next reply.",
        [{"label": "Return-to-centre windows", "value": returned, "unit": ""}, {"label": "Complete wide windows", "value": len(recoveries), "unit": ""}],
        [{"time": row["time"], "label": "Wide movement and recovery"} for row in sorted(recoveries, key=lambda r: r["returned"])[:3]],
        "A centreward move is not necessarily optimal tactical recovery. The 0.8m/2s rule is an experimental review screen.")
    activity = match["activity_fraction"]
    add("court_movement", "Movement, reach & adjustment", "practice",
        f"The central 80% of lateral positions spans {match['lateral_span_m']:.1f}m. About {activity:.0%} of continuous observed time exceeds the movement-activity screen.",
        "Use the travel windows to review the final adjustment and the next recovery, rather than judging the arm from a distant view.",
        "Court travel is readable in this broadcast even where individual joints are too small. A wide reach can be necessary and is not automatically a technique fault.",
        "Use controlled left/right feeds, shorten the final adjustments when time allows and continue into recovery.",
        "Inspect complete move–play–recover windows in the same footage; increase pace only while maintaining useful positioning.",
        [{"label": "Approximate sampled travel", "value": match["travel_m"], "unit": "m"}, {"label": "Lateral spread", "value": match["lateral_span_m"], "unit": "m"}],
        [{"time": row["time"], "label": "Travel burst to review"} for row in match["settling"][:3]],
        "This measures box-based court movement, not exact steps, reaction time, balance or physical energy.")
    add("playing_nature", "Playing pattern & forward entries", "practice",
        f"The sampled pattern is {'mainly deep baseline positioning' if defend >= .55 else 'a mixture of baseline and forward positions'}. {len(match['approaches'])} sustained entries inside the service line are visible in continuous windows.",
        "Review each forward entry alongside the incoming ball and available target.",
        "Forward position creates different options, but does not by itself prove a good attacking decision or a volley.",
        "Use short-ball approach feeds: move forward with time, choose a target and prepare to cover the reply.",
        "Compare the highlighted entries with the shot choice and result, without equating forward movement with a winner.",
        [{"label": "Sampled forward entries", "value": len(match["approaches"]), "unit": ""}],
        [{"time": row["time"], "label": "Forward entry"} for row in match["approaches"][:3]],
        "This is a positional playing pattern, not a psychological label or a complete attack/defence count.")
    stance = next(row for row in base["assessments"] if row["id"] == "stance")
    stance = {**stance, "finding": "This broadcast supports court-position analysis; fine ankle spacing and hitting stance are not resolved reliably.",
              "decision": "Use the movement and recovery findings above; do not force a stance change from this camera angle.",
              "drill": "Review the original rally around the highlighted movements, especially the transition into and out of the shot.",
              "next_session_goal": "Apply the movement decision that has supporting court evidence."}
    tactics = next(row for row in base["assessments"] if row["id"] == "tactics")
    tactics = {**tactics, "finding": "Court position is measured here. Incoming-ball pressure, shot placement, contact and point outcomes are not yet verified.",
               "decision": "Use the measured position and recovery windows alongside the situational guide; judge the shot choice in playback.",
               "reason": "The same deep or forward position can be appropriate or inappropriate depending on the ball and opponent."}
    order = {"work_on": 0, "practice": 1, "maintain": 2}
    return {**base, "version": BROADCAST_VERSION, "assessments": rows + [stance, tactics],
            "priorities": sorted(rows, key=lambda row: order[row["status"]])[:3],
            "movement_tendency": "Court-based lateral travel and baseline depth", "method": match["method"] + " " + match["limits"]}


def ratings_from_broadcast(match):
    rows = []
    seconds = match["continuous_seconds"]
    recoveries, settling = match["recoveries"], match["settling"]
    def add(key, title, value, kind, evidence, rubric, decision, limitation):
        rows.append({"id": key, "title": title, "score": round(max(0, min(10, value)), 1) if value is not None else None,
                     "kind": kind, "evidence": evidence, "rubric": rubric, "decision": decision, "limitation": limitation,
                     "coverage": match["court_coverage"], "status": "experimental" if value is not None else "not_enough_evidence"})
    quality = "training_quality_proxy"
    add("recovery", "Centreward recovery pattern", 10 * sum(r["returned"] for r in recoveries) / len(recoveries) if len(recoveries) >= 3 else None,
        quality, f"{sum(r['returned'] for r in recoveries)}/{len(recoveries)} complete wide-movement windows show a centreward return.",
        "10 × fraction of complete wide windows (|x|≥2.25m) with ≥0.8m return toward centre within 2s. Requires ≥3 windows.",
        "Review recovery direction after the widest movements and cover the likely reply.", "This screen does not establish optimal recovery against the opponent's next shot.")
    add("settling", "Movement settling", 10 * sum(r["settled"] for r in settling) / len(settling) if len(settling) >= 3 else None,
        "descriptive_index", f"{sum(r['settled'] for r in settling)}/{len(settling)} travel windows include a quieter position afterwards.",
        "10 × fraction of ≥0.3s travel bursts above 1.2m/s followed within 1.2s by ≥0.25s below 0.65m/s. Requires ≥3 complete windows.",
        "Inspect final adjustments when there is time to set; running shots can require continued movement.", "This is gross movement settling, not contact timing or a judgement that the feet should always stop.")
    descriptive = "descriptive_index"
    add("body_movement", "Court-movement activity", 10 * match["activity_fraction"] if seconds >= 5 else None, descriptive,
        f"{match['activity_fraction']:.0%} active time across {seconds:.1f}s of continuous observed movement.",
        "10 × fraction of continuous observed time with median court speed ≥0.7m/s. Requires ≥5 seconds. Describes activity; higher is not automatically better.",
        "Aim for purposeful travel, adjustment and recovery in the situations highlighted.", "Not a measurement of stamina, energy, effort or fitness.")
    add("coverage", "Lateral court use", 10 * match["lateral_span_m"] / SINGLES_WIDTH, descriptive,
        f"Central 80% of lateral positions spans {match['lateral_span_m']:.1f}m.",
        "min(10, 10 × 10th-to-90th-percentile lateral span /8.23m). Describes where the player was pulled, not coverage effectiveness.",
        "Review whether the recovery after wide travel covers the next likely ball.", "Wide travel can reflect incoming pressure; a larger span is not a higher skill grade.")
    zones = match["zone_seconds"] if sum(match["zone_seconds"].values()) >= 5 else match["zone_samples"]
    total = sum(zones.values())
    forward = sum(zones.get(z, 0) * weight for z, weight in [("finish", 1), ("attack", .7), ("neutral", .3)]) / max(.001, total)
    add("aggression", "Positional aggression", 10 * forward, descriptive,
        "Time-weighted forward position in continuous windows." if zones is match["zone_seconds"] else "Forward-position share of mapped snapshots.",
        "10 × weighted position share: FINISH=1, ATTACK=0.7, NEUTRAL=0.3, DEFEND=0. Describes position only.",
        "Advance when the incoming ball and available time create an opportunity.", "A deep defensive position may be the correct choice. This does not measure attacking success or intent.")
    score = rows[0]["score"] if seconds >= 10 else None
    return {"version": BROADCAST_VERSION, "title": "Experimental centreward-recovery index", "score": score,
            "scope": "Observed centreward recovery after wide movement. This is one movement pattern; it is not an overall gameplay or player-skill grade.",
            "rubric": "The supported centreward-recovery fraction, expressed out of ten, with ≥3 complete wide windows and ≥10 seconds of continuous positions. Descriptive activity and position indices are excluded.",
            "categories": rows, "supported_categories": sum(r["score"] is not None for r in rows),
            "notice": "Experimental court-movement rubrics. Higher descriptive activity, court use or forward positioning is not automatically better. No inference about talent, psychology, fitness or future potential."}
