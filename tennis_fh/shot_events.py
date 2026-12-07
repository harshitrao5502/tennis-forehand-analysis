"""Review hypotheses from observed ball turns and player/court context.

All automatic outcomes remain candidates. In particular, disappearance is not
a missed shot, and projecting an airborne ball does not establish a landing.
"""
import math

import numpy as np

from .court import COURT_LENGTH, NET_Y, SINGLES_WIDTH, project

OUTCOMES = {"net", "wide", "long", "unreturned", "in_play", "unknown"}
MISSES = {"net", "wide", "long", "unreturned"}
LABELS = {"net": "Possible shot into the net", "wide": "Possible wide shot", "long": "Possible long shot",
          "unreturned": "Possible unreturned ball", "in_play": "Possible rally continuation", "unknown": "Outcome not established"}


def angle(a, b):
    size = math.hypot(*a) * math.hypot(*b)
    return math.degrees(math.acos(max(-1, min(1, sum(x * y for x, y in zip(a, b)) / size)))) if size else 0


def box_distance(point, actor):
    if not actor:
        return float("inf")
    x0, y0, x1, y1 = actor["box"]
    h = max(1, y1 - y0)
    if point[1] > y1 - h * .12 or point[1] < y0 - h * .3:
        return float("inf")
    return math.hypot(max(x0 - point[0], 0, point[0] - x1), max(y0 - point[1], 0, point[1] - y1)) / h


def context_for_event(rows, time):
    samples = [r for r in rows if time - 1.5 <= r["time"] <= time and (r.get("target") or {}).get("world")]
    observations, factors = [], []
    if not samples:
        return {"observations": ["Selected-player court movement is unavailable around this moment."], "possible_factors": [],
                "cause_status": "not_established", "practice_cue": "Review the incoming ball and the shot together; this interval cannot establish a movement correction."}
    last = min(samples, key=lambda r: abs(r["time"] - time))
    x, y = last["target"]["world"]
    depth = y - COURT_LENGTH if y >= NET_Y else -y
    observations.append(f"The selected player is approximately {abs(depth):.1f}m {'behind' if depth >= 0 else 'inside'} their baseline near the highlight.")
    travel, seconds = 0, 0
    for a, b in zip(samples, samples[1:]):
        dt = b["time"] - a["time"]
        if not 0 < dt <= .25 or (a.get("court") or {}).get("segment") != (b.get("court") or {}).get("segment"):
            continue
        distance = math.dist(a["target"]["world"], b["target"]["world"])
        if distance / dt <= 8:
            travel += distance
            seconds += dt
    if seconds >= .4:
        observations.append(f"Approximate visible travel is {travel:.1f}m across {seconds:.1f}s of continuous position samples before this moment.")
        if travel / seconds > 1.2:
            factors.append("Movement pressure or final adjustment may be worth reviewing. Continued movement can also be appropriate for the incoming ball.")
    if abs(x) >= 2.5:
        observations.append("The player is in a wide court position.")
        factors.append("Wide-ball coverage and the previous recovery are possible review topics; the position does not prove poor footwork.")
    opponent = last.get("opponent")
    if opponent and opponent.get("world"):
        ox, oy = opponent["world"]
        observations.append(f"The opposing on-court player candidate is about {abs(ox):.1f}m from the centre line, {'nearer the net' if 6 < oy < COURT_LENGTH - 6 else 'toward a baseline'}.")
    return {"observations": observations, "possible_factors": factors, "cause_status": "not_established",
            "practice_cue": "Replay the incoming ball, final adjustment and next movement. If you confirm an error, use a similar controlled feed to test an adjustment; this video alone does not establish its cause."}


def _turns(rows):
    contacts, bounces, turns = [], [], []
    for index in range(2, len(rows) - 2):
        group = rows[index - 2:index + 3]
        if any(not r.get("ball") for r in group):
            continue
        if len({r["ball"]["segment"] for r in group}) != 1 or len({r.get("scene", 0) for r in group}) != 1:
            continue
        if any(not 0 < b["time"] - a["time"] <= .09 for a, b in zip(group, group[1:])):
            continue
        a, b, c = [group[i]["ball"] for i in [0, 2, 4]]
        incoming, outgoing = [b[k] - a[k] for k in ["x", "y"]], [c[k] - b[k] for k in ["x", "y"]]
        if min(math.hypot(*incoming), math.hypot(*outgoing)) < 3:
            continue
        turn = angle(incoming, outgoing)
        row = rows[index]
        if turn < 35:
            continue
        point = [b["x"], b["y"]]
        distances = sorted([(box_distance(point, row.get(key)), key) for key in ["target", "opponent"]])
        actor = distances[0][1] if distances[0][0] <= .45 and distances[1][0] - distances[0][0] >= .1 else None
        record = {"frame": row["frame"], "time": row["time"], "turn_deg": round(turn, 1), "point": point,
                  "actor": actor, "incoming": incoming, "outgoing": outgoing, "row": row}
        turns.append(record)
        if actor:
            if contacts and actor == contacts[-1]["actor"] and row["time"] - contacts[-1]["time"] < .35:
                if turn > contacts[-1]["turn_deg"]:
                    contacts[-1] = record
            else:
                contacts.append(record)
        elif incoming[1] > 2 and outgoing[1] < -2:
            court = row.get("court")
            world = None
            if court:
                try:
                    xy = project([point], np.linalg.inv(court["world_to_image"]))[0]
                    if np.isfinite(xy).all() and abs(xy[0]) <= 9 and -8 <= xy[1] <= COURT_LENGTH + 8:
                        world = [float(v) for v in xy]
                except np.linalg.LinAlgError:
                    pass
            record = {**record, "world_if_bounce": world}
            if not bounces or row["time"] - bounces[-1]["time"] >= .2:
                bounces.append(record)
    return contacts, bounces, turns


def build_events(rows):
    contacts, bounces, turns = _turns(rows)
    events = []

    def add(row, outcome, evidence, ambiguity, launch=None):
        time = row["time"]
        context = context_for_event(rows, (launch or row)["time"])
        events.append({"id": f"shot_{row['frame']}_{outcome}", "time": time, "frame": row["frame"],
            "start_s": max(rows[0]["time"], (launch or row)["time"] - 1.5), "end_s": min(rows[-1]["time"], time + 1),
            "title": LABELS[outcome], "suggested_outcome": outcome, "actor": "selected", "status": "candidate",
            "evidence": evidence, "ambiguity": ambiguity, "review_status": "unreviewed", **context})

    for hit in [r for r in contacts if r["actor"] == "target"]:
        end = min(rows[-1]["time"], hit["time"] + 4)
        following = next((r for r in contacts if r["time"] > hit["time"] + .15
                          and r["row"].get("scene") == hit["row"].get("scene")
                          and r["row"]["ball"]["segment"] == hit["row"]["ball"]["segment"]), None)
        if following:
            end = min(end, following["time"])
        target = hit["row"].get("target") or {}
        position = target.get("world")
        found = False
        if position:
            near = position[1] >= NET_Y
            for bounce in bounces:
                if not hit["time"] + .12 < bounce["time"] < end or bounce["row"].get("scene") != hit["row"].get("scene") or bounce["row"]["ball"]["segment"] != hit["row"]["ball"]["segment"]:
                    continue
                p = bounce["world_if_bounce"]
                if p is None or (p[1] < NET_Y) != near:
                    continue
                outcome = "wide" if abs(p[0]) > SINGLES_WIDTH / 2 + .35 else "long" if p[1] < -.35 or p[1] > COURT_LENGTH + .35 else None
                if outcome:
                    add(bounce, outcome, ["A ball-direction change occurs close to the selected player before this flight.",
                        "A later downward-to-upward image-path turn is a possible bounce.",
                        f"If it is a ground bounce, its estimated position is outside the {'sideline' if outcome == 'wide' else 'baseline'} by more than the review margin."],
                        "The bounce and hit are candidates. An airborne turn or a tracking error can invalidate this outcome; this is not an automatic line call.", hit)
                    found = True
                    break
        if found:
            continue
        for turn in turns:
            if not hit["time"] + .12 < turn["time"] < end or turn["actor"] or not turn["row"].get("court") or turn["row"].get("scene") != hit["row"].get("scene") or turn["row"]["ball"]["segment"] != hit["row"]["ball"]["segment"]:
                continue
            court = turn["row"]["court"]
            line = project([[-5.485, NET_Y], [5.485, NET_Y]], court["world_to_image"])
            v, p = line[1] - line[0], np.array(turn["point"]) - line[0]
            distance = abs(v[0] * p[1] - v[1] * p[0]) / max(1, float(np.linalg.norm(v)))
            baseline = project([[0, 0], [0, COURT_LENGTH]], court["world_to_image"])
            corridor = max(10, abs(baseline[1, 1] - baseline[0, 1]) * .22)
            if position and distance <= corridor and turn["incoming"][1] * turn["outgoing"][1] < 0:
                add(turn, "net", ["A possible selected-player hit precedes this trajectory.",
                    "The observed ball path changes direction near the projected net corridor without a detected opponent hit."],
                    "Net interaction is unverified. A bounce, occlusion or perspective can produce a similar image path.", hit)
                found = True
                break
        if not found and not (following and following["actor"] == "opponent"):
            add(hit, "unknown", ["Ball motion changes direction near the selected player's strike region."],
                "The subsequent landing or net interaction is not established. A lost ball track or the end of this clip is not counted as a miss.")

    for first, second in zip(bounces, bounces[1:]):
        p, q = first["world_if_bounce"], second["world_if_bounce"]
        if not p or not q or not .25 < second["time"] - first["time"] < 3:
            continue
        target = (first["row"].get("target") or {}).get("world")
        previous = next((r for r in reversed(contacts) if r["time"] < first["time"]), None)
        if target is None or previous is None or previous["actor"] != "opponent":
            continue
        if any(r["actor"] == "target" and first["time"] <= r["time"] <= second["time"] for r in contacts):
            continue
        if len({r["row"].get("scene") for r in [previous, first, second]}) != 1 or len({r["row"]["ball"]["segment"] for r in [previous, first, second]}) != 1:
            continue
        side = target[1] >= NET_Y
        if abs(p[0]) < SINGLES_WIDTH / 2 - .3 and .3 < p[1] < COURT_LENGTH - .3 and (p[1] >= NET_Y) == side and (q[1] >= NET_Y) == side:
            add(second, "unreturned", ["A possible opponent hit is followed by two possible bounces on the selected player's side.",
                "No selected-player hit was detected between these bounce candidates."],
                "Missed detections can hide a return. Both bounces and the actor association need review.", first)
    if not events:
        row = rows[len(rows) // 2]
        add(row, "unknown", ["This window was inspected for ball motion, player positions and trajectory turns."],
            "No sufficiently supported missed-shot hypothesis was found. This does not establish zero misses; mark a visible outcome manually if needed.")
    events = sorted(events, key=lambda r: r["time"])[:40]
    return {"events": events, "contacts": [{k: v for k, v in r.items() if k != "row"} for r in contacts],
            "bounce_candidates": [{k: v for k, v in r.items() if k != "row"} for r in bounces]}
