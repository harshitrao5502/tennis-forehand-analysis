"""Four mutually exclusive, reviewable stroke estimates from saved rally evidence.

These are explicit geometry/trajectory rules, not a trained stroke classifier.
A contact candidate is not a confirmed hit. No new model inference is used.
"""
import math

import numpy as np

from .court import NET_Y, project

STROKE_TYPES = ("forehand", "backhand", "volley", "smash")
STROKE_NAMES = {"forehand": "Forehands", "backhand": "Backhands", "volley": "Volleys", "smash": "Smashes"}
STROKE_VERSION = "strokes-0.2"


def _same_flight(a, b):
    return (a.get("ball") and b.get("ball") and a.get("scene") == b.get("scene")
            and a["ball"]["segment"] == b["ball"]["segment"])


def _continuous(rows, first, last):
    path = [r for r in rows if first["frame"] <= r["frame"] <= last["frame"]]
    return (len(path) >= 5 and last["time"] - first["time"] >= .16
            and all(_same_flight(first, r) for r in path)
            and all(b["frame"] == a["frame"] + 1 and 0 < b["time"] - a["time"] <= .09
                    for a, b in zip(path, path[1:])))


def classify_contact(contact, rows, by_frame, contacts, bounces, handedness):
    """Abstain when bounce, rally context, court or side evidence is missing."""
    evidence = ["A ball-path turn near the selected player proposes a contact; contact is unverified."]

    def answer(kind, reason):
        return {"suggested_type": kind, "evidence": evidence, "reason": reason}

    row = by_frame.get(contact.get("frame"))
    target = (row or {}).get("target") or {}
    if not row or not row.get("ball") or not target.get("world") or not row.get("court"):
        return answer("unknown", "Court position and visible ball evidence are needed to estimate the stroke.")
    box, world = target["box"], target["world"]
    height = box[3] - box[1]
    if height < 24:
        return answer("unknown", "The player is too small to distinguish the contact side.")
    point = contact["point"]
    near = world[1] >= NET_Y
    previous = next((c for c in reversed(contacts) if c["time"] < contact["time"] - .15), None)
    prior = by_frame.get(previous["frame"]) if previous else None
    incoming = bool(previous and previous["actor"] == "opponent" and prior
                    and .2 <= row["time"] - prior["time"] <= 3
                    and _continuous(rows, prior, row))
    landing = None
    for bounce in reversed(bounces):
        p = bounce.get("world_if_bounce")
        source = by_frame.get(bounce["frame"])
        if (p and source and .12 <= row["time"] - source["time"] <= 2
                and (p[1] >= NET_Y) == near and _continuous(rows, source, row)):
            # Do not join a previous shot's bounce across a later contact.
            if not previous or source["time"] > previous["time"]:
                landing = bounce
                break
    if incoming:
        evidence.append("The incoming flight is continuously observed from a possible opponent hit.")
    # An above-head rally contact can suggest an overhead; require incoming
    # opponent context so an isolated serve/toss is not labelled a smash.
    if point[1] < box[1] - .03 * height:
        if incoming and not landing and contact.get("incoming", [0, 0])[1] > 2:
            evidence.append("The proposed contact is above the player's box as the incoming ball descends in the image.")
            return answer("smash", "Overhead rally-contact estimate. Racket contact and stroke mechanics need replay review.")
        return answer("unknown", "An overhead position alone cannot distinguish a smash, serve or tracking error.")
    if (incoming and not landing and abs(world[1] - NET_Y) <= 4
            and point[1] <= box[1] + .65 * height):
        evidence.extend(["The player is within approximately 4m of the net with an elevated proposed contact.",
                         "No bounce candidate occurs in the continuously observed incoming flight."])
        return answer("volley", "Volley estimate only: a missed bounce or half-volley can invalidate it. Net position alone is insufficient.")
    if not landing:
        return answer("unknown", "A same-flight incoming bounce was not established, so a groundstroke is not assumed.")
    evidence.append(f"A possible incoming bounce on the player's side occurs at {landing['time']:.2f}s.")
    if handedness not in {"left", "right"}:
        return answer("unknown", "Confirm the player's playing hand to distinguish forehand from backhand.")
    if not box[1] + .1 * height <= point[1] <= box[1] + .88 * height:
        return answer("unknown", "The proposed contact height is ambiguous for a forehand/backhand estimate.")
    matrix = row["court"].get("world_to_image")
    if matrix is None:
        return answer("unknown", "The court direction is unavailable.")
    lateral = project([[world[0] - .5, world[1]], [world[0] + .5, world[1]]], matrix)
    axis = lateral[1] - lateral[0]
    size = float(np.linalg.norm(axis))
    if not math.isfinite(size) or size < 2:
        return answer("unknown", "The camera does not separate the player's two court sides clearly.")
    offset = float(np.dot(np.array(point) - [(box[0] + box[2]) / 2, box[1] + .45 * height], axis / size)) / height
    if abs(offset) < .12:
        return answer("unknown", "The ball is too close to the body centre to distinguish the contact side.")
    hitting_side = offset * (1 if near else -1) * (1 if handedness == "right" else -1)
    kind = "forehand" if hitting_side > 0 else "backhand"
    evidence.append(f"The ball is on the {'playing-hand' if hitting_side > 0 else 'opposite'} side, using the {handedness} hand and current court end.")
    return answer(kind, "Court-side estimate after a possible bounce. Body rotation, reaching across the body, mirrored footage and tracking errors can invalidate it.")


def build_stroke_report(analysis, handedness="unknown", reviews=None):
    """Derive estimates and apply human labels without altering saved evidence."""
    rows = analysis.get("frames", [])
    by_frame = {r["frame"]: r for r in rows}
    contacts = sorted(analysis.get("contacts", []), key=lambda c: c["time"])
    bounces = sorted(analysis.get("bounce_candidates", []), key=lambda b: b["time"])
    strokes = []
    for contact in contacts:
        if contact.get("actor") != "target":
            continue
        strokes.append({"id": f"stroke_{contact['frame']}", "time": contact["time"], "frame": contact["frame"],
                        "origin": "contact_candidate", **classify_contact(contact, rows, by_frame, contacts, bounces, handedness)})
    for candidate in analysis.get("pose_swing_candidates", []):
        if not any(abs(s["time"] - candidate["time"]) <= .4 for s in strokes):
            strokes.append(dict(candidate))
    reviews = reviews or {}
    for key, review in reviews.items():
        if review.get("manual"):
            strokes.append({"id": key, "time": review["time"], "frame": round(review["time"] * analysis["fps"]),
                            "origin": "manual", "suggested_type": "unknown", "evidence": ["Shot marked by you in replay."],
                            "reason": "A human observation; this stroke was not automatically detected."})
    for stroke in strokes:
        review = reviews.get(stroke["id"], {})
        stroke.update(review_status=review.get("status", "unreviewed"), reviewed_type=review.get("stroke_type"),
                      review_note=review.get("note", ""))
    strokes.sort(key=lambda s: s["time"])
    return {"schema_version": STROKE_VERSION, "handedness": handedness, "strokes": strokes,
            "estimated_counts": {kind: sum(s["origin"] != "manual" and s["suggested_type"] == kind for s in strokes) for kind in STROKE_TYPES},
            "reviewed_counts": {kind: sum(s["review_status"] == "confirmed" and s["reviewed_type"] == kind for s in strokes) for kind in STROKE_TYPES},
            "unclassified_candidates": sum(s["origin"] != "manual" and s["suggested_type"] == "unknown" and s["review_status"] == "unreviewed" for s in strokes),
            "scope": ("Selected player only across the continuous movement windows in this analysis. Estimates count stroke-like movements, not verified ball contacts or complete match totals. " if analysis.get("schema_version", "").startswith("stroke-scan") else "Selected player only, inside this analysed rally. Estimates count proposed contacts, not verified strokes or whole-match totals. ") + "Each shot belongs to one of the four categories: forehand/backhand groundstroke, volley (either side), or overhead smash. Serves and unclear shots are not forced into these categories.",
            "method": ("Automatic pose-based overview: continuous wrist/elbow movement and anatomical preparation side suggest stroke-like actions. Court depth can suggest compact volleys; isolated overhead actions remain unclassified because they can be serves. Ball/racket contact and bounces are not verified. These are unvalidated movement estimates, not confirmed shot totals. " if analysis.get("schema_version", "").startswith("stroke-scan") else "Experimental court/contact rules use playing hand, current court end, ball location and observed incoming bounce/flight cues. Missing incoming evidence remains unclassified. ") + "This is not a trained or accuracy-validated stroke classifier. Confirmed counts come only from your replay reviews."}
