"""Decision-oriented training recommendations with explicit evidence boundaries."""

import statistics
from bisect import bisect_left, bisect_right

from .movement import quantile

REFERENCES = [
    {"title": "LTA: Footwork, adjustment steps and recovery", "url": "https://www.lta.org.uk/play/tennis-tips-and-techniques/improve-your-tennis-footwork-on-court-with-these-simple-tips/"},
    {"title": "LTA: Ready position, court coverage and rally consistency", "url": "https://www.lta.org.uk/play/tennis-tips-and-techniques/how-to-play-better-tennis-rallies/"},
    {"title": "USTA: Forehand fundamentals and game planning", "url": "https://www.usta.com/en/home/improve/tips-and-instruction/national/learning-the-basics--forehand.html"},
]


def build_coaching(movement, frame_count, camera_view):
    body = movement["body"]
    velocities = movement["velocities"]
    quiet = movement["quiet_base"]
    events = movement["arm_events"]
    coverage = len(body) / max(1, frame_count)
    enough_feet = len(velocities) >= 12 and coverage >= .25
    assessments = []

    def add(identifier, title, status, finding, decision, reason, drill, goal, evidence=None, times=None, limitation=""):
        row = {"id": identifier, "title": title, "status": status,
               "confidence": "moderate" if status in {"work_on", "maintain", "practice"} else "limited",
               "finding": finding, "decision": decision, "reason": reason,
               "drill": drill, "next_session_goal": goal, "evidence": evidence or [],
               "moments": times or [], "limitation": limitation}
        assessments.append(row)
        return row

    if coverage < .25:
        add("visibility", "Make the feet and torso readable first", "capture_first",
            f"The full set of joints needed for footwork is usable in {len(body)} of {frame_count} frames.",
            "Re-record a closer, steady full-body clip before changing your stance or movement technique.",
            "A training decision about footwork needs visible feet, hips and shoulders. Missing or tiny joints can look like movement mistakes.",
            "Record one short rally with both feet visible throughout, then check the annotated playback before starting a longer session.",
            "Get a clip with the target's hands and feet visible through the complete movement.",
            [{"label": "Usable full-body frames", "value": len(body), "unit": ""}],
            limitation="This is a recording decision, not a judgement of the player's technique.")

    frontal = camera_view in {"baseline", "front"}
    narrow = [row for row in quiet if row["width"] < .1]
    narrow_fraction = len(narrow) / max(1, len(quiet))
    if frontal and len(quiet) >= 12 and enough_feet:
        typical = quantile([row["width"] for row in quiet], .5)
        persistent_narrow = narrow_fraction >= .65
        status = "work_on" if persistent_narrow else "maintain" if narrow_fraction < .35 else "practice"
        selected = narrow if persistent_narrow else quiet
        sample = selected[len(selected) // 2]
        add("stance", "Stance & ready base", status,
            f"Feet appear close together in {len(narrow)} of {len(quiet)} comparable low-motion frames. Typical sideways spacing is {typical:.2f} target-body heights.",
            "Build a repeatable ready base before adding shot speed." if persistent_narrow else
            "Keep a deliberate ready-base reset between efforts; choose your hitting stance to suit the ball and time available.",
            "A ready base should allow the next movement. The visible foot-spacing pattern is more useful here than one extreme knee angle.",
            "Shadow a forehand, return to ready position, then react to a partner's left/right signal. Repeat at a controlled pace with both feet visible.",
            "Complete 2 sets of 8 controlled move–set–swing–reset repetitions; compare the reset positions in the next recording.",
            [{"label": "Low-motion frames with close feet", "value": len(narrow), "unit": ""},
             {"label": "Low-motion frames assessed", "value": len(quiet), "unit": ""}],
            [{"time": sample["time"], "label": "Ready-base evidence"}],
            "This is projected ready-position spacing. Open, semi-open or neutral stance at a confirmed hit is not classified; 0.10 body heights is a screening heuristic, not an ideal stance width.")
    else:
        add("stance", "Stance & ready base", "limited",
            "There are too few comparable quiet foot positions, or the camera view does not support a sideways-spacing judgement.",
            "Use a balanced move–set–swing–reset routine; obtain a clear baseline/front view before changing stance width.",
            "Side-on views and moving feet can make a perfectly usable stance look narrow in the image.",
            "Record 8 controlled shadow strokes from a steady baseline view, including the ready position before and after each stroke.",
            "Capture both ankles and the torso during the ready-position resets.",
            limitation="The report cannot declare an open/closed stance good or bad without shot and court context.")

    moving_events = [event for event in events if event["foot_repositioning"]]
    if enough_feet and len(events) >= 3:
        fraction = len(moving_events) / len(events)
        work_on = fraction >= .5
        times = (moving_events if work_on else events)[:3]
        add("agility", "Footwork & agility", "work_on" if work_on else "maintain",
            f"Rapid foot repositioning overlaps {len(moving_events)} of {len(events)} candidate arm-movement bursts.",
            "Prioritize final adjustment steps and a controlled base before increasing pace." if work_on else
            "Keep the move–set sequence while gradually varying the direction of controlled feeds.",
            "Overlapping foot and arm activity is a useful coordination flag for practice. Running strokes can also require it, so these events are not automatically mistakes.",
            "Use easy alternating feeds: travel to the ball, shorten the final steps, play the shot, then recover. Keep the pace low enough to repeat the full sequence.",
            "Record 10 controlled feeds and check whether you can complete the movement-and-reset pattern consistently before making them faster.",
            [{"label": "Arm bursts with rapid foot changes", "value": len(moving_events), "unit": ""},
             {"label": "Candidate arm bursts", "value": len(events), "unit": ""}],
            [{"time": event["time"], "label": "Foot and arm activity overlap" if event["foot_repositioning"] else "Arm-movement window"} for event in times],
            "These are arm-motion candidates, not verified strokes or contacts. Relative foot movement is not court speed, reaction time, or a validated agility score.")
    else:
        add("agility", "Footwork & agility", "limited",
            f"Only {len(events)} candidate arm-movement bursts have enough accompanying foot evidence.",
            "Practise movement and adjustment steps with controlled feeds; collect several complete strokes before judging agility.",
            "A single fast movement or a few missing ankle estimates cannot establish court agility.",
            "Use a short fan-style footwork drill: move from a central starting position to marked locations and return facing the net. Record the whole sequence.",
            "Capture at least several complete move–play–recover sequences from one stable view.",
            limitation="No conclusion about being slow, fit, tired or agile is drawn from insufficient movement windows.")

    resets = []
    quiet_times = [row["time"] for row in quiet]
    for event in events:
        for candidate in quiet[bisect_left(quiet_times, event["time"] + .15):bisect_right(quiet_times, event["time"] + 1.5)]:
            delay = candidate["time"] - event["time"]
            if not .15 <= delay <= 1.5:
                continue
            # Require a short visible interval rather than one stationary frame.
            following = quiet[bisect_left(quiet_times, candidate["time"]):bisect_right(quiet_times, candidate["time"] + .25)]
            if len(following) >= 3 and following[-1]["time"] - following[0]["time"] >= .15:
                resets.append({"time": candidate["time"], "delay": delay})
                break
    if enough_feet and len(events) >= 3:
        reset_text = (f"A sustained quiet-base window follows {len(resets)} of {len(events)} arm bursts; the median observed delay is {statistics.median(row['delay'] for row in resets):.2f}s."
                      if resets else "No sustained quiet-base reset was measurable in the 1.5s windows after the detected arm bursts.")
        add("recovery", "Recovery & readiness", "practice",
            reset_text,
            "Make recovery part of every practice repetition, rather than ending the repetition at the swing.",
            "Preparing for the next ball is a distinct movement task. A quiet foot position alone does not show that you covered the opponent's reply.",
            "During a cooperative rally, say 'play–recover–ready' and regain a position covering the likely reply before the next feed. Use a partner or coach to check the position.",
            "Complete a controlled rally where every shot includes a deliberate recovery and ready-position reset.",
            [{"label": "Observed quiet-base resets", "value": len(resets), "unit": ""},
             {"label": "Arm bursts checked", "value": len(events), "unit": ""}],
            [{"time": row["time"], "label": "Observed quiet-base reset"} for row in resets[:3]],
            "This is time after arm motion, not time after confirmed ball contact. It does not measure split-step timing, optimal court position or recovery before the opponent hits.")
    else:
        add("recovery", "Recovery & readiness", "limited",
            "There are too few complete movement windows to establish a repeated recovery pattern.",
            "Include the return to ready position in your practice and in the recording.",
            "Clips ending at the swing cannot show what happens before the next ball.",
            "Film a cooperative rally without cutting between shots, including the opponent and both players' recovery.",
            "Keep complete move–play–recover sequences in the next clip.",
            limitation="A missing measured reset is not proof of poor recovery.")

    active = movement["active_feet_fraction"]
    tendency = ("Frequent relative foot repositioning" if active >= .6 else "Mostly quiet relative foot positions" if active <= .2 else
                "A mixture of quiet feet and active repositioning") if enough_feet else "Not enough comparable foot evidence"
    add("playing_nature", "Playing tendencies", "context_needed",
        f"Movement tendency in this clip: {tendency.lower()}.",
        "Develop a tactical style from complete-point evidence and repeated outcomes; keep this clip's movement pattern as a separate observation.",
        "Active feet do not establish attacking intent, and quiet feet do not establish defensive play. Tactical identity needs ball direction, court position and point outcomes.",
        "Keep a point log for your next practice set: mark the situation as attack, neutral or defend, the shot choice, and how the point ended. Review the repeated patterns with a coach.",
        "Collect complete points showing both players and the ball before assigning a tactical style.",
        [{"label": "Observed foot-movement pattern", "value": tendency, "unit": ""}],
        limitation="Aggressive baseliner, counterpuncher, serve-and-volley style, psychological traits and future potential are not inferred from pose alone.")
    add("tactics", "Defence & attacking decisions", "context_needed",
        "The available body-pose evidence does not establish incoming-ball pressure, shot placement, opponent recovery or point outcomes.",
        "Use the situational decision guide below during practice; do not treat this report as a verdict that your defence or attack is good or bad.",
        "A tactical judgement needs the situation and outcome of the shot. The current report has no verified ball/court event model.",
        "Play a controlled situation drill: one feed with time, one neutral rally ball, and one feed that pulls you wide. State the intended decision before playing each situation.",
        "Record the full point from the opponent's shot through the outcome, with the ball and court visible.",
        limitation="No attack/defence counts, winner/error counts or tactical success percentages are manufactured from body movement.")

    order = {"capture_first": 0, "work_on": 1, "practice": 2, "maintain": 3, "limited": 4, "context_needed": 5}
    supported = [row for row in assessments if row["status"] in {"capture_first", "work_on", "practice", "maintain"}]
    priorities = sorted(supported, key=lambda row: order[row["status"]])[:3]
    if not priorities:
        priorities = [assessments[0]]
    for assessment in assessments:
        if assessment["id"] == "stance":
            assessment["situational_choice"] = "With time to set, practise a side-on/neutral setup. When rushed or pulled wide, practise an open stance and recovery. The right choice depends on the ball and available time."
    return {
        "version": "decisions-0.2.0", "assessments": assessments, "priorities": priorities,
        "movement_tendency": tendency, "tactical_style": {"status": "not_assessed", "value": None},
        "game_plan": [
            {"situation": "Under pressure, pulled wide, or late", "category": "Defend",
             "decision": "Choose a controlled recovery ball with margin and recover to cover the reply.",
             "reason": "Buy time to regain a usable position; avoid forcing an attack from a rushed position."},
            {"situation": "Neither player has a clear advantage", "category": "Build",
             "decision": "Choose a repeatable target with margin, maintain rally depth, and prepare for the next ball.",
             "reason": "Build a playable opportunity before increasing risk."},
            {"situation": "A genuinely short ball, time to set, and an open target", "category": "Attack",
             "decision": "Move into position, choose the available target, and follow the shot with recovery or an appropriate approach.",
             "reason": "Use a real positional opportunity instead of equating a harder swing with a better decision."},
        ],
        "game_plan_scope": "General coaching scenarios, not automatically detected events in this video.",
        "references": REFERENCES,
        "method": "Training priorities use screened 2D pose sequences, relative foot motion, and candidate arm-motion windows. Screening thresholds are transparent engineering heuristics, not validated biomechanics or performance ratings. No ball, racket, court calibration or point outcomes are inferred.",
    }
