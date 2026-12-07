import copy
import math

import numpy as np
import pytest

from tennis_fh.identity import clothing_descriptor
from tennis_fh.keypoints import HALPE26_NAMES
from tennis_fh.stroke_scan import recover_targets, swing_candidates


def sequence(kind='forehand', hand='right', translating=False):
    rows = []
    for i in range(31):
        wave = math.sin(i / 30 * 4 * math.pi)
        shift = i * 3 if translating else 0
        points = [[0, 0, 0] for _ in HALPE26_NAMES]
        positions = {'left_shoulder': [40, 30], 'right_shoulder': [60, 30], 'head': [50, 20]}
        sign = 1 if kind != 'backhand' else -1
        if hand == 'left': sign *= -1
        positions[hand + '_wrist'] = [50 + sign * (35 + (0 if translating else 25 * wave)), 5 if kind == 'serve' else 55]
        positions[hand + '_elbow'] = [50 + sign * (13 + (0 if translating else 10 * wave)), 10 if kind == 'serve' else 45]
        for name, p in positions.items():
            points[HALPE26_NAMES.index(name)] = [p[0] + shift, p[1], .9]
        rows.append({'frame': i * 3, 'time': i / 10, 'scene': 0, 'keypoints': points,
                     'target': {'box': [shift, 0, 100 + shift, 100], 'world': [0, 23]}})
    return rows


@pytest.mark.parametrize('hand', ['right', 'left'])
@pytest.mark.parametrize('kind', ['forehand', 'backhand'])
def test_anatomical_preparation_side_supports_either_playing_hand(kind, hand):
    result, usable = swing_candidates(sequence(kind, hand), hand)
    assert usable == 31 and result
    assert all(s['suggested_type'] == kind for s in result)
    assert all(s['origin'] == 'pose_swing_candidate' for s in result)


def test_body_translation_without_relative_arm_motion_is_not_a_stroke():
    result, usable = swing_candidates(sequence(translating=True), 'right')
    assert usable == 31 and result == []


def test_overhead_serve_is_not_forced_into_smash_count():
    result, _ = swing_candidates(sequence('serve'), 'right')
    assert result and all(s['suggested_type'] == 'unknown' for s in result)


def test_cuts_gaps_and_unreliable_wrists_do_not_invent_swings():
    for reason in ['confidence', 'cuts', 'gaps']:
        rows = sequence()
        for i, row in enumerate(rows):
            if reason == 'confidence': row['keypoints'][HALPE26_NAMES.index('right_wrist')][2] = .2
            if reason == 'cuts': row['scene'] = i
            if reason == 'gaps': row['time'] = i * .5
        assert swing_candidates(rows, 'right')[0] == []


def test_image_continuity_recovers_identity_without_a_court_but_ambiguous_people_abstain():
    frame = np.full((130, 130, 3), (25, 25, 210), np.uint8)
    descriptor = clothing_descriptor(frame, [10, 10, 50, 120])
    anchor = {'box': [10, 10, 50, 120], 'descriptor': descriptor, 'track_id': 1}
    source = [{'time': 0, 'scene': 0, 'target': anchor, 'people': [anchor]},
              {'time': .1, 'scene': 0, 'target': None, 'people': [{**anchor, 'box': [12, 10, 52, 120]}]}]
    rows = copy.deepcopy(source)
    assert recover_targets(rows, []) == 1
    assert rows[1]['target']['origin'] == 'appearance_and_image_continuity'
    rows = copy.deepcopy(source)
    rows[1]['people'].append({**anchor, 'box': [14, 10, 54, 120], 'track_id': 2})
    assert recover_targets(rows, []) == 0 and rows[1]['target'] is None
