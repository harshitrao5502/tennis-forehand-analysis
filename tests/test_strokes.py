import copy

import pytest

from tennis_fh.strokes import STROKE_TYPES, build_stroke_report


def rally(kind='forehand', near=True, bounce=True, opponent=True):
    world = [0, 22 if near else 2]
    point = [245 if kind == 'forehand' else 155, 180]
    if not near:
        point[0] = 400 - point[0]
    if kind == 'volley':
        world[1], point = 15, [245, 170]
    if kind == 'smash':
        point = [235, 100]
    rows = [{'frame': i, 'time': i / 25, 'scene': 0,
             'court': {'world_to_image': [[10, 0, 200], [0, 10, 0], [0, 0, 1]]},
             'target': {'box': [170, 120, 230, 240], 'world': world},
             'ball': {'x': point[0], 'y': point[1], 'segment': 1}} for i in range(21)]
    contacts = ([{'frame': 0, 'time': 0, 'actor': 'opponent'}] if opponent else []) + [
        {'frame': 20, 'time': .8, 'actor': 'target', 'point': point, 'incoming': [0, 5]}]
    bounces = [{'frame': 5, 'time': .2, 'world_if_bounce': [0, world[1]]}] if bounce else []
    return {'frames': rows, 'contacts': contacts, 'bounce_candidates': bounces, 'fps': 25}


@pytest.mark.parametrize('kind', STROKE_TYPES)
def test_four_mutually_exclusive_estimates_require_incoming_evidence(kind):
    source = rally(kind, bounce=kind in {'forehand', 'backhand'})
    original = copy.deepcopy(source)
    result = build_stroke_report(source, 'right')
    assert result['estimated_counts'][kind] == 1
    assert sum(result['estimated_counts'].values()) == 1
    assert sum(result['reviewed_counts'].values()) == 0
    assert source == original


def test_handedness_and_end_changes_reverse_the_contact_side_consistently():
    for near in [True, False]:
        source = rally('forehand', near=near)
        assert build_stroke_report(source, 'right')['estimated_counts']['forehand'] == 1
        assert build_stroke_report(source, 'left')['estimated_counts']['backhand'] == 1
        assert build_stroke_report(source, 'unknown')['unclassified_candidates'] == 1


def test_net_position_alone_and_isolated_overhead_do_not_establish_volley_or_smash():
    assert build_stroke_report(rally('volley', bounce=False, opponent=False), 'right')['unclassified_candidates'] == 1
    assert build_stroke_report(rally('smash', bounce=False, opponent=False), 'right')['unclassified_candidates'] == 1
    source = rally('forehand')
    for row in source['frames']:
        row['target']['world'][1] = 15
    source['bounce_candidates'][0]['world_if_bounce'][1] = 15
    result = build_stroke_report(source, 'right')
    assert result['estimated_counts']['forehand'] == 1 and result['estimated_counts']['volley'] == 0


@pytest.mark.parametrize('break_kind', ['missing_ball', 'scene_cut', 'different_ball'])
def test_missing_or_unrelated_flights_do_not_produce_stroke_counts(break_kind):
    source = rally('forehand')
    for row in source['frames'][10:]:
        if break_kind == 'missing_ball':
            row['ball'] = None
        elif break_kind == 'scene_cut':
            row['scene'] = 1
        else:
            row['ball']['segment'] = 2
    result = build_stroke_report(source, 'right')
    assert not any(result['estimated_counts'].values())
    assert result['unclassified_candidates'] == 1


def test_unclear_side_and_no_ground_bounce_remain_unclassified():
    source = rally('forehand', bounce=False)
    assert build_stroke_report(source, 'right')['unclassified_candidates'] == 1
    source = rally('forehand')
    source['contacts'][-1]['point'][0] = 200
    assert build_stroke_report(source, 'right')['unclassified_candidates'] == 1


def test_reviewed_corrections_are_not_added_to_initial_estimates_or_counted_twice():
    source = rally('forehand')
    reviews = {'stroke_20': {'status': 'confirmed', 'stroke_type': 'backhand'},
               'manual_1': {'manual': True, 'time': 1.5, 'status': 'confirmed', 'stroke_type': 'volley'}}
    result = build_stroke_report(source, 'right', reviews)
    assert result['estimated_counts']['forehand'] == 1
    assert result['reviewed_counts'] == {'forehand': 0, 'backhand': 1, 'volley': 1, 'smash': 0}
    reviews['stroke_20']['status'] = 'rejected'
    assert build_stroke_report(source, 'right', reviews)['reviewed_counts']['backhand'] == 0
    # Opponent contact never creates a selected-player stroke card.
    assert len(result['strokes']) == 2
