import numpy as np

from tennis_fh.tracking import IouTracker


def test_ids_stable_and_survive_short_miss():
    tr = IouTracker(max_age_frames=5)
    ids = []
    for i in range(20):
        a = [10 + 2 * i, 10, 50 + 2 * i, 100]
        b = [200, 10 + i, 230, 80 + i]
        boxes = np.array([a, b] if i not in (8, 9, 10) else [b], np.float32)
        ids.append(tr.update(boxes, i))
    assert ids[0] == [1, 2]
    assert all(x[-1] == 2 for x in ids)
    assert ids[11][0] == 1


def test_new_id_after_max_age():
    tr = IouTracker(max_age_frames=2)
    tr.update(np.array([[0, 0, 10, 20]], np.float32), 0)
    assert tr.update(np.array([[0, 0, 10, 20]], np.float32), 10) == [2]
