import numpy as np

from .geometry import center, height, iou


class Track:
    def __init__(self, track_id, box, frame_index):
        self.track_id = track_id
        self.box = np.asarray(box, dtype=np.float32)
        self.velocity = np.zeros(4, np.float32)
        self.last_frame = frame_index
        self.first_frame = frame_index
        self.hits = 1

    def predict(self, frame_index):
        gap = frame_index - self.last_frame
        return self.box + self.velocity * gap

    def update(self, box, frame_index):
        box = np.asarray(box, dtype=np.float32)
        gap = max(1, frame_index - self.last_frame)
        self.velocity = 0.5 * self.velocity + 0.5 * (box - self.box) / gap
        self.box = box
        self.last_frame = frame_index
        self.hits += 1


class IouTracker:
    def __init__(self, iou_match_threshold=0.2, max_center_jump_ratio=0.6, max_age_frames=15):
        self.iou_match_threshold = iou_match_threshold
        self.max_center_jump_ratio = max_center_jump_ratio
        self.max_age_frames = max_age_frames
        self.tracks = []
        self.next_id = 1

    def update(self, boxes, frame_index):
        self.tracks = [t for t in self.tracks if frame_index - t.last_frame <= self.max_age_frames]
        candidates = []
        for ti, t in enumerate(self.tracks):
            pred = t.predict(frame_index)
            for di, b in enumerate(boxes):
                ov = iou(pred, b)
                jump = np.linalg.norm(center(pred) - center(b)) / max(1.0, height(pred))
                if ov >= self.iou_match_threshold or (ov > 0 and jump <= self.max_center_jump_ratio):
                    candidates.append((ov - 0.1 * jump, ti, di))
        candidates.sort(reverse=True)
        used_t, used_d = set(), set()
        assigned = [None] * len(boxes)
        for _, ti, di in candidates:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].update(boxes[di], frame_index)
            assigned[di] = self.tracks[ti].track_id
        for di, b in enumerate(boxes):
            if assigned[di] is None:
                t = Track(self.next_id, b, frame_index)
                self.next_id += 1
                self.tracks.append(t)
                assigned[di] = t.track_id
        return assigned
