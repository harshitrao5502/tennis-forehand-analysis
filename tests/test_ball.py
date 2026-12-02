import json
import math

import cv2
import numpy as np
import pytest

from tennis_fh.ball.config import load_ball_config, select_frames
from tennis_fh.ball.detectors import COCO_SPORTS_BALL, MotionBallDetector, YoloxBallDetector, decode_yolox, yolox_grids
from tennis_fh.ball.hits import find_hit_candidates
from tennis_fh.ball.labels import display_to_frame, evaluate, frame_to_display, init_labels, set_label
from tennis_fh.ball.pipeline import run_ball_detection
from tennis_fh.ball.tiling import make_grid_tiles, merge_duplicates, tile_boxes_to_frame
from tennis_fh.ball.trajectory import build_trajectory
from tennis_fh.export import OutputExistsError
from tennis_fh.video_io import sha256_file

INPUT = 640
GRIDS, STRIDES = yolox_grids(INPUT)


def anchor_index(cx, cy, stride=8):
    n = INPUT // stride
    offset = {8: 0, 16: (INPUT // 8) ** 2, 32: (INPUT // 8) ** 2 + (INPUT // 16) ** 2}[stride]
    return offset + int(cy // stride) * n + int(cx // stride)


def head_output(balls, n_classes=80):
    """Raw YOLOX output with one confident ball per (cx, cy, side) in model-input pixels; everything else scores 0."""
    out = np.zeros((len(GRIDS), 5 + n_classes), np.float32)
    out[:, 2:4] = 0.0
    for cx, cy, side in balls:
        i = anchor_index(cx, cy)
        out[i, 0], out[i, 1] = cx / 8 - GRIDS[i, 0], cy / 8 - GRIDS[i, 1]
        out[i, 2] = out[i, 3] = math.log(side / 8)
        out[i, 4], out[i, 5 + COCO_SPORTS_BALL] = 1.0, 0.9
    return out


class FakeSession:
    """Stands in for onnxruntime: returns one ball centred on the bright (all channels >= 200) pixels of the tile, if any."""

    class _In:
        name = "images"

    def get_inputs(self):
        return [self._In()]

    def run(self, _, feeds):
        img = feeds["images"][0].transpose(1, 2, 0)
        ys, xs = np.where((img >= 200).all(axis=2))
        balls = [(float(xs.mean()) + 0.5, float(ys.mean()) + 0.5, 12.0)] if len(xs) else []
        return [head_output(balls)[None]]


def test_decode_and_map_to_frame_coordinates():
    out = head_output([(100.5, 200.5, 12.0)])
    boxes, scores = decode_yolox(out, GRIDS, STRIDES, COCO_SPORTS_BALL)
    i = int(np.argmax(scores))
    assert scores[i] == pytest.approx(0.9)
    assert boxes[i] == pytest.approx([94.5, 194.5, 106.5, 206.5])
    # tile at (1000, 400); a ratio of 0.5 means the tile was downscaled 2x into the model input
    mapped = tile_boxes_to_frame(boxes[i:i + 1], 0.5, [1000, 400, 2280, 1680])[0]
    assert mapped == pytest.approx([1189.0, 789.0, 1213.0, 813.0])


def test_grid_tiles_cover_frame_with_overlap_and_stay_in_bounds():
    tiles = make_grid_tiles(2560, 1440, 640, 96)
    assert all(0 <= x0 < x1 <= 2560 and 0 <= y0 < y1 <= 1440 and x1 - x0 == 640 and y1 - y0 == 640 for x0, y0, x1, y1 in tiles)
    covered = np.zeros((1440, 2560), bool)
    for x0, y0, x1, y1 in tiles:
        covered[y0:y1, x0:x1] = True
    assert covered.all()
    xs = sorted({t[0] for t in tiles})
    assert xs[-1] == 2560 - 640 and all(b - a <= 640 - 96 for a, b in zip(xs, xs[1:]))
    assert make_grid_tiles(320, 240, 640, 96) == [[0, 0, 320, 240]]
    with pytest.raises(ValueError):
        make_grid_tiles(2560, 1440, 640, 640)


def test_ball_on_tile_boundary_is_reported_once():
    det = YoloxBallDetector(None, tile_size=640, tile_overlap=96, session=FakeSession())
    frame = np.zeros((1440, 2560, 3), np.uint8)
    # x = 560 lies inside both the first tile (0-640) and the second (544-1184)
    frame[300, 560] = (255, 255, 255)
    cands, diag = det.detect(frame)
    assert len(cands) == 1 and cands[0]["n_merged"] == 2 and len(cands[0]["tiles"]) == 2
    assert cands[0]["x"] == pytest.approx(560.5, abs=0.6) and cands[0]["y"] == pytest.approx(300.5, abs=0.6)


def test_merge_duplicates_keeps_best_and_separates_distinct_balls():
    cands = [{"x": 100, "y": 100, "score": 0.4, "tiles": [[0, 0, 1, 1]]}, {"x": 104, "y": 101, "score": 0.8, "tiles": [[1, 1, 2, 2]]},
             {"x": 400, "y": 100, "score": 0.5, "tiles": [[0, 0, 1, 1]]}]
    out = merge_duplicates(cands, 12)
    assert [c["score"] for c in out] == [0.8, 0.5]
    assert out[0]["n_merged"] == 2 and out[0]["x"] == 104 and len(out[0]["tiles"]) == 2


def test_no_detections_are_explicit():
    det = YoloxBallDetector(None, session=FakeSession())
    cands, diag = det.detect(np.zeros((1440, 2560, 3), np.uint8))
    assert cands == [] and diag["n_above_threshold"] == 0
    motion = MotionBallDetector()
    assert motion.detect(np.zeros((50, 50, 3), np.uint8), None)[0] is None
    assert motion.detect(np.zeros((50, 50, 3), np.uint8), np.zeros((50, 50, 3), np.uint8))[0] == []


def test_motion_detector_finds_moving_yellow_ball():
    prev = np.full((200, 300, 3), (140, 90, 40), np.uint8)
    cur = prev.copy()
    cv2.circle(cur, (150, 80), 5, (40, 230, 220), -1)
    cands, _ = MotionBallDetector().detect(cur, prev)
    assert len(cands) == 1 and cands[0]["x"] == pytest.approx(150, abs=1.5) and cands[0]["y"] == pytest.approx(80, abs=1.5)


def test_region_exclusion_drops_scoreboard_candidates():
    det = YoloxBallDetector(None, session=FakeSession(), exclude_regions=[[200, 200, 400, 400]])
    frame = np.zeros((640, 640, 3), np.uint8)
    frame[300, 300] = (255, 255, 255)
    cands, diag = det.detect(frame)
    assert cands == [] and diag["n_rejected_region"] == 1


def test_frame_selection_includes_every_window_frame():
    cfg = load_ball_config()
    sel = select_frames(cfg["frames"], 836)
    for a, b in [(282, 303), (369, 390), (618, 648), (774, 804)]:
        assert all(i in sel for i in range(a, b + 1))
    assert 5 in sel and 6 not in sel and 834 not in sel
    assert "fh_candidate_1" in sel[300] and "every_5" in sel[300]


def _ball_video(path, n=20, size=(320, 240)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for i in range(n):
        img = np.full((size[1], size[0], 3), (140, 90, 40), np.uint8)
        if i not in (7, 8):
            cv2.rectangle(img, (38 + 10 * i, 58 + 2 * i), (42 + 10 * i, 62 + 2 * i), (255, 255, 255), -1)
        w.write(img)
    w.release()
    return path


def test_ball_run_writes_separate_outputs_and_preserves_existing_runs(tmp_path):
    video = _ball_video(tmp_path / "clip.mp4")
    pose_run = tmp_path / "runs" / "clip" / "run03_rtmpose"
    pose_run.mkdir(parents=True)
    for name in ("pose_raw.json", "qc_report.json", "tracks.json"):
        (pose_run / name).write_text(json.dumps({"kind": name}))
    before = {p.name: sha256_file(p) for p in pose_run.iterdir()}
    cfg = load_ball_config(None, {"video": {"path": str(video)}, "output_dir": str(tmp_path / "runs"),
                                  "frames": {"mode": "windows", "windows": [{"id": "w1", "frames": [2, 12]}]}})
    det = YoloxBallDetector(None, session=FakeSession())
    run_dir = run_ball_detection(cfg, tmp_path, "ball01", yolox=det, motion=MotionBallDetector())
    assert run_dir.parent == pose_run.parent and run_dir != pose_run
    assert {p.name: sha256_file(p) for p in pose_run.iterdir()} == before
    raw = json.loads((run_dir / "ball_raw.json").read_text())
    assert [f["frame_index"] for f in raw["frames"]] == list(range(2, 13))
    by = {f["frame_index"]: f for f in raw["frames"]}
    assert by[7]["detections"]["yolox_tiled"] == {"status": "no_detection", "best": None, "candidates": [], "diagnostics": by[7]["detections"]["yolox_tiled"]["diagnostics"]}
    assert by[5]["detections"]["yolox_tiled"]["status"] == "detected" and by[5]["detections"]["yolox_tiled"]["best"]["x"] == pytest.approx(90.5, abs=1.5)
    assert all(f["candidate_window"] == "w1" for f in raw["frames"])
    assert (run_dir / "review" / "w1_f2-12.jpg").is_file()
    with pytest.raises(OutputExistsError):
        run_ball_detection(cfg, tmp_path, "ball01", yolox=det, motion=None)
    with pytest.raises(OutputExistsError):
        run_ball_detection(cfg, tmp_path, "run03_rtmpose", yolox=det, motion=None)
    assert {p.name: sha256_file(p) for p in pose_run.iterdir()} == before


def _raw(points, fps=30.0):
    frames = []
    for fi, p in points.items():
        cands = [] if p is None else [{"cand_id": f"{fi:05d}-y0", "x": p[0], "y": p[1], "score": 0.8}]
        frames.append({"frame_index": fi, "timestamp_s": fi / fps, "candidate_window": None,
                       "detections": {"yolox_tiled": {"status": "detected" if cands else "no_detection", "best": cands[0] if cands else None, "candidates": cands}}})
    return {"video": {"video_id": "v", "sha256": "abc", "fps": fps}, "run": {"run_id": "b1"}, "frames": frames,
            "backends": {"yolox_tiled": {}}, "frame_selection": {"windows": []}}


def test_trajectory_marks_interpolated_points_and_respects_max_gap():
    pts = {0: (0, 0), 1: (10, 0), 2: None, 3: (30, 0), 10: (100, 0), 11: (110, 0)}
    traj = build_trajectory(_raw(pts), min_score=0.3, max_gap_frames=3, max_step_px=50)
    assert traj["n_segments"] == 2
    s0 = traj["segments"][0]["points"]
    interp = [p for p in s0 if p["kind"] == "interpolated"]
    assert [p["frame_index"] for p in interp] == [2] and interp[0]["det_id"] is None and interp[0]["x"] == 20
    assert interp[0]["interpolation"]["reason"] == "no_detection"
    assert all(p["kind"] == "detected" and p["det_id"] for p in s0 if p["frame_index"] != 2)
    assert not any(4 <= p["frame_index"] <= 9 for s in traj["segments"] for p in s["points"])


def test_trajectory_with_no_detections_is_empty():
    traj = build_trajectory(_raw({0: None, 1: None}))
    assert traj["n_segments"] == 0 and traj["segments"] == []


def _pose(frames, wrist_xy, fps=30.0):
    names = ["right_wrist", "left_wrist"]
    return {"video": {"video_id": "v", "sha256": "abc", "fps": fps}, "run": {"run_id": "p1"}, "keypoint_schema": {"names": names},
            "frames": [{"frame_index": f, "target": {"bbox_xyxy": [0, 0, 100, 300]},
                        "pose": {"keypoints": [[*wrist_xy, 0.6], [500, 500, 0.6]]}} for f in frames]}


def test_hit_candidates_are_intervals_without_contact_frame():
    pts = {0: (100, 300), 1: (100, 200), 2: (100, 100), 3: (100, 250), 4: (100, 400)}
    traj = build_trajectory(_raw(pts), max_step_px=150)
    doc = find_hit_candidates(traj, _pose(range(5), (100, 110)), [{"id": "w", "frames": [0, 4]}])
    assert doc["n_candidates"] == 1
    c = doc["candidates"][0]
    assert c["frame_interval"] == [0, 4] and c["contact_frame"] is None and c["status"] == "candidate_unverified"
    assert c["overlaps_window"] == "w" and doc["windows"][0]["status"] == "has_candidates"
    far = find_hit_candidates(traj, _pose(range(5), (900, 900)), [{"id": "w", "frames": [0, 4]}])
    assert far["n_candidates"] == 0 and far["windows"][0]["status"] == "no_evidence_found"


def test_labels_template_mapping_and_evaluation(tmp_path):
    raw = _raw({0: (100, 100), 1: None, 2: (300, 300)})
    raw["video"].update({"width": 640, "height": 480})
    path = init_labels(raw, "ball_raw.json", tmp_path / "labels.json", "clip.mp4")
    with pytest.raises(OutputExistsError):
        init_labels(raw, "ball_raw.json", tmp_path / "labels.json", "clip.mp4")
    labels = json.loads(path.read_text())
    assert all(l["visibility"] is None and l["x"] is None for l in labels["frames"])
    assert labels["frames"][0]["suggestion"]["x"] == 100 and labels["frames"][1]["suggestion"] is None
    view = (1000, 400, 4.0)
    assert display_to_frame(*frame_to_display(1123.5, 456.25, view), view) == pytest.approx((1123.5, 456.25))
    with pytest.raises(ValueError):
        set_label(labels["frames"][0], "visible")
    set_label(labels["frames"][0], "visible", 103, 100, "tester")
    set_label(labels["frames"][1], "out_of_frame", 5, 5, "tester")
    set_label(labels["frames"][2], "visible", 340, 300, "tester")
    assert labels["frames"][1]["x"] is None
    ev = evaluate(raw, labels, tolerance_px=8)["backends"]["yolox_tiled"]
    assert ev["visible_frames"] == 2 and ev["top1_recall"] == 0.5 and ev["top1_wrong_place_on_visible"] == 1 and ev["misses"] == [2]


def test_trajectory_foot_filter_skips_shoe_candidate_but_keeps_it_in_rejected():
    raw = _raw({0: (0, 0), 1: (10, 0)})
    raw["frames"][1]["detections"]["yolox_tiled"]["candidates"].insert(0, {"cand_id": "00001-y9", "x": 500, "y": 500, "score": 0.9})
    feet = {1: (300.0, [(502.0, 503.0)])}
    traj = build_trajectory(raw, max_step_px=50, foot_points=feet)
    assert [p["det_id"] for p in traj["segments"][0]["points"]] == ["00000-y0", "00001-y0"]
    assert traj["rejected"][0]["det_id"] == "00001-y9" and "shoe" in traj["rejected"][0]["reason"]
    assert raw["frames"][1]["detections"]["yolox_tiled"]["candidates"][0]["cand_id"] == "00001-y9"


def test_video_review_keeps_resolution_fps_and_inputs(tmp_path):
    from tennis_fh.ball.hits import find_hit_candidates
    from tennis_fh.ball.video_review import render_review_videos
    from tennis_fh.export import write_json

    video = _ball_video(tmp_path / "clip.mp4", n=20)
    cfg = load_ball_config(None, {"video": {"path": str(video)}, "output_dir": str(tmp_path / "runs"),
                                  "frames": {"mode": "windows", "windows": [{"id": "w1", "frames": [4, 9]}]}})
    run_dir = run_ball_detection(cfg, tmp_path, "ball01", yolox=YoloxBallDetector(None, session=FakeSession()), motion=MotionBallDetector())
    raw = json.loads((run_dir / "ball_raw.json").read_text())
    write_json(run_dir / "ball_trajectory.json", build_trajectory(raw, max_step_px=50))
    before = {p.name: sha256_file(p) for p in run_dir.iterdir() if p.is_file()}
    out_dir, outputs = render_review_videos(run_dir, pad_frames=2, codec="mp4v", video_path=video)
    assert out_dir == run_dir / "video_review"
    assert {p.name: sha256_file(p) for p in run_dir.iterdir() if p.is_file()} == before
    by = {o["file"]: o for o in outputs}
    assert by["w1_f4-9.mp4"]["frame_range"] == [2, 11] and by["w1_f4-9.mp4"]["decoded_frames"] == 10
    assert by["full_clip_f0-19.mp4"]["decoded_frames"] == 20
    assert all(o["verified"] and o["width"] == 320 and o["height"] == 240 and o["fps"] == 10 for o in outputs)
    assert (out_dir / "README.md").is_file() and json.loads((out_dir / "manifest.json").read_text())["source"]["inputs_unchanged"]
    with pytest.raises(OutputExistsError):
        render_review_videos(run_dir, codec="mp4v", video_path=video)


def test_dashed_circle_leaves_gaps():
    from tennis_fh.ball.video_review import dashed_circle
    img = np.zeros((100, 100, 3), np.uint8)
    dashed_circle(img, (50, 50), 30, (0, 165, 255), 2, 12)
    ring = [img[int(50 + 30 * math.sin(math.radians(a))), int(50 + 30 * math.cos(math.radians(a)))].any() for a in range(0, 360, 5)]
    assert any(ring) and not all(ring)
