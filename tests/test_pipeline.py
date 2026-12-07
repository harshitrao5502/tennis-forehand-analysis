import json

import pytest

from tennis_fh.config import load_config
from tennis_fh.export import OutputExistsError
from tennis_fh.pipeline import run
from conftest import FakeDetector, FakePose
from tennis_fh.identity import clothing_descriptor
from tennis_fh.video_io import sha256_file


def _cfg(video, out):
    return load_config(None, {"video": {"path": str(video)}, "output_dir": str(out), "pose": {"backend": "none"},
                              "qc": {"min_reliable_box_height_px": 100}, "overlay": {"width": 320, "contact_sheet_frames": 4}})


def test_end_to_end_outputs_and_missing_values(synthetic_video, tmp_path):
    cfg = _cfg(synthetic_video, tmp_path / "runs")
    run_dir = run(cfg, run_id="r1", detector=FakeDetector(missing_frames={12, 13}), pose_backend=FakePose())
    for name in ["pose_raw.json", "tracks.json", "video_metadata.json", "qc_report.json", "qc_report.md", "overlay.mp4", "contact_sheet.jpg"]:
        assert (run_dir / name).is_file(), name
    raw = json.loads((run_dir / "pose_raw.json").read_text())
    assert raw["video"]["width"] == 320 and len(raw["frames"]) == 30
    f12 = raw["frames"][12]
    assert f12["target"] is None and f12["target_status"] == "not_detected" and f12["pose"] is None and f12["pose_status"] == "skipped_no_target"
    f0 = raw["frames"][0]
    assert len(f0["pose"]["keypoints"]) == 26 and f0["pose"]["keypoints"][10][2] == 0.1
    assert raw["derived_data"]["normalized_coordinates"]["status"] == "not_computed"
    assert "_hist" not in json.dumps(raw)
    qc = json.loads((run_dir / "qc_report.json").read_text())
    assert qc["frames_without_target"] == 2
    assert qc["tracking"]["gaps"][0]["start_frame"] == 12
    assert qc["pose"]["per_joint"]["right_wrist"]["missing_rate"] == 1.0
    meta = json.loads((run_dir / "video_metadata.json").read_text())
    assert meta["surface"]["value"] == "unknown" and meta["surface_policy"]["classification"] == "no_preference"


def test_refuses_to_overwrite(synthetic_video, tmp_path):
    cfg = _cfg(synthetic_video, tmp_path / "runs")
    run(cfg, run_id="r1", detector=FakeDetector(), pose_backend=None)
    with pytest.raises(OutputExistsError):
        run(cfg, run_id="r1", detector=FakeDetector(), pose_backend=None)


def test_pose_not_run_is_explicit(synthetic_video, tmp_path):
    cfg = _cfg(synthetic_video, tmp_path / "runs")
    run_dir = run(cfg, run_id="r2", detector=FakeDetector(), pose_backend=None)
    raw = json.loads((run_dir / "pose_raw.json").read_text())
    assert raw["models"]["pose"]["status"] == "not_run"
    assert all(f["pose"] is None and f["pose_status"] == "not_run" for f in raw["frames"])


def test_broadcast_graphic_occlusion_flag(synthetic_video, tmp_path):
    import yaml
    meta = tmp_path / "meta.yaml"
    meta.write_text(yaml.safe_dump({"broadcast_graphics_regions": [{"label": "scoreboard", "bbox_xyxy": [190, 200, 320, 240]}]}))
    cfg = _cfg(synthetic_video, tmp_path / "runs")
    cfg["metadata_file"] = str(meta)
    run_dir = run(cfg, run_id="r3", detector=FakeDetector(), pose_backend=None)
    qc = json.loads((run_dir / "qc_report.json").read_text())
    assert qc["broadcast_graphic_occlusion"]["n_frames"] > 0
    assert qc["broadcast_graphic_occlusion"]["segments"][0]["start_frame"] >= 10


def test_selected_identity_pipeline_exports_gaps_and_survives_end_change(tmp_path):
    import cv2
    import numpy as np
    video = tmp_path / "end-change.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    near, far = [70, 110, 130, 230], [210, 20, 230, 70]
    for i in range(30):
        image = np.full((240, 320, 3), (80, 120, 60), np.uint8)
        for box, color in [(near, (0, 0, 230) if i < 15 else (230, 0, 0)), (far, (230, 0, 0) if i < 15 else (0, 0, 230))]:
            x0, y0, x1, y1 = box
            cv2.rectangle(image, (x0, y0), (x1, y1), color, -1)
            cv2.rectangle(image, (x0, int(y0 + .55 * (y1 - y0))), (x1, y1), (15, 15, 15), -1)
        writer.write(image)
    writer.release()
    capture = cv2.VideoCapture(str(video))
    ok, first = capture.read()
    capture.release()
    assert ok
    selection = {"video_sha256": sha256_file(video), "description": "red shirt, black shorts", "references": [{"frame_index": 0, "box": near,
        "descriptor": clothing_descriptor(first, near), "negative_descriptors": [clothing_descriptor(first, far)]}]}
    class Detector:
        def __call__(self, frame):
            return np.array([near, far], np.float32), [.9, .9]
    cfg = _cfg(video, tmp_path / "runs")
    cfg["target"].update(mode="appearance", player_selection=selection)
    result = run(cfg, run_id="selected", detector=Detector(), pose_backend=FakePose())
    raw = json.loads((result / "pose_raw.json").read_text())
    assert raw["target"]["identity"]["mode"] == "selected_player"
    assert raw["frames"][10]["target"]["bbox_xyxy"] == near
    assert raw["frames"][15]["target"] is None
    assert raw["frames"][15]["pose"] is None
    assert raw["frames"][20]["target"]["bbox_xyxy"] == far
    assert raw["target"]["identity"]["review_intervals"]
    assert raw["frames"][15]["player_identity"]["status"] == "reacquiring"
    qc = json.loads((result / "qc_report.json").read_text())
    assert qc["flag_counts"]["identity_uncertain"] >= 2
    assert "_clothing" not in (result / "tracks.json").read_text()


def test_fast_pipeline_limits_inference_and_leaves_overview_pose_unmeasured(tmp_path):
    import cv2
    import numpy as np
    from tennis_fh.processing import MAX_FAST_FRAMES, MAX_MOVEMENT_FRAMES
    video = tmp_path / "long-synthetic.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    image = np.full((120, 160, 3), (50, 80, 50), np.uint8)
    for _ in range(5400):
        writer.write(image)
    writer.release()
    class Detector:
        calls = 0
        def __call__(self, frame):
            self.calls += 1
            return np.array([[60, 20, 100, 115]], np.float32), [.9]
    class Pose(FakePose):
        calls = 0
        def estimate(self, frame, box):
            self.calls += 1
            return super().estimate(frame, box)
    cfg = _cfg(video, tmp_path / "runs")
    cfg["processing"]["mode"] = "fast"
    cfg["overlay"]["enabled"] = False
    detector, pose = Detector(), Pose()
    result = run(cfg, run_id="fast", detector=detector, pose_backend=pose)
    raw = json.loads((result / "pose_raw.json").read_text())
    assert detector.calls <= MAX_FAST_FRAMES < 5400
    assert pose.calls <= MAX_MOVEMENT_FRAMES
    assert any(frame["pose_status"] == "skipped_sampling" and frame["pose"] is None for frame in raw["frames"])
    assert raw["frame_selection"]["mode"] == "fast"
    assert raw["video"]["frame_count"] == 5400
    assert raw["run"]["performance"]["detection_samples"] == detector.calls
    assert not (result / "overlay.mp4").exists()


def test_reanalysis_reuses_detections_without_rewriting_previous_run(synthetic_video, tmp_path):
    cfg = _cfg(synthetic_video, tmp_path / "runs")
    cfg["overlay"]["enabled"] = False
    first = run(cfg, run_id="previous", detector=FakeDetector(), pose_backend=FakePose())
    original = (first / "pose_raw.json").read_bytes()
    cfg["processing"]["reuse_run"] = str(first)
    class NoInference:
        def __call__(self, frame):
            raise AssertionError("Cached detections must not run the person model")
    second = run(cfg, run_id="updated", detector=NoInference(), pose_backend=FakePose())
    updated = json.loads((second / "pose_raw.json").read_text())
    assert updated["run"]["performance"]["detector_calls"] == 0
    assert updated["frame_selection"]["reused_detection_samples"] == 30
    assert (first / "pose_raw.json").read_bytes() == original
