import json

import pytest

from tennis_fh.config import load_config
from tennis_fh.export import OutputExistsError
from tennis_fh.pipeline import run
from conftest import FakeDetector, FakePose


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
