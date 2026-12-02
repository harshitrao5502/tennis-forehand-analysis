# Evidence index

Every path is relative to `E:\Work\PRJ 1\`, and `RUNS` = `tennis-fh/runs/trimmed_without_any_point_1`. Line numbers were checked on 2026-10-23.

The **Type** column says how far each piece of evidence can be trusted:

| Type | Meaning |
|---|---|
| **Code** | Implementation |
| **Output** | Written by the pipeline |
| **Derived** | Written by an analysis script from outputs |
| **Doc** | Human-written documentation; claims, not proof |
| **Session** | Seen during the Claude Code sessions; not stored in the repository |

## 1. Inputs, configuration, environment

| Claim | Evidence | Type |
|---|---|---|
| Input video: 2560×1440, 30 fps, 836 frames, SHA-256 `deaf8dd3…` | `RUNS/run03_rtmpose/pose_raw.json` → `video`; file `tennis-fh/data/videos/video_1.mp4` | Output |
| Same video as the earlier `Trimmed_without_any_point_1.mp4` | Identical SHA-256 in `pose_raw.json` (root) and in `RUNS/run03_rtmpose/pose_raw.json` | Output |
| Constant 30 fps (ffprobe) | `qc_report.md` (root, run02): "Variable frame rate: False" | Output (run02) |
| Clip metadata (surface, camera, scoreboard region, unknown source) | `tennis-fh/data/metadata/trimmed_without_any_point_1.yaml` (scoreboard at lines 43–45) | Doc / config |
| Pose run configuration | `tennis-fh/configs/first_clip.yaml`; defaults in `tennis-fh/tennis_fh/config.py` | Code / config |
| Ball run configuration | `tennis-fh/configs/ball_first_clip.yaml`; defaults in `tennis-fh/tennis_fh/ball/config.py:8-49` | Code / config |
| Recorded environment (Python 3.14.0, OpenCV 5.0.0.93, ORT 1.31.0, rtmlib 0.0.16) | `RUNS/run03_rtmpose/pose_raw.json` → `run.environment`; `RUNS/ball02_full/ball_raw.json` → `run.environment` | Output |
| Cloud environment for run02 (Linux, Python 3.12.3) | `pose_raw.json` (root) → `run.environment` | Output |
| Requirements | `tennis-fh/requirements.txt`, `requirements-rtmpose.txt`, `requirements-dev.txt` | Config |
| No Git repository | Only `tennis-fh/.gitignore` exists (it excludes `runs/`, `models/*.onnx`, `data/videos/`) | Verified |
| Earlier code snapshot | `tennis-fh-stage1-4.zip`: 34/36 files identical to the current files; `README.md` and `configs/first_clip.yaml` differ | Verified |

## 2. Models

| Claim | Evidence | Type |
|---|---|---|
| YOLOX-m file and hash `21ff6cfd…` | `tennis-fh/models/yolox_m.onnx`; `pose_raw.json` → `models.detector.sha256`; `ball_raw.json` → `backends.yolox_tiled.sha256` | Output + file |
| Person = COCO class 0 | `tennis-fh/tennis_fh/detection.py:39` (`out[:, 4] * out[:, 5]`) | Code |
| Ball = COCO class 32 | `tennis-fh/tennis_fh/ball/detectors.py:12` (`COCO_SPORTS_BALL = 32`), `:29` | Code |
| CPU execution provider | `detection.py:14`; `ball/detectors.py:56-58`; `pose_raw.json` → `models.pose.device = "cpu"` | Code / output |
| RTMPose variant, ONNX file, hash `26f3a19e…`, rtmlib/ORT versions, input 192×256, padding 1.25 | `RUNS/run03_rtmpose/pose_raw.json` → `models.pose` | Output |
| RTMPose call through rtmlib | `tennis-fh/tennis_fh/pose/rtmpose_backend.py:25` | Code |
| Halpe26 names and skeleton | `tennis-fh/tennis_fh/keypoints.py` | Code |
| Score semantics (SimCC, not calibrated) | `rtmpose_backend.py:64`; `ball/detectors.py:35,122` | Code |
| No training or fine-tuning | No training code, configs or custom checkpoints anywhere in `tennis-fh/` | Verified absence |

## 3. Pipeline stages

| Stage | Code | Output |
|---|---|---|
| Frame iteration, timestamps | `tennis_fh/video_io.py:77-92` | `frame_index`, `timestamp_s` in every JSON |
| No-overwrite guarantees | `tennis_fh/export.py:33` (`prepare_run_dir`), `:42` (`check_writable`), `:26` (no NaN) | — |
| Person detection | `tennis_fh/detection.py:6-64` | `RUNS/run03_rtmpose/tracks.json` |
| Tracking | `tennis_fh/tracking.py:28-62` | `tracks.json` (25 tracks, 10,549 detections) |
| Target selection / relink | `tennis_fh/target.py:43` (`select_seed_track`), `:83` (`build_target_chain`) | `pose_raw.json` → `target` |
| Pose | `tennis_fh/pipeline.py:136-144`; `pose/rtmpose_backend.py:43` | `pose_raw.json` → `frames[].pose` |
| Pose QC | `tennis_fh/qc.py:32` (flags), `:82` (report), `:142-176` (per-joint stats; thresholds at `:150-151`) | `RUNS/run03_rtmpose/qc_report.json/.md` |
| Pose review package | `tennis-fh/scripts/make_review_artifacts.py` (spot check `:110`, verification `:242`) | `RUNS/run03_rtmpose_review/pose_review_summary.json`, `forehand_review_sample.json`, `ball_review_sample.json`, `qc_report.md` |
| Tiling | `tennis_fh/ball/tiling.py:6-20` (grid), `:27` (mapping), `:35` (merge) | — |
| YOLOX ball detection | `tennis_fh/ball/detectors.py:33-117` | `RUNS/ball02_full/ball_raw.json` → `detections.yolox_tiled` |
| Motion detection | `tennis_fh/ball/detectors.py:119-162` | `ball_raw.json` → `detections.motion` |
| Ball run orchestration, statuses | `tennis_fh/ball/pipeline.py:85-165`; status definitions (`STATUS_DEFINITIONS` at `:22`) | `ball_raw.json`, `ball_summary.md`, `review/*.jpg` |
| Shoe filter | `tennis_fh/ball/trajectory.py:11-34`, `:49-54` | `ball_trajectory.json` → `rejected` |
| Trajectory + interpolation | `tennis_fh/ball/trajectory.py:60-116` | `RUNS/ball02_full/ball_trajectory.json` |
| Hit candidates | `tennis_fh/ball/hits.py:10-16`, `:43-140`; `contact_frame: None` at `:108` | `RUNS/ball02_full/hit_candidates.json/.md` |
| Review videos | `tennis_fh/ball/video_review.py:90` (render), `:218` (writer), `:232` (probe), `:252` (orchestration) | `RUNS/ball02_full/video_review/*.mp4`, `manifest.json`, `README.md` |
| Labels / evaluation | `tennis_fh/ball/labels.py:32` (template), `:61` (`set_label`), `:88` (`evaluate`); `tennis_fh/ball/annotate.py` | None: no labels exist |
| Statistics script | `tennis-fh/scripts/ball_run_stats.py` | Prints to the console (used for this audit) |
| CLIs | `tennis_fh/cli.py`; `tennis_fh/ball/cli.py` | — |

## 4. Key results

| Claim | Evidence | Type |
|---|---|---|
| 836/836 poses, 0 failures | `RUNS/run03_rtmpose/pose_raw.json` → `run.pose_failures = 0`; `pose_review_summary.json` → `frames` | Output / derived |
| Confidence distribution, per-joint rates, wrist statistics | `RUNS/run03_rtmpose_review/pose_review_summary.json` → `overall`, `per_joint`; `RUNS/run03_rtmpose_review/qc_report.md` | Derived |
| QC per-joint rates match the run's own QC | `pose_review_summary.json` → `consistency_with_qc_report_json.all_joints_match = true` | Derived |
| Wrist statistics per forehand window | `RUNS/run03_rtmpose_review/forehand_review_sample.json` → `windows[].key_joint_summary` | Derived |
| Real-inference checks + spot re-inference | `pose_review_summary.json` → `real_inference_verification` | Derived |
| Target track 1, frames 0–835, 0 relinks; scoreboard overlap 69 frames | `RUNS/run03_rtmpose/qc_report.json` → `tracking`, `broadcast_graphic_occlusion` | Output |
| Ball coverage, candidate counts (ball02) | `RUNS/ball02_full/ball_raw.json`; reproducible with `python scripts/ball_run_stats.py runs/trimmed_without_any_point_1/ball02_full` | Output + script |
| Trajectory segments, rejections | `RUNS/ball02_full/ball_trajectory.json` | Output |
| 17 hit intervals, `contact_frame: null` | `RUNS/ball02_full/hit_candidates.json` | Output |
| ball01 sparse sampling (253 frames) | `RUNS/ball01_baseline/ball_raw.json` → `frame_selection` | Output |
| ball01 = ball02 on shared frames | `scripts/ball_run_stats.py RUNS/ball02_full --compare RUNS/ball01_baseline` → 253/253 identical for each detector | Script (re-runnable, read-only) |
| Videos: decoded frame counts, 2560×1440, 30 fps, H.264, inputs unchanged | `RUNS/ball01_baseline/video_review/manifest.json`; `RUNS/ball02_full/video_review/manifest.json` | Output |
| Tiling vs full-frame probe (0.003–0.07 vs 0.52–0.85) | `tennis-fh/docs/ball_tracking_proposal.md` (summary only) | Doc + Session |
| Shoe false positives (visual) | `RUNS/ball01_baseline/review/fh_candidate_1_f282-303.jpg` (frames 297–302), `fh_candidate_3_f618-648.jpg` (frame 626); `RUNS/ball02_full/video_review/*.mp4` | Output (visual) |

## 5. Visual material for the presentation

| What | Path |
|---|---|
| Pose overlay video (run03, with pose) | `RUNS/run03_rtmpose/overlay.mp4` (1280×720, mp4v) |
| Pose contact sheet (run03) | `RUNS/run03_rtmpose/contact_sheet.jpg` |
| Older overlay / contact sheet **without pose** (run02) | `overlay.mp4`, `contact_sheet.jpg` (workspace root). Do not present these as pose results |
| Ball window contact sheets | `RUNS/ball02_full/review/fh_candidate_{1..4}_f*.jpg` (identical to the ball01 versions) |
| Ball review videos (full-frame run) | `RUNS/ball02_full/video_review/fh_candidate_1_f282-303.mp4`, `fh_candidate_2_f369-390.mp4`, `fh_candidate_3_f618-648.mp4`, `fh_candidate_4_f774-804.mp4`, `full_clip_f0-835.mp4` |
| Ball review videos (sparse baseline, for comparison) | `RUNS/ball01_baseline/video_review/*.mp4` |
| Overlay colour key | `RUNS/ball02_full/video_review/README.md` |
| Hit-candidate table | `RUNS/ball02_full/hit_candidates.md` |
| Pose QC tables | `RUNS/run03_rtmpose_review/qc_report.md` |

## 6. Tests

| File | Count | Evidence |
|---|---|---|
| `tennis-fh/tests/test_ball.py` | 16 | Test names at lines 56–272 |
| `tennis-fh/tests/test_pipeline.py` | 4 | |
| `tennis-fh/tests/test_rtmpose_backend.py` | 2 | Uses a synthetic ONNX SimCC stand-in |
| `tennis-fh/tests/test_target_and_metadata.py` | 9 (4 functions, one parametrised ×5) | |
| `tennis-fh/tests/test_tracking.py` | 2 | |
| `tennis-fh/tests/test_video_io.py` | 3 | |
| Fakes used by the tests | `tennis-fh/tests/conftest.py` (`FakeDetector`, `FakePose`); `test_ball.py` (`FakeSession`) | |
| Latest result | 36 passed, 0 skipped (run during this audit with `-p no:cacheprovider`, `PYTHONDONTWRITEBYTECODE=1`). No test-result file is stored in the repository. | Verified |

## 7. Session-only evidence (not in the repository)

These facts come from the Claude Code sessions. Their supporting files sit in the session scratchpad outside the project and may be deleted.

- The full-frame vs tiled probe on 6 frames and its visual crop check.
- The HSV calibration samples for the motion detector.
- The ball02 progress log, plus the Windows power log showing the laptop asleep from about 15:30 to 20:51 local time on 2026-10-22. This explains why `timing_s.yolox_tiled = 22257.7` is inflated.
- The first version of `RUNS/ball01_baseline/hit_candidates.*` (17 intervals). It was replaced after the hit rules were tightened.
- The origin of the four forehand windows (earlier Claude Chat visual review).
