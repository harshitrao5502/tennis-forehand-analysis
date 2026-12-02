# Project technical report: tennis forehand analysis prototype

Audit date: 2026-10-23. This was a read-only audit of the workspace `E:\Work\PRJ 1\`. **All paths in this document are relative to that folder** unless marked absolute. The project root is `tennis-fh/`.

The audit did not modify, delete or re-run anything:
- no detector, pose model or video rendering was re-run;
- the test suite was run once in a mode that writes no caches into the repository, with temporary files in the system temp folder only.

Each claim carries one of these status labels:

| Label | Meaning |
|---|---|
| **Verified** | Checked directly in code, outputs or the environment during this audit |
| **Recorded** | Stated in an output file written by the pipeline; not independently re-measured |
| **Session-only** | Observed in the Claude Code session, but the evidence is not stored in the repository |
| **Not verified** | Could not be checked from the repository |

---

## 1. Project state at a glance

| Item | Finding | Status |
|---|---|---|
| Project | `tennis-fh`: "video-to-pose prototype (stages 1–4)" plus an experimental ball module | Verified (`tennis-fh/README.md`) |
| Purpose | Read one broadcast tennis rally clip, detect and track people, select the near-court player, estimate pose, detect ball candidates, link them into a trajectory, and propose candidate hit intervals for manual review | Verified (code) |
| Language | Python. Recorded runs used Python 3.14.0; README says 3.10+ | Verified |
| Main libraries | OpenCV 5.0.0.93, NumPy 2.5.4, ONNX Runtime 1.31.0, rtmlib 0.0.16, jsonschema 4.26.0, PyYAML 6.0.3, plus pytest 9.1.1 and onnx 1.23.2 for tests | Verified (installed versions match those recorded in the run outputs) |
| Version control | **No Git repository.** `tennis-fh/.gitignore` exists, but there is no `.git`. There is no commit history. | Verified |
| Hardware | Intel Core i5-13450HX, 16 logical processors, 15.6 GB RAM. All inference ran on the ONNX Runtime CPU provider; the available providers are `CPUExecutionProvider` and `AzureExecutionProvider`. | Verified |
| Input clip | `tennis-fh/data/videos/video_1.mp4`: 2560×1440, 30 fps, 836 frames, SHA-256 `deaf8dd3…a8ee7c` | Verified |
| Latest pose run | `tennis-fh/runs/trimmed_without_any_point_1/run03_rtmpose/` | Verified |
| Latest ball run | `tennis-fh/runs/trimmed_without_any_point_1/ball02_full/`: all 836 frames | Verified |
| Human labels | **None exist.** There is no `tennis-fh/annotations/` directory. | Verified |
| Tests | 36 collected, 36 passed, 0 skipped (run during this audit) | Verified |
| Unrelated content | `fake-news-detector/` (created 2026-10-23) and `.claude/` sit in the workspace root. They are not part of this project and were not audited. | Verified |

---

## 2. Repository structure

```
E:\Work\PRJ 1\
├── pose_raw.json, qc_report.json/.md, tracks.json, video_metadata.json,
│   overlay.mp4, contact_sheet.jpg         ← OLDER run "run02_detect_track" (cloud sandbox, no pose)
├── files.zip                              ← bundle of the files above + tennis-fh-stage1-4.zip
├── tennis-fh-stage1-4.zip                 ← snapshot of the stage 1–4 code (36 files)
└── tennis-fh/                             ← PROJECT ROOT
    ├── tennis_fh/                         ← main package (entry point: python -m tennis_fh)
    │   ├── cli.py, config.py, pipeline.py ← stage 1–4 orchestration
    │   ├── video_io.py                    ← probe, SHA-256, frame iterator
    │   ├── detection.py                   ← YOLOX person detector (COCO class 0)
    │   ├── tracking.py                    ← IoU tracker
    │   ├── target.py, appearance.py       ← target selection, relinking, colour histograms
    │   ├── pose/ (base.py, rtmpose_backend.py) ← RTMPose via rtmlib
    │   ├── keypoints.py                   ← Halpe26 names, skeleton, body groups
    │   ├── qc.py, report.py               ← QC flags, per-joint stats, QC markdown
    │   ├── overlay.py                     ← pose overlay video + contact sheet
    │   ├── metadata.py, export.py         ← metadata validation; JSON writing, no-overwrite guard
    │   └── ball/                          ← experimental ball module (entry: python -m tennis_fh.ball)
    │       ├── cli.py, config.py, pipeline.py
    │       ├── detectors.py               ← YOLOX tiled (COCO class 32) + motion detector
    │       ├── tiling.py                  ← tile grid, coordinate mapping, duplicate merge
    │       ├── trajectory.py              ← linking, foot filter, interpolation
    │       ├── hits.py                    ← candidate hit intervals
    │       ├── labels.py, annotate.py     ← label template, OpenCV labelling tool, evaluation
    │       └── video_review.py            ← annotated review videos
    ├── scripts/make_review_artifacts.py   ← pose review JSON/MD from run03 (read-only)
    ├── scripts/ball_run_stats.py          ← coverage / trajectory statistics (read-only)
    ├── configs/ default.yaml, first_clip.yaml, ball_first_clip.yaml
    ├── data/videos/video_1.mp4, data/metadata/trimmed_without_any_point_1.yaml
    ├── models/yolox_m.onnx                ← 101 MB; RTMPose ONNX lives in ~/.cache/rtmlib (outside repo)
    ├── schemas/ pose_raw.schema.json, video_metadata.schema.json
    ├── docs/ball_tracking_proposal.md, docs/mentor_review_2026/ (this audit)
    ├── tests/ (6 files, 36 tests)
    ├── requirements.txt, requirements-rtmpose.txt, requirements-dev.txt
    └── runs/trimmed_without_any_point_1/
        ├── run03_rtmpose/          ← detection + tracking + RTMPose (latest pose run)
        ├── run03_rtmpose_review/   ← compact pose review artifacts (derived, read-only)
        ├── ball01_baseline/        ← ball detection on 253 sampled frames + trajectory + hits + videos
        └── ball02_full/            ← ball detection on all 836 frames + trajectory + hits + videos
```

**Entry points (verified):**
- `python -m tennis_fh` (`tennis-fh/tennis_fh/__main__.py` → `cli.py:main`)
- `python -m tennis_fh.ball <detect|labels-init|annotate|evaluate|trajectory|hits|video-review>` (`tennis-fh/tennis_fh/ball/cli.py`)
- `python scripts/make_review_artifacts.py`
- `python scripts/ball_run_stats.py`

---

## 3. Architecture (implemented components only)

```mermaid
flowchart TD
  V[video_1.mp4<br/>2560x1440, 30 fps, 836 frames] --> IO[video_io.iter_frames<br/>frame_index, timestamp = index/fps]
  IO --> PD[YOLOX-m ONNX, COCO class 0<br/>person detection, full frame @640]
  PD --> TR[IouTracker<br/>IoU + centre-jump matching]
  TR --> TS[select_seed_track 'near'<br/>+ build_target_chain relinking]
  TS --> PE[RTMPose-m Halpe26 via rtmlib<br/>ONNX Runtime CPU]
  PE --> PR[(run03_rtmpose/pose_raw.json<br/>tracks.json, qc_report.*, overlay.mp4)]
  PR --> REV[scripts/make_review_artifacts.py] --> PRV[(run03_rtmpose_review/*)]

  IO --> BY[YOLOX-m ONNX, COCO class 32 'sports ball'<br/>15 native-res tiles 640px, overlap 96<br/>per-tile NMS + centre-distance merge]
  IO --> BM[Motion detector<br/>frame diff AND yellow-green HSV<br/>blob size/shape filter]
  BY --> BR[(ballXX/ball_raw.json<br/>every candidate + status per frame)]
  BM --> BR
  BR --> TJ[trajectory.py<br/>score>=0.3, foot filter, step gate,<br/>linear interpolation <=3 frames]
  PR -. target foot keypoints .-> TJ
  TJ --> BT[(ball_trajectory.json<br/>detected / interpolated / rejected)]
  BT --> HC[hits.py<br/>direction change or track gap near wrist]
  PR -. target wrist keypoints .-> HC
  HC --> HJ[(hit_candidates.json<br/>intervals, contact_frame = null)]
  BR --> VR[video_review.py]
  BT --> VR
  HJ --> VR
  VR --> VV[(video_review/*.mp4 + manifest.json)]
  BR --> LB[labels.py / annotate.py<br/>implemented, NOT yet used]
  LB -. future .-> EV[evaluate: precision/recall vs labels<br/>NOT yet run]
```

**What is not implemented** (verified absent from code): forehand classification, stroke phase segmentation, racket detection, exact contact detection, 3D reconstruction, coordinate normalisation and biomechanical features. `derived_data` in `pose_raw.json` is recorded as `not_computed`.

---

## 4. Model and algorithm inventory (summary)

`MODEL_AND_DEPENDENCY_INVENTORY.md` has the full details.

| Component | Model/algorithm | Version/checkpoint | Purpose | Status | Verified evidence | Main limitation |
|---|---|---|---|---|---|---|
| A. Player detection | YOLOX-m (anchor-free one-stage detector), ONNX, COCO-pretrained | `models/yolox_m.onnx`, SHA-256 `21ff6cfd…1d15b3f`, from the YOLOX GitHub release 0.1.1rc0 | Person boxes (COCO class 0) | Executed (run03, and run02 in the cloud) | `tennis_fh/detection.py:39`; `pose_raw.json` → `models.detector` | Generic COCO detector; detects every person on court (25 tracks) |
| B. Tracking + target selection | Own IoU tracker plus a target-selection heuristic and HSV-histogram relinking | Own code | Keep one identity for the near-court player | Executed; 1 track for 836 frames, 0 relinks | `tracking.py`, `target.py`; `qc_report.json` → `tracking` | Heuristic; target choice is "requires_manual_confirmation", still pending |
| C. Pose | RTMPose-m, SimCC head, Halpe26 (26 keypoints), via rtmlib | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx`, SHA-256 `26f3a19e…b0bf2ecf`; rtmlib 0.0.16; ORT 1.31.0, CPU | 2D keypoints of the target | Executed on 836/836 frames, 0 failures | `pose/rtmpose_backend.py`; `pose_raw.json` → `models.pose` | No ground truth; wrists low-confidence in about 44% of frames |
| D. Ball detector | Same YOLOX-m ONNX file, COCO class 32 "sports ball" | Same checkpoint; **no fine-tuning** | Ball candidates | Executed (ball01: 253 frames; ball02: 836 frames) | `ball/detectors.py:12,29`; `ball_raw.json` → `backends.yolox_tiled` | Not a tennis-specific class; fires on yellow shoes |
| E. Tiling + merging | 15 native-resolution 640 px tiles, 96 px overlap; per-tile IoU NMS (0.3); cross-tile **centre-distance merge** (12 px) | Own code | Keep the ball at about 11–32 px instead of about 3–8 px | Executed | `ball/tiling.py`, `ball/detectors.py:79-106` | About 3.5 s per frame on CPU |
| F. Motion detector | Frame difference ∧ HSV colour mask ∧ connected-component filter | Own code; no weights | Independent classical baseline | Executed (both runs); **not used by the trajectory** | `ball/detectors.py:119-162` | About 3.7 candidates per frame; fires on shoes, shirts and body parts |
| G. Candidate filtering | Score ≥ 0.3, foot-keypoint proximity filter (0.08 × box height), step gate (220 px/frame) | Own code | Remove likely shoe detections and jumps | Executed | `ball/trajectory.py:11-58,60-90` | Also removes a real ball that is next to the feet |
| H. Trajectory | Greedy frame-to-frame linking plus linear interpolation for gaps ≤ 3 frames | Own code | Linked ball path (unverified) | Executed | `ball/trajectory.py:60-116` | Image-space only; no physics; no global optimisation |
| I. Forehand windows | Four fixed frame ranges supplied by the user from earlier visual review | 282–303, 369–390, 618–648, 774–804 | Focus review | Used as configuration; **not detected by any model** | `ball/config.py:8-13`; `configs/ball_first_clip.yaml` | Provisional; source not stored in the repository |
| J. Hit candidates | Rule-based: direction change ≥ 60° or track gap/end within 0.75 box heights of a target wrist | Own code | Intervals for manual review; `contact_frame` always `null` | Executed | `ball/hits.py:10-16,43-140` | Cannot separate hit from bounce; unvalidated |
| K. Review rendering | OpenCV drawing; H.264 via Windows Media Foundation | Own code | Annotated MP4s | Executed (both ball runs) | `ball/video_review.py`; `video_review/manifest.json` | Full clip is 375 MB (fixed high bitrate) |
| Pose overlay | OpenCV drawing; `mp4v` fallback because ffmpeg is absent | Own code | `run03_rtmpose/overlay.mp4` (1280×720) | Executed | `overlay.py:91-111`; file FourCC `FMP4` | MPEG-4 Part 2 may not play in browsers |
| Labelling / evaluation | Label template, OpenCV click tool, precision/recall at a pixel tolerance | Own code | Ground-truth workflow | **Implemented, tested on synthetic data only; never used on real frames** | `ball/labels.py`, `ball/annotate.py`; no `annotations/` directory | No labels, so no accuracy numbers |

---

## 5. Pipeline in execution order

Every stage writes to a new run directory. `export.prepare_run_dir` (`tennis_fh/export.py:33`) refuses a non-empty directory, and `check_writable` (`:42`) refuses to overwrite a file.

### 5.1 Video loading, frame numbering, timestamps

- **In:** `data/videos/video_1.mp4`.
- **Internals:** `video_io.probe_video` (`video_io.py:26`) reads the size, fps and frame count with OpenCV, and with ffprobe when it is on PATH. `iter_frames` (`:77`) decodes frames in order and yields `(frame_index, frame_index / fps, frame)`. Timestamps are therefore computed from the frame index (`:92`), not read from container timestamps. `sha256_file` fingerprints the video.
- **Out:** a `video` block in every output JSON, holding the SHA-256, width, height, fps and frame count.
- **Can fail:** variable-frame-rate video, which would make index/fps timestamps wrong; frame-count mismatches; missing ffprobe.
- **Validation:**
  - `tests/test_video_io.py` (3 tests) covers this stage.
  - run02 (cloud, ffprobe available) recorded `variable_frame_rate: false` and intervals of 0.033333–0.033334 s.
  - run03 (local) recorded `codec`, `variable_frame_rate` and `frame_interval_s` as `null`, because **ffprobe/ffmpeg are not installed locally** (verified).

### 5.2 Player detection

- **In:** full BGR frames.
- **Internals:** `YoloxPersonDetector` (`detection.py:6`):
  - letterboxes the frame to 640×640, padding with value 114;
  - runs the ONNX model on the CPU provider and decodes the anchor-free grid outputs (strides 8/16/32);
  - computes score = objectness × class-0 probability (`:39`) and keeps scores ≥ 0.3;
  - applies OpenCV NMS (IoU 0.45) and drops boxes shorter than 40 px.
- **Out:** person boxes and scores per frame, stored in `tracks.json` (all detections, with track IDs).
- **Can fail:** occlusion, people close together, the far player being small, ball kids and line judges detected as persons.
- **Validation:** `tracks.json` (25 tracks, 10,549 detections in run03); a visual check in `overlay.mp4`.

### 5.3 Tracking and target selection

- **In:** per-frame person boxes.
- **Internals:**
  1. `IouTracker.update` (`tracking.py:36`) predicts each track's box with a smoothed constant velocity. It matches greedily on IoU ≥ 0.2, or on IoU > 0 with a centre jump ≤ 0.6 box heights, and drops tracks unseen for more than 15 frames.
  2. `select_seed_track` in "near" mode (`target.py:43`) considers tracks present in the first 60 frames for at least 5 frames, keeps the moving ones (mean motion > 2% of box height per frame) with feet in the lower half of the image, and picks the largest.
  3. `build_target_chain` (`target.py:83`) can relink the target to a later track, based on gap, distance, size ratio and HSV-histogram similarity (`appearance.py`: 16×8 H–S bins from 10–60% of the box height, Bhattacharyya similarity).
- **Out:** `pose_raw.json` → `target`, and `qc_report.json` → `tracking`.
- **Result (verified, run03):**
  - target = track 1, frames 0–835, one segment, 0 relinks, 0 gaps; 14 candidates considered;
  - box height min 233.9 / median 313.2 / max 399.1 px;
  - appearance similarity to the reference: min 0.615, p05 0.677, median 0.757.
- **Can fail:** identity switches when players cross (unlikely here, because the players are on opposite sides of the net); wrong target choice.
- **Validation:**
  - QC flags for identity jumps and size changes;
  - `requires_manual_confirmation: true` with `manual_review_status: "pending"`, so **nobody has confirmed the target yet**;
  - tests `tests/test_tracking.py` (2) and `tests/test_target_and_metadata.py` (9).

### 5.4 Pose inference and keypoint confidence

- **In:** the full frame plus the target box.
- **Internals:**
  - `RTMPoseBackend.estimate` (`pose/rtmpose_backend.py:43`) calls rtmlib's `RTMPose` with the box.
  - rtmlib crops the box with 1.25 padding (recorded as `bbox_padding`), resizes to 192×256 (w×h) and runs the ONNX model.
  - It decodes the SimCC x/y distributions to 26 keypoints mapped back to original pixels.
  - Coordinates are rounded to 0.01 px and scores to 4 decimals (`pipeline.py:140`).
- **Out:** `pose_raw.json` → `frames[i].pose.keypoints = [[x, y, score] × 26]`, in original 2560×1440 pixels. There is no smoothing or interpolation (`coordinate_system.notes`).
- **Confidence handling:**
  - QC labels score < 0.3 as "missing" and 0.3–0.5 as "low" (`qc.py:149-151`), but **keeps every value**.
  - Scores are SimCC maxima and are not calibrated probabilities: 67 values exceed 1.0, with a maximum of 1.1204.
- **Can fail:** fast arm motion causing motion blur at 30 fps, self-occlusion from the rear camera view, left/right swaps, and racket confusion near the hand.
- **Validation:**
  - QC statistics (`qc_report.json`) and the review summary (`run03_rtmpose_review/`).
  - A spot re-check that re-ran RTMPose in memory on frames 0, 295, 380, 630 and 790 and reproduced the stored values exactly (Recorded in `pose_review_summary.json` → `real_inference_verification.spot_check`).
  - `tests/test_rtmpose_backend.py`: 2 tests with a synthetic ONNX stand-in.
  - **No accuracy measurement against human keypoints exists.**

### 5.5 Ball detection: YOLOX tiled

- **In:** full frames, every frame in ball02_full.
- **Internals** (`ball/detectors.py:33-117`):
  1. Split the frame into 15 overlapping 640×640 tiles (5 columns × 3 rows; overlap ≥ 96 px; the last row and column sit flush with the frame edge; `tiling.py:6-20`). Each tile is fed at native resolution, with no downscaling.
  2. Decode YOLOX and compute score = objectness × class-32 probability (`detectors.py:29`); keep scores ≥ 0.05.
  3. Apply per-tile IoU NMS at 0.3 (`:89`).
  4. Map boxes back to frame pixels (`tiling.py:27`).
  5. Keep boxes whose longest side is 3–64 px, and drop candidates whose centre lies in the scoreboard region `[458, 1225, 820, 1355]`.
  6. Merge across tiles greedily by centre distance ≤ 12 px (`tiling.py:35`), keeping the highest score and recording `n_merged` and the tiles involved.
  7. Keep the top 5 candidates.
- **Note:** the cross-tile step is a **distance-based duplicate merge**, not IoU NMS. IoU NMS is applied only within each tile.
- **Out:** `ball_raw.json` → `frames[i].detections.yolox_tiled`, containing:
  - `status`: `detected` or `no_detection`;
  - `best`, or `null`;
  - `candidates`, each with `cand_id`, `x`, `y`, `bbox_xyxy`, `score`, `tiles` and `n_merged`.
- **Can fail:** blurred balls, the ball over the net or crowd, yellow shoes, the far player's yellow shirt, and the ball occluded by the racket.
- **Validation:**
  - unit tests for coordinate mapping, tile coverage, boundary duplicates and region exclusion (`tests/test_ball.py`);
  - review contact sheets and videos;
  - **no labelled precision or recall.**

### 5.6 Ball detection: motion baseline

- **In:** the current frame and the previous video frame.
- **Internals** (`ball/detectors.py:119-162`):
  1. Compute the absolute grey-level difference and keep pixels ≥ 20.
  2. AND that with the HSV range `[30, 60, 140]`–`[60, 255, 255]` (yellow-green).
  3. Dilate with a 3×3 kernel and find connected components with area 6–500 px and aspect ratio ≤ 4.
  4. Score each blob as the fraction of ball-coloured pixels in its box, a heuristic. Keep the top 5.
- Frame 0 is `not_evaluable` because it has no previous frame.
- **Out:** `ball_raw.json` → `detections.motion`.
- **Can fail:** a blurred ball that loses its colour; moving yellow objects such as shoes and the far player's shirt; camera panning.
- **Validation:** one synthetic unit test.
- **Note:** **the motion output is not consumed by the trajectory**; `trajectory.backend = yolox_tiled`.

### 5.7 Candidate filtering, trajectory linking and interpolation

- **In:** `ball_raw.json`, plus `run03_rtmpose/pose_raw.json` for the foot keypoints.
- **Internals** (`ball/trajectory.py`):
  1. Keep YOLOX candidates with score ≥ 0.3.
  2. Reject any candidate within 0.08 × target box height (about 25 px) of a target ankle, toe or heel keypoint whose score is ≥ 0.3. These are logged in `rejected` with the reason "likely shoe".
  3. Take the best remaining candidate per frame.
  4. If it is more than 220 px per frame from the previous point and a lower-ranked candidate is within the gate, use that candidate instead (logged).
  5. Start a new segment when the gap exceeds 4 frames or the step exceeds 220 px per frame.
  6. Fill gaps of 1–3 frames inside a segment by **linear interpolation in image space**. These points are marked `kind: interpolated`, with `det_id: null` and the method, endpoints and reason.
- **Out:** `ball_trajectory.json`, with segments of points (`detected`, `interpolated` or `manual_label`) and a `rejected` list.
- **Can fail:** linking a false positive into the path, wrong interpolation across a bounce or hit, and removing a real ball near the feet (for example at a bounce).
- **Validation:** unit tests for interpolation marking, max-gap handling, the empty case and the foot filter; video review. **No ground truth.**

### 5.8 Candidate hit intervals

- **In:** `ball_trajectory.json`, plus the target's wrist keypoints from `pose_raw.json`.
- **Internals** (`ball/hits.py`). There are two signals:
  1. **Direction change:** the image-space direction measured 2 points before and after a point turns by ≥ 60°, both motion vectors are at least 8 px, and the ball is within 0.75 target-box heights of a wrist whose score is ≥ 0.3.
  2. **Track gap/end:** a segment of ≥ 3 points ends near a wrist and restarts within 10 frames, or does not restart.

  Candidates closer than 3 frames are merged. `possible_bounce` is set when the ball is in the bottom 15% of the target box.
- **Out:** `hit_candidates.json` / `.md`, with `status: candidate_unverified` and **`contact_frame: null` always** (`hits.py:108`).
- **Can fail:** bounces, false trajectory points, wrist errors, and 2D proximity without 3D contact.
- **Validation:** one unit test. **There is no labelled contact data.**

### 5.9 Annotated video generation

- `ball/video_review.py` re-reads the original video and the stored JSON, and draws:
  - raw YOLOX candidates as thin red circles with their score;
  - motion candidates as cyan diamonds;
  - rejected candidates as a grey X;
  - linked trajectory points as a thick green ring labelled "unverified";
  - interpolated points as a dashed orange ring labelled "not observed";
  - a header showing the frame number, timestamp, statuses and hit interval.
- A footer on every frame states that nothing is human-verified.
- It writes H.264 at the source resolution and fps, then re-opens every output and decodes it fully. It also checks that the input SHA-256 values are unchanged (`manifest.json`).

### 5.10 Human review and labelling

- **Implemented** (`ball/labels.py`, `ball/annotate.py`):
  - a label template with `visibility` ∈ {visible, occluded, out_of_frame, uncertain}, x/y, annotator and time;
  - detector suggestions kept in a separate field;
  - a click tool;
  - evaluation of top-1 and any-candidate recall, precision and localisation error at an 8 px tolerance.
- **Not done:** no labels exist, and the GUI has not been exercised on real frames.

---

## 6. Key conceptual distinctions

| Pair | Difference in this project |
|---|---|
| Detection vs tracking | Detection finds objects in **one frame** (YOLOX boxes). Tracking links them **across frames** into identities (the IoU tracker for people; the trajectory linker for the ball). |
| Pose estimation vs action recognition | RTMPose gives 26 body points per frame. It does **not** say "this is a forehand". Forehand recognition is not implemented; the four windows came from visual review. |
| Raw ball detections vs linked trajectory | `ball_raw.json` lists every candidate (up to 5 per detector per frame). `ball_trajectory.json` picks at most one per frame using heuristics. A linked point is still unverified. |
| Detected vs interpolated point | Detected: the detector produced a candidate at that position. Interpolated: a straight-line guess between two detected points; nothing was observed there. |
| Candidate hit interval vs confirmed contact | A candidate is an interval [a, b] where the ball turned or vanished near a wrist. Confirmed contact would need human or high-speed evidence. `contact_frame` is never set. |
| Model confidence vs accuracy | A score is the model's internal response (YOLOX objectness × class probability; SimCC peak for pose). Accuracy can only be measured against human labels. A shoe can score 0.71 (verified among the rejected candidates in ball02). |

### Why the tennis ball is hard to detect here

1. **It is tiny.** The linked YOLOX boxes in ball02 have a median side of 17.6 px (p5 11.0, p95 32.3) in a 2560×1440 frame. Feeding the whole frame to a 640 px model shrinks everything by 4×, so the ball becomes about 3–8 px. The earlier 6-frame probe found full-frame sports-ball scores of 0.003–0.07 (Session-only; summarised in `docs/ball_tracking_proposal.md`).
2. **Motion blur.** At 30 fps a fast ball becomes a streak whose colour washes out into the court colour.
3. **Look-alikes.** The near player's shoes are yellow, the far player wears a yellow shirt, and there are line markings and advertising.
4. **Occlusion.** The racket, the player's body, the net and the scoreboard.
5. **COCO's class is generic.** "Sports ball" covers footballs, basketballs and so on, and was not trained on broadcast tennis.
6. **The camera pans**, which makes simple frame differencing noisy.

---

## 7. Experiment history (chronological)

Times are UTC. The local machine is UTC+5:30.

| Run/experiment | Objective | Input | Configuration | Work performed | Existing outputs | Findings | Limitations |
|---|---|---|---|---|---|---|---|
| **run02_detect_track** (2026-10-22 06:55; cloud sandbox) | Detect and track people; select the target | `Trimmed_without_any_point_1.mp4` (same SHA-256 as `video_1.mp4`) | YOLOX-m person, near target; Linux, Python 3.12.3, OpenCV 4.13.0.92, ORT 1.24.4 | Detection + tracking + QC. **Pose not run**: weights blocked by the sandbox network. | **Workspace root:** `pose_raw.json`, `qc_report.json/.md`, `tracks.json`, `video_metadata.json`, `overlay.mp4` (H.264), `contact_sheet.jpg`; bundled in `files.zip` | Target T1 0–835; 27 tracks; 69 scoreboard-overlap frames; ffprobe: constant 30 fps, 27.887 s | Not in `runs/`; different environment from run03; no pose |
| run01 | — | — | — | **Not found anywhere**; no evidence it exists | — | — | Unknown |
| **run03_rtmpose** (2026-10-22 08:01; local Windows) | Add RTMPose pose estimation | `tennis-fh/data/videos/video_1.mp4` | `configs/first_clip.yaml`; RTMPose-m Halpe26, CPU | Detection + tracking + pose + QC + overlay | `runs/.../run03_rtmpose/*` | 836/836 poses, 0 failures; 25 tracks; T1 0–835 | ffprobe missing; overlay is `mp4v` |
| **Pose review artifacts** (2026-10-22 08:37) | Compact, uploadable pose review; check that inference was real | run03 outputs (read-only) | `scripts/make_review_artifacts.py --spot-check 0,295,380,630,790` | Per-joint statistics; forehand-window samples; ball status; spot re-inference | `runs/.../run03_rtmpose_review/*` | Spot check reproduced exactly; 0 absent values; wrists weakest | Derived statistics only; no ground truth |
| **Ball probe** (2026-10-22, about 08:45) | Can YOLOX see the ball? Full frame vs tiles | 6 frames (100, 290, 300, 380, 630, 790) | Ad-hoc script | Compared class-32 scores; visual check of crops | **Session-only** (scratchpad); summarised in `docs/ball_tracking_proposal.md` | Full frame 0.003–0.07; tiles 0.52–0.85; top tile candidate was the ball in 6/6 (visual) | Script and crops not in the repository; 6 frames is not an evaluation |
| **ball01_baseline** (finished 2026-10-22 09:14) | First ball detection run | video_1.mp4 | `configs/ball_first_clip.yaml`, `frames.mode = review_set` (windows + every 5th frame) | YOLOX tiled + motion on **253 / 836 frames** | `runs/.../ball01_baseline/ball_raw.json`, `ball_summary.md`, `review/*.jpg` | YOLOX candidate in 204/253; motion in 209/253; shoes are a false-positive source | Sparse sampling outside the windows |
| ball01 trajectory + hits (09:15) | Link points and propose hit intervals | ball01 + run03 | Foot filter on; trajectory defaults | First hits version (17 noisy intervals) **replaced** after tightening the rules; v1 moved to the session scratchpad | `ball_trajectory.json`, `hit_candidates.json/.md` (v2) | 81 segments (77 are 1 frame long); 7 hit intervals, all in windows | Fragmented because of sampling |
| ball01 video review (09:44) | Visual review videos | ball01 outputs | `video-review` defaults (pad 10) | 4 window videos + full clip | `ball01_baseline/video_review/*` | All decode; inputs unchanged | Full clip flickers (every-5th-frame sampling) |
| **ball02_full** (started about 09:53, finished 2026-10-22 16:05) | Detection on every frame | video_1.mp4 | `ball_first_clip.yaml` + `--frames all` | YOLOX tiled + motion on **836 / 836** | `runs/.../ball02_full/ball_raw.json` etc. | See §8; detections identical to ball01 on the 253 shared frames | Recorded `timing_s.yolox_tiled = 22257.7` **includes about 5.3 h of laptop sleep** (Session-only evidence) |
| ball02 trajectory, hits, videos (16:05–16:06) | Continuous trajectory | ball02 + run03 | Same parameters as ball01 | Trajectory, hits, 5 videos | `ball02_full/ball_trajectory.json`, `hit_candidates.*`, `video_review/*` | 34 segments; 17 hit intervals (7 in windows) | Unverified |

---

## 8. Ball-tracking results audit: latest run `ball02_full`

All numbers are **Verified** from `runs/trimmed_without_any_point_1/ball02_full/*.json` using `scripts/ball_run_stats.py`. **These are coverage numbers, not accuracy numbers.**

| Quantity | Value |
|---|---|
| Total video frames | 836 |
| Frames processed: YOLOX / motion | 836 / 836 (contiguous 0–835; no frames unprocessed) |
| Frames with ≥1 YOLOX candidate | 662 (79.2%); `no_detection` in 174 |
| Frames with ≥1 motion candidate | 695 (83.1%); `no_detection` in 140; `not_evaluable` in 1 (frame 0) |
| Frames with no candidate from either detector | 27 |
| Frames with a YOLOX candidate only / a motion candidate only | 114 / 147 |
| Total candidates: YOLOX / motion | 886 / 3,058 (motion averages 3.66 per frame) |
| Frames with 2+ candidates: YOLOX / motion | 187 / 684 |
| YOLOX frames whose best score is ≥ 0.3 (trajectory threshold) | 473 |
| Rejected by the trajectory step | 48 = 47 foot filter ("likely shoe") + 1 step-gate substitution |
| Rejected candidates that were YOLOX's top candidate | 30 |
| Rejected shoe candidate scores | median 0.508, maximum 0.71 |
| Trajectory segments | 34; length (frames) min 1, median 11, p90 45.6, max 69 |
| Segments by length | 1 frame: 5; 2–4: 3; 5–14: 13; 15–29: 6; ≥30: 7 |
| Longest segments | 343–411 (2.3 s), 277–336 (2.0 s), 98–147, 19–66, 537–576 |
| Points: detected / interpolated / manual | 448 / 134 / 0 |
| Frames with any trajectory point | 582 of 836 (448 detected + 134 interpolated); 254 have none |
| Interpolation reason | All 134 are `no_detection` (real gaps of 1–3 frames, not sampling gaps) |
| YOLOX candidate ≥ 0.3 but not linked | 25 frames |
| Linked YOLOX box size | median side 17.6 px (p5 11.0, p95 32.3) |
| Linked score | p5 0.376, median 0.716, p95 0.829 |
| Hit-candidate intervals | 17 |
| Contact frame | **Undetermined for all candidates** (`contact_frame: null`) |
| Accuracy vs human labels | **Not measured. No labels exist.** |

**Hit intervals (ball02_full, frames):**
- 53–58, 104–108, 118–123, 192–200, 207–212;
- **284–288, 297–302** (fh_candidate_1);
- **374–378, 383–388** (fh_candidate_2);
- 459–464, 482–487, 555–560;
- **625–630, 642–651** (fh_candidate_3);
- 703–709, 718–723;
- **795–800** (fh_candidate_4).

**Comparison with ball01_baseline** (253 sampled frames):
- 81 segments, 77 of them a single frame; 148 detected and 23 interpolated points; 18 rejected (all foot filter, 8 of them the top candidate); 7 hit intervals.
- On the 253 frames both runs processed, YOLOX and motion candidates are **identical** (253/253 for each), so the inference is deterministic.

**False-positive patterns observed** (visual review of contact sheets and videos; qualitative):
1. The near player's yellow shoes, from both detectors.
2. The far player's yellow shirt (motion).
3. Body parts and the racket in motion (motion).
4. Blurred-ball misses, especially around racket contact.

**Coverage vs accuracy.** 79% YOLOX coverage means "79% of frames produced at least one candidate". It does **not** mean the ball was found in 79% of frames. Some candidates are shoes, and some frames where the ball is visible may have none. Precision and recall need human labels.

---

## 9. Pose estimation audit (run03_rtmpose)

Verified from `runs/.../run03_rtmpose/pose_raw.json`, `qc_report.json`, and `run03_rtmpose_review/pose_review_summary.json`.

| Item | Value |
|---|---|
| Frames processed / with target / with pose | 836 / 836 / 836; `pose_failures: 0` |
| Keypoints | Halpe26: 26 points per frame; row `[x, y, score]` in original pixels |
| Model / backend | RTMPose-m SimCC Halpe26 (body7 pretraining per the file name); rtmlib 0.0.16 → ONNX Runtime 1.31.0, CPU |
| Keypoint cells | 21,736 (836 × 26) |
| Absent values (null or non-finite) | **0** |
| Score < 0.3 ("missing" in QC) | 81 (0.37%) |
| 0.3 ≤ score < 0.5 (low) | 1,603 (7.37%) |
| Score ≥ 0.5 | 20,052 (92.25%) |
| Score distribution | min 0.174, p05 0.458, median 0.724, p95 0.877, max 1.120 (67 values > 1) |
| Weakest joints (share of frames ≥ 0.5) | left_small_toe 50.96%, right_wrist 54.90%, left_wrist 55.38% |
| Right wrist | median 0.515; 1.56% < 0.3; 43.54% low |
| Left wrist | median 0.515; 0.84% < 0.3; 43.78% low |
| Right wrist in the windows (median / min / n < 0.3 / n low) | fh1 0.523 / 0.289 / 1 / 9 of 22; fh2 0.621 / 0.383 / 0 / 4 of 22; fh3 0.569 / 0.342 / 0 / 12 of 31; fh4 0.509 / 0.311 / 0 / 12 of 31 |
| Tracking continuity | One track for all frames; 0 gaps; 0 relinks; 0 identity flags |
| Occlusion / graphics | The scoreboard overlaps the target box in 69 frames (max 8.8% of the box): 196–210, 212, 217–230, 235–238, 711, 713–716, 718, 721, 725–736, 740–742, 748–760. None are in the forehand windows. |
| Usable segments (QC) | 0–195, 239–710, 761–835 |
| Real-inference evidence | Backend `rtmpose`; ONNX SHA-256 matches the local rtmlib cache; 5,442 distinct scores and 21,697 distinct positions (the test fake has 1 position and 2 scores); spot re-inference matched with 0.0 px difference |

**Low score ≠ absent.** Every keypoint has coordinates and a score. A score below 0.3 means the model's response was weak, not that the joint is missing. The coordinates may still be roughly right (or wrong). Genuinely absent data (`null` or no pose) is counted separately and is 0 here.

**Is this sufficient for preliminary biomechanics?**
- It is adequate for **exploratory, qualitative** analysis of the trunk, legs and shoulders, which mostly score ≥ 0.5.
- It is **not yet adequate for quantitative wrist or forearm kinematics around contact**, because:
  1. about 44% of wrist values are low-confidence;
  2. there is no keypoint ground truth;
  3. data is 2D only, so depth is unknown;
  4. at 30 fps the arm moves far between frames;
  5. left/right swaps for a rear-view player have not been reviewed;
  6. the dominant hand is `not_evaluated` in the metadata.

**Still to validate:**
- a sample of human keypoint labels to compute PCK or a pixel error;
- a manual check of target identity;
- handedness confirmation;
- a review of left/right consistency.

---

## 10. Testing, reproducibility and software quality

**Tests (Verified, run during this audit):** 36 collected, 36 passed, 0 skipped. The run used `python -B -m pytest -p no:cacheprovider` with `PYTHONDONTWRITEBYTECODE=1`.

| File | Tests | Covers |
|---|---|---|
| `tests/test_video_io.py` | 3 | Probing; stride and timestamps; time window |
| `tests/test_tracking.py` | 2 | Stable IDs across short misses; new ID after max age |
| `tests/test_target_and_metadata.py` | 9 | Near selection, relink recorded or rejected, surface vocabulary, height source rules, surface policy (5 cases) |
| `tests/test_pipeline.py` | 4 | End-to-end on a synthetic video with fake detector/pose; missing target as `null`; refusal to overwrite; pose-not-run status; scoreboard occlusion flag |
| `tests/test_rtmpose_backend.py` | 2 | Mapping of an ONNX SimCC stand-in to frame pixels; rejection of a wrong keypoint count |
| `tests/test_ball.py` | 16 | YOLOX decode + tile→frame mapping; tile coverage; tile-boundary duplicates; merge; explicit no-detection; motion on a synthetic ball; region exclusion; frame selection; ball run preserves existing runs; trajectory interpolation and max gap; empty trajectory; hit intervals with `contact_frame: null`; labels and evaluation; foot filter; video review keeps resolution, fps and inputs; dashed circle |

**What the tests do not establish:**
- detection, pose or trajectory accuracy on real footage;
- the correctness of the real YOLOX or RTMPose weights (they use fakes or stand-ins);
- the labelling GUI;
- runtime performance.

**They establish software correctness, not model accuracy.**

**Reproducibility evidence (Verified):**
- Every run output records the video SHA-256, the full configuration, the package versions, the platform and the model file SHA-256.
- Run directories refuse to be overwritten.
- The pose review JSONs record SHA-256 values for 7 run03 files; these still match today.
- The video-review manifests record input SHA-256 values before and after rendering.
- ball01 and ball02 give identical detections on the 253 shared frames.
- The pose spot re-check reproduced exactly.

**Environment issues:**
- ffmpeg and ffprobe are not installed, so run03 has `codec`, `variable_frame_rate` and `frame_interval_s` set to `null`, and `overlay.mp4` falls back to `mp4v`.
- OpenCV's FFMPEG H.264 encoder fails (no openh264 DLL); review videos use Windows Media Foundation instead.
- The RTMPose ONNX file lives outside the repository (`~/.cache/rtmlib/hub/checkpoints/`).
- There is no Git, so code changes are not versioned. `tennis-fh-stage1-4.zip` holds an earlier code snapshot: 34 of its 36 files are identical to the current files; `README.md` and `configs/first_clip.yaml` differ (the video path was renamed and the README gained the ball section).
- Recorded and installed versions agree for the local runs. run02 (cloud) used different versions (Python 3.12.3, OpenCV 4.13.0.92, ORT 1.24.4) and found 27 tracks where run03 found 25.

---

## 11. Compute and storage (recorded or verified)

| Item | Value | Status |
|---|---|---|
| YOLOX tiled, ball01 | 885.4 s for 253 frames ≈ **3.5 s per frame** (15 tiles) | Recorded |
| YOLOX tiled, ball02 | Recorded 22,257.7 s, **including about 19,234 s of system sleep**; active ≈ 3,020 s ≈ 3.6 s per frame | Recorded value; sleep correction is Session-only (Windows power log + progress log) |
| Motion | 7.9 s / 253 frames; 36.6 s / 836 frames (about 0.04 s per frame) | Recorded |
| RTMPose run03 runtime | Not recorded | Not available |
| Video rendering, ball01 | About 43 s for all five videos | Session-only |
| Storage | ball01 403 MB, ball02 405 MB (mostly `full_clip_f0-835.mp4`, 375 MB each); `run03_rtmpose/overlay.mp4` 21 MB; `yolox_m.onnx` 101 MB; input video 42 MB | Verified |

---

## 12. Discrepancies and unknowns

| # | Issue | Evidence |
|---|---|---|
| 1 | Root-level `pose_raw.json`, `qc_report.*`, `tracks.json`, `overlay.mp4` and `contact_sheet.jpg` come from **run02_detect_track (no pose)**, not from run03. It is not verifiable which overlay was "uploaded and reviewed" earlier. | `run_id` fields in the root files |
| 2 | Video filename differs: `Trimmed_without_any_point_1.mp4` (run02, metadata) vs `video_1.mp4` (run03 onward). The SHA-256 is identical, so it is the same content. | `video.sha256` |
| 3 | Duration: 27.887 s (ffprobe, run02) vs 27.867 s (OpenCV, run03). | Run JSONs |
| 4 | Track count: 27 (run02, cloud) vs 25 (run03, local). The target is the same (T1 0–835); the different library versions likely explain it, but this was not investigated. | `tracks.json` files |
| 5 | The README command example uses `--run-id run02_rtmpose`, but the existing run is `run03_rtmpose`. No `run01*` or `run02_rtmpose` directories exist. | `tennis-fh/README.md:38` |
| 6 | The README says tiling costs "about 2.2 s per frame" and `--frames all` takes "about 30 min". Measured: about 3.5 s per frame and about 50 min of active compute. | `README.md:79,131`; `ball_raw.json` → `run.timing_s` |
| 7 | The README says YOLOX scores shoes "up to about 0.84". The maximum score among the 47 foot-filter rejections in ball02 is **0.71**. The 0.84 figure likely came from reading a contact-sheet label that showed the frame's best score, which belonged to the ball. Treat 0.84 as unsupported. | `README.md:130`; `ball_trajectory.json` → `rejected` |
| 8 | ball02 `timing_s` includes laptop sleep. | Session-only |
| 9 | ball01 `hit_candidates.json` is a second version; the first (17 intervals, looser rules) is not in the repository. | Session-only |
| 10 | The ball probe (full frame vs tiles) and the HSV calibration samples are not stored in the repository. | `docs/ball_tracking_proposal.md` only |
| 11 | The four forehand windows come from earlier visual review (Claude Chat). The repository contains them only as configuration; the reasoning behind them is not stored. | `ball/config.py:8-13` |
| 12 | `docs/ball_tracking_proposal.md` proposes about 250 manually labelled frames with 20% double annotation. **None of this has been carried out.** | No `annotations/` directory |
| 13 | rtmlib's expected input colour order: frames are passed as BGR (`input_color_order_passed: bgr`), and this audit did not independently verify rtmlib's internal assumption. | `pose/rtmpose_backend.py:44` |
| 14 | Model-weight training data and licences: the Apache-2.0 labels come from configuration and upstream documentation. The weight files ship without licence files, and the training-dataset terms (COCO; the Body7 datasets) were not verified. | `config.py` → `model_license` |
| 15 | Footage rights are unknown (`source.reference: null`; Australian Open broadcast branding). | `data/metadata/trimmed_without_any_point_1.yaml` |
