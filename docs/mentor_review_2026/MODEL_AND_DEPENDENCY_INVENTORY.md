# Model and dependency inventory

Paths are relative to `E:\Work\PRJ 1\`. Each fact is labelled with its source:

| Label | Meaning |
|---|---|
| **V** | Verified in this audit: code, output file, installed package metadata or file hash |
| **R** | Recorded by the pipeline in an output file |
| **U** | Upstream documentation or general knowledge; not verifiable from local files |
| **NV** | Not verified |

**No model in this project was trained or fine-tuned by us** (V: there is no training code, training config or custom checkpoint anywhere in the repository). Everything is pretrained inference plus hand-written algorithms.

---

## 1. YOLOX-m: person detector (component A)

| Field | Value |
|---|---|
| Architecture | YOLOX-m: anchor-free one-stage detector with a decoupled head; ONNX export. Output tensor `[1, 8400, 85]` = 8400 grid cells over strides 8/16/32 at 640×640; 85 = 4 box + 1 objectness + 80 COCO classes (V, from the ONNX output shape inspected during the session and the decode code) |
| Paper | Ge et al., "YOLOX: Exceeding YOLO Series in 2021", arXiv:2107.08430 (U) |
| Provider | Megvii-BaseDetection/YOLOX GitHub release `0.1.1rc0` (R: `configs` default `model_source_url`) |
| File | `tennis-fh/models/yolox_m.onnx`, 101,259,744 bytes, SHA-256 `21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f` (V; matches the README's expected hash) |
| Training | Pretrained on COCO by the YOLOX authors (U). No fine-tuning by us (V) |
| Input / preprocessing | BGR frame letterboxed to 640×640 with pad value 114, uint8 → float32, CHW, no normalisation (V `tennis_fh/detection.py:29-42`) |
| Output used | COCO class 0 (person). Score = objectness × class prob (V `detection.py:39`) |
| Thresholds | score ≥ 0.3, NMS IoU 0.45, min box height 40 px (V `tennis_fh/config.py`; R `pose_raw.json` → `models.detector`) |
| Runtime | ONNX Runtime 1.31.0, `CPUExecutionProvider` (V `detection.py:14` `providers=["CPUExecutionProvider"]`) |
| Licence | Apache-2.0 (R: config `model_license`; U: YOLOX repository licence). No licence file ships with the `.onnx` (V) |
| Why chosen | Apache-2.0 licence (avoids AGPL Ultralytics), a single ONNX file, CPU-friendly, standard COCO person class (design choice recorded in README and proposal) |
| Strengths for tennis | Reliable for large near-court players (target box 234–399 px tall) |
| Limitations | Generic COCO detector. It detects every person (25 tracks: players, ball kids, officials). The far player is about half the size. No tennis-specific training |
| Executed? | Yes: run02 (cloud) and run03 (local) |

## 2. YOLOX-m: "sports ball" detector (components D, E)

| Field | Value |
|---|---|
| Model | **The same file** as §1. No new weights and no fine-tuning (V: `ball_raw.json` → `backends.yolox_tiled.sha256` equals the person-detector SHA-256) |
| Class | COCO class index 32 = "sports ball". Score = objectness × class-32 probability (V `tennis_fh/ball/detectors.py:12,25-30`) |
| How the class is identified | Hard-coded index `COCO_SPORTS_BALL = 32` in COCO's 80-class order (V code; U: COCO class list). There is no class-name lookup in the ONNX file |
| Input | 15 native-resolution tiles of 640×640 per 2560×1440 frame (overlap 96 px; V `ball/tiling.py`, `ball/config.py`). A full tile is not resized (ratio 1.0) |
| Thresholds | Per-tile score ≥ 0.05, per-tile NMS IoU 0.3, box side 3–64 px, cross-tile centre-distance merge 12 px, top-k 5, scoreboard region excluded (V `ball/config.py:20-34`; R `ball_raw.json` → `backends`) |
| Runtime | ONNX Runtime 1.31.0, CPU; about 3.5 s per frame (R ball01: 885.4 s / 253 frames) |
| Why chosen | Already available, Apache-2.0, no new download. Tiling was tested against full-frame input before committing (Session-only probe) |
| Limitations | "Sports ball" is not tennis-specific. Scores are uncalibrated. Yellow shoes are a known false positive. CPU cost scales with tile count |
| Executed? | Yes: ball01_baseline (253 frames) and ball02_full (836 frames) |

## 3. RTMPose-m Halpe26: pose estimator (component C)

| Field | Value |
|---|---|
| Model variant | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605` (R `pose_raw.json` → `models.pose.model_reference`, `onnx_file`) |
| Name components | m = medium size; SimCC = coordinate-classification head; `body7` pretrain + train; Halpe26 keypoints; 700 epochs; 256×192 input; checkpoint date 2023-06-05 (U: MMPose naming convention) |
| Architecture | RTMPose: CSPNeXt backbone with a SimCC-based head (1D x/y classification per keypoint) (U: Jiang et al., "RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose", arXiv:2303.07399) |
| Training data | "Body7", which MMPose documentation describes as a merge of seven public human-pose datasets (U; NV locally). Not trained by us (V) |
| File | ONNX at `~/.cache/rtmlib/hub/checkpoints/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx`, **outside the repository**. SHA-256 `26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf` (V: the hash matches the recorded value) |
| Download source | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip` (R) |
| Inference library | rtmlib 0.0.16, `RTMPose(model, model_input_size=(192, 256), backend="onnxruntime", device="cpu")` (V `tennis_fh/pose/rtmpose_backend.py:25`; R runtime block) |
| Runtime | ONNX Runtime 1.31.0, device `cpu`; available providers are CPU and Azure only (V) |
| Input / preprocessing | Full BGR frame + target box. rtmlib crops the box with 1.25 padding and resizes to 192×256 (w×h) (R `bbox_padding`, `input_size_wh`). Colour order passed: BGR (R). rtmlib's internal expectation is NV in this audit |
| Output | 26 keypoints `[x, y, score]` in original pixels, rounded to 0.01 px / 4 decimals (V `tennis_fh/pipeline.py:140`) |
| Keypoint convention | Halpe26: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles, head, neck, hip (pelvis centre), big toes, small toes, heels (V `tennis_fh/keypoints.py`) |
| Score semantics | SimCC maximum response; not a calibrated probability; can exceed 1 (67 values > 1, max 1.1204) (V) |
| QC thresholds | < 0.3 = "missing" label (value kept); 0.3–0.5 = low; ≥ 0.5 = OK (V `tennis_fh/qc.py:150-151`) |
| Licence | Apache-2.0 (R config `model_license`; U: MMPose repository). No licence file with the ONNX (V). The terms of the Body7 source datasets are NV |
| Why chosen | Real-time on CPU, Halpe26 includes **feet** (toes and heels, useful for footwork and the shoe filter), Apache-2.0, ONNX via a light library (rtmlib) without the full MMPose/MMCV stack (design rationale from README; no comparative experiment against other pose models in the repository) |
| Limitations | Single-person top-down: it depends on the target box. 2D only. Wrists weak (about 44% low). No tennis-specific fine-tuning. No ground-truth evaluation |
| Executed? | Yes: run03_rtmpose, 836/836 frames, 0 failures (V). Also the spot re-check of 5 frames in memory (R) |

## 4. Algorithms written for this project (no learned weights)

| Component | Algorithm | Key parameters | Code | Executed |
|---|---|---|---|---|
| B. Person tracker | Greedy IoU + centre-jump matching with constant-velocity prediction (velocity EMA 0.5) | IoU 0.2, jump ≤ 0.6 box heights, max age 15 frames | `tennis_fh/tracking.py` | Yes |
| B. Target selection | "near": moving track, feet in lower half, largest median height, present in first 60 frames | `selection_window_frames` 60 | `tennis_fh/target.py:43-80` | Yes; T1 |
| B. Relinking | Gap ≤ 30, distance ≤ 1.5 box heights, size ratio 0.6–1.6, HSV similarity ≥ 0.5 | `config.py` → `target` | `target.py:83-127`, `appearance.py` | Ran; 0 relinks |
| E. Tiling + merge | Grid tiles; per-tile NMS; centre-distance greedy merge | 640 / 96 / 0.3 / 12 px | `ball/tiling.py`, `ball/detectors.py:79-106` | Yes |
| F. Motion | Abs grey diff ≥ 20 ∧ HSV [30, 60, 140]–[60, 255, 255]; dilate 3×3; CC area 6–500, aspect ≤ 4 | `ball/config.py` → `motion` | `ball/detectors.py:119-162` | Yes; output not used by the trajectory |
| G. Shoe filter | Reject a candidate within 0.08 × box height of any target foot keypoint with score ≥ 0.3 | `FOOT_RADIUS_BOX_HEIGHTS` | `ball/trajectory.py:11-34` | Yes (47 rejections in ball02) |
| H. Trajectory | Greedy linking; step gate 220 px/frame; segment break if gap > 4 frames; linear interpolation for gaps ≤ 3 | `ball/config.py` → `trajectory` | `ball/trajectory.py:60-116` | Yes |
| J. Hit candidates | Direction change ≥ 60° (2-point baseline, ≥ 8 px motion) or track gap/end near a wrist (≤ 0.75 box heights); merge within 3 frames | `ball/hits.py:10-14` | `ball/hits.py` | Yes |
| K. Review video | OpenCV drawing; MSMF H.264 with `mp4v` fallback; decode verification | — | `ball/video_review.py` | Yes |
| Pose QC | Per-joint missing/low rates, displacement, scoreboard overlap, usable segments | `config.py` → `qc` | `tennis_fh/qc.py` | Yes |
| Labels / eval | Template, click tool, top-1 and any-candidate recall/precision at 8 px | — | `ball/labels.py`, `ball/annotate.py` | **Not run on real data** |

## 5. Software dependencies (installed in `tennis-fh/.venv`)

The installed versions match the versions recorded in every local run (V via `importlib.metadata`).

| Package | Installed | Required by | Licence (from package metadata, V) |
|---|---|---|---|
| Python | 3.14.0 | — | PSF (U) |
| numpy | 2.5.4 | `requirements.txt` (>= 1.26) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| opencv-python | 5.0.0.93 | `requirements.txt` (>= 4.9) | Apache 2.0 |
| onnxruntime | 1.31.0 | `requirements.txt` (>= 1.17) | MIT |
| jsonschema | 4.26.0 | `requirements.txt` | MIT |
| PyYAML | 6.0.3 | `requirements.txt` | MIT |
| rtmlib | 0.0.16 | `requirements-rtmpose.txt` (== 0.0.16) | Apache License 2.0 |
| onnx | 1.23.2 | `requirements-dev.txt` (tests) | Apache-2.0 |
| pytest | 9.1.1 | `requirements-dev.txt` | MIT |
| ffmpeg / ffprobe | **Not installed** | Optional (README) | — |

The cloud run run02 used Python 3.12.3, numpy 2.4.4, OpenCV 4.13.0.92 and ORT 1.24.4 on Linux (R: root `pose_raw.json`).

No Ultralytics or other AGPL package is installed or imported (V: `requirements*.txt`, imports).

## 6. Licensing summary and open questions

| Item | Licence / status | Evidence | Needs verification? |
|---|---|---|---|
| Project code | No licence file in `tennis-fh/` | V | Yes: choose one before sharing |
| YOLOX code + weights | Apache-2.0 | Config + upstream (U) | Confirm on the release page; COCO image terms for training data (U) |
| RTMPose / MMPose weights | Apache-2.0 | Config + upstream (U) | Body7 dataset terms vary; check for commercial use |
| rtmlib | Apache-2.0 | Package metadata (V) | — |
| OpenCV, ONNX Runtime, NumPy, PyYAML, jsonschema | Apache / MIT / BSD | Package metadata (V) | — |
| Broadcast footage | **Unknown**: `source.reference: null`; Australian Open branding | `data/metadata/trimmed_without_any_point_1.yaml` | **Yes.** Rights to store, annotate, publish frames, or train on it are unconfirmed |
