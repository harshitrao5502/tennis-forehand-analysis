# tennis-fh: video-to-pose prototype (stages 1–4)

Local pipeline that reads one tennis rally clip, detects and tracks people, selects one target player, estimates pose (RTMPose Halpe26 via rtmlib), and writes raw pose JSON, tracking JSON, video metadata, an annotated overlay video, a contact sheet and a QC report.

A separate, experimental ball module (`tennis_fh.ball`, see [Ball candidates](#ball-candidates-experimental)) finds unverified ball candidates and candidate hit intervals for manual review.

Not implemented yet, by design: forehand classification, phase segmentation, exact contact detection, racket tracking, normalisation, features, anthropometrics, comparison.

## What is (and isn't) in this repository

| Included | Not included (kept out of Git) |
|---|---|
| Code (`tennis_fh/`, `scripts/`), configs, schemas, tests, docs | The input video `data/videos/*.mp4`: broadcast footage, rights unknown. Get it privately from the project owner. |
| Run outputs as JSON/Markdown under `runs/` (pose, QC, ball candidates, trajectory, hit candidates, manifests), for reference and comparison | Model weights `models/*.onnx`: download them (see Setup); `yolox_m.onnx` is 101 MB, over GitHub's file limit |
| Clip metadata `data/metadata/*.yaml` | Rendered videos (`*.mp4`) and frame images (`*.jpg`) under `runs/`: they show broadcast frames and are large. Regenerate them with the commands below. |
| Mentor review pack `docs/mentor_review_2026/` (paths in it are relative to the original workspace, one level above this folder) | `.venv/`, caches |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the team workflow.

## Setup

Python 3.10+ and ffmpeg/ffprobe on PATH are recommended (ffprobe gives exact fps and variable-frame-rate checks; ffmpeg re-encodes the overlay to H.264).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-rtmpose.txt
pip install -r requirements-dev.txt
```

Detector weights (YOLOX-m, COCO, Apache-2.0, from the official Megvii release):

```bash
mkdir -p models
curl -L -o models/yolox_m.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx
```

Expected SHA-256: `21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f`

Pose weights (RTMPose-m Halpe26, Apache-2.0) are downloaded automatically by rtmlib on first run into `~/.cache/rtmlib/hub/checkpoints`. If that host is blocked, download the zip manually from the URL in `tennis_fh/config.py` (`pose.model`), extract it, and pass the `.onnx` path with `--pose-model`.

For GPU inference install `onnxruntime-gpu` instead of `onnxruntime` and pass `--device cuda`.

## Run

Put the clip in `data/videos/`, describe it in `data/metadata/<video_id>.yaml` (unknown values stay `null` / `unknown`), then:

```bash
python -m tennis_fh --config configs/first_clip.yaml --run-id run04_rtmpose   # pick an unused run id; run03_rtmpose already exists
```

Useful options: `--target near|far|track_id|seed_box`, `--track-id N`, `--stride N`, `--start S --end S`, `--pose-backend none`, `--no-overlay`.

Outputs go to `runs/<video_id>/<run_id>/`. The pipeline refuses to write into a non-empty run directory unless `--overwrite` is passed.

| File | Content |
|---|---|
| `pose_raw.json` | Per-frame target box, raw keypoints `[x, y, score]` in original pixels, model/config/environment metadata |
| `tracks.json` | Every detection with track IDs, plus track summaries |
| `video_metadata.json` | Source, surface (+ status/confidence), surface policy, camera notes, players, constraints, technical probe |
| `qc_report.json` / `.md` | Presence, gaps, size, occlusion and identity flags, per-joint confidence and jitter, usable segments |
| `overlay.mp4` | Annotated video with target inset |
| `contact_sheet.jpg` | Zoomed target crops at evenly spaced frames |

## Data rules

- Raw keypoints are never smoothed, interpolated or filtered. Missing targets are `null` with an explicit status.
- Normalised coordinates and features are reserved for separate files (`derived_data` in `pose_raw.json` records them as `not_computed`).
- Surface uses `grass | clay | hard | artificial_turf | carpet | unknown` with a status. With `dataset.preferred_surface` set, each video is classified as `preferred_match`, `preferred_match_unconfirmed`, `fallback` or `unknown_surface`; only `preferred_match` counts as a match.
- Player height is accepted only with status `reported`, `measured` or `confirmed` and a source.
- Target selection and every relink are marked for manual confirmation.

## Tests

```bash
python -m pytest -q
```

## Ball candidates (experimental)

`tennis_fh.ball` is separate from the pose pipeline. It reads the video, and optionally an existing pose run, but never writes into an existing run directory. Person detection, tracking and pose code are unchanged. Design and rationale: [docs/ball_tracking_proposal.md](docs/ball_tracking_proposal.md).

### Backends

| Backend | What it does | Weights / licence |
|---|---|---|
| `yolox_tiled` | Runs the existing `models/yolox_m.onnx` on overlapping 640 px tiles at native resolution (15 tiles for 2560x1440). Keeps COCO class 32 "sports ball". Merges duplicates across tiles. | YOLOX-m, Apache-2.0 (the same file as the person detector) |
| `motion` | Frame difference ∧ yellow-green HSV mask, then a connected-component size/shape filter | Own code, no weights |

Full-frame YOLOX at 640 px input shrinks the ball to about 2–4 px. On this clip it scores 0.003–0.07, so tiling is required. Tiling costs about 3.5 s per frame on CPU (measured on an Intel i5-13450HX), so the default frame set is `review_set`: every frame in the provisional forehand windows plus every 5th frame. No Ultralytics/AGPL code and no new weights are used.

### Commands

Run from `tennis-fh/`. Each command refuses to overwrite existing files.

```bash
# 1. detect -> runs/<video_id>/<run_id>/ball_raw.json, ball_summary.md, review/<window>.jpg
python -m tennis_fh.ball detect --config configs/ball_first_clip.yaml --run-id ball01_baseline
#    options: --frames review_set|windows|all, --every-n N, --no-yolox, --no-motion

# 2. create a label template (outside runs/) with original frame indices and detector suggestions
python -m tennis_fh.ball labels-init --ball-run runs/trimmed_without_any_point_1/ball01_baseline --out annotations/trimmed_without_any_point_1/ball_labels_v1.json

# 3. label in an OpenCV window (click = visible at point; a = accept suggestion; o/n/u = occluded/out_of_frame/uncertain;
#    z = zoom; d/p or arrows = next/prev; j = next unlabelled; q = save+quit). Saves after every change.
python -m tennis_fh.ball annotate --labels annotations/trimmed_without_any_point_1/ball_labels_v1.json --annotator YOUR_NAME

# 4. evaluate detections against labels -> <ball run>/evaluations/ball_eval_<utc>.json/.md
python -m tennis_fh.ball evaluate --ball-run runs/trimmed_without_any_point_1/ball01_baseline --labels annotations/trimmed_without_any_point_1/ball_labels_v1.json

# 5. trajectory (separate file). --pose-run skips candidates on the target's foot keypoints (yellow shoes are a
#    frequent false positive) and lists them under "rejected"; --labels lets labels override detections; --name for variants
python -m tennis_fh.ball trajectory --ball-run runs/trimmed_without_any_point_1/ball01_baseline --pose-run runs/trimmed_without_any_point_1/run03_rtmpose

# 6. candidate hit intervals from the trajectory and the pose run's wrists
python -m tennis_fh.ball hits --ball-run runs/trimmed_without_any_point_1/ball01_baseline --pose-run runs/trimmed_without_any_point_1/run03_rtmpose

# 7. annotated review videos (one per window plus the full clip) from the stored JSON; no re-detection.
#    Writes <ball run>/video_review/ with the MP4s, manifest.json (input hashes, verification) and an overlay-key README.
#    Options: --pad-frames N (context around windows, default 10), --codec avc1|mp4v, --no-full-clip, --out-name DIR
python -m tennis_fh.ball video-review --ball-run runs/trimmed_without_any_point_1/ball01_baseline
```

Review videos keep the source resolution and fps. H.264 is written through Windows Media Foundation when available, otherwise MPEG-4 Part 2 (`mp4v`). Media Foundation uses a fixed high bitrate, so the 2560x1440 full clip is about 375 MB.

Configuration defaults are in `tennis_fh/ball/config.py`, with clip settings in `configs/ball_first_clip.yaml`. The sections are `frames`, `yolox`, `motion`, `trajectory`, `hits` and `review`. The scoreboard region from the video metadata is excluded by default (`exclude_graphics_regions`).

### Output files

| File | Content |
|---|---|
| `ball_raw.json` | One record per processed frame. Each backend has a `status` (`detected`, `no_detection`, `not_evaluable`), `best` (or `null`) and every candidate `{cand_id, x, y, bbox_xyxy, score, ...}` in original pixels. Frames that were not processed are not listed. |
| `review/*.jpg` | Contact sheet for each provisional window: red circles are YOLOX candidates, cyan squares are motion candidates |
| `annotations/.../ball_labels_*.json` | Human labels: `visibility`, `x`, `y`, annotator, time. Detector `suggestion`s are stored separately and are never counted as labels. |
| `ball_trajectory.json` | Linked segments. Every point is `detected`, `manual_label` or `interpolated` (with method, endpoints and reason). Interpolation only fills gaps of at most `max_gap_frames`. |
| `hit_candidates.json/.md` | Intervals `[a, b]` with evidence (direction change or track gap near a target wrist, wrist distance, bounce flag). `contact_frame` is always `null`. |

### Limitations

- COCO "sports ball" is not a tennis-ball class. Scores are uncalibrated, and every candidate is unverified until it is labelled.
- Both backends fire on the near player's yellow shoes. In `ball02_full`, shoe candidates rejected by the foot filter scored up to 0.71, and 30 of them were YOLOX's top candidate, so a high score does not mean "ball". `motion` also fires on the far player's yellow shirt and misses blurred balls whose colour washes out. It is not evaluable on frame 0.
- In `review_set` mode, frames outside the windows are only every 5th frame, so the trajectory there is fragmented. Use `--frames all` (about 50 min on CPU for 836 frames) for continuous tracks; `ball02_full` is such a run.
- The trajectory is image-space only. Interpolation across a bounce or hit is wrong by construction.
- Hit candidates cannot tell a hit from a bounce near the player, and they never give an exact contact frame. At 30 fps the ball moves about 1 m between frames.
- The four forehand windows are provisional candidates from visual review, not detections.
- Broadcast footage: check your rights before redistributing labels or anything trained on them.
