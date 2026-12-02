# Ball tracking: proposal and implementation status

Status: Steps 1, 2 and 4 are implemented as a baseline in `tennis_fh/ball/` (see README, "Ball candidates"). Step 3 (choosing or training another model) is open until labelled evaluation results exist.

Implemented:
- YOLOX tiling with 640 px tiles and 96 px overlap at native resolution.
- Duplicate merging across tiles.
- Exclusion of the scoreboard region.
- Motion baseline.
- `ball_raw.json` with explicit `no_detection` / `not_evaluable` states.
- Label template, OpenCV labelling tool and evaluation.
- `ball_trajectory.json` with an explicit kind for every point.
- `hit_candidates.json` with `contact_frame: null`.

Deviation from the original plan:
- Hit candidates use the target's wrist keypoints from the pose run as the proximity reference.
- No racket is detected.

Initial probe on 6 frames (assistant visual check, not ground truth):
- Full-frame YOLOX scored 0.003–0.07 for the ball.
- Native-resolution tiles scored 0.52–0.85, and the top tile candidate was the ball in all 6 frames.

## Goals and non-goals

- Goal: per-frame 2D ball positions in image pixels for clips like `video_1.mp4` (2560x1440, 30 fps, broadcast view from behind the near baseline). These positions should be good enough to bracket *when* the target player's racket could have met the ball.
- Non-goal: exact racket-ball contact. At 30 fps a professional forehand ball moves roughly 1 m between frames, and contact lasts a few milliseconds, so contact almost always falls *between* frames. A ball close to the racket in the 2D image also says nothing about depth. The module will only ever produce **candidate hit intervals** with evidence. It will never produce a contact frame.

## Step 1: a small, manually verified reference set (before any model)

- Tool: a small OpenCV click-annotator inside the repo (`tennis_fh/ball/annotate.py`). It needs no new dependencies or licenses. CVAT (MIT) or Label Studio (Apache-2.0) are alternatives if a GUI is preferred. Check those licenses at install time.
- Frames to annotate:
  - All 106 frames in the four candidate forehand windows (282–303, 369–390, 618–648, 774–804).
  - Every 5th frame of the rest of the clip (about 145 frames), for negatives and far-court play.
- Labels per frame:
  - `visibility`: `visible | occluded | out_of_frame | uncertain`
  - `x, y` (ball centre in px, only when visible)
  - optional blur-streak endpoints
  - `annotator`, `annotated_utc`, `reviewed: bool`
- Double-annotate about 20% of the frames, by a second pass or a second person. This measures human disagreement in pixels, and that disagreement sets the evaluation tolerance. A detector cannot be held to a tighter standard than the labels.
- The reference set is stored in its own file (`annotations/ball_manual_v1.json`). Nothing else ever writes to it.

## Step 2: baselines, evaluated against the reference set

Both baselines have no new licence exposure:

| Baseline | What | Licence | Why |
|---|---|---|---|
| B0 | Classical motion: frame differencing plus colour/size/shape blob filter, masked to the court region | own code | No weights at all. Often surprisingly strong for a broadcast tennis ball. |
| B1 | YOLOX-m already in `models/` (COCO class 32 "sports ball"), run on **tiles at native resolution** (the detector already supports `tiles`) | Apache-2.0 (already in use) | Full-frame 640 px input shrinks the ball to about 2–4 px. Tiling keeps it at roughly 10 px or more. |

Metrics, reported separately for near-half court, far-half court and the forehand windows:
- Precision, recall and F1 per frame at distance tolerance τ, where τ = max(4 px, p95 of annotator disagreement).
- Localisation error (median and p95).
- False-positive rate on frames labelled `occluded` or `out_of_frame`.

Decision gate: if neither baseline reaches a recall agreed in advance on `visible` frames in the forehand windows, move to Step 3.

## Step 3: model options, licence first

| Option | Licence notes | Use only if |
|---|---|---|
| Fine-tune YOLOX or RT-DETR on own annotations | YOLOX Apache-2.0; RT-DETR reference implementation Apache-2.0 (verify the exact repo and weights) | Baselines are close but miss small or blurred balls |
| TrackNet family (V2/V3, heat-map over 3 consecutive frames) | **Check each repository individually.** Several public TrackNet repos have no licence file, which grants no reuse rights. Released weights may have separate terms. | Licence is explicit and compatible |
| Ultralytics YOLOv8/YOLO11 | **AGPL-3.0** (or a paid licence). Copyleft extends to networked use. | Avoid unless the project accepts AGPL |

Two more licence points to record before any training:
- **Data rights:** the clip is broadcast footage (Australian Open branding). Annotations and fine-tuned weights derived from it may not be redistributable. Record `source.reference` and the rights status in `video_metadata.json` before training on it.
- **COCO-pretrained weights:** these inherit COCO's mixed image licences. This is common practice, but it is worth a line in the model card.

## Step 4: separate data structures

Each structure is its own file under `runs/<video_id>/<run_id>_ball/`, written once, never edited by a later stage. Later stages refer back by ID.

1. **`ball_detections.json`** holds raw detector output only.
   - Per frame: `frame_index`, `timestamp_s`, and `candidates`. The list holds zero or more entries of `{det_id, x, y, bbox_xyxy, score, source_model, source_model_sha256}`.
   - No temporal filtering and no single "best" pick.
   - An empty list means *nothing detected*, not *no ball*.
2. **`ball_trajectory.json`** holds the derived track.
   - Segments of points `{frame_index, x, y, kind, det_id}`, where `kind ∈ {detected, interpolated}`. An `interpolated` point has `det_id: null`.
   - Interpolation is allowed only inside gaps of ≤ N frames (configurable), with its method recorded.
   - Rejected outliers are listed with a reason, never deleted.
3. **`hit_candidates.json`** holds candidate events only.
   - Fields: `{event_id, status: "candidate_unverified", frame_interval: [a, b], contact_frame: null, evidence: {...}}`.
   - Evidence includes the direction or speed change in the trajectory, the distance from the ball to the target's hitting wrist, the wrist keypoint score, and whether the points involved were `detected` or `interpolated`.
   - A candidate built mostly on interpolated points is labelled as such.
4. **`annotations/ball_manual_v1.json`** is the ground truth (Step 1). It stays separate from all model output.

## Module layout

```
tennis_fh/ball/
  annotate.py    # click tool -> annotations/ball_manual_v1.json
  backends.py    # BallDetector interface; motion (B0) and yolox_tiled (B1) backends
  detect.py      # writes ball_detections.json
  evaluate.py    # detections vs. manual set -> metrics json + md
  trajectory.py  # detections -> ball_trajectory.json
  events.py      # trajectory + pose_raw.json -> hit_candidates.json
```

The module reads the video and an existing pose run read-only. It never modifies `pose_raw.json` or other stage 1–4 outputs.

## Proposed order of work

1. Annotation tool and the reference set for this clip.
2. B0 and B1 backends, plus `evaluate.py`.
3. Review the metrics, then decide whether Step 3 is needed.
4. Trajectory, then hit candidates, each with its own QC section.
