# Presentation outline (10 slides)

Paths are relative to `E:\Work\PRJ 1\`, and `RUNS` = `tennis-fh/runs/trimmed_without_any_point_1`. Use only existing outputs; nothing needs to be re-run.

Do not use the root-level `overlay.mp4` or `contact_sheet.jpg` for pose slides. They come from run02, before pose estimation existed.

---

### 1. Problem and goal
- **Main points:**
  - Forehand analysis from broadcast video needs four things: player pose, ball position, stroke timing and contact timing.
  - The goal is a reproducible prototype that is honest about uncertainty.
- **Visual:** one still frame from `tennis-fh/data/videos/video_1.mp4`, for example a screenshot from `RUNS/ball02_full/video_review/full_clip_f0-835.mp4` around frame 642, to show the scale of the ball.
- **Say:** "The ball is about 17 pixels in a 2560-pixel-wide frame, and the player is seen from behind. That shapes every design decision."

### 2. What exists today (scope)
- **Main points:**
  - Implemented: person detection, tracking, pose, ball detection (2 methods), trajectory, hit candidates, review videos, labelling tool.
  - Not implemented: forehand classification, racket detection, exact contact, training.
- **Visual:** the architecture diagram from `PROJECT_TECHNICAL_REPORT.md` §3.
- **Say:** "Everything is pretrained inference plus rule-based logic. I haven't trained anything yet."

### 3. Player detection, tracking and target selection
- **Main points:**
  - YOLOX-m (COCO person) at 640 px, plus my own IoU tracker and a near-player selection rule.
  - Result: 1 track, frames 0–835, no relinks.
  - The scoreboard overlaps the target box in 69 frames.
- **Visual:** `RUNS/run03_rtmpose/overlay.mp4` (person boxes + target inset) and `RUNS/run03_rtmpose/qc_report.md`.
- **Say:** "Target selection is a heuristic, and it's marked as needing manual confirmation."

### 4. Pose estimation with RTMPose
- **Main points:**
  - RTMPose-m Halpe26 (26 keypoints, includes feet), via rtmlib + ONNX Runtime on CPU.
  - 836/836 frames, 0 failures.
  - The stored output was re-checked as real inference: a 5-frame re-run matched exactly.
- **Visual:** `RUNS/run03_rtmpose/contact_sheet.jpg` and a short clip from `RUNS/run03_rtmpose/overlay.mp4`.
- **Say:** "A confidence score isn't accuracy. A low score isn't a missing joint either: every joint has a value."

### 5. Pose quality: where it is weak
- **Main points:**
  - 92.25% of values score ≥ 0.5.
  - Wrists are only about 55% ≥ 0.5 (about 44% low); left small toe about 51%.
  - Right-wrist medians in the windows are 0.51–0.62.
- **Visual:** the per-joint table in `RUNS/run03_rtmpose_review/qc_report.md`, or a bar chart built from `RUNS/run03_rtmpose_review/pose_review_summary.json` → `per_joint`.
- **Say:** "The wrist matters most for a forehand, and it's the least confident joint. That needs validation before any biomechanics."

### 6. Why the ball is hard, and why tiling
- **Main points:**
  - Downscaling 2560 → 640 makes a 17 px ball about 4 px.
  - In the 6-frame probe, full-frame scores were 0.003–0.07 and tiled scores 0.52–0.85.
  - The frame is split into 15 overlapping tiles; duplicates are merged across tiles.
- **Visual:**
  - `RUNS/ball02_full/review/fh_candidate_3_f618-648.jpg`, which shows the ball tracked mid-air in frames 627–642;
  - a simple diagram of the 5×3 tile grid.
- **Say:** "The probe was only 6 frames and is a feasibility check, not an evaluation. The cost is about 3.5 seconds per frame on CPU."

### 7. Two detectors and their false positives
- **Main points:**
  - YOLOX candidate in 79.2% of frames; motion in 83.1%.
  - Motion is noisy: about 3.7 candidates per frame.
  - Yellow shoes are the main YOLOX false positive.
- **Visual:**
  - `RUNS/ball01_baseline/review/fh_candidate_1_f282-303.jpg`: shoe detections at frames 297–302 next to correct ball detections at 288–296;
  - `RUNS/ball02_full/video_review/fh_candidate_1_f282-303.mp4`.
- **Say:** "Coverage isn't accuracy. 79% means 'the detector said something', not 'it found the ball'."

### 8. From detections to a trajectory
- **Main points:**
  - Score ≥ 0.3, then the shoe filter (pose foot keypoints), the step gate, and interpolation of gaps of 3 frames or fewer.
  - Result: 34 segments, 448 detected + 134 interpolated points, 48 rejected.
  - The sparse baseline gave 81 segments; the full run gives 34.
- **Visual:** `RUNS/ball02_full/video_review/full_clip_f0-835.mp4`, which shows the legend: red = raw YOLOX, cyan = motion, green = linked (unverified), orange dashed = interpolated, grey X = rejected.
- **Say:** "A green point is 'accepted by my rules', not 'confirmed ball'. Interpolated points weren't observed."

### 9. Candidate hit intervals, and why there is no contact frame
- **Main points:**
  - 17 intervals (7 overlap the four forehand windows), built from a direction change or track gap next to the wrist.
  - At 30 fps the ball moves about 1 m per frame, so contact falls between frames.
- **Visual:** `RUNS/ball02_full/hit_candidates.md` and `RUNS/ball02_full/video_review/fh_candidate_3_f618-648.mp4` (interval 642–651 in the header).
- **Say:** "These are things to review, not detections of contact. A bounce near the player can look the same."

### 10. Limitations and next steps
- **Main points:**
  - No ground truth yet: no precision or recall for any component.
  - Next: label ball positions and visibility (with agreement checks), evaluate both detectors, validate wrists, label forehand and contact intervals, sort out footage rights and Git.
  - Training a tennis-specific model only if the numbers justify it.
- **Visual:** the "Next steps" list from `MENTOR_BRIEFING.md` §F.
- **Say:** "The biggest open problem is measuring correctness, not adding more models."

---

**Backup slides, if asked:**
- Reproducibility: SHA-256 values, manifests, and ball01 vs ball02 being identical on the 253 shared frames.
- Test suite: 36 passing tests, and what they don't prove.
- Licensing table (`MODEL_AND_DEPENDENCY_INVENTORY.md` §6).
