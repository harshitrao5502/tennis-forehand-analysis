# Mentor briefing: tennis forehand analysis prototype

Paths are relative to `E:\Work\PRJ 1\`. Every number here is taken from files in the repository; see `EVIDENCE_INDEX.md`.

## A. Project summary

**Problem.**
- Analysing a tennis forehand from ordinary broadcast video needs four things: where the player's body is (pose), where the ball is, when the stroke happens, and when the racket meets the ball.
- Broadcast footage is hard. The camera is far away, the ball is about 11–32 px in a 2560×1440 frame, motion blur is heavy at 30 fps, and the scene has many look-alike objects.

**Objective.** Build a reproducible pipeline that turns a rally clip into:
- per-frame 2D pose of the near-court player;
- ball positions linked into a trajectory;
- candidate forehand contact intervals for review.

The pipeline should be honest about uncertainty at every step.

**Approach.** Pretrained, permissively licensed models run locally on CPU:
- **YOLOX-m** for people and for the ball;
- **RTMPose-m Halpe26** for pose;
- rule-based algorithms for tracking, trajectory linking and hit candidates.

No model has been trained or fine-tuned yet.

**Current state.** A working prototype on one 27.9 s clip, which has:
- pose for all 836 frames;
- ball candidates on all 836 frames, from two independent detectors;
- a linked ball trajectory with interpolated points explicitly marked;
- 17 candidate hit intervals, with no contact frame claimed;
- annotated review videos.

**Nothing has been validated against human labels yet.** That is the next essential step.

## B. Work completed (implemented and demonstrated)

1. **Video I/O with provenance.** Every output records the video SHA-256, the configuration, the package versions and the model file hashes. Run folders cannot be overwritten.
2. **Person detection + tracking + target selection.**
   - Detection: YOLOX-m (COCO "person"). Tracking: own IoU tracker. Target: automatic near-player selection.
   - Result: one continuous target track for all 836 frames, 0 gaps, 0 relinks (`run03_rtmpose`).
3. **Pose estimation.**
   - RTMPose-m Halpe26 via rtmlib/ONNX Runtime on CPU: 836/836 frames, 0 failures, 26 keypoints each.
   - Per-joint QC and a compact review package (`run03_rtmpose_review/`).
   - Re-running the model on 5 frames reproduced the stored keypoints exactly, which shows the outputs are real inference and not test data.
4. **Ball detection, two independent methods.**
   - YOLOX "sports ball" on 15 full-resolution tiles. Without tiles the ball shrinks to a few pixels and scores near zero.
   - A classical motion + colour detector with no learned weights.
   - Both ran on every frame (`ball02_full`).
5. **Trajectory construction.**
   - Linking with a shoe filter that uses the pose foot keypoints.
   - Interpolation of gaps up to 3 frames, with every interpolated point marked.
   - Rejected candidates kept in a list with reasons.
6. **Candidate hit intervals.** Ball direction change, or a track gap, next to the player's wrist. Always reported as an interval with `contact_frame: null`.
7. **Review tooling.**
   - Annotated MP4s per forehand window and for the full clip, at original resolution and fps, verified to decode completely.
   - A labelling tool and evaluation code, ready but not yet used.
8. **Software tests.** 36 automated tests pass. They check software behaviour, not model accuracy.

## C. Technical architecture

```
video → frame iterator (index, time = index/30)
      ├─ YOLOX-m person (640 letterbox) → IoU tracker → near-player target
      │                                      └─ RTMPose-m (crop 192×256) → 26 keypoints/frame → QC
      └─ YOLOX-m sports ball (15 tiles @ native res) ┐
         Motion: frame diff ∧ yellow-green colour     ┴→ ball_raw.json (all candidates, status per frame)
            → trajectory (score ≥ 0.3, shoe filter via foot keypoints, step gate, ≤3-frame interpolation)
            → hit candidates (direction change / gap near wrist keypoint) → intervals only
            → review videos (raw vs linked vs interpolated vs rejected drawn differently)
```

- **Libraries:** OpenCV 5.0, NumPy 2.5, ONNX Runtime 1.31 (CPU), rtmlib 0.0.16, Python 3.14.
- **Hardware:** Intel i5-13450HX laptop CPU.

## D. Demonstrated results (verified numbers)

| Area | Result | What it shows | What it does not show |
|---|---|---|---|
| Pose | 836/836 frames; 92.25% of keypoint values score ≥ 0.5; 0 absent values; wrists about 55% ≥ 0.5 | The model runs end-to-end and is confident on the trunk and legs | Keypoint accuracy (no ground truth) |
| Pose, real inference | 5-frame re-run: 0.0 px difference; 5,442 distinct scores | Outputs are genuine RTMPose outputs | That they are correct |
| Tracking | 1 target track, frames 0–835, 0 relinks | Stable identity for this clip | Generalisation to crossings or occlusions |
| Ball coverage (ball02) | YOLOX candidate in 662/836 frames (79.2%); motion in 695/836 (83.1%); neither in 27 | How often each detector produces something | How often that something is the ball |
| Tiling effect (6-frame probe) | Full frame 0.003–0.07 vs tiles 0.52–0.85 | Tiling is necessary at this resolution | A statistical evaluation (6 frames only) |
| Trajectory (ball02) | 34 segments (median 11, max 69 frames); 448 detected + 134 interpolated points; 48 rejected (47 likely shoes) | Multi-second continuous segments (longest 69 frames = 2.3 s) | That linked points are the ball |
| Hit intervals | 17 intervals, 7 overlap the four provisional forehand windows; `contact_frame: null` for all | Candidate times worth reviewing | Any confirmed contact |
| Determinism | ball01 vs ball02: identical detections on all 253 shared frames | Reproducible inference | — |

## E. Limitations

- **Ball false positives.**
  - The near player's yellow shoes are detected as balls. 47 shoe candidates were rejected in ball02, 30 of them YOLOX's top choice, with scores up to 0.71.
  - Motion fires on shoes, the far player's yellow shirt and limbs: about 3.7 candidates per frame.
- **Ball misses.** A blurred ball near the racket often loses its colour and shape; 174 frames have no YOLOX candidate.
- **No ground truth.** No human labels exist, so no precision, recall or localisation error has been measured for ball or pose.
- **Baseline sampling.** The first run (`ball01_baseline`) processed only 253/836 frames (every 5th outside the windows). This was fixed by `ball02_full`.
- **Contact is not determined.** At 30 fps frames are 33 ms apart, contact lasts milliseconds, and 2D proximity does not prove 3D contact. Hit candidates cannot tell a hit from a bounce near the player.
- **Forehand windows are provisional.** They came from my own earlier visual review. No stroke classifier exists.
- **Pose limits.**
  - Wrists are low-confidence in about 44% of frames.
  - Data is 2D only; there is no handedness confirmation and no left/right swap review.
  - The target choice is not manually confirmed.
- **One clip.** Results come from a single 27.9 s broadcast clip of uncertain usage rights.
- **Engineering.**
  - CPU tiling is slow: about 3.5 s per frame, so about 50 min per clip.
  - ffmpeg is not installed.
  - There is no Git history.
  - The full review video is 375 MB.

## F. Next steps

**Essential (in order):**
1. **Build a labelled evaluation set for the ball** with the existing tool:
   - all 106 window frames plus a spread of other frames;
   - per-frame visibility (visible / occluded / out of frame / uncertain) and x, y;
   - about 20% double-labelled to measure annotator agreement.
2. **Measure YOLOX and motion separately:** precision, recall, localisation error and per-window breakdown, using `python -m tennis_fh.ball evaluate`.
3. **Confirm the target player and handedness**, and spot-check pose on a small labelled keypoint sample (PCK or pixel error), especially the wrists.
4. **Label forehand events:** stroke intervals and contact intervals (a bracketing pair of frames, never a single frame). Then evaluate the hit-candidate rules.
5. **Resolve footage rights and record versions in Git.**

**Optional improvements (decide after step 2's numbers):**
- Smarter linking (for example a Kalman filter or a global optimisation), plus a court-region mask.
- Restricting tiles to the court area or the region around the predicted ball, to cut CPU time.
- A tennis-specific ball detector (fine-tuning YOLOX on our labels, or a licence-checked heat-map tracker), but only if the baseline numbers justify it.
- A GPU ONNX Runtime provider.
- More clips, to test generalisation.

## G. Suggested presentation structure

See `PRESENTATION_OUTLINE.md` (10 slides, with paths to visuals).

## H. Short oral explanation (about 2.5 minutes)

> My project is about analysing tennis forehands from ordinary broadcast video. To do that I need to know where the player's body is, where the ball is, and roughly when the racket meets the ball. So far I've built a working prototype on one 28-second Australian Open-style clip at 2560 by 1440 and 30 frames per second.
>
> The first part is the player. I use a pretrained YOLOX-m detector to find people, my own simple IoU tracker to follow them, and a rule that picks the near-court player. On this clip that gave one continuous track for all 836 frames. Then RTMPose-m, a real-time pose model, gives 26 body keypoints per frame, including the feet. It ran on every frame with no failures. About 92% of keypoint scores are above 0.5, but the wrists are the weak point, at only about 55%. That matters, because the wrist is exactly what I care about in a forehand. I also re-ran the model on a few frames to make sure the stored results are real inference, and they matched exactly.
>
> The ball was the hard part. In the full frame it's only around 11 to 32 pixels. If you shrink the frame down to the 640-pixel input the detector expects, the ball almost disappears, and the detector's score was close to zero. So I cut each frame into 15 overlapping full-resolution tiles and merged duplicate detections across tiles. That made the ball visible to the detector. I also wrote a simple motion-and-colour detector as an independent baseline. Both now run on every frame.
>
> The detections aren't all correct. The player's yellow shoes are the biggest false positive, so when I link detections into a trajectory I use the pose foot keypoints to reject candidates sitting on the shoes. I also clearly mark any point that's interpolated rather than detected. The result is 34 trajectory segments with 448 detected and 134 interpolated points, and I can show it in annotated videos.
>
> For contact, I only produce candidate intervals: places where the ball changes direction or disappears next to the wrist. I don't claim an exact contact frame, because at 30 fps the ball moves about a metre between frames and contact lasts only a few milliseconds.
>
> The main gap is validation. I have coverage numbers but no accuracy numbers yet, because I haven't labelled any ground truth. My next step is to label ball positions and visibility on a few hundred frames, measure precision and recall for each detector, and then label forehand and contact intervals. That will tell me whether I need a tennis-specific detector or better tracking.
