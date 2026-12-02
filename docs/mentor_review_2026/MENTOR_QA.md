# Likely mentor questions with evidence-based answers

Paths are relative to `E:\Work\PRJ 1\`, and `RUNS` = `tennis-fh/runs/trimmed_without_any_point_1`. Answers marked **Unknown** need work before they can be answered conclusively.

## 1. Problem definition and motivation

**Q1. What exactly is the problem you are solving?**
Extracting the information needed to analyse a forehand from monocular broadcast video:
- the player's 2D pose over time;
- the ball's image position over time;
- when a forehand contact probably happens.

The current deliverable is a prototype pipeline plus review tools. It is not yet a validated analysis system.

**Q2. Why broadcast footage rather than a controlled recording?**
Broadcast video is abundant and shows real match play. The cost is far camera distance, a tiny ball (median about 17.6 px wide among linked detections), 30 fps motion blur, overlays and unknown usage rights. Those challenges are exactly what the pipeline has to handle.

**Q3. What does "done" look like for this stage?**
A labelled evaluation set, plus measured precision, recall and localisation error for ball detection, pose spot checks on the wrists, and labelled forehand and contact intervals to test the hit-candidate rules. None of that is done yet. The pipeline that will be evaluated is done.

## 2. Model selection and architecture

**Q4. Why RTMPose rather than another pose estimator?**
- It runs in real time on CPU and is available as a standalone ONNX file through the lightweight rtmlib library, without the full MMPose/MMCV stack.
- It has a Halpe26 variant that includes **foot keypoints** (toes and heels), which I use for footwork and to reject shoe false positives.
- It is Apache-2.0 licensed.

I did **not** run a comparative experiment against other pose estimators such as OpenPose, ViTPose or MediaPipe. The choice is based on practicality and licence, not on a benchmark on my footage.

**Q5. Why YOLOX for the tennis ball?**
- It was already in the project for person detection (Apache-2.0, a single ONNX file, CPU-friendly).
- COCO includes a generic "sports ball" class (index 32), so it costs nothing to try.
- I avoided Ultralytics YOLO because of its AGPL-3.0 licence.

It is a **baseline**: the class is not tennis-specific, and whether it is good enough must be decided by measured recall and precision, which I don't have yet.

**Q6. What architecture is YOLOX-m?**
- An anchor-free one-stage detector with a decoupled classification/regression head (Ge et al. 2021).
- The ONNX file outputs 8,400 predictions at 640×640 input (strides 8, 16 and 32), each with 4 box values, objectness and 80 class probabilities.
- I compute score = objectness × class probability (`tennis_fh/ball/detectors.py:25-30`).

**Q7. Did you train or fine-tune any model?**
No. Both models are pretrained, by the YOLOX authors on COCO and by OpenMMLab on "Body7" according to the checkpoint name. There is no training code in the repository.

**Q8. What's the difference between a pretrained model and one trained on our dataset?**
A pretrained model learned from someone else's data and classes. Here that is COCO "sports ball", which covers footballs, basketballs and so on, and mostly not tiny, blurred tennis balls. A model fine-tuned on our labelled frames would learn our camera angle, ball size, blur and look-alikes (such as yellow shoes). That needs labels and a leakage-free split first.

## 3. Data and preprocessing

**Q9. What data have you processed?**
One clip, `tennis-fh/data/videos/video_1.mp4`:
- 2560×1440, 30 fps, 836 frames, 27.87 s (27.887 s according to ffprobe in the earlier cloud run);
- SHA-256 `deaf8dd3…`.

Event and players are not confirmed; the metadata notes Australian Open branding.

**Q10. How are frames numbered and timestamped?**
Frames are decoded sequentially with OpenCV. `frame_index` starts at 0, and `timestamp = frame_index / fps` (`tennis_fh/video_io.py:77-92`). This is valid only for constant-frame-rate video. The cloud run's ffprobe check confirmed a constant frame rate. ffprobe is not installed locally, so the local runs record `variable_frame_rate: null`.

**Q11. How do you preprocess for each model?**
- **YOLOX person:** whole frame letterboxed to 640×640 (pad value 114).
- **YOLOX ball:** 640×640 native-resolution tiles, so no downscaling.
- **RTMPose:** target box padded 1.25× and resized to 192×256 by rtmlib.
- **Motion:** greyscale difference plus an HSV colour mask on the full-resolution frame.

## 4. Player detection and tracking

**Q12. How do you track the player and pick the right one?**
- **Tracking:** greedy matching on IoU (≥ 0.2), or on a small centre jump, with constant-velocity prediction; tracks expire after 15 unseen frames (`tracking.py`).
- **Target:** the "near" rule picks a moving track whose feet are in the lower half of the image and whose box is the largest (`target.py:43`).
- **Relinking:** if the track breaks, it can be relinked using gap, distance, size and colour-histogram similarity.

Result: track 1 covers all 836 frames, with 0 relinks.

**Q13. How do you know the target is the right player throughout?**
- Partly yes: there is one unbroken track, appearance similarity to the start of the clip is at least 0.615, there are 0 identity flags, and the overlay video shows it.
- However, the selection is marked `requires_manual_confirmation: true` and the review status is still `pending`. **I should confirm it by watching the overlay before the meeting.**

**Q14. What can break tracking?**
Players crossing, long occlusions, camera cuts, and the near player leaving the frame. None of these occur in this clip according to the QC: no gaps, no relinks, and no cuts detected by scene-change analysis in the metadata. So robustness is **untested**.

## 5. Pose estimation

**Q15. What does RTMPose output, and in what format?**
26 Halpe keypoints per frame, each `[x, y, score]` in original 2560×1440 pixels, stored in `RUNS/run03_rtmpose/pose_raw.json`. There is no smoothing or interpolation.

**Q16. How good is the pose?**
I can state confidence, not accuracy:
- 92.25% of values score ≥ 0.5;
- wrists score ≥ 0.5 in only about 55% of frames, and the left small toe in about 51%;
- right-wrist medians in the forehand windows are 0.51–0.62.

**Accuracy is unknown**, because no keypoints have been hand-labelled.

**Q17. Why isn't a low-confidence keypoint the same as a missing keypoint?**
The model always outputs a position and a score for all 26 joints. A low score means the model's response was weak, often because of blur or occlusion. The position might still be roughly right or completely wrong. "Missing" in my QC is just a label for score < 0.3. The value is kept. Genuinely absent data (null or no pose) is counted separately, and there is none.

**Q18. Can a confidence above 1 happen?**
Yes. 67 values exceed 1.0 (maximum 1.1204). RTMPose's SimCC score is the peak of a 1D classification response, not a calibrated probability.

**Q19. Are the pose outputs good enough for biomechanics?**
- They are good enough for exploratory work on the trunk, legs and shoulders.
- They are not yet good enough for quantitative wrist or forearm kinematics at contact: wrists are weak, the data is 2D only, 30 fps is coarse, handedness and left/right swaps have not been checked, and there is no ground truth.

## 6. Ball detection and trajectory

**Q20. Why is tiled inference necessary?**
- The model's input is 640 px wide; the frame is 2560 px wide.
- Feeding the whole frame shrinks it 4×, so a ball 11–32 px wide becomes about 3–8 px, below what the model was trained to see.
- In a 6-frame probe, full-frame sports-ball scores were 0.003–0.07 and tiled scores 0.52–0.85.
- Tiles keep the native resolution: 15 tiles of 640 px with 96 px overlap. The cost is about 3.5 s per frame on CPU.

The probe script is not stored in the repository; the result is summarised in `tennis-fh/docs/ball_tracking_proposal.md`.

**Q21. How do you avoid counting the same ball twice in overlapping tiles?**
- Within each tile, OpenCV IoU-based non-maximum suppression (0.3).
- Across tiles, a greedy merge: candidates whose centres are within 12 px are merged and the highest score is kept, with `n_merged` and the tiles involved recorded (`tiling.py:35`).

A unit test checks that a ball exactly on a tile boundary is reported once.

**Q22. Why can a high-confidence detection still be wrong?**
- The score measures how much the input resembles what the model learned as "sports ball", not whether it is a tennis ball.
- A yellow shoe is small, round-ish and bright, so it can score highly. In ball02 the shoe candidates rejected by my filter scored up to **0.71** (median 0.51), and 30 of them were YOLOX's top choice for their frame.
- Scores are also uncalibrated.

**Q23. Why are yellow shoes mistaken for the ball?**
Colour, size and texture all match: yellow-green, about 10–30 px, often moving. COCO training didn't teach the model tennis-specific context. The motion detector is fooled too, because it looks for moving yellow-green blobs.

**Q24. How do you handle the shoe problem?**
- The trajectory step rejects any YOLOX candidate within 0.08 target-box heights (about 25 px) of a foot keypoint (ankle, toe or heel with score ≥ 0.3) from RTMPose.
- Rejections are recorded with reasons (47 in ball02), not deleted, and drawn as a grey X in the videos.
- Trade-off: a real ball bouncing next to the feet is also rejected.

**Q25. What is the difference between `ball_raw.json` and `ball_trajectory.json`?**
- **`ball_raw.json`** has every candidate from both detectors for every frame (up to 5 each) with an explicit status: `detected`, `no_detection` or `not_evaluable`.
- **`ball_trajectory.json`** picks at most one YOLOX candidate per frame using rules, links them into segments, and adds interpolated points. Rejected candidates are listed in it too.

Neither file is ground truth.

**Q26. How do you know the ball is actually tracked?**
Only qualitatively, from the review videos and contact sheets. For example, frames 627–642 in window 3 show the ball tracked mid-air. Quantitatively **I don't know yet**. That needs human labels and the evaluation command, which exists but has not been run.

**Q27. What evidence shows this is real model inference, not test fixtures?**
- **Pose:** the recorded ONNX SHA-256 matches the downloaded model file. There are 5,442 distinct scores and 21,697 distinct positions, whereas the test fake puts all 26 joints at the box centre with scores 0.9 and 0.1. Re-running RTMPose on frames 0, 295, 380, 630 and 790 reproduced the stored keypoints with 0.0 px difference.
- **Ball:** the YOLOX file hash is recorded, and two separate runs (ball01, ball02) produced identical candidates on all 253 shared frames.

## 7. Hit-event detection

**Q28. How are hit candidates generated?**
From the trajectory and the wrist keypoints (`ball/hits.py`). A candidate is an interval [a, b] where either:
- the ball's direction turns by at least 60° (measured over 2 points either side, with at least 8 px of motion), within 0.75 box heights of a wrist; or
- a tracked segment ends next to the wrist, and may restart within 10 frames.

ball02 has 17 intervals, 7 of them overlapping the four provisional forehand windows.

**Q29. Why can't you determine the contact frame at 30 fps?**
- Frames are 33 ms apart. Ball-racket contact lasts only a few milliseconds, so it almost always falls between frames.
- A fast ball moves roughly a metre between frames. Near contact it is often blurred or hidden by the racket.
- 2D closeness of ball and wrist does not prove 3D contact, because depth is unknown.

So the code always writes `contact_frame: null` and reports an interval.

**Q30. How will you decide whether a hit candidate is a real forehand contact?**
- Label forehand stroke intervals and contact *bracketing intervals* (the last frame before and the first frame after contact) on the review videos.
- Score candidates against them: an interval-overlap hit rate (recall), the false-candidate rate (precision), and the timing offset.
- Separate bounces from hits using ball height in the box and post-event direction.

Not done yet.

**Q31. Where do the four forehand windows come from?**
From my earlier visual review of the clip, done outside this repository. They are stored only as configuration (`tennis_fh/ball/config.py:8-13`). No model detected them. They are provisional and unconfirmed.

## 8. Evaluation and metrics

**Q32. Why don't passing tests prove detection accuracy?**
The 36 tests use synthetic videos and fake or stand-in models. They check that the software behaves as specified: coordinates map correctly, tiles cover the frame, no file is overwritten, interpolated points are marked. They say nothing about how often the real YOLOX finds the real ball in real footage.

**Q33. How will you measure ball detection precision and recall?**
- On labelled frames, a detection is a true positive if its centre lies within a pixel tolerance of the label. The tolerance is set from the disagreement between annotators; the default is 8 px.
- **Recall** = TP / visible-labelled frames. **Precision** = TP / all predictions.
- Report top-1 and any-candidate recall, the localisation error (median and p95), and false positives on occluded or out-of-frame frames.
- Report per window, for near-court and far-court separately, and for YOLOX and motion separately.

`tennis_fh/ball/labels.py:evaluate` already implements this.

**Q34. How will you evaluate trajectory continuity?**
Against labelled sequences:
- the fraction of visible frames covered by a correct linked point;
- the number of fragmentations per true flight;
- ID or flight switches (linking a shoe into a ball track);
- the error of interpolated points against labels.

These tell me whether interpolation helps or hurts.

**Q35. What's the difference between coverage and accuracy?**
Coverage is how often a detector produces anything: YOLOX produced a candidate in 79.2% of frames. Accuracy is how often that output is correct. That can only be measured against ground truth, which I don't have yet.

## 9. Dataset and annotation

**Q36. What will you label, and how?**
- **Ball (per frame):** visibility (visible / occluded / out of frame / uncertain), plus x, y when visible, using `python -m tennis_fh.ball annotate`. Detector suggestions are shown but kept separate.
- **Events (per stroke):** forehand interval and contact bracketing interval.
- **Optionally:** a small set of wrist and elbow keypoints for pose checks.

About 20% of frames should be double-labelled to measure agreement. The plan is in `DATASET_AND_EVALUATION_PLAN.md`; nothing has been labelled yet.

**Q37. How will you avoid leakage between train and test?**
Neighbouring frames are almost identical, so I would split by **clip or rally**, never by individual frame. Ideally the split would also be by match or player, if I gather more footage. With one clip, any trained model can't be fairly tested; I would need more clips.

## 10. Limitations, licensing and future work

**Q38. What are the main sources of bias and error?**
- A single clip, camera angle, court, player and lighting.
- COCO "sports ball" bias, and yellow look-alikes.
- 30 fps motion blur.
- Heuristic thresholds tuned by eye on this clip (HSV range, step gate, wrist distance).
- Target selection and the forehand windows decided by me without independent confirmation.
- 2D-only pose.

**Q39. What is the biggest unresolved technical problem?**
Knowing whether the ball track is correct. Without labelled ground truth I can't separate real ball points from look-alikes or measure whether interpolation and filtering help. Close behind it: the ball is often invisible exactly at contact.

**Q40. What's the next experiment, and why?**
Label about 250 frames (all 106 window frames plus a spread elsewhere) and run `evaluate` on ball02 for YOLOX and motion separately. This is the cheapest experiment that turns "it looks like it works" into numbers, and it decides whether a tennis-specific detector is worth building.

**Q41. What supports the claim that the pipeline is reproducible?**
- Every output records the video SHA-256, the full configuration, the package versions and the model file hashes.
- Run folders can't be overwritten.
- Re-running pose on 5 frames reproduced the stored values exactly, and the ball detections were identical across two runs on 253 shared frames.
- The review manifests confirm the inputs were unchanged.

**Gap:** there is no Git history, so code versions are not tied to runs, except through the one earlier code zip.

**Q42. What are the licensing and footage concerns?**
- **Code dependencies:** permissive (Apache-2.0, MIT, BSD), verified from package metadata.
- **Model weights:** stated as Apache-2.0 upstream, but no licence files are bundled. The terms of the training datasets (COCO images; the Body7 datasets) were not checked.
- **The footage:** an Australian Open-branded broadcast with no recorded source. The rights to store, annotate, publish frames or train on it are **unknown** and must be resolved before sharing a dataset.

**Q43. How slow is it, and can it be faster?**
- YOLOX tiling: about 3.5 s per frame on an i5-13450HX CPU, so about 50 min of compute for 836 frames. The motion detector takes about 0.04 s per frame.
- Options: a GPU execution provider, tiling only the court area or a region around the predicted ball position, or a smaller or tennis-specific model.
