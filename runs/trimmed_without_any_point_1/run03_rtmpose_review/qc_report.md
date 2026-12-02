# Pose QC review: trimmed_without_any_point_1 (run03_rtmpose)

Generated 2026-10-22T08:37:49 UTC by `scripts/make_review_artifacts.py` from `runs/trimmed_without_any_point_1/run03_rtmpose/`. The original run files were read only; their SHA-256 hashes are recorded in each review JSON and were re-checked after writing.

## Summary

- **Real inference: real_rtmpose_inference.** RTMPose-m Halpe26 ONNX (sha256 `26f3a19e6130…`), rtmlib 0.0.16, onnxruntime 1.31.0, cpu.
- 836 frames processed; 836 with target; **836 with actual pose inference**; 0 pose failures.
- **No keypoint values are absent** (0 of 21736 cells). Every keypoint has raw x, y and score.
- 0.37% of keypoint cells score < 0.3 (pipeline label "missing"), 7.37% score 0.3–0.5 (low), 92.25% score ≥ 0.5.
- **Weakest joints** (lowest share of scores at or above 0.5): left_small_toe: 4.9% < 0.3, 44.14% low, median 0.503; right_wrist: 1.56% < 0.3, 43.54% low, median 0.515; left_wrist: 0.84% < 0.3, 43.78% low, median 0.5149.
- **Wrists:** right wrist 54.9% high / 43.54% low / 1.56% < 0.3; left wrist 55.38% high. For a forehand, the hitting wrist is the joint that matters most, so treat wrist positions near contact with caution.
- Single target track (T1) for all frames, no gaps, no relinks. 69 frames have the scoreboard overlapping the target box.
- No ball detections exist. Ball tracking is not implemented.

## "Missing" vs. low score

The pipeline's QC calls a keypoint "missing" when its score is below 0.3. That keypoint is not absent: the model still output coordinates and a score, and both are stored unchanged. In the review files these are reported as `score_below_missing_threshold`. Genuinely absent values (null, non-finite or no pose) are counted separately as `absent_values`, and that count is 0 for this run.
Scores are SimCC maximum responses, not calibrated probabilities. 67 cells score above 1.0, with a maximum of 1.1204.

## Real-inference verification

- `pose_backend_is_rtmpose`: True
- `pose_backend_not_test_fake`: True
- `onnx_sha256_recorded`: 26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf
- `onnx_sha256_matches_local_rtmlib_cache`: True
- `runtime_recorded`: {'rtmlib': '0.0.16', 'onnxruntime': '1.31.0'}
- `video_sha256_matches_local_file`: True
- `detector_sha256_matches_local_file`: True
- `resolution`: [2560, 1440]
- `distinct_score_values`: 5442
- `distinct_xy_positions`: 21697
- `test_fixture_signature_absent`: True
- Spot re-check (reproduced): RTMPose was re-run in memory on frames 0, 295, 380, 630, 790. Max xy diff 0.0 px, max score diff 0.0. Nothing was written.

## Per-joint confidence (all frames with pose)

| Joint | median | p05 | min | absent | < 0.3 | low | high |
|---|---|---|---|---|---|---|---|
| nose | 0.873 | 0.745 | 0.501 | 0 | 0 (0.0%) | 0.0% | 100.0% |
| left_eye | 0.707 | 0.615 | 0.530 | 0 | 0 (0.0%) | 0.0% | 100.0% |
| right_eye | 0.743 | 0.652 | 0.562 | 0 | 0 (0.0%) | 0.0% | 100.0% |
| left_ear | 0.789 | 0.606 | 0.520 | 0 | 0 (0.0%) | 0.0% | 100.0% |
| right_ear | 0.719 | 0.515 | 0.374 | 0 | 0 (0.0%) | 3.35% | 96.65% |
| left_shoulder | 0.794 | 0.644 | 0.471 | 0 | 0 (0.0%) | 0.36% | 99.64% |
| right_shoulder | 0.802 | 0.656 | 0.514 | 0 | 0 (0.0%) | 0.0% | 100.0% |
| left_elbow | 0.677 | 0.484 | 0.350 | 0 | 0 (0.0%) | 6.94% | 93.06% |
| right_elbow | 0.698 | 0.460 | 0.338 | 0 | 0 (0.0%) | 8.97% | 91.03% |
| left_wrist | 0.515 | 0.349 | 0.223 | 0 | 7 (0.84%) | 43.78% | 55.38% |
| right_wrist | 0.515 | 0.340 | 0.223 | 0 | 13 (1.56%) | 43.54% | 54.9% |
| left_hip | 0.685 | 0.588 | 0.480 | 0 | 0 (0.0%) | 0.24% | 99.76% |
| right_hip | 0.669 | 0.580 | 0.416 | 0 | 0 (0.0%) | 0.6% | 99.4% |
| left_knee | 0.751 | 0.591 | 0.455 | 0 | 0 (0.0%) | 0.12% | 99.88% |
| right_knee | 0.763 | 0.549 | 0.396 | 0 | 0 (0.0%) | 2.39% | 97.61% |
| left_ankle | 0.791 | 0.673 | 0.472 | 0 | 0 (0.0%) | 0.12% | 99.88% |
| right_ankle | 0.796 | 0.641 | 0.217 | 0 | 3 (0.36%) | 0.6% | 99.04% |
| head | 0.822 | 0.734 | 0.523 | 0 | 0 (0.0%) | 0.0% | 100.0% |
| neck | 0.806 | 0.692 | 0.545 | 0 | 0 (0.0%) | 0.0% | 100.0% |
| hip | 0.703 | 0.477 | 0.322 | 0 | 0 (0.0%) | 7.54% | 92.46% |
| left_big_toe | 0.617 | 0.477 | 0.324 | 0 | 0 (0.0%) | 9.21% | 90.79% |
| right_big_toe | 0.695 | 0.527 | 0.403 | 0 | 0 (0.0%) | 1.79% | 98.21% |
| left_small_toe | 0.503 | 0.303 | 0.183 | 0 | 41 (4.9%) | 44.14% | 50.96% |
| right_small_toe | 0.692 | 0.475 | 0.214 | 0 | 3 (0.36%) | 6.46% | 93.18% |
| left_heel | 0.638 | 0.456 | 0.174 | 0 | 10 (1.2%) | 10.05% | 88.76% |
| right_heel | 0.772 | 0.583 | 0.194 | 0 | 4 (0.48%) | 1.56% | 97.97% |

Body groups (share of joint-frame cells):

| Group | < 0.3 | low | high |
|---|---|---|---|
| right_arm | 0.52% | 17.5% | 81.98% |
| left_arm | 0.28% | 17.03% | 82.7% |
| trunk | 0.0% | 1.46% | 98.54% |
| legs | 0.09% | 0.81% | 99.1% |
| feet | 1.16% | 12.2% | 86.64% |
| head | 0.0% | 0.56% | 99.44% |

Cross-check against the run's own `qc_report.json` per-joint rates and medians: all joints match.

## Candidate forehand windows

These windows come from an earlier visual review and are approximate. They are not forehand detections. Every frame in each window is included, with its original frame index.

| Window | time (s) | frames | usable | flags | R wrist median / min | R wrist < 0.3 / low | R elbow median | R shoulder median |
|---|---|---|---|---|---|---|---|---|
| fh_candidate_1 | 9.4–10.1 | 282–303 (22) | yes | none | 0.523 / 0.2894 | 1 / 9 | 0.568 | 0.6754 |
| fh_candidate_2 | 12.3–13.0 | 369–390 (22) | yes | none | 0.6209 / 0.3826 | 0 / 4 | 0.6324 | 0.7011 |
| fh_candidate_3 | 20.6–21.6 | 618–648 (31) | yes | none | 0.5687 / 0.3421 | 0 / 12 | 0.5937 | 0.6804 |
| fh_candidate_4 | 25.8–26.8 | 774–804 (31) | yes | none | 0.5092 / 0.3112 | 0 / 12 | 0.6039 | 0.7121 |

## Tracking

- Target selection: largest_moving_track_in_lower_half (14 candidates). Manual confirmation required: True; review status: pending.
- Track chain: T1 0–835 (seed); relinks: 0; gaps: 0.
- Target box height: min 233.9, median 313.2, max 399.1 px. Frames below 120 px: 0.
- Appearance similarity to the reference: {'min': 0.615, 'p05': 0.677, 'median': 0.757}; frames flagged for identity review: 0.
- Recomputed per-frame flags over all 836 frames: {'occluded_by_broadcast_graphic': 69}. The run reported: {'occluded_by_broadcast_graphic': 69}.
- Scoreboard overlap on the target box: 69 frames, at most 0.088 of the box covered. Segments:
  - frames 196–210 (6.53–7.00 s)
  - frames 212–212 (7.07–7.07 s)
  - frames 217–230 (7.23–7.67 s)
  - frames 235–238 (7.83–7.93 s)
  - frames 711–711 (23.70–23.70 s)
  - frames 713–716 (23.77–23.87 s)
  - frames 718–718 (23.93–23.93 s)
  - frames 721–721 (24.03–24.03 s)
  - frames 725–736 (24.17–24.53 s)
  - frames 740–742 (24.67–24.73 s)
  - frames 748–760 (24.93–25.33 s)
- Usable segments (frames with no blocking flag, at least 10 frames long): 0–195 (0.00–6.50 s); 239–710 (7.97–23.67 s); 761–835 (25.37–27.83 s)

## Known limitations

- ffprobe was not on PATH during this run, so the codec, variable-frame-rate check and frame-interval range are `null` in `pose_raw.json`. The earlier detect/track run (run02) had ffprobe and reported constant 30 fps, with frame intervals of 0.033333–0.033334 s. Duration also differs between the runs (27.867 s from OpenCV vs. 27.887 s from ffprobe).
- Scores are uncalibrated SimCC responses. The 0.3 and 0.5 thresholds are pipeline conventions, not probabilities.
- The three weakest joints are left_small_toe, right_wrist, left_wrist. Motion blur at 30 fps during fast swings, and self-occlusion of a player seen from behind, are plausible causes. Neither has been verified frame by frame.
- Each per-frame keypoint is the model's best guess. Left/right swaps are possible, especially for a player seen from behind, and have not been reviewed.
- `possible_identity_switch_appearance` cannot be recomputed per frame because appearance histograms are not persisted. The run itself reported 0 such frames.
- Target selection and the forehand windows still need manual confirmation. Dominant hand, stance and player height are `not_evaluated`.
- No smoothing, interpolation, normalisation or features are applied anywhere. `derived_data` is `not_computed`.
- No ball or racket data exists. Contact timing cannot be inferred from this run.

Manual review status: pending.
