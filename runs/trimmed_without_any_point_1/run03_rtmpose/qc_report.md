# QC report: trimmed_without_any_point_1 (run run03_rtmpose)

## Video
- File: video_1.mp4 (2560x1440, 30.000 fps, 836 frames, 27.87 s)
- Variable frame rate: None; frame interval range (s): None
- Surface: hard (status: visually_inferred, confidence: medium)
- Surface policy: no_preference

## Models
- Detector: yolox_m.onnx (Apache-2.0)
- Pose: estimated (https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip)

## Target and tracking
- Selection: {'mode': 'near', 'reason': 'largest_moving_track_in_lower_half', 'candidates_considered': 14, 'requires_manual_confirmation': True}
- Seed track: 1; track segments in chain: 1
- Frames processed: 836; target present: 836 (100.0%)
  - T1 frames 0-835 (seed) 
- Gaps without target: 0
- Target box height px: min 233.9, median 313.2, max 399.1; below 120 px: 0 frames
- Appearance similarity to reference: {'min': 0.615, 'p05': 0.677, 'median': 0.757}
- Frames flagged for identity review: 0
- Frames where a broadcast graphic covers the target box: 69 (max fraction covered 0.088)
  - frames 196-210 (6.53-7.00 s)
  - frames 212-212 (7.07-7.07 s)
  - frames 217-230 (7.23-7.67 s)
  - frames 235-238 (7.83-7.93 s)
  - frames 711-711 (23.70-23.70 s)
  - frames 713-716 (23.77-23.87 s)
  - frames 718-718 (23.93-23.93 s)
  - frames 721-721 (24.03-24.03 s)
  - frames 725-736 (24.17-24.53 s)
  - frames 740-742 (24.67-24.73 s)
  - frames 748-760 (24.93-25.33 s)

## Flag counts
- occluded_by_broadcast_graphic: 69 (8.2%)

## Pose
- Frames with pose: 836
- Body groups (missing / low-confidence):
  - right_arm: 0.5% / 17.5%
  - left_arm: 0.3% / 17.0%
  - trunk: 0.0% / 1.5%
  - legs: 0.1% / 0.8%
  - feet: 1.2% / 12.2%
  - head: 0.0% / 0.6%
- Worst joints by missing rate: left_small_toe, right_wrist, left_heel, left_wrist, right_heel, right_ankle

## Usable segments
- Criteria: {'excluded_flags': ['occluded_by_broadcast_graphic', 'possible_identity_switch_appearance', 'possible_identity_switch_jump', 'possible_identity_switch_relink', 'possible_occlusion_low_confidence', 'target_missing', 'target_too_small'], 'min_length_frames': 10}
- frames 0-195 (0.00-6.50 s, 196 frames)
- frames 239-710 (7.97-23.67 s, 472 frames)
- frames 761-835 (25.37-27.83 s, 75 frames)

Manual review status: pending. All flags are heuristics and require visual confirmation in overlay.mp4.
