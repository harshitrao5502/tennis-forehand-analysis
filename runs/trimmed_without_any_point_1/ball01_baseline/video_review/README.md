# Ball tracking review videos (ball01_baseline)

These videos are rendered from stored outputs only: `ball_raw.json`, `ball_trajectory.json` and `hit_candidates.json` on the original video. No detector was re-run, and no input file was modified (SHA-256 before and after are in `manifest.json`). Resolution and frame rate match the source (2560x1440, 30.0 fps).

| File | frames | size | fps | frames decoded | duration | codec |
|---|---|---|---|---|---|---|
| `fh_candidate_1_f282-303.mp4` | 272–313 | 2560x1440 | 30.0 | 42 | 1.4 s | h264 (avc1, Media Foundation) |
| `fh_candidate_2_f369-390.mp4` | 359–400 | 2560x1440 | 30.0 | 42 | 1.4 s | h264 (avc1, Media Foundation) |
| `fh_candidate_3_f618-648.mp4` | 608–658 | 2560x1440 | 30.0 | 51 | 1.7 s | h264 (avc1, Media Foundation) |
| `fh_candidate_4_f774-804.mp4` | 764–814 | 2560x1440 | 30.0 | 51 | 1.7 s | h264 (avc1, Media Foundation) |
| `full_clip_f0-835.mp4` | 0–835 | 2560x1440 | 30.0 | 836 | 27.867 s | h264 (avc1, Media Foundation) |

Window videos include 10 context frames on each side of the window. The header marks each frame as "inside window" or "context frame outside window".

## Overlay key

| Marker | Meaning |
|---|---|
| Thin **red circle** + `Y0.83` | Raw YOLOX tiled candidate (COCO "sports ball") and its score. Unverified, and can be a shoe or other yellow object. |
| **Cyan diamond** + `M0.61` | Raw motion-baseline candidate (frame difference + yellow-green colour). Unverified. |
| Grey **X** + "rejected" | YOLOX candidate that the trajectory step skipped (here: next to the target's foot keypoints, likely a shoe) |
| Thick **green circle** "trajectory (unverified)" | Point the trajectory linker accepted on this frame. "Accepted" means it passed the score, step-size and foot filters. It does **not** mean a human confirmed the ball. |
| **Orange dashed circle** "interpolated (not observed)" | Linear interpolation between two linked points. Nothing was detected at this position. |
| Green line / orange dashed line | Trail of earlier points of the same trajectory segment, up to 20 frames back. Lines are dashed where an endpoint is interpolated. Points are never joined across segments or to future frames. |
| Zoom inset | 2x crop around the trajectory point, or else the best raw candidate. It sits on the side away from the ball. |

Header lines, top left:
- frame number and timestamp, and the provisional window if the frame is in one;
- each backend's status (`detected`, `no_detection`, `not_evaluable`), number of candidates and best score;
- the trajectory status for this frame;
- a yellow line when the frame is inside a hit-candidate interval.

The hit-candidate line names an interval only. **No contact frame is shown or implied anywhere.**

## How to read them

- Frames marked "NOT PROCESSED" were not run through ball detection. The run used `review_set` mode: all window frames plus every 5th frame. Missing markers there say nothing about the ball. This is why the full-clip video flickers outside the windows.
- A raw marker without a green circle means the linker did not use it: score below 0.3, too far from the previous point, or rejected.
- Red or cyan markers on the near player's shoes are known false positives.
- Step through frame by frame (for example VLC `e`, or mpv `.`): the ball moves many pixels per frame.
- To confirm or correct positions, label the frames with `python -m tennis_fh.ball annotate` (see the main README) and re-run `trajectory --labels`.
