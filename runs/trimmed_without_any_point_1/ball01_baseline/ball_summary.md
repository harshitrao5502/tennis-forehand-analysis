# Ball candidates: trimmed_without_any_point_1 (ball01_baseline)

Processed 253 of 836 frames (mode `review_set`). Candidates are unverified. Check them against `review/*.jpg` (red circle: YOLOX, larger = top candidate; cyan square: motion) or label them with `python -m tennis_fh.ball annotate`.

Timing (s): yolox_tiled 885.4, motion 7.9

| Scope | frames | yolox_tiled detected | yolox_tiled best score median | motion detected | motion best score median |
|---|---|---|---|---|---|
| all processed | 253 | 204 (81%) | 0.64 | 209 (83%) | 0.62 |
| fh_candidate_1 | 22 | 21 (95%) | 0.81 | 18 (82%) | 0.61 |
| fh_candidate_2 | 22 | 20 (91%) | 0.70 | 18 (82%) | 0.45 |
| fh_candidate_3 | 31 | 23 (74%) | 0.75 | 25 (81%) | 0.63 |
| fh_candidate_4 | 31 | 25 (81%) | 0.52 | 25 (81%) | 0.62 |

Not established by this file: that any candidate is the ball, ball trajectory, bounces, or racket-ball contact.
