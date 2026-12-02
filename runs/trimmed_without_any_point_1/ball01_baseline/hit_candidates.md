# Hit candidates (ball01_baseline, pose run03_rtmpose)

Candidates for manual review only. contact_frame is always null: frames are 33 ms apart, contact lasts a few ms and lies between frames, and image-space proximity of ball and wrist does not establish 3D contact.

| id | frames | time (s) | window | min wrist dist (box h) | evidence | interpolated? | possible bounce |
|---|---|---|---|---|---|---|---|
| hit_cand_000 | 284–288 | 9.467–9.6 | fh_candidate_1 | 0.214 | direction_change_near_wrist | True | False |
| hit_cand_001 | 297–315 | 9.9–10.5 | fh_candidate_1 | 0.393 | direction_change_near_wrist, track_gap_near_wrist | True | False |
| hit_cand_002 | 374–378 | 12.467–12.6 | fh_candidate_2 | 0.366 | direction_change_near_wrist | False | False |
| hit_cand_003 | 383–395 | 12.767–13.167 | fh_candidate_2 | 0.199 | direction_change_near_wrist, track_gap_near_wrist | True | False |
| hit_cand_004 | 625–630 | 20.833–21.0 | fh_candidate_3 | 0.608 | direction_change_near_wrist | True | False |
| hit_cand_005 | 642–652 | 21.4–21.733 | fh_candidate_3 | 0.447 | track_ends_near_wrist | False | False |
| hit_cand_006 | 795–800 | 26.5–26.667 | fh_candidate_4 | 0.403 | direction_change_near_wrist | True | False |

Provisional forehand windows:

- fh_candidate_1 (frames 282–303): has_candidates, 2 candidates, 16 observed ball points
- fh_candidate_2 (frames 369–390): has_candidates, 2 candidates, 17 observed ball points
- fh_candidate_3 (frames 618–648): has_candidates, 2 candidates, 20 observed ball points
- fh_candidate_4 (frames 774–804): has_candidates, 1 candidates, 16 observed ball points
