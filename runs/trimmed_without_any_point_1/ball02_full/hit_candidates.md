# Hit candidates (ball02_full, pose run03_rtmpose)

Candidates for manual review only. contact_frame is always null: frames are 33 ms apart, contact lasts a few ms and lies between frames, and image-space proximity of ball and wrist does not establish 3D contact.

| id | frames | time (s) | window | min wrist dist (box h) | evidence | interpolated? | possible bounce |
|---|---|---|---|---|---|---|---|
| hit_cand_000 | 53–58 | 1.767–1.933 | - | 0.267 | direction_change_near_wrist | False | False |
| hit_cand_001 | 104–108 | 3.467–3.6 | - | 0.585 | direction_change_near_wrist | False | False |
| hit_cand_002 | 118–123 | 3.933–4.1 | - | 0.296 | direction_change_near_wrist | True | False |
| hit_cand_003 | 192–200 | 6.4–6.667 | - | 0.537 | direction_change_near_wrist, track_gap_near_wrist | False | False |
| hit_cand_004 | 207–212 | 6.9–7.067 | - | 0.216 | direction_change_near_wrist | True | False |
| hit_cand_005 | 284–288 | 9.467–9.6 | fh_candidate_1 | 0.214 | direction_change_near_wrist | True | False |
| hit_cand_006 | 297–302 | 9.9–10.067 | fh_candidate_1 | 0.393 | direction_change_near_wrist | True | False |
| hit_cand_007 | 374–378 | 12.467–12.6 | fh_candidate_2 | 0.366 | direction_change_near_wrist | False | False |
| hit_cand_008 | 383–388 | 12.767–12.933 | fh_candidate_2 | 0.199 | direction_change_near_wrist | True | False |
| hit_cand_009 | 459–464 | 15.3–15.467 | - | 0.688 | track_gap_near_wrist | False | False |
| hit_cand_010 | 482–487 | 16.067–16.233 | - | 0.238 | track_gap_near_wrist | False | False |
| hit_cand_011 | 555–560 | 18.5–18.667 | - | 0.234 | direction_change_near_wrist | True | False |
| hit_cand_012 | 625–630 | 20.833–21.0 | fh_candidate_3 | 0.608 | direction_change_near_wrist | True | False |
| hit_cand_013 | 642–651 | 21.4–21.7 | fh_candidate_3 | 0.447 | track_gap_near_wrist | False | False |
| hit_cand_014 | 703–709 | 23.433–23.633 | - | 0.698 | track_gap_near_wrist | False | False |
| hit_cand_015 | 718–723 | 23.933–24.1 | - | 0.24 | direction_change_near_wrist | True | False |
| hit_cand_016 | 795–800 | 26.5–26.667 | fh_candidate_4 | 0.403 | direction_change_near_wrist | True | False |

Provisional forehand windows:

- fh_candidate_1 (frames 282–303): has_candidates, 2 candidates, 16 observed ball points
- fh_candidate_2 (frames 369–390): has_candidates, 2 candidates, 17 observed ball points
- fh_candidate_3 (frames 618–648): has_candidates, 2 candidates, 20 observed ball points
- fh_candidate_4 (frames 774–804): has_candidates, 1 candidates, 16 observed ball points
