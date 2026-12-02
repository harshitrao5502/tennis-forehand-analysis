# Dataset and evaluation plan (proposal)

Paths are relative to `E:\Work\PRJ 1\`.

**Status:** this is a plan. No labels exist yet; there is no `tennis-fh/annotations/` directory.

What already exists:
- **Labelling tooling (implemented):** `tennis_fh/ball/labels.py`, `annotate.py`, and the CLI commands `labels-init`, `annotate` and `evaluate`.
- **An earlier proposal:** `tennis-fh/docs/ball_tracking_proposal.md` (Step 1). It suggests about 250 frames with 20% double annotation. That is a proposal only; it has **not** been carried out.

No final dataset size is set here. Sizes below are starting points to be revised once labelling speed and agreement are known.

---

## 1. What still has to be done

| Need | Why | Status |
|---|---|---|
| Ball position + visibility labels | Measure YOLOX and motion precision, recall and localisation error | Tool ready, no labels |
| Target-player confirmation and handedness | The pose and wrist analysis assume the right player and hand | Pending (`requires_manual_confirmation`, `dominant_hand: not_evaluated`) |
| Small keypoint label sample (wrists, elbows, shoulders) | Turn pose confidence into measured pose error | Not started; no tool yet |
| Forehand stroke intervals | Replace the four provisional windows with labelled events | Not started |
| Contact bracketing intervals | Evaluate the hit candidates | Not started |
| More clips | Fair train/test splits; test generalisation | Only 1 clip |
| Footage rights | Lawful storage, annotation and sharing | Unknown |

## 2. Ball labels

**Format** (already implemented in `init_labels`, `tennis_fh/ball/labels.py:32`). One entry per frame:

| Field | Meaning |
|---|---|
| `frame_index`, `timestamp_s` | Original indices from the source video; never renumbered |
| `candidate_window` | Which forehand window the frame is in, if any |
| `visibility` | One of `visible`, `occluded`, `out_of_frame`, `uncertain`, or `null` (= not labelled yet) |
| `x`, `y` | Ball centre in original pixels; set **only** when `visible` |
| `labeled_by`, `labeled_utc`, `notes` | Who labelled it and when |
| `suggestion` | The detector's best candidate. A hint only; never counted as a label |

**Rules for annotators:**
- `visible`: click the **centre** of the ball. For a motion-blurred streak, click the centre of the streak and note "blur".
- `occluded`: the ball is in the frame but hidden by the racket, body, net or a graphic. Do not guess a position.
- `out_of_frame`: the ball is outside the image, for example on a high lob.
- `uncertain`: you can't tell, for example a yellow-green blob that might be a shoe or the ball. Uncertain frames are **excluded** from precision and recall, but their count is reported.
- Never accept a suggestion without looking at the zoomed view (`z`).

**Frame selection (first pass):**
- all 106 frames of the four provisional windows (282–303, 369–390, 618–648, 774–804);
- plus every 5th frame elsewhere (about 145 frames);
- plus all frames in the 17 hit-candidate intervals of `ball02_full`, if not already covered.

That is about 250–300 frames. All frames come from the existing ball run, so original indices are kept.

## 3. Player identity and pose labels (if needed)

- **Identity:** watch `RUNS/run03_rtmpose/overlay.mp4` (`RUNS` = `tennis-fh/runs/trimmed_without_any_point_1`) and record "target = near player, correct for frames 0–835". Also record handedness, as observed, in `data/metadata/*.yaml` → `constraints.dominant_hand_right`, with `method` and `reviewed: true`.
- **Keypoints:** on about 50–100 frames (with more weight on the windows), click the shoulder, elbow, wrist and hip positions for the target. Mark joints that are not visible as `occluded`, not guessed. This needs a small new tool or an existing annotation tool whose licence has been checked (for example CVAT, MIT, or Label Studio, Apache-2.0; verify at install).

## 4. Forehand events and contact intervals

For each stroke by the target, label:

| Field | Meaning |
|---|---|
| `stroke_type` | `forehand`, `backhand`, `serve`, `volley`, `other` or `uncertain` |
| `stroke_interval` | [start, end] frames, from the start of the forward swing to the end of the follow-through (define this precisely in the guide) |
| `contact_bracket` | [last frame clearly before contact, first frame clearly after contact]. **Not a single frame.** |
| `contact_visible` | yes / partly / no (ball hidden by racket or blur) |
| `confidence` | high / medium / low |

**Candidate interval vs exact contact frame:**
- A *candidate interval* (from `hits.py`) is a machine proposal that something happened near the wrist between frames a and b.
- A *contact bracket* is a human judgement that contact happened between two consecutive observable states.
- An *exact contact frame* is generally **not observable at 30 fps**: contact lasts milliseconds and frames are 33 ms apart. So "exact contact frame" is not used as a label. A sub-frame contact time would need a high-speed camera or audio synchronisation.

## 5. Annotation consistency

- Write a 1-page labelling guide (definitions above, with example screenshots) before starting.
- **Double-label about 20% of frames.** That means a second annotator, or the same annotator a week later blind to the first labels.
- Measure:
  - **position agreement:** median and p95 pixel distance between the two labels on frames both marked `visible`. Use the p95 as the evaluation tolerance, because a detector can't be judged more precisely than humans agree;
  - **visibility agreement:** Cohen's kappa on the 4 visibility classes;
  - **event agreement:** overlap (IoU) of stroke intervals, and whether the contact brackets overlap.
- Resolve disagreements by discussion and record the final label. Keep both originals.

## 6. Splits and leakage

- Neighbouring frames are nearly identical. **A frame-level random split leaks**: the model would effectively see test frames in training.
- Split by **rally or clip**, and preferably by match and by player as more footage is added.
- Keep the four windows of this clip together in one split.
- With a single clip, use it as an **evaluation-only** set for the pretrained baselines. Don't train on it and then test on it.
- Suggested once there are several clips: about 70/15/15 train/validation/test **by clip**, with the test set frozen and untouched until final reporting.

## 7. Metrics

**Ball detection (tiny objects)**, per detector (YOLOX and motion separately):
- **Top-1 recall:** best candidate within τ px of a `visible` label. τ comes from annotator p95 disagreement; the default is 8 px.
- **Any-candidate recall:** any of the top-5 candidates within τ. This is the upper bound a better linker could reach.
- **Precision:** correct predictions ÷ all predictions, counting predictions on `occluded` or `out_of_frame` frames as false positives.
- **Localisation error:** median and p95 pixel error of true positives.
- Breakdowns: near-court vs far-court, in vs out of the windows, blur vs no blur.
- Box IoU-based mAP is less suitable: ball boxes are 10–30 px, so one pixel of box error changes IoU a lot. Centre distance is the standard choice for tiny objects.
- `python -m tennis_fh.ball evaluate` already computes the first four and the per-window breakdown.

**Trajectory:**
- Correct-coverage: the fraction of `visible` frames with a linked trajectory point within τ.
- Fragmentation: segments per true flight.
- Contamination: the fraction of linked points that are not the ball (shoes and so on).
- Interpolated-point error vs labels.
- Error on rejected candidates, to check that the shoe filter is not removing real balls (for example at bounces).

**Hit events:**
- Event recall: labelled contact brackets that overlap a candidate interval.
- Event precision: candidates that overlap a labelled contact.
- Timing offset (frames) between the candidate interval and the contact bracket.
- The hit-vs-bounce confusion count.

**Pose (if labelled):** PCK@α (the share of keypoints within α × box height of the label) and the median pixel error for wrists, elbows and shoulders, compared with the model's own scores. This checks whether a low score really predicts a large error.

## 8. Using labels to evaluate YOLOX and motion separately

`ball_raw.json` stores each detector's candidates separately. The evaluation (`labels.py:evaluate`) loops over `backends`, so YOLOX and motion each get their own recall, precision and error. The labels never see detector output, apart from the separate `suggestion` field.

To avoid anchoring bias, consider labelling a subset **without** suggestions shown.

## 9. How labels could later support model improvement (not assumed to be next)

- **Without training:** tune thresholds (score, step gate, foot radius, HSV range) on a *validation* split and report on a held-out split.
- **With training:**
  - Fine-tune YOLOX (Apache-2.0) on tennis-ball boxes derived from the labels. A fixed-size box around each centre works.
  - Or train a heat-map ball tracker after checking its licence.
  - This needs more clips and a clip-level split, and the footage rights must allow it.
- **Hit events:** the labelled contact brackets become the test set for any rule- or learning-based event detector.

The order should be: label → measure the baselines → decide. Training is only justified if the measured baseline recall or precision is insufficient for the analysis goal.
