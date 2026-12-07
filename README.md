# tennis-fh: video-to-pose prototype (stages 1–4)

Local pipeline that reads one tennis rally clip, detects and tracks people, selects one target player, estimates pose (RTMPose Halpe26 via rtmlib), and writes raw pose JSON, tracking JSON, video metadata, an annotated overlay video, a contact sheet and a QC report.

A separate, experimental ball module (`tennis_fh.ball`, see [Ball candidates](#ball-candidates-experimental)) finds unverified ball candidates and candidate hit intervals for manual review.

Not implemented yet: trained/validated stroke classification, phase segmentation, exact contact detection, racket tracking, anthropometrics and comparison. The dashboard offers separate experimental geometry-based stroke estimates and human-reviewed counts.

## What is (and isn't) in this repository

| Included | Not included (kept out of Git) |
|---|---|
| Code (`tennis_fh/`, `scripts/`), configs, schemas, tests, docs | The input video `data/videos/*.mp4`: broadcast footage, rights unknown. Get it privately from the project owner. |
| Run outputs as JSON/Markdown under `runs/` (pose, QC, ball candidates, trajectory, hit candidates, manifests), for reference and comparison | Model weights `models/*.onnx`: download them (see Setup); `yolox_m.onnx` is 101 MB, over GitHub's file limit |
| Clip metadata `data/metadata/*.yaml` | Rendered videos (`*.mp4`) and frame images (`*.jpg`) under `runs/`: they show broadcast frames and are large. Regenerate them with the commands below. |
| Mentor review pack `docs/mentor_review_2026/` (paths in it are relative to the original workspace, one level above this folder) | `.venv/`, caches |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the team workflow.

## Setup

Python 3.10+ and ffmpeg/ffprobe on PATH are recommended (ffprobe gives exact fps and variable-frame-rate checks; ffmpeg re-encodes the overlay to H.264).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-rtmpose.txt
pip install -r requirements-dev.txt
```

Detector weights (YOLOX-m, COCO, Apache-2.0, from the official Megvii release):

```bash
mkdir -p models
curl -L -o models/yolox_m.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx
```

Expected SHA-256: `21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f`

Pose weights (RTMPose-m Halpe26, Apache-2.0) are downloaded automatically by rtmlib on first run into `~/.cache/rtmlib/hub/checkpoints`. If that host is blocked, download the zip manually from the URL in `tennis_fh/config.py` (`pose.model`), extract it, and pass the `.onnx` path with `--pose-model`.

For GPU inference install `onnxruntime-gpu` instead of `onnxruntime` and pass `--device cuda`.

## Run

### Local video feedback dashboard

CourtLab follows one flow: **upload a tennis video → analyze the player → review detailed movement feedback**.

```bash
source .venv/bin/activate
pip install -r requirements-dashboard.txt
python -m tennis_fh.dashboard
# Or on Linux/macOS: ./start-dashboard.sh
```

Open **http://localhost:8765**. Use `--port 8766` to choose another port.

The session report leads with playback, a compact session snapshot, the four shot counts, court movement and a short practice plan. Navigation jumps directly to each section. Full technique feedback, movement scores, detailed rally review and method/coverage notes remain available in expandable sections. One training-estimate label qualifies the overview without repeating caveats on every card.

Short clips up to 60 seconds use a separate worker so they do not wait behind a long-match job. Queued work shows its queue status before measured progress begins. Repeated uploads can reuse person detections when the video hash, sampling plan, interval, stride and confirmed reference frames match; player association and feedback are rebuilt for the current profile. Private media, profiles, generated dashboard runs and model weights remain outside Git.

#### Short-rally ball and shot review

Open an analysed video, seek to a rally, then choose **Analyse this rally** in **Ball + opponent context**. Start with the default six seconds; twelve and twenty seconds are available (maximum 1,200 source frames). This separate worker checks consecutive source frames with a three-frame TrackNet model, reuses saved people detections when possible, and adds the opposing on-court player's position. It does not run a second technique assessment for the opponent. Completed rallies reopen immediately without inference.

Install the optional local research checkpoint and CPU optimisation:

```bash
pip install -r requirements-ball-setup.txt
python scripts/setup_ball_model.py
# Optional INT8 model, calibrated on your own representative video:
python scripts/optimize_ball_model.py --help
```

The setup downloads ONNX weights from [WhiteMasky/TrackNet](https://github.com/WhiteMasky/TrackNet), records file hashes and provenance, and adds a label output; it executes no downloaded repository code. This is an unofficial checkpoint for the [TrackNet research architecture](https://arxiv.org/abs/1907.03698). Its upstream weight licence is unspecified; weights remain local and are excluded from Git. The optional quantised model is preferred when both its ONNX and provenance JSON exist. Calibration is not an accuracy evaluation. CPU inference can take approximately one second per source frame on this machine; use saved results for a live presentation rather than processing a full match with this pass.

Yellow trails show observed ball locations, green boxes the selected player, and blue boxes an opposing-player candidate. Boxes may interpolate briefly between matching detections; missing ball points are never filled in. Camera cuts and broken ball tracks stop links between flights. A possible hit and later bounce/trajectory evidence can propose **net, wide, long or unreturned** outcomes. Unclear endings stay unknown. Only a possible ground bounce permits a conditional court projection; an airborne ball is never treated as a measured landing or automatic line call.

Each event links to replay, explains its evidence, describes available movement/opponent context and suggests a conditional practice review. The actual cause remains unestablished. Confirm, correct or reject outcomes; manually mark a visible outcome the tracker missed, including which player it belongs to. Counts include only **selected-player outcomes confirmed by you** and apply only to that interval. Zero reviewed misses does not establish error-free play. Reviews persist separately from model observations, and downloads include a reviewed JSON report and the initially tracked rally MP4. The MP4 keeps its original observations when reviews change.

The ball model and event rules have not been validated on a labelled match set. Coverage and heatmap responses are not accuracy percentages. This feature does not establish exact contact, forced/unforced errors, racket-face faults, grip or why a point was lost.

**Four stroke counters run automatically** after the player analysis, and opening an older selected-player report backfills them automatically. The separate CPU worker reuses saved person detections and poses, recovers appearance/continuity matches when the court is cropped, and estimates any missing crop poses. The 20.9-second portrait test required 120 additional pose calls and finished this pass in 3.7 seconds on the local machine. This is an observed example, not a runtime guarantee. No ball-model pass or second user action is required. Results persist under `.dashboard/stroke_scans/`; progress, four numeric estimates, replay evidence, optional corrections, printing and JSON export are part of the main report.

The automatic overview uses continuous wrist/elbow movements relative to the shoulders and the anatomical preparation side to suggest forehand/backhand actions. Compact near-net movements can suggest volleys; overhead actions during ongoing play can suggest smashes. Isolated overhead actions remain unclassified because they can be serves. These are **stroke-like movement estimates**, not verified racket contacts or a trained action classifier. Walking/body translation alone is excluded, missing/low-response joints and discontinuous sequences are screened out, and nearby peaks are suppressed to reduce double counting of swing and recovery. Similar actions, pose errors and unobserved footage can still cause missed or false counts. Long videos retain the original bounded movement windows; counts are partial and never extrapolated to the whole match.

Forehand/backhand means groundstroke; volleys from either side share one category, and a smash is an overhead rally shot. Each reviewed movement/contact has only one type. Serves and unclear actions are not forced into the four categories. The report shows unclassified candidates separately. Your confirmed labels remain separate from initial estimates.

The optional detailed ball/rally pass additionally uses explicit court/contact rules, not a trained stroke-classification model. A same-flight incoming bounce supports a groundstroke estimate; playing hand, current court end and lateral ball position suggest forehand versus backhand. A continuously observed incoming flight from a possible opponent hit, near-net position and elevated contact can suggest a volley. An above-head descending-ball contact with incoming rally evidence can suggest a smash; an isolated overhead action is insufficient. Missing bounces, body rotation, mirrored footage and false contacts can invalidate these estimates. These rules are unvalidated and do not establish complete match totals.

Expand **Review proposed or marked shots** to confirm/correct/exclude a contact, or **Mark a stroke the tracker missed** to label one in replay. Duplicate marks near an existing shot are rejected. Four separate confirmed counts update immediately and persist independently of outcome reviews; correcting a forehand to backhand moves that one reviewed shot rather than adding another. Initial estimates remain available for audit. Existing saved rallies gain these counters from their stored observations without another tracking pass, and the reviewed JSON export includes both counts. The initial tracked MP4 retains its original overlays.

#### Upload and movement analysis

Create or select a **player profile**, then upload a match or practice video. Before analysis, choose the player from detected image cards or draw a full-body box in a clear frame, then **Confirm this player**. Seek the source video and choose **Show players at current video moment** if the first frame is unclear. A clothing description such as “red shirt, black shorts” can suggest a card; unsupported prose is saved as notes and never silently identifies a person. Confirm the playing hand, recording date and camera view, then click **Analyze my video**. Uploads support files up to 512 MB; a local-path import handles larger footage without making another copy. Original source files are preserved.

**Fast overview is the default for new selected-player analyses.** The work budget scales with duration, up to a hard limit of 2,400 person-detection samples for long matches and at most 1,800 dense pose samples. Movement windows are sampled at up to 10 fps, spread across the match and around confirmed player references; remaining samples provide sparse appearance snapshots across the timeline. A three-hour 30 fps video therefore uses at least 135× fewer detection frames than every-frame analysis. This is a workload reduction, not a guaranteed wall-time multiplier. Fast results are explicitly sampled observations, not complete shot counts or whole-match totals, and identity between snapshots is unobserved. Short clips up to a minute use continuous sampling at up to 10 fps.

The report opens the original video without rendering another match-length MP4. **Court graphics track independently during playback**, including on saved Fast/Continuous/Every-frame reports. A court-only service prepares small cached windows at 5 fps with no person, pose or ball-model inference; the browser draws/interpolates valid mappings in sync with video frames. Seeking fetches a new window. Cuts and invalid mappings clear the graphic rather than holding a stale plane. Player markers, skeletons and all report measurements keep their original sampled evidence limits. The player offers zone on/off, selected/near/far/both-half controls, mapping status and a fullscreen button that includes the overlay. When the selected end is unknown, both halves are shown. Browser-unsupported sources fall back to an available rendered MP4.

**Calibrate court** above the report video saves a four-point mapping without rerunning analysis or rendering the whole match. Cropped views can use the centre-to-sideline rectangle between the two service lines. Calibration persists locally and is checked/tracked against the actual video; it does not silently add movement measurements to an old report. Automatic fitting can also use a cropped court when the centre axis, remaining sidelines, baselines and service lines support a consistent plane. Colour alone cannot establish a court.

Seek to any moment and choose **Analyse this moment in detail** to prepare a 20-second every-frame interval with optional annotated output. **Continuous** samples the requested interval at about 10 fps; **Every frame** retains the original cadence. Generating an annotated video is an explicit, slower option in these modes. Fast overviews longer than two minutes skip the full-length ball/rendering pass; ball candidates can be generated for detailed intervals. Exported court graphics no longer require visible player feet; movement measurements still do. The UI shows planned work and a live ETA based on actual progress. A running analysis can be switched to Fast overview; the source and player references are retained.

Sparse decoding seeks over long gaps and avoids converting skipped frames to BGR. Pose decoding only visits frames that have a selected target and are scheduled for movement analysis. Video probing samples packet timing over the first ten seconds instead of scanning the entire match. File hashes are cached by path, inode, size, modification time and change time, and invalidated when the file changes. Player-preview jobs use a separate worker, so they do not queue behind a long match analysis. Command-line users can choose `--processing-mode fast` (which disables video rendering), `continuous` or `full`; existing CLI defaults remain every-frame.

Each profile has its own saved videos and dated analysis history. Profiles and history persist locally between visits and server restarts, so older recordings can be kept alongside new sessions over the years. Switching profiles changes the videos and reports shown. Earlier uploads remain unassigned until you explicitly add them to a profile; linking them preserves their original analysis outputs. These are local player profiles, not authenticated online accounts.

New dashboard analyses follow the **selected player across court ends**, using shirt/shorts and whole-outfit colour distributions, opponent differences and temporal continuity. They do not assume that the near-side person remains the same. In readable court views the model compares one athlete per end, excludes sideline officials and learns a bounded gallery of outfit views from stable, clearly separated matches. Painted court lines must verify a surface hypothesis; optical flow propagates the mapping through short continuous intervals. Camera cuts and sampling gaps stop continuity. Use **Add another view of this player** if needed (up to twelve references). Views without a usable court retain the stricter appearance matcher. Similar uniforms, tiny players, occlusion, lighting changes and changed outfits can prevent a reliable match; uncertain frames are excluded. This is experimental clothing association, not biometric identification or guaranteed identity tracking.

Choose **Profile for this player** before confirming the person. Analysing the same source for a different profile creates a separate video entry sharing the source file, with its own player references and analysis history. Changing the profile does not rewrite older reports or reuse the other profile's selected player. The report exposes match coverage and timestamped identity gaps, with **Add reference / correct player & reanalyse** to create a corrected analysis. Previous near-side reports retain their original target; rerun them with player selection to follow end changes. The command-line near/far and track-ID modes remain available for existing workflows.

The existing YOLOX detector and RTMPose model process the video on your computer. The report includes:

- Up to three prioritized practice decisions, with the observed reason, a drill, a next-session goal, and timestamped evidence.
- Broadcast movement analysis independent of joint visibility: baseline depth, approximate sampled travel, lateral spread, centreward recovery windows and sustained forward entries. Ordinary full-court footage can support these findings even when the arms are too small for joint angles. The five court-movement ratings cover recovery, settling, activity, lateral use and positional aggression, with explicit rubrics. The summary uses coverage of readable court views rather than presenting missing arm detail as failure of the whole analysis.
- Stance/ready-base screening, relative foot-repositioning patterns around candidate arm movements, and observed return-to-quiet-base windows.
- Explicit playing-tendency and defence/attack sections. Body movement is described separately from tactical style; a conditional defend/build/attack guide provides situational practice choices.
- Annotated playback and timestamped movement moments.
- An experimental gameplay score for movement readiness, plus nine category cards: ready base, footwork coordination, recovery resets, lower-body movement, foot activity, positional aggression, reach/contact timing, attacking effectiveness and defensive effectiveness. Unsupported categories show **N/A**, with the evidence needed; every supported score exposes its exact rubric and practice decision.
- An optional enhanced video with perspective-correct FINISH / ATTACK / NEUTRAL / DEFEND bands, a recent travel trail, a court mini-map, candidate-hit counter and experimental movement score. Enable annotated output for a continuous/every-frame interval, or use **Generate court & ball analysis** on a compatible saved report. The original pose overlay is retained.
- Approximate mapped travel and zone occupancy, with mapped seconds and coverage. The map rotates for the selected player's current end, with the net always at the top; travel does not bridge end changes. Automatic fits require the full painted court with both baselines and sidelines visible and at least two seconds of stable support. If the view is cropped or ambiguous, choose **Calibrate court**, select a frame and mark four visible singles-line intersections in the shown order. The calibration tracks forward until it is lost; it does not assume a fixed camera through a cut. All corners of the chosen rectangle must be visible. Uncalibrated footage shows image-space foot positions without metres.
- Ball-supported candidate contact intervals, separate from arm-motion bursts. Watch each candidate and choose **Confirm hit** or **Reject candidate**. Human-confirmed counts remain partial counts of the generated candidates; missed hits are not counted.
- Hitting-elbow extension and projected knee-bend measurements.
- Image-space trunk position and hitting-arm height observations.
- Visibility, limb-geometry and temporal checks, including abrupt angle flips and target-size/position discontinuities. Detailed angle measurements are available in an expandable evidence section.
- A downloadable JSON report, printable feedback, and access to previous completed analyses.

Joint-based feedback uses raw joints with response scores of at least 0.5 in QC-usable intervals, then screens ambiguous limb geometry and abrupt temporal changes. Relative foot speeds use coordinates normalized to the target box and hip position. Broadcast movement instead projects the bottom centre of accepted person boxes onto the verified court; it does not require the joint-size quality gate. A short median reduces derived position jitter. Distance excludes missing identity, cuts, end changes, gaps over 0.25s and implausible speeds over 8m/s. Box shape and jumping affect the approximate floor position. Raw outputs are unchanged.

Following identity at the far end does not guarantee useful body detail: small-player pose frames still fail the existing size/visibility checks. Replays and non-rally footage are not automatically classified. The report measures the accepted, visible evidence rather than claiming every shot or frame was analysed reliably.

Decision rules are **transparent engineering heuristics**, not a validated technique or agility grade. The pose model does not identify stroke phases or exact contact, track racket mechanics, or assess ball speed, spin, grip, 3D rotation, force or weight transfer. Separate rally rules offer unvalidated four-category stroke estimates with replay review, as described above. A knee-angle change does not establish loading force; an arm-motion burst is not a confirmed stroke; a quiet-base window does not establish optimal tactical recovery. Open/closed hitting stance, split-step timing, aggressive/defensive style, and winner/error counts require verified court/ball/shot context and remain unassessed. Conditional tactical advice is clearly separated from findings about the uploaded video.

For readable body clips, the overall /10 rubric averages three supported movement proxies (ready base, coordination and visible resets), with at least ten seconds of usable body observations. Broadcast reports instead show a narrowly named **centreward-recovery index**, requiring at least three complete wide-movement windows and ten seconds of continuous positions. Neither is an overall tennis-skill grade. Descriptive activity, settling, court use, knee-range and forward-position indices are excluded from the overall calculation: higher is not automatically better. Ratings cannot establish fitness, energy levels, personality or future potential. Court views can include between-point movement and replays; they are not verified rally-only totals.

The enhanced pass combines yellow-green motion blobs with sampled detections from the existing YOLOX COCO sports-ball class (up to roughly 120 tile inferences per clip). Short tracks require at least three observed points and sports-ball support. Wrist proximity plus a direction change or track gap proposes possible contact; foot-region blobs, possible bounces and candidates relying on interpolated points are excluded. Tiny/blurred balls can be missed, and visible candidates can be false positives. Counts are explicitly unverified until reviewed. There is no claim to winner, error, volley or attack/defence-success detection.

Court dimensions use the [ITF court description](https://www.world.tennis/en/about-us/organisation/tennis-glossary/). Zone boundaries are training conventions: near-net 0–3.2 m FINISH, next 3.2 m ATTACK, service line to baseline NEUTRAL, and up to 6 m behind the baseline DEFEND. These are positional labels. Court-plane travel uses confident ankle midpoints, a short median and discontinuity/jitter rejection; it is approximate and excludes unmapped intervals. Ball image positions are never treated as ground-plane landing locations. Enhanced artifacts are saved separately under `.dashboard/enhanced/`; hit reviews and profile history persist in the local workspace.

Practice guidance draws on linked LTA and USTA coaching resources. Training repetition counts are suggested practice goals, not published performance standards. Older reports refresh to the current derived-report version from their stored pose/QC data; refreshed reports are cached under `.dashboard/derived_reports/` without rewriting original run artifacts or rerunning inference. Older wide-match reports also offer **Update broadcast match analysis** to add court positions and improve identity using the saved detections and player references, without another person-detection pass. Updates create a separate run and preserve the previous artifacts.

The optional sample report uses the repository's stored pose estimates and is clearly labeled; the original sample video is not included. The sample metadata describes its surface as a visually inferred blue acrylic-type hard court, with medium confidence.

The dashboard expects local weights at `models/yolox_m.onnx` and `models/rtmpose-halpe26.onnx`. FFmpeg support from `requirements-dashboard.txt` makes new overlays playable in the browser. The server listens on `127.0.0.1` only. Local media and job history are stored in the ignored `.dashboard/` directory; unique analysis outputs, including separate derived `feedback.json` files, go under `runs/`.

Run tests with `python -m pytest -q`. Optional browser QA uses `requirements-dashboard-dev.txt` and installed Chrome:

```bash
python scripts/check_dashboard_browser.py
```

### Command line

Put the clip in `data/videos/`, describe it in `data/metadata/<video_id>.yaml` (unknown values stay `null` / `unknown`), then:

```bash
python -m tennis_fh --config configs/first_clip.yaml --run-id run04_rtmpose   # pick an unused run id; run03_rtmpose already exists
```

Useful options: `--target near|far|track_id|seed_box`, `--track-id N`, `--stride N`, `--start S --end S`, `--pose-backend none`, `--no-overlay`.

Outputs go to `runs/<video_id>/<run_id>/`. The pipeline refuses to write into a non-empty run directory unless `--overwrite` is passed.

| File | Content |
|---|---|
| `pose_raw.json` | Per-frame target box, raw keypoints `[x, y, score]` in original pixels, model/config/environment metadata |
| `tracks.json` | Every detection with track IDs, plus track summaries |
| `video_metadata.json` | Source, surface (+ status/confidence), surface policy, camera notes, players, constraints, technical probe |
| `qc_report.json` / `.md` | Presence, gaps, size, occlusion and identity flags, per-joint confidence and jitter, usable segments |
| `overlay.mp4` | Annotated video with target inset |
| `contact_sheet.jpg` | Zoomed target crops at evenly spaced frames |

## Data rules

- Raw keypoints are never smoothed, interpolated or filtered. Missing targets are `null` with an explicit status.
- Normalised coordinates and features are reserved for separate files (`derived_data` in `pose_raw.json` records them as `not_computed`).
- Surface uses `grass | clay | hard | artificial_turf | carpet | unknown` with a status. With `dataset.preferred_surface` set, each video is classified as `preferred_match`, `preferred_match_unconfirmed`, `fallback` or `unknown_surface`; only `preferred_match` counts as a match.
- Player height is accepted only with status `reported`, `measured` or `confirmed` and a source.
- Target selection and every relink are marked for manual confirmation.

## Tests

```bash
python -m pytest -q
```

## Ball candidates (experimental)

`tennis_fh.ball` is separate from the pose pipeline. It reads the video, and optionally an existing pose run, but never writes into an existing run directory. Person detection, tracking and pose code are unchanged. Design and rationale: [docs/ball_tracking_proposal.md](docs/ball_tracking_proposal.md).

### Backends

| Backend | What it does | Weights / licence |
|---|---|---|
| `yolox_tiled` | Runs the existing `models/yolox_m.onnx` on overlapping 640 px tiles at native resolution (15 tiles for 2560x1440). Keeps COCO class 32 "sports ball". Merges duplicates across tiles. | YOLOX-m, Apache-2.0 (the same file as the person detector) |
| `motion` | Frame difference ∧ yellow-green HSV mask, then a connected-component size/shape filter | Own code, no weights |

Full-frame YOLOX at 640 px input shrinks the ball to about 2–4 px. On this clip it scores 0.003–0.07, so tiling is required. Tiling costs about 3.5 s per frame on CPU (measured on an Intel i5-13450HX), so the default frame set is `review_set`: every frame in the provisional forehand windows plus every 5th frame. No Ultralytics/AGPL code and no new weights are used.

### Commands

Run from `tennis-fh/`. Each command refuses to overwrite existing files.

```bash
# 1. detect -> runs/<video_id>/<run_id>/ball_raw.json, ball_summary.md, review/<window>.jpg
python -m tennis_fh.ball detect --config configs/ball_first_clip.yaml --run-id ball01_baseline
#    options: --frames review_set|windows|all, --every-n N, --no-yolox, --no-motion

# 2. create a label template (outside runs/) with original frame indices and detector suggestions
python -m tennis_fh.ball labels-init --ball-run runs/trimmed_without_any_point_1/ball01_baseline --out annotations/trimmed_without_any_point_1/ball_labels_v1.json

# 3. label in an OpenCV window (click = visible at point; a = accept suggestion; o/n/u = occluded/out_of_frame/uncertain;
#    z = zoom; d/p or arrows = next/prev; j = next unlabelled; q = save+quit). Saves after every change.
python -m tennis_fh.ball annotate --labels annotations/trimmed_without_any_point_1/ball_labels_v1.json --annotator YOUR_NAME

# 4. evaluate detections against labels -> <ball run>/evaluations/ball_eval_<utc>.json/.md
python -m tennis_fh.ball evaluate --ball-run runs/trimmed_without_any_point_1/ball01_baseline --labels annotations/trimmed_without_any_point_1/ball_labels_v1.json

# 5. trajectory (separate file). --pose-run skips candidates on the target's foot keypoints (yellow shoes are a
#    frequent false positive) and lists them under "rejected"; --labels lets labels override detections; --name for variants
python -m tennis_fh.ball trajectory --ball-run runs/trimmed_without_any_point_1/ball01_baseline --pose-run runs/trimmed_without_any_point_1/run03_rtmpose

# 6. candidate hit intervals from the trajectory and the pose run's wrists
python -m tennis_fh.ball hits --ball-run runs/trimmed_without_any_point_1/ball01_baseline --pose-run runs/trimmed_without_any_point_1/run03_rtmpose

# 7. annotated review videos (one per window plus the full clip) from the stored JSON; no re-detection.
#    Writes <ball run>/video_review/ with the MP4s, manifest.json (input hashes, verification) and an overlay-key README.
#    Options: --pad-frames N (context around windows, default 10), --codec avc1|mp4v, --no-full-clip, --out-name DIR
python -m tennis_fh.ball video-review --ball-run runs/trimmed_without_any_point_1/ball01_baseline
```

Review videos keep the source resolution and fps. H.264 is written through Windows Media Foundation when available, otherwise MPEG-4 Part 2 (`mp4v`). Media Foundation uses a fixed high bitrate, so the 2560x1440 full clip is about 375 MB.

Configuration defaults are in `tennis_fh/ball/config.py`, with clip settings in `configs/ball_first_clip.yaml`. The sections are `frames`, `yolox`, `motion`, `trajectory`, `hits` and `review`. The scoreboard region from the video metadata is excluded by default (`exclude_graphics_regions`).

### Output files

| File | Content |
|---|---|
| `ball_raw.json` | One record per processed frame. Each backend has a `status` (`detected`, `no_detection`, `not_evaluable`), `best` (or `null`) and every candidate `{cand_id, x, y, bbox_xyxy, score, ...}` in original pixels. Frames that were not processed are not listed. |
| `review/*.jpg` | Contact sheet for each provisional window: red circles are YOLOX candidates, cyan squares are motion candidates |
| `annotations/.../ball_labels_*.json` | Human labels: `visibility`, `x`, `y`, annotator, time. Detector `suggestion`s are stored separately and are never counted as labels. |
| `ball_trajectory.json` | Linked segments. Every point is `detected`, `manual_label` or `interpolated` (with method, endpoints and reason). Interpolation only fills gaps of at most `max_gap_frames`. |
| `hit_candidates.json/.md` | Intervals `[a, b]` with evidence (direction change or track gap near a target wrist, wrist distance, bounce flag). `contact_frame` is always `null`. |

### Limitations

- COCO "sports ball" is not a tennis-ball class. Scores are uncalibrated, and every candidate is unverified until it is labelled.
- Both backends fire on the near player's yellow shoes. In `ball02_full`, shoe candidates rejected by the foot filter scored up to 0.71, and 30 of them were YOLOX's top candidate, so a high score does not mean "ball". `motion` also fires on the far player's yellow shirt and misses blurred balls whose colour washes out. It is not evaluable on frame 0.
- In `review_set` mode, frames outside the windows are only every 5th frame, so the trajectory there is fragmented. Use `--frames all` (about 50 min on CPU for 836 frames) for continuous tracks; `ball02_full` is such a run.
- The trajectory is image-space only. Interpolation across a bounce or hit is wrong by construction.
- Hit candidates cannot tell a hit from a bounce near the player, and they never give an exact contact frame. At 30 fps the ball moves about 1 m between frames.
- The four forehand windows are provisional candidates from visual review, not detections.
- Broadcast footage: check your rights before redistributing labels or anything trained on them.
