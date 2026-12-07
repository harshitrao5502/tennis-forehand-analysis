# CourtLab — Tennis Video Analysis and Coaching Feedback

**A local computer-vision application for reviewing tennis movement, court positioning and stroke patterns from uploaded video.**

CourtLab combines a browser dashboard, pretrained ONNX models, classical computer vision and transparent analysis rules. A user creates a player profile, uploads footage, selects the player, and receives annotated playback, four stroke estimates, court movement information and a focused practice plan.

This README is both the project manual and a viva preparation guide. It explains what the application actually implements, how its components depend on one another, how to install it, how its calculations work, and how to present its strengths and remaining work accurately.

> **Project status:** working local prototype. Person detection and pose estimation use pretrained models. Stroke classification, coaching decisions and ratings use engineering rules built on those model outputs. The repository does not contain a trained tennis action classifier or a validated overall player-skill model.

**Documentation baseline:** the local dashboard implementation at commit `5b21aa6`, checked on 7 December 2026. Later changes may alter thresholds, dependencies or test counts; the linked source files remain the implementation reference.

## Contents

- [1. Project overview](#1-project-overview)
- [2. Features and implementation status](#2-features-and-implementation-status)
- [3. User workflow and report layout](#3-user-workflow-and-report-layout)
- [4. High-level architecture](#4-high-level-architecture)
- [5. Repository structure and module responsibilities](#5-repository-structure-and-module-responsibilities)
- [6. Dependencies and dependency architecture](#6-dependencies-and-dependency-architecture)
- [7. Setup](#7-setup)
- [8. Models and inference details](#8-models-and-inference-details)
- [9. Main video-to-feedback pipeline](#9-main-video-to-feedback-pipeline)
- [10. Detection, tracking and player identity](#10-detection-tracking-and-player-identity)
- [11. Court mapping and positional zones](#11-court-mapping-and-positional-zones)
- [12. Body measurements and quality control](#12-body-measurements-and-quality-control)
- [13. Court-based movement analysis](#13-court-based-movement-analysis)
- [14. Automatic four-stroke overview](#14-automatic-four-stroke-overview)
- [15. Detailed ball, opponent and shot-outcome review](#15-detailed-ball-opponent-and-shot-outcome-review)
- [16. Ratings, coaching rules and improvement feedback](#16-ratings-coaching-rules-and-improvement-feedback)
- [17. Data storage, schemas and reproducibility](#17-data-storage-schemas-and-reproducibility)
- [18. Server, APIs and background workers](#18-server-apis-and-background-workers)
- [19. Performance, sampling and caching](#19-performance-sampling-and-caching)
- [20. Command-line usage](#20-command-line-usage)
- [21. Legacy ball research, annotation and evaluation tools](#21-legacy-ball-research-annotation-and-evaluation-tools)
- [22. Configuration, metadata and court surfaces](#22-configuration-metadata-and-court-surfaces)
- [23. Testing and validation](#23-testing-and-validation)
- [24. Troubleshooting](#24-troubleshooting)
- [25. Privacy, external services and source management](#25-privacy-external-services-and-source-management)
- [26. Viva questions and model answers](#26-viva-questions-and-model-answers)
- [27. Presentation and live-demo plan](#27-presentation-and-live-demo-plan)
- [28. Limitations and future development](#28-limitations-and-future-development)
- [29. Glossary](#29-glossary)
- [30. References and source of truth](#30-references-and-source-of-truth)


## 1. Project overview

### 1.1 Problem statement

A learner watching a tennis recording can see that a shot went wrong but may struggle to identify a useful practice priority. Reviewing a whole match manually is slow. Raw pose coordinates alone also do not answer practical questions such as:

- Where does the player spend time on the court?
- How does the player recover after moving wide?
- Which forehand-like and backhand-like movements occur in the observed footage?
- What should the learner practise next?
- Which video moment supports a recommendation?
- How can recordings from different training sessions stay attached to the same player?

CourtLab converts video into structured observations and replay-linked feedback while keeping source measurements separate from derived interpretations and human corrections.

### 1.2 Main objective

Build a usable local workflow:

```text
Player profile → Video → Confirm player → Analyse → Replay → Practice priorities
```

The application is designed to run on an ordinary computer with local model files. It does not require an LLM API, paid inference API, cloud database, GPU or JavaScript build server for its core workflow.

### 1.3 Intended users

| User | How the application helps |
|---|---|
| Tennis learner | Reviews movement patterns, shot estimates and specific practice tasks |
| Coach | Uses timestamps, court maps and measurements as discussion material |
| Viewer or student | Explores how movement analysis is constructed from video |
| Research/development team | Inspects raw outputs, quality flags, labels and reproducible runs |
| Returning player | Keeps dated recordings and reports together in a local profile |

### 1.4 A suitable project description for a viva

> CourtLab is a local tennis video-analysis prototype. It detects people with YOLOX, estimates the selected player's body joints with RTMPose, maps readable court views using perspective geometry, and derives movement feedback and experimental stroke estimates. The dashboard connects each finding to playback and stores analyses under player profiles. Heavy ball tracking is optional and restricted to short rallies, while the default movement overview uses a bounded sampling plan for faster results.

### 1.5 Project contribution

The main contribution is the integrated analysis workflow, rather than a newly trained neural network:

1. Selecting and associating one player across recordings and court ends.
2. Combining image-space pose observations with court-plane movement.
3. Separating a fast automatic stroke overview from a slower ball/rally pass.
4. Turning measurements into practice decisions, drills and replay moments.
5. Preserving original model outputs while storing derived results and human reviews separately.
6. Supporting short clips and long videos without forcing every workflow to render or process every frame.

## 2. Features and implementation status

### 2.1 Feature matrix

| Feature | Current implementation | Important scope |
|---|---|---|
| Player profiles | Create profiles with name and playing hand; retain dated video/report history | Local profiles, without online login or authentication |
| Upload video | MP4, MOV, M4V, AVI, MKV and WebM extensions accepted | Actual decoding depends on codec support |
| Large local videos | Import a local file path without another media copy | The file must remain accessible on that computer |
| Player selection | Detected-player image cards or a manually drawn bounding box | User confirms the target |
| Clothing descriptions | Basic colour words can suggest a detected-player card | General prose is not semantic person identification |
| Multiple player views | Store up to 12 confirmed reference views per selected player/video | Useful for changing pose, lighting and court end |
| Person detection | YOLOX-m ONNX person detections | Pretrained general person detector |
| Tracking | Geometric track association with IoU and centre displacement | Track IDs can break after cuts, occlusion or gaps |
| Identity across ends | Clothing appearance, playing-pair comparison and continuity | Similar outfits and tiny players can remain ambiguous |
| Body pose | RTMPose-m Halpe26 joint estimates | 2D image coordinates with response scores |
| Body measurements | Elbow/knee angles, trunk lean and wrist height observations | Projection-dependent measurements |
| Court mapping | Painted-line fitting, perspective mapping, optical-flow tracking and manual calibration | Requires a usable visible court plane |
| Continuous court overlay | Cached court-only windows requested during playback | Independent of pose sample times |
| Positional zones | FINISH, ATTACK, NEUTRAL and DEFEND floor bands | Positional training conventions |
| Court movement | Approximate travel, lateral spread, baseline depth, zone occupancy and recovery windows | Derived only from continuous accepted positions |
| Four stroke counters | Automatic forehand, backhand, volley and smash movement estimates | Rule-based stroke-like actions; no trained action classifier |
| Stroke corrections | Confirm, change, exclude or manually mark strokes | Human labels remain separate from initial estimates |
| Detailed ball tracking | Optional three-frame TrackNet ONNX inference | Short intervals, potentially slow on CPU |
| Opponent context | Opposing on-court player candidate and position in rally review | No second full technique assessment |
| Shot outcomes | Possible net, wide, long and unreturned-ball events | Candidates need replay review |
| Causes of errors | Movement context and possible contributing factors | Exact cause is not established from the video alone |
| Practice feedback | Up to three priorities, drills, goals and supporting timestamps | Explicit engineering rules |
| Ratings | Supported movement/court indices out of 10 | Training proxies; not an official tennis grade |
| Report | Playback, snapshot, shots, court movement and practice cards | Full details remain expandable |
| Export | JSON report, printing, generated videos and JSON/Markdown ZIP export | Different export types contain different artifacts |
| Quality control | Missing targets, size, occlusion, geometry and discontinuity checks | Coverage is reported separately from accuracy |
| YouTube support | Backend source-link storage and optional YouTube Data API search | Not a video downloader or match scraper |
| CLI tools | Pose pipeline, ball candidates, annotation, evaluation and review rendering | Useful for experiments and reproducibility |

### 2.2 Features that are future work

Do not present the following as completed capabilities:

- A trained and independently evaluated forehand/backhand/volley/smash action-recognition network.
- Reliable complete shot totals from every frame of an arbitrary multi-hour match.
- Automatic winner, forced-error and unforced-error statistics.
- Exact racket-ball contact, grip, racket-face angle, spin or ball speed.
- Reliable automatic rally segmentation, scoreboard interpretation and replay removal.
- Validated open/closed hitting-stance classification or split-step timing.
- 3D body rotation, force, weight transfer or biomechanical load estimation.
- Fitness, fatigue, energy expenditure, personality or future-potential assessment.
- A professional-player reference library with phase-aligned learner comparison.
- Online accounts, cloud synchronisation, multi-user deployment or a production database.

## 3. User workflow and report layout

### 3.1 Normal dashboard workflow

1. Start the dashboard locally.
2. Create or select a player profile.
3. Upload a video, or import a large file by local path.
4. Select the player from the preview image cards or draw a box.
5. Confirm the player, playing hand, recording date and camera view.
6. Choose the processing mode. Fast overview is the default for selected-player analysis.
7. Start analysis and watch measured progress.
8. Open the report automatically when the main analysis completes.
9. Allow the automatic stroke overview to populate the four counters.
10. Use playback, the court map and the practice cards to review the session.
11. Optionally run detailed ball analysis for a selected rally and correct labels.
12. Download or print the report.

### 3.2 Report sections

| Section | What the user sees |
|---|---|
| Overview | Source/annotated playback, controls and a compact session snapshot |
| Shots | Forehand, backhand, volley and smash estimates; review controls |
| Court movement | Player travel map, distance, recovery information and positional-zone distribution |
| Practice plan | Up to three priorities with a drill, a goal and replay links |
| Rally review | Optional ball tracking, outcome candidates and corrections |
| Key moments | Timestamped links back to important observations |
| Full analysis | Movement scores, technique assessments, detailed measurements and player-tracking information |
| About this analysis | Sampling, coverage, methods and evidence notes |

The interface uses a short training-estimate label and expandable technical notes. The stored report retains the detailed evidence even though the default screen is concise.

### 3.3 Recording guidance

The following are practical recording suggestions, not validated minimum sample sizes:

| Purpose | Suggested footage | Reason |
|---|---|---|
| First demonstration | A steady 15–30 second rally clip | Short enough for a live workflow and long enough to show preparation/recovery |
| Review a movement pattern | About 30–60 seconds with several comparable shots | Repetition helps distinguish a recurring pattern from one reach |
| Compare practice sessions | Several similar rallies from the same camera setup | Reduces changes caused by viewpoint, opponent and drill |
| Long-match overview | A longer match in Fast overview | Spreads bounded movement windows across the timeline |
| Ball/outcome review | Begin with 6 seconds; 12 and 20 seconds are available | Consecutive-frame ball inference costs more than pose overview |

Prefer a stable camera, readable full body, limited obstruction and a visible court. Keep some footage before and after a shot. Landscape full-court views often support positioning better; closer views often support joint detail better. Portrait/cropped footage can support some pose movements even when a court map cannot be established.

The selected player can move to the far end if appearance association remains reliable. A small far-end player may still be too small for detailed arm measurements.

## 4. High-level architecture

### 4.1 System architecture

```mermaid
flowchart TD
    U[User and local browser] --> UI[HTML CSS JavaScript dashboard]
    UI --> API[Python ThreadingHTTPServer]
    API --> WS[Workspace and job manager]
    WS --> STORE[Local JSON state and media files]
    WS --> MAIN[Main pose analysis subprocess]
    WS --> SCAN[Automatic stroke overview subprocess]
    WS --> RALLY[Optional detailed rally subprocess]
    API --> CP[Court-only playback service]
    MAIN --> DET[YOLOX person detector]
    DET --> TRACK[Geometric tracking and selected-player association]
    TRACK --> POSE[RTMPose body joints]
    POSE --> QC[Quality control and derived movement]
    QC --> FEED[Coaching rules and ratings]
    SCAN --> CACHE[Saved detections and poses]
    SCAN --> CROP[Additional crop poses where needed]
    RALLY --> BALL[TrackNet ball observations]
    RALLY --> CTX[Selected player and opponent context]
    FEED --> REPORT[Report data and artifacts]
    SCAN --> REPORT
    BALL --> REPORT
    CTX --> REPORT
    CP --> CANVAS[Browser court overlay]
    REPORT --> UI
```

### 4.2 Three analysis paths

| Path | Main input | Main output | Why it exists |
|---|---|---|---|
| Main movement pipeline | Video and confirmed player references | Person tracks, raw pose, QC, movement feedback and optional overlay | Establishes the selected player's visible movement |
| Automatic stroke overview | Saved tracks/poses and original video | Stroke-like movement estimates and four counters | Populates a useful report without expensive continuous ball tracking |
| Detailed rally pass | A bounded source-video interval and selected player | Ball trail, opponent context, outcome candidates and tracked rally video | Supplies more evidence around specific shots |

A fourth, lighter service maps the court for playback. It does not generate new body or ball measurements.

### 4.3 Request and background-job sequence

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as Local server
    participant W as Worker
    participant P as Analysis subprocess
    participant F as Local files
    B->>S: Upload or import video
    S->>F: Store video metadata and profile link
    B->>S: Confirm selected player
    S->>F: Save reference boxes and appearance descriptors
    B->>S: Start player analysis
    S->>W: Queue standard or short-clip job
    W->>P: Launch Python analysis command
    loop While processing
        P-->>W: PROGRESS JSON lines
        W->>F: Update job status
        B->>S: Poll current state
        S-->>B: Phase, completed work and ETA
    end
    P->>F: Write tracks, pose and QC artifacts
    W->>F: Build derived feedback
    W->>S: Complete report and queue automatic stroke overview
    B->>S: Fetch report
    S-->>B: Report plus automatic stroke-job status
    W->>F: Save stroke estimates
    B->>S: Poll and fetch completed stroke overview
    S-->>B: Updated counters and replay evidence
```

### 4.4 Design choices

- **Local inference:** media and primary model processing remain on the user's computer.
- **Small server stack:** Python's standard library handles HTTP, jobs and JSON persistence.
- **Browser-native UI:** HTML, CSS, JavaScript, SVG and Canvas avoid a frontend build step.
- **Pretrained perception, explicit interpretation:** neural models detect people/joints/balls; separate rules produce the current reports.
- **Separate inference paths:** slow ball tracking does not block the default stroke overview.
- **Preserved observations:** derived calculations and human reviews do not silently rewrite source measurements.
- **Bounded work:** long-video overviews spend work on sampled windows rather than every source frame.

## 5. Repository structure and module responsibilities

```text
tennis-forehand-analysis/
├── README.md                         Project manual and viva guide
├── CONTRIBUTING.md                   Team workflow and data rules
├── requirements*.txt                Runtime and optional dependency groups
├── start-dashboard.sh                Local dashboard launcher
├── configs/
│   ├── default.yaml                  Base command-line configuration
│   ├── first_clip.yaml               Example pose run
│   └── ball_first_clip.yaml          Example ball experiment
├── schemas/
│   ├── pose_raw.schema.json          Raw pose export schema
│   └── video_metadata.schema.json    Video metadata schema
├── tennis_fh/
│   ├── dashboard.py                  HTTP routes, workspace and jobs
│   ├── dashboard_assets/             Buildless frontend and court overlay
│   ├── cli.py                        Main command-line entry point
│   ├── config.py                     Defaults, merge and validation
│   ├── pipeline.py                   Main detection/pose pipeline
│   ├── processing.py                 Frame and movement-window plans
│   ├── video_io.py                   Probe, decode and source hashes
│   ├── detection.py                  YOLOX person inference
│   ├── tracking.py                   Geometric multi-person track IDs
│   ├── target.py                     Legacy near/far/seed target selection
│   ├── identity.py                   Confirmed-player appearance association
│   ├── appearance.py                 Appearance histograms and similarity
│   ├── pose/rtmpose_backend.py        RTMPose adapter
│   ├── keypoints.py                  Joint order and skeleton definitions
│   ├── geometry.py                   Box and geometry helpers
│   ├── qc.py                         Raw-frame quality flags and summaries
│   ├── movement.py                   Derived image-space movement features
│   ├── court.py                      Court geometry, fitting and tracking
│   ├── court_playback.py             Cached court-only playback windows
│   ├── broadcast.py                  Court-based movement and rubrics
│   ├── spatial.py                    Court/ball enrichment and rendered output
│   ├── feedback.py                   Body-measurement report assembly
│   ├── coaching.py                   Decisions, drills and priorities
│   ├── ratings.py                    Body-movement rating formulas
│   ├── stroke_scan.py                Automatic pose-based stroke overview
│   ├── strokes.py                    Four-category reports and human labels
│   ├── shot_review.py                Bounded detailed ball/rally pipeline
│   ├── shot_events.py                Ball-turn and outcome hypotheses
│   ├── overlay.py                    Annotated video and contact sheets
│   ├── export.py                     JSON conversion, validation and writes
│   ├── report.py                     QC Markdown report
│   ├── metadata.py                   Surface, source and metadata validation
│   └── ball/                         Separate ball research/annotation CLI
├── scripts/
│   ├── setup_ball_model.py           Download/export optional TrackNet model
│   ├── optimize_ball_model.py        Optional INT8 calibration/export
│   └── check_dashboard_browser.py    Chrome/Playwright workflow checks
├── tests/                            Unit, pipeline and HTTP tests
├── models/                           Local ONNX weights; not committed
├── runs/                             Analysis outputs and selected reference runs
├── data/                             Local inputs and example metadata
├── annotations/                      Local human labels; ignored
└── .dashboard/                       Private profiles, media, jobs and caches
```

Some historical reference JSON/Markdown runs are tracked in Git. Newly generated dashboard runs under `runs/*/dashboard_*/`, local media and weights are ignored.

## 6. Dependencies and dependency architecture

### 6.1 Dependency groups declared by this repository

| File | Declared requirements | Purpose |
|---|---|---|
| `requirements.txt` | `numpy>=1.26`, `opencv-python>=4.9`, `onnxruntime>=1.17`, `jsonschema>=4.20`, `PyYAML>=6.0` | Core pipeline and data handling |
| `requirements-rtmpose.txt` | `rtmlib==0.0.16` | RTMPose preprocessing, decoding and inference adapter |
| `requirements-dashboard.txt` | `imageio-ffmpeg>=0.5` | FFmpeg executable discovery/fallback for video output |
| `requirements-dev.txt` | `pytest>=8.0`, `onnx>=1.15` | Automated tests and ONNX-related development |
| `requirements-dashboard-dev.txt` | `playwright>=1.50` | Optional browser automation |
| `requirements-ball-setup.txt` | `onnx>=1.16` | Optional TrackNet graph conversion/setup |

Installing multiple groups combines their constraints. For example, installing both development and ball-setup groups requires ONNX to satisfy the stricter `>=1.16` bound.

These are dependency specifications, not a complete lock file. Except for `rtmlib`, they use lower bounds rather than pinning an exact environment.

### 6.2 Dependency graph

```mermaid
flowchart TD
    APP[CourtLab application] --> PY[Python standard library]
    APP --> NP[NumPy]
    APP --> CV[OpenCV]
    APP --> ORT[ONNX Runtime]
    APP --> RT[rtmlib 0.0.16]
    APP --> JS[jsonschema]
    APP --> YAML[PyYAML]
    APP --> FF[imageio-ffmpeg]
    RT --> ORT
    RT --> NP
    RT --> CV
    RT --> CONTRIB[opencv-contrib-python]
    RT --> TQDM[tqdm]
    ORT --> PB[protobuf]
    ORT --> FB[flatbuffers]
    ORT --> PACK[packaging]
    ONNX[ONNX graph tools] --> NP
    ONNX --> PB
    ONNX --> ML[ml_dtypes]
    JS --> ATTRS[attrs]
    JS --> REF[referencing and schema specifications]
    REF --> RPDS[rpds-py]
    TEST[pytest] --> APP
    BROWSER[Playwright and installed Chrome] --> WEB[Browser UI]
    APP --> WEB
```

This diagram shows the important relationships observed in package metadata. The exact transitive dependency set depends on package versions, Python version, platform and enabled extras.

### 6.3 What each direct dependency does

| Dependency | Used for | Why it is needed |
|---|---|---|
| Python | Server, CLI, orchestration, files and algorithms | Connects the perception and reporting components |
| NumPy | Images/tensors, coordinates, histograms, distances, medians and matrices | Efficient numerical operations used throughout the pipelines |
| OpenCV (`cv2`) | Video reading, resizing, colour conversion, masks, connected components, NMS, court lines, optical flow and image/video writing | Core classical vision and video processing |
| ONNX Runtime | Executing YOLOX, RTMPose and optional TrackNet ONNX graphs | Runs exported neural models without requiring their original training framework |
| `rtmlib` | Top-down RTMPose crop preprocessing and SimCC output decoding | Avoids implementing the entire pose inference adapter from scratch |
| `jsonschema` | Validating exported raw pose and video metadata structures | Detects malformed output contracts |
| PyYAML | Reading configuration and metadata files | Supports readable experiment configuration |
| `imageio-ffmpeg` | Finding an available FFmpeg binary | Helps create browser-compatible encoded videos |
| ONNX Python package | Loading/checking/editing a model graph and model setup | Needed for graph manipulation, not the same role as ONNX Runtime |
| pytest | Synthetic fixtures, pipeline tests and local HTTP tests | Verifies code behaviour and data integrity |
| Playwright | Driving Chrome through upload/report/review workflows | Tests real DOM interactions, downloads, playback and responsive layout |

### 6.4 Important transitive dependencies

| Package/family | How it enters the environment | Role |
|---|---|---|
| `opencv-contrib-python` | Declared by `rtmlib` | OpenCV distribution including extra modules |
| `tqdm` | Declared by `rtmlib` | Progress display in that dependency |
| `protobuf` | ONNX / ONNX Runtime | Structured model-related serialization |
| `flatbuffers` | ONNX Runtime | Runtime serialization infrastructure |
| `packaging` | ONNX Runtime and development tools | Version and package metadata handling |
| `ml_dtypes` | ONNX and quantization-related dependencies | Additional numerical dtype support |
| `attrs` | `jsonschema` | Structured object support within schema tooling |
| `referencing`, `jsonschema-specifications`, `rpds-py` | `jsonschema` | JSON Schema references/specifications and persistent data structures |
| `pluggy`, `iniconfig`, `pygments` | pytest | Test hooks, configuration and formatted output |
| `greenlet` | Playwright | Supports the synchronous Python automation API |

Do not describe every transitive package as a module directly imported by CourtLab. They support libraries the application imports.

`rtmlib==0.0.16` declares both `opencv-python` and `opencv-contrib-python`. They share the `cv2` import namespace. Keep a clean virtual environment and inspect it if OpenCV imports fail; replacing packages blindly can make the environment inconsistent.

### 6.5 Standard-library dependencies

The project deliberately uses standard-library components for much of the application layer:

| Module | Responsibility |
|---|---|
| `http.server` | Local HTTP request handling |
| `concurrent.futures` | Separate background-worker lanes |
| `threading` | Workspace locks and test servers |
| `subprocess` | Running analysis processes and FFmpeg |
| `json` | Workspace, requests, progress and result data |
| `pathlib` | Filesystem paths and scoped artifact lookup |
| `hashlib` | SHA-256 source/model fingerprints |
| `urllib` | Optional API search and model downloads |
| `zipfile` | Model archives and report ZIP export |
| `argparse` | Command-line options |
| `datetime`, `time` | Recording dates, job timestamps, elapsed time and ETA |
| `math`, `statistics`, `collections`, `bisect` | Geometry, robust summaries, caches and time-window queries |

### 6.6 Frontend and system dependencies

- A modern browser with HTML5 video, Canvas, SVG, Fetch and fullscreen support.
- HTML/CSS/JavaScript assets served directly by the local Python server.
- FFmpeg for encoding/transcoding operations.
- `ffprobe` on `PATH` for richer codec/FPS metadata and sampled timing checks.
- A graphical desktop if using the legacy interactive OpenCV annotation window.
- Installed Chrome/Chromium for the repository's browser-check script.

There is no required Node.js, npm, Vite, React, Next.js, Flask, Django, FastAPI, SQL server, Redis, TensorFlow, PyTorch or OpenAI package in the core application environment.

This does not mean the pretrained networks were created without deep-learning frameworks. It means their exported ONNX inference is sufficient for this application's runtime.

### 6.7 Example local environment

The following versions were observed locally while preparing this guide. They are an environment snapshot, not recommended universal pins or a promise that every combination is supported:

| Component | Observed version |
|---|---|
| Python | 3.13.7 |
| NumPy | 2.5.5 |
| OpenCV Python | 5.1.0.95 |
| ONNX Runtime | 1.32.0 |
| `rtmlib` | 0.0.16 |
| `jsonschema` | 4.26.0 |
| PyYAML | 6.0.4 |
| ONNX | 1.23.2 |
| `imageio-ffmpeg` | 0.8.2 |
| pytest | 9.2.0 |
| Playwright | 1.65.3 |

For your actual environment:

```bash
python --version
python -m pip list
python -m pip check
python -m pip freeze > requirements-local-snapshot.txt
```

A `pip freeze` snapshot records the environment you used; it does not automatically make that environment portable to every operating system.

## 7. Setup

### 7.1 Requirements before starting

- Python 3.10 or newer, subject to wheel availability for the chosen package versions.
- A writable project directory and enough disk space for models, uploads and optional rendered videos.
- A modern web browser.
- Internet access for the initial dependency/model downloads.
- Local model weights at the filenames expected by the dashboard.

A CPU-only setup is supported. A GPU is not required. More CPU/RAM can help, but the repository does not establish a formally benchmarked minimum or recommended hardware specification.

### 7.2 Clone the implementation branch

```bash
git clone https://github.com/harshitrao5502/tennis-forehand-analysis.git
cd tennis-forehand-analysis
git switch codex/local-dashboard
```

If this implementation is merged into another branch later, check out that branch instead. The dashboard code must be present before following the dashboard commands.

### 7.3 Create a virtual environment

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If activating PowerShell scripts is restricted, invoke the environment's Python executable directly rather than changing machine-wide execution settings:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-rtmpose.txt -r requirements-dashboard.txt
```

### 7.4 Install the core dashboard dependencies

```bash
python -m pip install -r requirements.txt -r requirements-rtmpose.txt -r requirements-dashboard.txt
```

For tests and browser QA:

```bash
python -m pip install -r requirements-dev.txt -r requirements-dashboard-dev.txt
```

For optional TrackNet setup/quantization:

```bash
python -m pip install -r requirements-ball-setup.txt
```

### 7.5 Install the person-detector weights

Download the model data from the configured YOLOX release:

```bash
mkdir -p models
curl -L -o models/yolox_m.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx
```

Expected SHA-256 for the configured file:

```text
21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f
```

Cross-platform hash check after download:

```bash
python -c "from pathlib import Path; import hashlib; print(hashlib.sha256(Path('models/yolox_m.onnx').read_bytes()).hexdigest())"
```

The application expects this filename exactly: `models/yolox_m.onnx`.

### 7.6 Install the RTMPose weights

The main CLI's default pose configuration refers to an OpenMMLab archive, which `rtmlib` can download/cache. The **dashboard explicitly expects a local file** at:

```text
models/rtmpose-halpe26.onnx
```

Use the following Python snippet to download the configured archive and copy only its ONNX model into that filename. Run it as a temporary Python script or in a Python environment; it is model-data setup, not application code you need to commit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

url = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip"
)
models = Path("models")
models.mkdir(exist_ok=True)
with TemporaryDirectory() as temporary:
    archive = Path(temporary) / "rtmpose.zip"
    urlretrieve(url, archive)
    with ZipFile(archive) as source:
        names = [name for name in source.namelist() if name.endswith(".onnx")]
        if len(names) != 1:
            raise RuntimeError(f"Inspect the archive: expected one ONNX file, got {names}")
        (models / "rtmpose-halpe26.onnx").write_bytes(source.read(names[0]))
print("Installed models/rtmpose-halpe26.onnx")
```

The model must produce the **26-joint Halpe26 order** expected by the code. A different pose model with 17 or 133 points is not a drop-in replacement.

### 7.7 FFmpeg and ffprobe

Check availability:

```bash
ffmpeg -version
ffprobe -version
```

When a system FFmpeg executable is unavailable, dashboard helpers can use the binary supplied through `imageio-ffmpeg`. That fallback does not itself establish that a separate `ffprobe` command is available. Without `ffprobe`, video probing falls back to OpenCV metadata and some timing/codec information stays unknown.

### 7.8 Start the dashboard

```bash
python -m tennis_fh.dashboard
```

Linux/macOS convenience launcher:

```bash
./start-dashboard.sh
```

Open:

```text
http://localhost:8765
```

Alternative port:

```bash
python -m tennis_fh.dashboard --port 8766
```

Alternative workspace root:

```bash
python -m tennis_fh.dashboard --root /path/to/project --port 8766
```

Run commands from the repository root so `python -m tennis_fh...` can import the package. The shell launcher changes to its own project directory automatically.

### 7.9 Verify installation

```bash
python -c "import cv2, numpy, onnxruntime, rtmlib, jsonschema, yaml; print('Core imports OK')"
python -c "from pathlib import Path; print({name: (Path('models') / name).is_file() for name in ['yolox_m.onnx', 'rtmpose-halpe26.onnx']})"
python -m pytest -q
```

Then try a small readable clip before a long match.

### 7.10 GPU scope

The main CLI exposes a `--device cuda` option for the pose backend, with an appropriate ONNX Runtime GPU installation and supported hardware/software environment. This does **not** automatically move every application stage onto a GPU:

- The current dashboard paths are configured around CPU execution.
- The person detector defaults to the CPU provider.
- The optional TrackNet wrapper explicitly uses the CPU provider.
- The automatic crop-pose overview bounds its CPU sessions.

Installing `onnxruntime-gpu` alone does not make the complete dashboard a GPU pipeline. Treat full GPU scheduling/provider configuration as additional engineering work.

## 8. Models and inference details

### 8.1 Perception models versus analysis rules

| Component | Input | Output | Learned here? |
|---|---|---|---|
| YOLOX-m | Resized/padded image | Person boxes and detection scores | Pretrained weights; no project training loop |
| RTMPose-m Halpe26 | Person crop transformed to model input | 26 body-joint coordinates and response scores | Pretrained weights |
| TrackNet tennis checkpoint | Three consecutive resized frames | Heatmap-intensity class output used for ball candidates | Optional pretrained checkpoint |
| Player association | Boxes, clothing descriptors, references and time | Selected-player matches and gaps | Handwritten association rules, no trained ReID embedding |
| Court mapping | Visible court lines and temporal image evidence | Court homography and segments | Classical vision/geometry |
| Stroke overview | Pose sequences and optional court position | Four-category movement estimates | Engineering rules |
| Feedback and /10 rubrics | Derived motion/court features | Decisions, drills, indices and timestamps | Deterministic rules, no LLM |

### 8.2 YOLOX person detection

YOLOX is an anchor-free object-detection family. CourtLab uses an exported YOLOX-m model and retains the COCO person class for the main pipeline. See the [official YOLOX repository](https://github.com/Megvii-BaseDetection/YOLOX).

The local wrapper:

1. Resizes the image to fit the configured 640-pixel square input.
2. Pads the remaining area with the configured image preparation convention.
3. Runs the ONNX model.
4. Decodes grid/stride outputs into boxes.
5. Computes person scores from objectness and the person-class score.
6. Applies the detection threshold and non-maximum suppression.
7. Clips boxes to the source-image boundaries and applies the size screen.

Core defaults are score `0.3`, NMS `0.45` and minimum box height `40px`. Player preview and some rally paths use different explicit settings; do not assume one threshold applies to every stage.

The current person wrapper bounds newly created CPU sessions to two intra-op threads and one inter-op thread. This reduces thread oversubscription when independent jobs run together.

### 8.3 RTMPose and SimCC

The pose backend uses a top-down approach: a person box is supplied, the crop is transformed to the model's input size, and joint locations are decoded from the pose outputs. The configured input size is `192 × 256` in width/height order, with a crop-padding factor recorded by the adapter.

RTMPose's SimCC representation predicts coordinate distributions along image axes, which the adapter decodes back to source-image positions. Background information is available in the [official RTMPose project](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose).

The project uses `rtmlib==0.0.16` rather than requiring the full training framework for inference. Raw outputs remain in source-image pixels, with their original model response scores.

### 8.4 Halpe26 joint order

| Index | Joint | Index | Joint |
|---|---|---|---|
| 0 | nose | 13 | left knee |
| 1 | left eye | 14 | right knee |
| 2 | right eye | 15 | left ankle |
| 3 | left ear | 16 | right ankle |
| 4 | right ear | 17 | head |
| 5 | left shoulder | 18 | neck |
| 6 | right shoulder | 19 | hip centre |
| 7 | left elbow | 20 | left big toe |
| 8 | right elbow | 21 | right big toe |
| 9 | left wrist | 22 | left small toe |
| 10 | right wrist | 23 | right small toe |
| 11 | left hip | 24 | left heel |
| 12 | right hip | 25 | right heel |

The schema's actual names, including `hip` for the centre joint, are defined in [keypoints.py](tennis_fh/keypoints.py). Skeleton edges are also stored in the raw report so the renderer uses the correct connections.

### 8.5 ONNX and ONNX Runtime

ONNX represents the exported model graph and parameters. ONNX Runtime executes that graph. They are related but distinct dependencies:

- **ONNX package:** inspect, check or modify a model graph.
- **ONNX Runtime:** run inference and obtain tensors.

CourtLab loads local model files rather than training the models during upload. The [ONNX Runtime documentation](https://onnxruntime.ai/docs/) describes its inference/runtime role and available execution providers.

### 8.6 Optional TrackNet model

TrackNet is a heatmap-based ball-tracking research approach using image information from consecutive frames. See the [TrackNet paper](https://arxiv.org/abs/1907.03698).

This repository's optional installer uses an **unofficial ONNX checkpoint** from [WhiteMasky/TrackNet](https://github.com/WhiteMasky/TrackNet). The local manifest records its source and hashes and notes that an explicit upstream checkpoint licence was not established. The weights are excluded from Git.

The installed wrapper expects:

```text
Input shape:       [1, 9, 360, 640]
Input order:       current BGR frame, previous BGR frame, previous-previous BGR frame
Input scale:       float32 values divided by 255
Temporal context:  three consecutive frames
Local output:      intensity-class labels reshaped to 360 × 640
```

The setup adds a label-output `ArgMax` to the exported graph. Connected components above the configured intensity-class screen generate ball candidates. Coordinates are scaled back to source pixels.

An intensity-class response divided by 255 is **not a calibrated probability** that the predicted point is the ball.

### 8.7 TrackNet setup and optional INT8 export

```bash
python -m pip install -r requirements-ball-setup.txt
python scripts/setup_ball_model.py
python scripts/optimize_ball_model.py --video /path/to/representative_video.mp4
```

Files:

| File | Purpose |
|---|---|
| `models/tracknet_source.onnx` | Downloaded source graph |
| `models/tracknet_tennis.onnx` | Local graph with label output |
| `models/tracknet_tennis.json` | Provenance and output semantics |
| `models/tracknet_tennis_int8.onnx` | Optional CPU-optimised graph |
| `models/tracknet_tennis_int8.json` | Quantization/provenance metadata |

The optional optimizer uses static per-channel QDQ INT8 quantization for convolution operations. Its current script samples four short, unlabelled calibration sequences at nominal times 0, 20, 90 and 180 seconds, clamping positions for shorter videos.

Calibration estimates numerical activation ranges. It is **not** a training run, ball annotation or accuracy evaluation. The original float graph remains available. The dashboard prefers the INT8 graph only when its model and companion manifest both exist.

## 9. Main video-to-feedback pipeline

### 9.1 Probe the video

[video_io.py](tennis_fh/video_io.py) reads dimensions, FPS, frame count and duration. If available, `ffprobe` supplies additional codec/FPS metadata and a timing sample over the first ten seconds.

The FPS value matters because timestamps and temporal windows use frame cadence. Variable-frame-rate checks are limited to the sampled timing interval; they do not prove constant timing throughout a complete match.

### 9.2 Fingerprint the source

SHA-256 identifies source content. Hash caches include path, device/inode, size, modification time and change time. A cached digest is reused only while that file signature remains compatible.

This helps prevent:

- Using player references from a different video.
- Joining a saved report to unrelated source footage.
- Reusing detections from different content.
- Accidentally evaluating labels against another input.

### 9.3 Build the processing plan

[processing.py](tennis_fh/processing.py) selects the frames and movement windows for the requested mode. Detailed mode behaviour is explained below.

### 9.4 Detect people and assign geometric tracks

The first pass runs the person detector, or reuses compatible stored detections. Tracks are associated geometrically. It also computes appearance/court evidence used for selected-player association.

### 9.5 Select the target player

The dashboard uses confirmed appearance references. The original CLI also supports near/far/track-ID/seed-box target modes.

### 9.6 Estimate selected-player poses

The second pass estimates joints only for selected targets scheduled for pose measurement. Pose inference can be skipped when the player is missing, outside the movement sampling plan, or too small under the pipeline's court-view quality rules.

Skipping a pose is recorded explicitly instead of creating synthetic joints.

### 9.7 Run quality control

QC builds frame flags, coverage summaries and usable intervals. It considers target presence, image size, occlusion, abrupt changes and response-score patterns.

### 9.8 Create raw artifacts

The run stores tracks, pose, source metadata and QC. Rendering/contact-sheet generation depends on configuration and available samples.

### 9.9 Build derived feedback

The dashboard combines body measurements, movement features, court observations, coaching rules and ratings into a report. Original run files stay intact when older reports are refreshed; refreshed derived reports are cached separately.

### 9.10 Start automatic stroke analysis

A separate worker reuses the completed run and adds the stroke overview. The movement report can open while this short additional pass finishes. Opening an older compatible report can schedule the same automatic backfill once.

## 10. Detection, tracking and player identity

### 10.1 Three different questions

| Question | Component |
|---|---|
| Where are people in this frame? | Person detector |
| Which box continues the previous box? | Geometric tracker |
| Which visible person is the user-selected player? | Appearance/reference association |

A detection index is not a permanent identity. A track ID is not a verified athlete name.

### 10.2 Intersection over Union

For two boxes `A` and `B`:

```text
IoU(A, B) = area(A ∩ B) / area(A ∪ B)
```

Higher overlap supports continuation. Centre displacement and size also help when boxes move. The project uses its own geometric tracker; it does not currently use DeepSORT, ByteTrack or a trained person-ReID model.

Core tracker defaults include IoU match threshold `0.2`, maximum centre-jump ratio `0.6` and maximum age `15` source frames. These are tunable configuration values rather than measured identity-accuracy guarantees.

### 10.3 Clothing descriptors

[identity.py](tennis_fh/identity.py) builds descriptors using:

- Upper-body and lower-body crop regions.
- HSV colour histograms and coarse colour proportions.
- A pooled outfit representation.
- A surrounding/background comparison to reduce background contamination.

HSV separates hue, saturation and brightness information. Coarse colour groups help express cues such as black shorts or a red top, while histograms retain more distribution information than a single dominant colour.

### 10.4 Confirmed references and multiple views

The user confirms a frame and box. Reference descriptors and competing appearance evidence are stored with the source hash. Up to twelve views help cover different body orientations, lighting and camera scale.

A description such as `red shirt, black shorts` can suggest a candidate. The application does not claim to understand arbitrary clothing descriptions or infer a named athlete from a face.

### 10.5 End changes

In readable court views, the association logic compares likely athletes at opposite ends and uses outfit differences and temporal continuity. The same profile can therefore follow a player after changing ends.

When camera evidence is weak, the system can leave identity unresolved. Identity does not transfer merely because someone is now nearest to the camera.

### 10.6 Cropped-view recovery in the automatic stroke pass

The stroke overview can reuse accepted identity anchors and recover appearances without requiring a court mapping for every frame. It combines a bounded appearance gallery with image-space continuity and a separation margin between candidates.

This is why cropped/portrait footage can produce additional movement samples even when the main court-dependent analysis excluded some frames. Recovered poses are written to the separate stroke artifact, not inserted into the original `pose_raw.json`.

## 11. Court mapping and positional zones

### 11.1 Coordinate system

The template uses:

| Constant | Value |
|---|---|
| Court length | 23.77 m |
| Singles width | 8.23 m |
| Doubles width | 10.97 m |
| Net longitudinal coordinate | 11.885 m |
| Service lines | 6.4 m from the net on either side |

See [court.py](tennis_fh/court.py) for the exact template and line segments.

### 11.2 Homography

A planar homography is a `3 × 3` projective transformation:

```text
[u, v, 1]ᵀ ∝ H · [X, Y, 1]ᵀ
```

- `(X, Y)` is a position on the flat court template.
- `(u, v)` is a pixel location in the image.
- `H` maps court coordinates into image coordinates.
- `H⁻¹` maps an image point onto the assumed court plane.

After multiplying, homogeneous coordinates are divided by their third component.

Four suitable point correspondences can define a homography. Collinear, tiny, incorrectly ordered or inconsistent points cannot define a useful court mapping.

### 11.3 Automatic fitting

Court fitting uses visible line evidence, including white-line masks, line/shape hypotheses and checks against the court template. Some cropped views can be fitted when enough consistent template structure remains.

A court-colour region by itself is insufficient. Court geometry must agree with painted-line evidence. This helps avoid treating a scoreboard, surrounding surface or crowd pattern as the playing court.

### 11.4 Temporal tracking

A mapping can be propagated through short continuous camera movement using image tracking/optical-flow evidence. Cuts, long gaps, poor support and inconsistent motion stop propagation rather than carrying an old court plane indefinitely.

### 11.5 Manual calibration

Manual presets support:

- Full singles rectangle.
- Near or far service-area rectangles.
- Left or right service rectangles suitable for some cropped views.

The user selects four visible line intersections in the displayed order. Calibration is saved locally and checked against the source video. A cropped court can therefore sometimes be calibrated without inventing off-screen corners.

### 11.6 Training zones

Distances below are measured away from the net on the selected player's oriented half:

| Zone | Range | Interpretation |
|---|---|---|
| FINISH | First 3.2 m from the net | Near-net position |
| ATTACK | Next 3.2 m, up to the service line | Forward court position |
| NEUTRAL | Service line to baseline | Backcourt position |
| DEFEND | Baseline to 6 m behind it | Deep court position |

These boundaries are project training conventions. Being in ATTACK does not prove that a successful attacking shot occurred. Being in DEFEND can be tactically appropriate for the incoming ball.

### 11.7 Continuous playback overlay

[court_playback.py](tennis_fh/court_playback.py) prepares short court-only windows:

- Mapping samples at 5 FPS.
- Windows extending approximately 2.2 seconds from the requested bucket.
- Bounded in-memory caches: up to 64 windows and 8 source/calibration reference galleries.
- No person, pose or ball neural inference in that service.

The frontend draws valid court mappings on Canvas in sync with source-video playback, including between pose sample times. Controls support near/far/both/selected half, zone toggle and fullscreen with the overlay.

**Key distinction for viva:** a smooth court graphic does not mean body pose or ball tracking was measured on every displayed video frame.

### 11.8 Why the ball is different from the player's feet

Feet or a box-floor point can approximate a point on the court plane. An airborne ball is above that plane. Applying the inverse homography to an airborne ball does not establish where it landed.

The detailed outcome logic therefore uses a court projection conditionally at a possible bounce, not as a measured landing for every ball observation.

## 12. Body measurements and quality control

### 12.1 Raw joint representation

Each joint is stored as:

```text
[x_in_source_pixels, y_in_source_pixels, model_response_score]
```

Coordinates refer to the original frame, rather than the resized model input or browser display size.

Response scores are model-specific strengths, not calibrated probabilities. A score of `0.7` should not be explained as “70% correct”.

### 12.2 Joint-angle calculation

For shoulder `S`, elbow `E` and wrist `W`:

```text
a = S - E
b = W - E
elbow_angle = arccos(clamp((a · b) / (||a|| ||b||), -1, 1))
```

Convert the result to degrees. Knee angles use hip–knee–ankle in the same way.

A smaller projected knee angle indicates more bend in the image. It does not measure force or establish an ideal stance.

### 12.3 Trunk lean

The code uses shoulder-centre and hip-centre positions to form an image-space trunk line. Its angle from image vertical describes projected lean.

Camera tilt and perspective affect that angle. The result is not a 3D balance or shoulder–hip rotation measurement.

### 12.4 Wrist height

The report observes how often the hitting wrist is above the hitting shoulder and highlights a corresponding moment. A high wrist may occur in preparation, finish or recovery, so the statistic does not independently identify a stroke phase.

### 12.5 Relative body movement

Some features use coordinates relative to the hip/shoulder region and normalised by target-body height:

```text
relative_coordinate = (joint_position - body_reference_position) / target_box_height
```

This reduces simple translation/scale effects. It does not provide full camera invariance, 3D normalisation or anthropometric comparison between players.

### 12.6 QC screens

| Screen | Example implementation/default |
|---|---|
| Missing target | Store a missing target and flag the frame |
| Small body detail | Main QC reliable-box-height default is 120 px |
| Low response | Missing/low thresholds are 0.3 / 0.5 in main QC |
| Occlusion | Overlapping detections and low-response patterns |
| Frame-edge crop | Target touches an image edge |
| Broadcast graphics | Configured graphic regions overlap the target |
| Identity/size discontinuity | Abrupt position, appearance or scale changes |
| Limb geometry | Reject implausible projected limb lengths/angles in derived measurements |
| Temporal discontinuity | Avoid treating distant or cut-separated observations as continuous movement |

Different consumers have different gates. The automatic stroke overview has its own crop/joint checks and can process players at least 48 px high, while the body-feedback path uses the main QC intervals. These are separate evidence channels.

### 12.7 Raw-data policy

- Raw pose coordinates and scores remain unchanged.
- Missing targets/joints are not silently filled into the raw pose report.
- Short medians and normalised coordinates belong to derived data.
- Human labels are stored as reviews rather than replacing model suggestions.
- New analysis runs use new run IDs instead of silently overwriting old experiments.

## 13. Court-based movement analysis

Court movement can remain useful when distant arm joints are unreadable. [broadcast.py](tennis_fh/broadcast.py) projects accepted person-box floor points onto the court and derives movement patterns separately from detailed body angles.

### 13.1 Travel distance

For accepted consecutive positions `pᵢ`:

```text
step_distance = sqrt((Xᵢ - Xᵢ₋₁)² + (Yᵢ - Yᵢ₋₁)²)
travel_distance = sum(accepted step distances)
```

The broadcast implementation:

- Uses short derived medians to reduce position jitter.
- Excludes discontinuous segments and gaps above 0.25 s.
- Rejects implausible steps above 8 m/s.
- Does not bridge missing identities, cuts or end changes.
- Applies a small-step screen when accumulating distance.

A person box's bottom centre is an approximation to floor position. Jumping, pose changes and box jitter can affect distance.

### 13.2 Other court features

| Feature | Meaning |
|---|---|
| Baseline depth | Typical distance inside or behind the player's baseline |
| Lateral spread | Central 80% span of lateral positions |
| Zone sample share | Fraction of accepted mapped samples in each zone |
| Continuous zone time | Duration in zones across valid continuous pairs |
| Recovery windows | Wide movements followed by a measurable return toward centre |
| Forward entries | Sustained movement across the service-line threshold |
| Activity fraction | Fraction of continuous observed time above the movement-activity screen |
| Settling windows | Travel bursts followed by a quieter position window |

Sample share and time share are different. Sparse snapshots can support a positional distribution but should not be presented as continuously observed time.

## 14. Automatic four-stroke overview

### 14.1 Why a separate pass exists

Continuous ball inference is expensive on the current CPU setup. The automatic overview therefore uses saved person/pose evidence to identify stroke-like movement sequences without requiring the slow ball model.

This solves a workflow problem: a normal report should not remain empty until the user manually starts another six-second ball-analysis job.

### 14.2 Automatic trigger and persistence

The dashboard:

1. Queues the overview after a compatible selected-player pose analysis completes.
2. Backfills older compatible reports when opened.
3. Avoids creating duplicate current-version overview jobs.
4. Stores output in `.dashboard/stroke_scans/<job_id>/stroke_analysis.json`.
5. Polls for completion and updates the report without restarting video playback.
6. Reuses completed output when the report is reopened.

A failed job remains visible for an explicit retry rather than repeatedly starting itself in a loop.

### 14.3 Overview algorithm

1. Read original tracks, poses, selection references and source hash.
2. Keep dense movement samples; do not interpret sparse overview snapshots as continuous swings.
3. Reconstruct clothing descriptors for stored person boxes.
4. Reuse accepted identities and recover some cropped-view targets through image continuity/appearance.
5. Reuse existing crop poses where available.
6. Run RTMPose only for additional accepted targets that need pose data.
7. Extract shoulders, hitting elbow, hitting wrist and optional head joints.
8. Measure wrist/elbow movement relative to the shoulders and body height.
9. Apply temporal continuity, response, geometry and movement screens.
10. Suppress nearby peaks that may represent one swing and its recovery.
11. Suggest one of four categories or leave the action unclassified.
12. Build initial counts separately from human-confirmed counts.

### 14.4 Important current thresholds

These values document the implementation; they are not published coaching standards:

| Rule | Current value/behaviour |
|---|---|
| Minimum target height | 48 px |
| Required joint responses | At least 0.5 |
| Compared pose-pair gap | Up to 0.22 s |
| Local movement window | Approximately ±0.4 s |
| Minimum sequence | At least 5 readable samples spanning at least 0.38 s |
| Peak movement screen | Wrist speed at least 0.85 body heights/s |
| Movement screens | Relative wrist travel/range and elbow variation must pass |
| Peak separation | Normally 1.35 s; compact near-net cases can use 0.55 s |
| Preparation-side margin | Absolute side projection at least 0.055 |
| Volley context | Near-net position plus compact movement |
| Isolated overhead action | Left unclassified because it may be a serve |

### 14.5 Category meanings

| Category | Current evidence used | Typical ambiguity |
|---|---|---|
| Forehand | Preparation wrist on the playing-hand side of the anatomical shoulder axis | Shadow swings, reaching and pose errors |
| Backhand | Preparation wrist across the opposite side | Side-on views, follow-through and joint confusion |
| Volley | Compact movement near the net when court context exists | Half-volley, another compact action or missing bounce context |
| Smash | Overhead movement in an ongoing-play sequence | Serve or another overhead action |

Forehand/backhand means groundstroke categories in the report. Forehand and backhand volleys are grouped into **volley**, so a reviewed shot occupies one category. Serves are outside the four requested categories.

### 14.6 Estimates versus confirmed counts

- Initial estimates preserve the model/rule output.
- Confirming a label adds it to the appropriate reviewed count.
- Correcting forehand to backhand changes one reviewed action's category; it does not add another action.
- Excluding an action removes it from confirmed counts.
- A visible missed action can be manually marked at its replay time.
- Nearby duplicate manual marks are rejected so one action is not counted twice accidentally.

A larger number of candidates is not automatically a better result. Walking, body translation, preparation, recovery and shadow swings are important false-positive cases to test.

## 15. Detailed ball, opponent and shot-outcome review

### 15.1 Workflow

Open **Rally review**, seek to a useful moment, and choose **Analyse this rally**. The UI offers 6, 12 or 20 seconds. The backend allows at most 20 seconds and 1,200 source frames per detailed request.

This pass is optional and separate from the automatic stroke overview.

### 15.2 Ball observation pipeline

- Decode consecutive original frames.
- Run the three-frame TrackNet model.
- Extract intensity-class connected components.
- Choose a candidate using recent observed motion and ambiguity checks.
- Reject ambiguous candidates or implausible jumps.
- Start new ball segments after breaks/cuts.
- Retain missing observations as missing.

The detailed rally path does not invent invisible ball points. This differs from the older research trajectory tool, which can explicitly mark short interpolated points in a separate artifact.

### 15.3 Player and opponent context

The pass reuses saved people detections where compatible and otherwise runs the person detector. It associates the selected player with the confirmed references, then considers a plausible person at the opposite court end as opponent context.

When multiple plausible opposite-end people remain, it can abstain instead of treating a coach/ball person as the opponent.

Player boxes can interpolate briefly between matching, same-scene detections. Their origin is recorded. Box interpolation is not new pose inference or new ball evidence.

### 15.4 Contact and bounce hypotheses

Trajectory direction changes near a player's strike region can propose contact. Direction reversals away from a player can suggest a bounce. These are image-based hypotheses, so the system retains their ambiguity and replay timestamps.

The logic requires contiguous actual ball observations for local turn evidence and avoids linking flights across camera scenes or unrelated ball segments.

### 15.5 Outcome hypotheses

| Outcome | Candidate evidence | Reason for caution |
|---|---|---|
| Net | Possible player contact followed by a path change near the projected net corridor | Bounce, occlusion and perspective may look similar |
| Wide | Possible hit followed by a possible bounce projected beyond a sideline margin | The hit, bounce and court plane must all be correct |
| Long | Possible hit followed by a possible bounce beyond a baseline margin | An airborne turn is not a measured landing |
| Unreturned | Possible opponent hit followed by two possible bounces on the selected side without a detected return | Missed contacts can hide a return |
| Continued in play | Can be recorded through review | Does not establish shot quality |
| Unknown | Subsequent evidence is insufficient | Disappearance or clip ending is not counted as a miss |

### 15.6 Error explanations

Feedback may describe wide position, recent travel, baseline depth, incoming context or the opposing player's location and suggest an adjustment to test in practice.

It cannot establish that the actual cause was late contact, incorrect grip, racket-face error, fatigue or poor decision-making without additional evidence. Confirming an outcome does not automatically confirm its cause.

### 15.7 Playback and artifacts

The tracked rally uses:

- Yellow observed ball trail.
- Green selected-player box.
- Blue opposing-player context box.
- Court bands when mapping is available.

The reviewed JSON can change after human correction. An already generated MP4 retains its original overlays until another render is produced; it is not silently rewritten by label edits.

## 16. Ratings, coaching rules and improvement feedback

### 16.1 How feedback is produced

There is no generative language-model call in the current coaching path. [coaching.py](tennis_fh/coaching.py), [ratings.py](tennis_fh/ratings.py) and [broadcast.py](tennis_fh/broadcast.py) apply explicit rules to the measured features.

A practice item contains:

```text
title → observed finding → decision → reason → drill → next-session goal → replay moments
```

The report selects up to three priorities. This makes it suitable for a learner to act on rather than presenting only raw angles.

### 16.2 Body-based rating cards

All supported scores are clamped to `[0, 10]` and rounded for display.

| Category | Main formula or rule | Evidence requirement |
|---|---|---|
| Ready-base consistency | `10 × fraction of quiet frames meeting the ankle-spacing screen` | Baseline/front view, at least 12 comparable quiet frames and at least 25% full-body coverage |
| Footwork coordination | `10 × fraction of arm bursts without rapid foot-motion overlap` | At least 3 bursts, enough velocity intervals and at least 25% full-body coverage |
| Visible recovery resets | `10 × fraction of bursts followed by a sustained quiet-base window` | Complete arm/foot windows and supported coverage |
| Lower-body movement | `min(10, 10 × central knee-angle range / 45°)` | At least 30 screened knee frames |
| Foot-movement activity | `10 × active foot-interval fraction` | At least 30 intervals and supported coverage |
| Positional aggression | Weighted forward-zone share × 10 | Sufficient mapped time and coverage |
| Reach/contact timing | Not scored without the required context | Verified contact/incoming-ball context is unavailable in the body-only rubric |
| Attacking effectiveness | Not scored by the current body-only rubric | Requires verified shot/result context |
| Defensive effectiveness | Not scored by the current body-only rubric | Requires verified shot/result context |

Ready-base and overlap screens describe visible patterns; a running stroke is not automatically a mistake and a wider base is not always better.

### 16.3 Body-based aggregate

When supported, the aggregate is the equal mean of:

1. Ready-base consistency.
2. Footwork coordination.
3. Visible recovery resets.

All three must be supported, with at least ten seconds of usable body observations. Descriptive activity, knee range and forward position are not included as if “more” always meant “better”.

### 16.4 Court-based rating cards

When broadcast court evidence is more suitable, the report uses a different set:

| Category | Rule |
|---|---|
| Centreward recovery pattern | Fraction of complete wide windows with sufficient return toward centre, scaled to 10 |
| Movement settling | Fraction of travel bursts followed by a quieter position window |
| Court-movement activity | Fraction of continuous observed time above the activity speed screen |
| Lateral court use | Central lateral span normalised by singles width, clamped to 10 |
| Positional aggression | Weighted positional share: FINISH 1.0, ATTACK 0.7, NEUTRAL 0.3, DEFEND 0.0 |

The court-based aggregate is specifically named the **experimental centreward-recovery index**. It requires at least three complete wide windows and ten seconds of continuous positions. It is not a mean of every descriptive card and is not an overall tennis-skill grade.

### 16.5 Defence, attack, stance and playing nature

The application separates:

- **Measured position:** where the selected player was.
- **Movement tendency:** lateral travel, baseline depth or forward entries.
- **Body observations:** ready-base and arm/foot coordination proxies.
- **Practice choices:** situational guidance for defending, building or attacking.
- **Tactical effectiveness:** currently needs verified ball and point outcomes.

This prevents a deep position from becoming an automatic “bad defence” label or a forward position from becoming a “winner” count.

## 17. Data storage, schemas and reproducibility

### 17.1 Storage model

The current application uses local JSON files and media directories, not a relational database.

```text
.dashboard/
├── workspace.json          Profiles, videos, jobs, links and review labels
├── media/                  Uploaded media and generated trims
├── job_configs/            Per-job configuration/metadata snapshots
├── player_previews/        Frame/player crops for confirmation
├── derived_reports/        Refreshed derived feedback cache
├── enhanced/               Court/ball enriched artifacts
├── shot_reviews/           Detailed rally observations and tracked video
├── stroke_scans/           Automatic stroke overview artifacts
├── hash_cache/             Source-file fingerprint cache
└── bin/                    FFmpeg helper link where applicable
```

Court-playback windows are an in-memory bounded cache; they are not saved model measurements in the original run.

### 17.2 Core run artifacts

| Artifact | What it contains |
|---|---|
| `pose_raw.json` | Source metadata, frame plan, selected targets, raw joints, model/config/environment information |
| `tracks.json` | Per-frame person detections and track summaries |
| `video_metadata.json` | Surface/source/camera/player metadata and known/unknown status |
| `qc_report.json` | Machine-readable coverage, flags, gaps and usable intervals |
| `qc_report.md` | Readable QC summary |
| `overlay.mp4` | Optional annotated pose playback |
| `contact_sheet.jpg` | Optional selected-player crop overview |
| `feedback.json` | Derived body/court feedback assembled for the dashboard run |

### 17.3 Additional artifacts

| Artifact/location | Contents |
|---|---|
| `stroke_scans/<job>/stroke_analysis.json` | Pose-derived action candidates, coverage, timings and stroke report |
| `shot_reviews/<job>/shot_analysis.json` | Detailed ball observations, person context and outcome candidates |
| `shot_reviews/<job>/tracked_rally.mp4` | Rendered short rally with tracking overlays |
| `enhanced/<job>/spatial_analysis.json` | Court path, candidate contacts and enriched analysis |
| `enhanced/<job>/ball_trajectory.json` | Separate enrichment trajectory |
| `enhanced/<job>/spatial_overlay.mp4` | Rendered court/movement/ball overlay |
| `enhanced/<job>/calibration.jpg` | Calibration inspection image when produced |
| `enhanced/<job>/preview.jpg` | Enrichment preview |

### 17.4 Example conceptual frame record

This is a simplified illustration, not a complete schema-valid raw document:

```json
{
  "frame_index": 90,
  "timestamp_s": 3.0,
  "target_status": "detected",
  "target": {
    "track_id": 1,
    "bbox_xyxy": [100.0, 80.0, 190.0, 320.0],
    "detection_score": 0.88
  },
  "pose_status": "estimated",
  "pose": {
    "keypoints": [[145.0, 100.0, 0.76]]
  }
}
```

A real Halpe26 pose record contains the complete expected joint array, not the one-joint illustration above.

### 17.5 Schemas

- [pose_raw.schema.json](schemas/pose_raw.schema.json) describes the raw pose contract.
- [video_metadata.schema.json](schemas/video_metadata.schema.json) describes video metadata.

Not every derived/dashboard JSON document currently has a separate formal JSON Schema. Do not claim universal schema validation for all outputs.

### 17.6 Reproducibility controls

- Source-video and model fingerprints.
- New run identifiers and overwrite protection.
- Configuration snapshots.
- Environment/package metadata.
- Original frame indices and timestamps.
- Separate raw, derived and human-reviewed data.
- Version fields for analysis/report components.

Current version fields include pipeline/schema `0.1.0`, feedback `feedback-0.6.2`, stroke overview `stroke-scan-0.1`, stroke report `strokes-0.2` and spatial analysis `spatial-0.3`. These describe different contracts, not one universally synchronised version number.

## 18. Server, APIs and background workers

### 18.1 Server stack

The server binds to `127.0.0.1` using Python's `ThreadingHTTPServer`. It serves frontend assets, media/artifacts and JSON endpoints. The browser polls state approximately every two seconds; the current UI does not use WebSockets.

Heavy analysis runs in subprocesses scheduled by thread-pool workers. This keeps HTTP request handling separate from long inference loops.

### 18.2 Worker lanes

| Lane | Typical work | Reason for separation |
|---|---|---|
| Standard | Longer pose analyses, trimming and enrichment work | Main background processing |
| Short clips | Pose requests up to 60 seconds | Reels need not wait behind a long match in the standard lane |
| Preview | Player-selection preview generation | Upload/player selection remains responsive |
| Detailed rally | TrackNet short-rally jobs | Slow ball inference stays separate |
| Stroke overview | Automatic pose-based stroke counts | Counts can populate independently of heavy ball analysis |

Each lane currently has one worker. Separate lanes reduce queue blocking; they do not create unlimited CPU capacity. Concurrent jobs still share CPU, memory, storage and video decoding resources.

### 18.3 Job lifecycle

```text
queued → running → completed
                 → failed
queued/running   → cancelled
unfinished work  → interrupted after a dashboard restart
```

Progress is emitted by subprocesses as lines beginning with `PROGRESS ` followed by JSON. The server stores phase/completed/total/elapsed/ETA values and the UI displays them.

The page distinguishes queued work from active processing. Poll overlap is guarded so one slow state request does not spawn an unlimited stack of additional polls.

### 18.4 Main read APIs

| Method and path | Purpose |
|---|---|
| `GET /api/state` | Profiles, videos, jobs, saved runs and system readiness |
| `GET /api/processing-plan?video=...` | Work plan for mode, interval and references |
| `GET /api/run?id=...` | Run details and playback samples |
| `GET /api/feedback?id=...` | Derived report, with automatic stroke overview/job state |
| `GET /api/stroke-analysis?run=...` | Saved automatic stroke overview and reviewed counts |
| `GET /api/shot-analysis?run=...&job=...` | Detailed rally observations/reviews |
| `GET /api/court-overlay?run=...&time=...` | Court-only playback mapping window |
| `GET /api/player-preview?id=...` | Player candidates for a preview job |
| `GET /api/player-image?...` | Allowed preview frame/player image |
| `GET /api/calibration-frame?...` | Image used for calibration |
| `GET /api/shot-artifact?...` | Allowed detailed-rally artifacts |
| `GET /api/enhanced-artifact?...` | Allowed enrichment artifacts |
| `GET /api/artifact?...` | Allowed run artifacts |
| `GET /api/export` | JSON/Markdown workspace/run export ZIP |
| `GET /api/youtube/search?q=...` | Optional configured YouTube API search |
| `GET /media/<video_id>` | Local source video by registered ID |

### 18.5 Main write APIs

| Method and path | Main fields / action |
|---|---|
| `POST /api/profiles` | `name`, `handedness` |
| `POST /api/upload` | Binary video body and upload headers |
| `POST /api/import` | Local `path`, optional title/surface/profile |
| `POST /api/assign-video` | Link earlier video to profile |
| `POST /api/player-profile` | Bind/shared-source video entry for selected profile |
| `POST /api/player-preview` | Queue preview at chosen frame |
| `POST /api/select-player` | Confirm preview candidate or drawn box |
| `POST /api/jobs` | Queue pose, ball-candidate or trim work |
| `POST /api/restart-fast` | Replace compatible analysis with Fast overview |
| `POST /api/update-match` | Rebuild compatible court/identity analysis from saved detections |
| `POST /api/stroke-scan` | Retry/start compatible automatic stroke overview |
| `POST /api/stroke-review` | Confirm/correct/exclude/manual stroke labels |
| `POST /api/shot-analysis` | Queue bounded detailed rally |
| `POST /api/shot-review` | Outcome reviews/manual labels |
| `POST /api/hit-review` | Review enrichment contact candidates |
| `POST /api/court-calibration` | Save manual court mapping |
| `POST /api/enhance` | Generate court/ball enrichment |
| `POST /api/cancel` | Cancel queued/running work |
| `POST /api/review` | Store run/clip review status and notes |
| `POST /api/sources` | Save YouTube source reference |
| `POST /api/settings` | Configure the optional in-memory YouTube key |

Inspect [dashboard.py](tennis_fh/dashboard.py) for exact validation and request fields. Internal UI APIs are not promised as a stable public integration contract.

### 18.6 Example read requests

```bash
curl http://127.0.0.1:8765/api/state
curl "http://127.0.0.1:8765/api/feedback?id=VIDEO_ID%2FRUN_ID"
```

`VIDEO_ID/RUN_ID` is a run path returned by the application. Encode the slash in a URL query value. Do not substitute a profile ID for a run ID.

### 18.7 Local request and file protections

The implementation checks expected local `Host`/`Origin` values, scopes artifact paths, restricts artifact names, validates intervals and supports media range requests for playback.

The original upload limit is 512 MiB in the implementation. A local-path import handles larger recordings without upload copying.

These protections support the intended local workflow. The server is not an authenticated, hardened multi-user production service and should not be described as one.

## 19. Performance, sampling and caching

### 19.1 Processing modes

| Mode | Sampling | Best use |
|---|---|---|
| Fast overview | Dense movement windows plus sparse appearance snapshots for longer footage | First report and long-match exploration |
| Continuous | Approximately 10 FPS across the requested interval | More continuous movement review |
| Full / Every frame | Every requested frame, respecting CLI stride | Short detailed analysis or experiments |

For short inputs up to 60 seconds, Fast overview uses continuous sampling up to approximately 10 FPS rather than spreading sparse windows over the clip.

For 25 FPS video, a stride of `ceil(25 / 10) = 3` yields about 8.33 sampled FPS. “Up to 10 FPS” is more precise than promising exactly 10 FPS for every source cadence.

### 19.2 Long-video work budget

Current Fast overview planning uses:

```text
maximum detection samples: 2,400
maximum planned dense movement samples: 1,800
movement-window duration: approximately 12 seconds
movement-window target cadence: up to 10 FPS
```

For longer inputs the detection budget scales with duration within its cap. Reference frames are included when compatible with the bounds, and additional snapshots provide timeline coverage.

Example:

```text
3 hours × 3,600 seconds/hour × 30 frames/second = 324,000 source frames
324,000 / 2,400 = 135
```

That is at least 135 times fewer detection samples at the cap than every-frame detection. It is **not** a guaranteed 135-times wall-clock speedup: decoding, hashes, court fitting, poses, I/O and scheduling also cost time.

### 19.3 Avoided work

- Long gaps are sought over where practical.
- Skipped frames are not unnecessarily converted to full BGR images.
- Pose inference only visits scheduled accepted targets.
- Source probing samples packet timing rather than scanning all packets of a long match.
- Original-video playback avoids rendering another full-match MP4 by default.
- Court graphics use small cached windows independent of person/pose inference.
- Automatic stroke analysis reuses saved detections/poses.

### 19.4 Repeated-upload detection reuse

The dashboard can reuse person detections only when the relevant compatibility checks agree, including:

- Matching source-video hash.
- Same mode, interval and stride.
- Compatible planned detection count.
- Required confirmed reference frames present in the cached frame set.
- Existing source run and tracking artifacts.

Player association and feedback are rebuilt for the current references/profile. Reusing person boxes does not mean copying another player's score or identity labels.

### 19.5 Example observed timings

| Operation | Observed local example | What the number means |
|---|---|---|
| Automatic stroke overview | About 3.7 s for a 20.9 s portrait clip, including 120 additional crop-pose calls | Additional pass after a main run already existed |
| Detailed ball/rally pass | About 202 s for one 6 s / 150-frame clip | CPU example including tracked-rally preparation |

These are demonstrations from this workspace, not benchmark guarantees or accuracy results. They use different paths and must not be quoted as interchangeable “processing speed”.

### 19.6 Complexity explanation for a viva

Let `D` be selected detection frames, `P` selected pose frames and `B` detailed ball frames:

```text
approximate inference work ≈ D × person-cost + P × pose-cost + B × ball-cost
```

Court fitting, decoding and rendering add separate costs. Fast overview caps `D` and dense movement work for long inputs. The detailed ball pass bounds `B` by interval/frame limits.

This explains why adding several pose calls can be fast while every-frame temporal ball tracking can remain expensive.

## 20. Command-line usage

### 20.1 Main pipeline

Basic fast analysis with the legacy near-player target:

```bash
python -m tennis_fh --video /path/to/rally.mp4 --pose-model models/rtmpose-halpe26.onnx --target near --processing-mode fast --run-id demo_fast_001
```

Continuous short interval:

```bash
python -m tennis_fh --video /path/to/rally.mp4 --pose-model models/rtmpose-halpe26.onnx --target near --processing-mode continuous --start 0 --end 20 --no-overlay --run-id demo_continuous_001
```

Every-frame short interval with rendering enabled by normal configuration:

```bash
python -m tennis_fh --video /path/to/rally.mp4 --pose-model models/rtmpose-halpe26.onnx --target near --processing-mode full --start 0 --end 10 --run-id demo_full_001
```

Configuration-based experiment:

```bash
python -m tennis_fh --config configs/first_clip.yaml --run-id my_experiment_001
```

The example config expects its private example video/metadata paths. Replace them with your own inputs. A Git clone does not include those videos.

### 20.2 Main options

| Option | Purpose |
|---|---|
| `--config` | YAML configuration |
| `--video`, `--metadata`, `--output-dir` | Override input/metadata/output paths |
| `--run-id` | New experiment name |
| `--processing-mode fast\|continuous\|full` | Work plan |
| `--start`, `--end`, `--stride` | Source interval and cadence |
| `--target near\|far\|track_id\|seed_box\|appearance` | Target-selection strategy |
| `--track-id` | Required for track-ID selection |
| `--pose-backend rtmpose\|none` | Pose inference or tracking-only run |
| `--pose-model` | Local model override |
| `--device cpu\|cuda` | Pose-device selection |
| `--no-overlay` | Avoid rendered pose MP4 |
| `--overwrite` | Explicitly allow overwrite where supported; use a new ID for normal experiments |

The CLI defaults to `full`; the dashboard defaults selected-player analysis to `fast`. Appearance selection needs valid saved references in configuration. The dashboard is the simpler way to create them.

### 20.3 Automatic stroke overview CLI

```bash
python -m tennis_fh.stroke_scan --video /path/to/source.mp4 --run runs/VIDEO_ID/RUN_ID --output .dashboard/stroke_scans/my_new_scan --pose-model models/rtmpose-halpe26.onnx --hand right
```

The existing run must match the source and contain selected-player references/tracks. Use a new output directory.

### 20.4 Detailed rally CLI

```bash
python -m tennis_fh.shot_review --video /path/to/source.mp4 --run runs/VIDEO_ID/RUN_ID --output .dashboard/shot_reviews/my_new_rally --start 20 --end 26 --selection /path/to/selection.json --ball-model models/tracknet_tennis.onnx --person-model models/yolox_m.onnx
```

`selection.json` must contain compatible confirmed player references and the matching `video_sha256`. `--no-render` skips the tracked MP4. If an INT8 local model is available, its path can be used explicitly.

### 20.5 Discover available options

```bash
python -m tennis_fh --help
python -m tennis_fh.dashboard --help
python -m tennis_fh.stroke_scan --help
python -m tennis_fh.shot_review --help
python -m tennis_fh.ball --help
python scripts/optimize_ball_model.py --help
```

## 21. Legacy ball research, annotation and evaluation tools

The separate [ball package](tennis_fh/ball/) remains useful for controlled experiments. It is distinct from both the automatic pose overview and the newer TrackNet rally pass.

### 21.1 Candidate backends

| Backend | Method |
|---|---|
| `yolox_tiled` | Apply the existing YOLOX COCO sports-ball class on overlapping native-resolution tiles and merge duplicate candidates |
| `motion` | Combine frame difference with a yellow-green HSV mask and component shape/size checks |

COCO sports-ball detections are not a specialised tennis-ball classifier. Tiling can preserve tiny objects but increases inference cost. Yellow clothing/shoes and blurred balls are important error cases.

### 21.2 Experimental workflow

Use actual run paths returned by your experiments. The paths below illustrate the stored reference example:

```bash
python -m tennis_fh.ball detect --config configs/ball_first_clip.yaml --run-id ball_demo_001
python -m tennis_fh.ball labels-init --ball-run runs/trimmed_without_any_point_1/ball_demo_001 --out annotations/ball_labels_demo.json
python -m tennis_fh.ball annotate --labels annotations/ball_labels_demo.json --annotator YOUR_NAME
python -m tennis_fh.ball evaluate --ball-run runs/trimmed_without_any_point_1/ball_demo_001 --labels annotations/ball_labels_demo.json
python -m tennis_fh.ball trajectory --ball-run runs/trimmed_without_any_point_1/ball_demo_001 --pose-run runs/trimmed_without_any_point_1/run03_rtmpose
python -m tennis_fh.ball hits --ball-run runs/trimmed_without_any_point_1/ball_demo_001 --pose-run runs/trimmed_without_any_point_1/run03_rtmpose
python -m tennis_fh.ball video-review --ball-run runs/trimmed_without_any_point_1/ball_demo_001
```

The original example input video is not included. The commands require its configured input or a configuration updated for your footage.

### 21.3 Useful options and behavior

- Detection frames: `review_set`, `windows` or `all`.
- `--every-n` controls sparse selection outside candidate windows.
- `--no-yolox` / `--no-motion` isolate backends.
- The annotation UI supports visible, occluded, out-of-frame and uncertain labels.
- Evaluation's default point tolerance is 8 pixels; choose an appropriate documented tolerance for your resolution.
- Manual labels can override trajectory suggestions in a separate derived file.
- A pose run can help reject foot-region candidates such as yellow shoes.
- The research trajectory can mark short interpolated points with endpoints/reasons.
- Video review renders saved outputs without repeating detection.
- Candidate hit files retain `contact_frame: null`; they do not claim an exact impact frame.

### 21.4 Research artifacts

| Artifact | Meaning |
|---|---|
| `ball_raw.json` | Per-selected-frame candidates, statuses and backend diagnostics |
| `ball_summary.md` | Readable candidate summary |
| `review/*.jpg` | Candidate inspection images |
| Human label JSON | Annotator, visibility, coordinates and source identity |
| `ball_trajectory.json` | Linked observed/manual/interpolated points with origins |
| `hit_candidates.json` / `.md` | Review intervals and evidence |
| `evaluations/` | Label-based evaluation results |
| `video_review/` | Rendered videos, manifests and overlay key |

## 22. Configuration, metadata and court surfaces

### 22.1 Configuration precedence

The main configuration flow merges:

```text
code defaults → YAML configuration → command-line overrides
```

See [config.py](tennis_fh/config.py). Some dashboard paths explicitly override defaults for the user-selected mode or local model filenames.

### 22.2 Example custom configuration

```yaml
video:
  path: /absolute/path/to/rally.mp4
  start_s: 0
  end_s: 20
  stride: 1
output_dir: runs
overwrite: false
processing:
  mode: continuous
target:
  mode: near
pose:
  backend: rtmpose
  model: models/rtmpose-halpe26.onnx
  keypoint_set: halpe26
  input_size: [192, 256]
  device: cpu
  color_order: bgr
overlay:
  enabled: false
```

### 22.3 Surface metadata

Supported values are:

```text
grass | clay | hard | artificial_turf | carpet | unknown
```

Values can carry status/source information such as `reported`, `confirmed`, `measured`, `visually_inferred`, `estimated` or `unknown`, subject to the metadata validator.

The application is not automatically determining a court's chemical/polymer composition from the video. A user-labelled acrylic-style court can be represented as hard court metadata; do not claim material analysis.

Court-colour/line detection used for geometry is separate from trustworthy surface classification. Current movement rules do not become a validated grass-versus-clay coaching model merely because a surface label is present.

### 22.4 Player and source metadata

Unknown height, camera, source or event fields should stay unknown until supported. Player height is not inferred from a pose box and is accepted only with the required status/source information.

Configured constraints such as right-handed, professional source, open stance or a height range are metadata requirements/checks. Defining a constraint does not mean the application has automatically verified it.

### 22.5 Preferred-surface policy

The optional `dataset.preferred_surface` configuration records whether a video matches a desired dataset surface. The pipeline writes the result to `surface_policy` in its video metadata:

| Classification | Meaning |
|---|---|
| `no_preference` | No preferred surface was configured |
| `unknown_surface` | The video's surface value or status is unknown |
| `preferred_match` | The value matches the preference and its status is `confirmed` |
| `preferred_match_unconfirmed` | The value matches, but its status is not `confirmed` |
| `fallback` | A known surface differs from the configured preference |

Only `preferred_match` sets `is_preferred_match` to true. This policy labels the metadata; it does not reject a video, automatically identify a surface, or change the movement-scoring rules.

## 23. Testing and validation

### 23.1 Automated tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The implementation baseline passed **145 pytest checks**. Treat that as a recorded code-validation result, not a permanently fixed count as the repository changes.

Most tests use synthetic inputs and fixtures rather than requiring the private videos or large model files.

### 23.2 What the tests cover

- Configuration validation and processing plans.
- Raw export/schema behavior and overwrite protection.
- Main pipeline behavior and preserved observations.
- Player references, clothing ambiguity, court-end association and gaps.
- Court geometry, calibration, playback windows and continuity.
- Derived body/court metrics and score formulas.
- Stroke-side behavior for left/right hands.
- No movement from simple body translation alone.
- No forced smash label for isolated overhead examples.
- No sequence inference across gaps, cuts or unreadable joints.
- Missing ball evidence does not become a confirmed miss.
- Candidate counts stay separate from reviewed counts.
- Corrections persist without duplicating one action.
- Profile persistence and local HTTP endpoints.
- Path/interval validation and artifact restrictions.
- Short-clip worker independence and compatible detection reuse.

### 23.3 Browser checks

Install the optional browser test dependency and an accessible Chrome/Chromium executable:

```bash
python -m pip install -r requirements-dashboard-dev.txt
python scripts/check_dashboard_browser.py
```

The script looks for installed `google-chrome` or `chromium`. Installing the Playwright Python package alone does not satisfy that executable lookup.

Additional checks:

```bash
python scripts/check_dashboard_browser.py --shots-only
python scripts/check_dashboard_browser.py --overview-run VIDEO_ID/RUN_ID
python scripts/check_dashboard_browser.py --court-run VIDEO_ID/RUN_ID --court-times 0 10 20
```

These cover upload/player/profile flows, failures, report rendering, navigation, court playback, fullscreen, seeking, review corrections, export, printing and mobile overflow. Screenshots are written into the ignored `.dashboard/` workspace.

### 23.4 Code tests versus model accuracy

Passing tests demonstrates that the implemented rules and workflows behave as expected on the checked inputs. It does not establish the real-world accuracy of a pretrained checkpoint or the tennis meaning of every heuristic label.

Similarly:

- Tracking coverage is not identity accuracy.
- Accepted ball frames are not ball precision.
- A confidence/response threshold is not an accuracy percentage.
- A CPU timing result is not a quality score.
- A /10 rubric is not an independently validated player rating.

### 23.5 Evaluation work needed for stronger claims

| Task | Suitable future evaluation |
|---|---|
| Person detection | Annotated boxes, detection precision/recall or mAP |
| Selected identity | Annotated identity intervals, switch count and identity metrics |
| Pose | Labelled joints with a documented normalised error/PCK/OKS-style protocol |
| Court map | Labelled intersections and reprojection error |
| Ball tracking | Labelled visible ball points, precision/recall and localisation error |
| Stroke categories | Human-labelled stroke intervals, confusion matrix and per-class F1 |
| Stroke count | Count error per clip/session, with missed/duplicate actions analysed |
| Outcomes | Reviewed net/out/unreturned events with an appropriate test set |
| Coaching usefulness | Coach-reviewed agreement and learner task evaluation |

The legacy ball-label/evaluation tool implements part of the ball-evaluation workflow. The table does not claim that every listed metric or benchmark is already implemented.

For binary/event evaluation:

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 × precision × recall / (precision + recall)
```

Use independent human ground truth, define matching tolerances, separate development from test footage and report failure cases. Evaluating predictions against their own suggestions would not be meaningful validation.

## 24. Troubleshooting

| Symptom | Likely explanation | Action |
|---|---|---|
| `ModuleNotFoundError` | Wrong interpreter or missing requirement group | Activate the environment, use `python -m pip`, install the relevant files |
| `No module named tennis_fh` | Command run outside the project root | Change into the cloned implementation directory |
| Detector missing | `models/yolox_m.onnx` absent or misnamed | Download and verify the expected detector file |
| Pose model missing | Dashboard's expected local filename absent | Install the Halpe26 ONNX file under `models/rtmpose-halpe26.onnx` |
| Wrong joint count | Incompatible pose model | Use the configured Halpe26 export rather than a different joint set |
| Dashboard cannot start on port | Port already occupied | Use another `--port`; avoid launching multiple servers over the same workspace |
| Browser cannot connect | Local server stopped or wrong URL | Start it from the correct environment and open the reported port |
| Queue looks inactive | Job is queued rather than performing inference | Check its queue status; short clips use a separate worker from long analyses |
| No progress initially | Model loading, source probing or preparation not yet at an emitted checkpoint | Wait for the first measured update and inspect the terminal/job status |
| Report finished but strokes still loading | Separate automatic overview is running | Keep the report open; its counters update when the job completes |
| No stroke candidates | Unreadable arm sequence, crop/identity loss or movements below the screens | Inspect replay and coverage; use a clearer view or correct visible actions manually |
| Unclassified action | Preparation/overhead/bounce evidence ambiguous | Review the timestamp instead of forcing a category |
| Too many/few stroke estimates | Motion rules can include recovery/shadow swings or miss real actions | Use candidate review and collect labelled examples for validation |
| Wrong player after a cut/end change | Appearance or reference ambiguity | Add a clearer reference and create a corrected analysis |
| Missing fine arm feedback in broadcast | Player too small for reliable joints | Use court movement for the wide view and a closer clip for technique |
| Court bands disappear | Mapping support lost through crop, cut or unclear lines | Calibrate a visible rectangle; do not keep a stale court plane |
| Court bands visible but skeleton absent | Court playback and sampled pose are independent | This can be expected; check pose coverage separately |
| Distance unavailable | No supported court plane/position continuity | Calibrate or use a suitable wider view |
| Some ratings are `N/A` | The rubric's required evidence is absent | Read the requirement rather than interpreting it as zero skill |
| Detailed rally much slower | Consecutive-frame TrackNet work has a different cost | Begin with 6 seconds and reuse saved output for presentation |
| Unsupported source video in browser | Browser codec support differs from OpenCV decoding | Prefer H.264 MP4 or an available rendered fallback |
| FFmpeg/ffprobe missing | Executables not found | Install/enable them or the dashboard FFmpeg fallback as appropriate |
| OpenCV annotation window fails | Headless environment or OpenCV package/display issue | Use a desktop environment for interactive annotation; inspect `cv2` installation |
| Reopened local file missing | Imported file moved/deleted | Reimport the available source; path import does not duplicate the file |
| Job interrupted after restart | Background process was not resumed | Start a new job; completed saved artifacts remain separate |
| Output already exists | Run/output overwrite protection | Use a new run ID/directory for the experiment |
| YouTube search rejected | Key, quota or network problem | Check optional API configuration; local analysis does not require it |

If the loading screen persists, distinguish **queued**, **running**, **failed** and **interrupted** in job state. Repeatedly submitting the same clip can create more work; it is better to inspect/cancel the intended job and reuse completed results where possible.

## 25. Privacy, external services and source management

### 25.1 Local data

Profiles, uploaded media, reference descriptors, reports and corrections are stored locally. Profiles are not online accounts. The application does not implement authentication, cloud backup or multi-device synchronisation.

Original input media is preserved. A local-path import refers to an existing file; an upload stores a local copy under `.dashboard/media/`.

### 25.2 Git exclusions

The repository ignores:

- `.dashboard/` private workspace.
- Local model ONNX files.
- Input videos under `data/videos/`.
- Newly generated dashboard run directories.
- Rendered videos and frame images under runs.
- Human annotation files under `annotations/`.
- Virtual environments and tooling caches.

Model provenance JSON and selected historical reference JSON/Markdown can be tracked. Be aware that raw/derived JSON can still contain source metadata; “not an image” does not automatically mean “not private”.

### 25.3 YouTube and offline operation

Backend support can save a YouTube reference and search using an optional YouTube Data API key. Search returns metadata/video IDs; it does not supply a local video file to the analysis pipeline.

There is no implemented general YouTube scraping/downloading system in the current dashboard workflow. Local analysis still needs accessible video bytes.

The optional key is held through the server's configuration/in-memory setting, not included in error URLs or the normal workspace export. After dependency/model setup, core analysis of available local media can run without calling a cloud inference API. Optional search and remote thumbnails/downloads are separate network operations.

### 25.4 Model provenance

YOLOX and the configured OpenMMLab pose source are documented by the implementation with their source information. The optional unofficial TrackNet manifest records its unresolved checkpoint licence status. Do not assume that a paper, a repository and every redistributed checkpoint necessarily share identical permissions.

The application does not redistribute model weights or the private demonstration videos in Git.

## 26. Viva questions and model answers

### Q1. What is the project in one sentence?

CourtLab is a local tennis video-review application that combines person detection, pose estimation, court mapping and explicit analysis rules to produce replay-linked movement feedback and stroke estimates.

### Q2. What problem does it solve?

It reduces the effort needed to turn a recording into a useful review: the user gets movement/court observations, shot estimates and a short practice plan instead of only a video or a raw joint table.

### Q3. Is this a machine-learning project or an image-processing project?

It is a hybrid. Pretrained neural models perform person, pose and optional ball perception. Classical computer vision handles tasks such as colour descriptors, line evidence, optical flow and homography. Rule-based analysis converts the observations into the current feedback.

### Q4. Did you train YOLOX, RTMPose or TrackNet yourself?

No. The project integrates exported pretrained checkpoints. Its contributions are orchestration, selected-player association, derived analysis, review workflows and the dashboard. A project-specific trained stroke classifier is future work.

### Q5. Which part is actually neural-network inference?

YOLOX box detection, RTMPose joint estimation and optional TrackNet ball inference. Histogram matching, homography fitting, score formulas and the current coaching/stroke rules are not neural networks trained by this project.

### Q6. Why use YOLOX?

The code already has an ONNX-compatible person detector that provides bounding boxes needed for tracking and top-down pose inference. The wrapper can also use the model's sports-ball class in the separate tiled-ball experiment.

### Q7. Why not run pose estimation on the whole image directly?

The selected top-down pose approach uses person boxes to provide a focused crop. This helps associate joints with the selected person and avoids asking a single crop to represent every player in the scene.

### Q8. What does RTMPose return?

For this model, 26 Halpe26 joint positions with response scores. The adapter maps them from the model crop back into source-image pixels.

### Q9. What is SimCC?

It is a coordinate-classification representation used by RTMPose. The adapter decodes axis-wise coordinate distributions into joint locations, then maps those locations back to the image.

### Q10. What is the difference between ONNX and ONNX Runtime?

ONNX describes an exported model graph and parameters. ONNX Runtime executes that model. CourtLab uses the ONNX package for graph setup/editing and ONNX Runtime for inference.

### Q11. Why are PyTorch and TensorFlow not required here?

The application runs already-exported ONNX inference models. It does not execute their training pipelines. Training or developing a new action model could introduce additional dependencies later.

### Q12. How do you identify the correct player?

The user confirms a reference person. Clothing descriptors, competing appearances, court-playing-pair evidence and temporal continuity associate later detections with that selection.

### Q13. Can the player switch ends?

Yes, when the same player's appearance can be associated across ends. Identity is not defined as “always near the camera”. When the image evidence is ambiguous, the application can leave the match unresolved.

### Q14. Is this face recognition?

No. The current association uses clothing, geometry and time, not a biometric face-recognition system.

### Q15. What is IoU?

The intersection area of two boxes divided by their union area. It measures overlap and is used in detection suppression and geometric association contexts.

### Q16. Why can a track ID change?

A person may disappear, be occluded, move across a gap or appear after a camera cut. A geometric track ID is a local association label, not a guaranteed permanent identity.

### Q17. Why use HSV histograms?

They provide a compact colour-distribution description useful for clothing comparison. Using distributions and upper/lower/outfit regions is more informative than comparing one average RGB colour, though it remains sensitive to lighting and similar uniforms.

### Q18. What is a homography?

A projective transformation between two planes, represented by a 3 × 3 matrix up to scale. Here it maps the flat court template to the image and allows conditional mapping of floor points back to court coordinates.

### Q19. Why do four calibration points matter?

Four suitable non-degenerate correspondences can define a plane-to-plane projective mapping. They must be correctly ordered and correspond to the known court rectangle; arbitrary clicks do not produce a trustworthy court map.

### Q20. Can a single-camera homography locate an airborne ball in 3D?

No. It assumes a plane. The detailed path only uses a possible-bounce projection conditionally; an airborne pixel does not establish a landing or height.

### Q21. Why do court graphics keep moving when no skeleton is visible?

Court playback uses a separate court-only service and browser drawing. A court mapping can be valid while body joints were not sampled or are too small to measure.

### Q22. How is travel distance calculated?

Accepted consecutive court positions provide Euclidean step distances. The code sums valid continuous steps while rejecting cuts, gaps, end changes, implausible speed and some jitter.

### Q23. Is the distance exact?

No. It is an approximation affected by court fit, detection-box position and continuity. The report shows the observed scope rather than extrapolating missing movement.

### Q24. How do you calculate an elbow angle?

Use the shoulder-to-elbow and wrist-to-elbow vectors, take their normalised dot product, clamp numerical error, and apply arccos. The result is a projected 2D angle.

### Q25. Why not tell every player to reach 180 degrees?

A measured maximum angle is not an ideal-technique prescription. Camera angle and valid stroke styles differ, and the code does not identify exact contact or a biomechanically optimal elbow angle.

### Q26. How are forehand and backhand counts produced?

The automatic pass detects continuous arm-movement patterns and uses anatomical preparation side with the confirmed playing hand. The optional detailed ball pass adds contact/bounce/court cues. Both produce estimates separately from human-reviewed labels.

### Q27. Is there a trained four-class stroke model?

No. The current four-category logic is explicit rules over perception outputs. A temporal action-recognition model trained and evaluated on labelled strokes is a future enhancement.

### Q28. How do you avoid counting walking as a shot?

The automatic overview measures wrist/elbow movement relative to the shoulders, normalised by body height, and requires temporal/geometry/movement screens. Simple whole-body translation alone should not create a stroke. Some recovery or shadow-swing actions can still be ambiguous.

### Q29. How do you distinguish a smash from a serve?

An isolated overhead action is not forced into smash. The overview looks for ongoing-play context before suggesting a smash, while the detailed path can use an incoming opponent-flight hypothesis. This is still a limitation without reliable serve/rally segmentation.

### Q30. Why are volleys grouped rather than counted again as forehands/backhands?

The report uses four mutually exclusive requested categories. Forehand/backhand refer to groundstroke categories; volleys from either side belong under volley, avoiding double counting one reviewed action.

### Q31. Why not always use the ball model for shot counting?

It is much more expensive on the current CPU path and needs consecutive source frames. The pose-based overview gives a fast first report; a short detailed ball pass supplies additional context where needed.

### Q32. What does an unavailable count mean compared with zero?

Unavailable means the necessary analysis/source evidence is absent. Zero estimates means the executed rules found no actions in that category within their observed scope. Neither establishes that the player played zero such shots in an entire unobserved match.

### Q33. How do you estimate missed shots?

The detailed pass combines possible contacts, ball turns, conditional bounce/court evidence and the opposing player. It proposes net/out/unreturned candidates and supports replay confirmation rather than treating a lost track as a miss.

### Q34. Can you explain exactly why a shot was missed?

The project can show movement context and suggest a factor to review, such as wide recovery or final adjustment. It cannot prove grip, racket-face, fatigue or contact errors that the measured evidence does not establish.

### Q35. Are the /10 values official ratings?

No. They are transparent training indices with explicit formulas and evidence requirements. The body aggregate and the court recovery index have different scopes; neither is an official player ranking.

### Q36. Does more movement mean a better player?

No. It can reflect pressure, an opponent moving the player around, unnecessary movement or effective coverage. Activity and forward position are descriptive, which is why they are not all averaged into a skill grade.

### Q37. Is the feedback generated by ChatGPT?

No. The current application uses deterministic analysis and text rules; it does not call an LLM service to generate the report.

### Q38. Why use JSON files rather than a database?

They keep a local prototype inspectable and easy to export, and preserve raw/derived artifacts naturally. As the number of users/runs grows, query performance, transactions, migrations and access control would justify a database/service redesign.

### Q39. Does local JSON mean there is no data model?

No. Profiles, videos, jobs, runs, references, derived analyses and reviews form an explicit data model. JSON is the storage mechanism; schema validation covers important raw contracts, though not every derived artifact has a formal schema.

### Q40. Why are there several worker lanes?

A preview, a short reel and an expensive detailed ball job should not all wait behind one long match. Separate bounded workers reduce queue blocking while still keeping CPU concurrency controlled.

### Q41. Why use subprocesses as well as threads?

The server's threads schedule work and serve requests. Heavy command-line analyses run in subprocesses with their own output/progress and cancellation handling, keeping long inference loops out of request handlers.

### Q42. Why sample a three-hour video?

Every-frame inference is costly. A bounded overview uses dense local movement windows and sparse timeline snapshots. It provides a first report with a known work budget while preserving the distinction from complete-match totals.

### Q43. Can sampling miss shots?

Yes. That is why counts remain scoped to the observed windows and are not extrapolated to unobserved portions of the match.

### Q44. How do you make repeated uploads faster?

Compatible source hashes and sampling plans allow person detections to be reused. Player association and report generation still run for the currently selected player and references.

### Q45. Why store SHA-256 hashes?

They help check that references, cached detections, annotations and outputs correspond to the same source/model content rather than trusting a filename alone.

### Q46. Is a 70% model response an accuracy measurement?

No. These responses are not calibrated correctness probabilities. Accuracy needs independently labelled data and a defined evaluation protocol.

### Q47. What does “145 tests pass” prove?

It proves the checked code contracts and workflows behaved as expected on those tests. It does not prove that 145 tennis shots were classified correctly or that model accuracy is 100%.

### Q48. How would you evaluate a new stroke classifier?

Collect independently labelled stroke intervals, split players/videos between development and test sets, define event matching, and report per-class precision/recall/F1, confusion and count errors. Include serves, preparation, recovery and camera changes as difficult negatives.

### Q49. Does the project automatically know whether the court is clay, grass or polymer?

No. Supported surface metadata can be supplied with a source/status. Geometry fitting is separate from material identification, and no validated surface-specific coaching model is implemented.

### Q50. Can you compare a learner with a professional's ideal forehand?

Not in the completed implementation. A meaningful comparison would need labelled stroke phases, handedness, camera/body normalisation, temporal alignment and a justified reference set; copying one professional pose is not enough.

### Q51. Can the application measure fitness or potential?

No. Visible activity does not establish fitness, energy expenditure, fatigue, personality or future potential. Those claims need different data and validation.

### Q52. What can you honestly demonstrate today?

A local upload/profile/player-selection workflow, measured pose/court observations, four-category movement estimates, replay-linked practice priorities, optional detailed ball review, manual corrections and persistent/exported results.

### Q53. What is the strongest engineering tradeoff?

The project balances responsiveness, visibility and evidence quality by separating a fast overview from detailed optional processing. It exposes the observed scope instead of pretending a small sample is a complete match analysis.

### Q54. What is the biggest current technical limitation?

Reliable tennis-specific event recognition is still limited. Pose patterns and image-space ball turns can resemble multiple actions, especially with small players, cuts, occlusion and incomplete ball visibility.

### Q55. What would you improve first with more time?

Build a labelled tennis event dataset, evaluate the current pipeline, improve identity/court robustness, and introduce a trained temporal stroke/rally model with honest held-out results before expanding tactical claims.

## 27. Presentation and live-demo plan

### 27.1 Suggested 6–8 minute explanation

| Time | What to explain/show |
|---|---|
| 0:00–0:45 | Problem, intended users and one-sentence project description |
| 0:45–1:30 | Main architecture: browser, local server, workers, pretrained models and rules |
| 1:30–2:30 | Upload/select a player or show the saved selection flow |
| 2:30–3:30 | Playback, four shot estimates and court movement |
| 3:30–4:30 | Practice priorities and a timestamped supporting moment |
| 4:30–5:30 | Raw versus derived data, confidence/coverage and rating formula |
| 5:30–6:30 | Saved detailed rally with ball/opponent context and a correction |
| 6:30–8:00 | Validation, limitations, contribution and next steps |

### 27.2 Before the presentation

1. Install dependencies and local weights in advance.
2. Confirm that the server starts and the browser can decode the chosen video.
3. Use a short readable clip for the live upload path.
4. Precompute a longer report and one detailed rally for immediate playback.
5. Confirm the selected player and playing hand.
6. Check court mapping or save a suitable calibration.
7. Open one JSON artifact so you can explain the data contract.
8. Keep a downloaded report/recorded demo available if a live inference is slow.
9. Avoid requiring a network model download during the demonstration.
10. Explain actual runtime and scope rather than promising instant full-match analysis.

### 27.3 Short viva closing statement

> The prototype demonstrates an end-to-end, inspectable video-analysis workflow. Its practical value comes from connecting selected-player tracking, body/court observations, replay and practice decisions. The current stroke and coaching interpretation remains rule-based, so my next step is labelled tennis-specific validation and a trained temporal action model rather than making unsupported accuracy or skill claims.

## 28. Limitations and future development

### 28.1 Current limitations

- Player identity depends on image appearance/continuity and can be lost.
- A readable court is not guaranteed in every camera view.
- 2D joints and box-floor projections have perspective/occlusion error.
- The automatic four-category overview can miss actions or include non-contact movements.
- Detailed ball tracking is camera-dependent and expensive on CPU.
- Contact, bounce and outcome events remain reviewable hypotheses.
- Long-match overviews are sampled rather than complete event logs.
- Ratings and recommendations are not validated player-skill diagnoses.
- The local file/server design is a prototype rather than a deployed multi-user product.

### 28.2 Prioritised roadmap

| Priority | Improvement | Why it matters |
|---|---|---|
| 1 | Label and evaluate representative player/ball/stroke clips | Establishes real failure rates and useful baselines |
| 2 | Trained temporal stroke/rally recognition | Helps separate strokes, serves, preparation and recovery |
| 3 | Better re-identification and view/cut handling | Improves continuity across ends and broadcast edits |
| 4 | Stronger court calibration and uncertainty estimates | Improves movement distances and positional context |
| 5 | Ball-model acceleration and evaluated quantization | Makes detailed review more practical |
| 6 | Racket/contact evidence and rally/score context | Supports stronger outcome and tactical features |
| 7 | Professional-reference comparison with alignment | Enables a defensible learner/reference workflow |
| 8 | Database, authentication and deployment architecture | Supports growth beyond one local workstation |
| 9 | Coach-reviewed longitudinal evaluation | Tests whether repeated feedback helps training |

## 29. Glossary

| Term | Meaning in this project |
|---|---|
| Detection | A model's proposed object box in one image |
| Track | A geometric association of detections over time |
| Re-identification | Associating a person again after a gap; current implementation uses appearance rules |
| Pose/keypoint | A body-joint coordinate and response score |
| Top-down pose | Estimate joints from a person crop supplied by detection |
| Tensor | Numerical array presented to/returned by a model |
| ONNX graph | Exported network operations, tensors and parameters |
| Inference | Running a pretrained model on new input |
| Training | Learning model parameters from examples; not performed by normal uploads |
| NMS | Non-maximum suppression for overlapping object detections |
| Homography | Projective mapping between planes |
| Optical flow | Image motion evidence used in temporal tracking |
| Normalisation | Expressing measurements relative to a scale/reference; not automatically 3D invariance |
| Candidate | A proposal that still needs review/evaluation |
| Coverage | How much of the selected evidence was usable/observed |
| Calibration | Geometric mapping setup, or numerical quantization-range estimation depending on context |
| Quantization | Reduced-precision model representation, here optional INT8 convolution export |
| QDQ | Quantize/dequantize node representation used in the optional export |
| Raw artifact | Preserved perception output and its provenance |
| Derived artifact | A calculation/interpretation made from preserved observations |
| Rubric | An explicit rule/formula producing a training index |
| Ground truth | Independent trusted annotations used for evaluation |
| False positive | A reported object/event that should not have been reported |
| False negative | A real object/event missed by the method |

## 30. References and source of truth

### Local implementation

- [Dashboard and API](tennis_fh/dashboard.py)
- [Main pipeline](tennis_fh/pipeline.py)
- [Default configuration](tennis_fh/config.py)
- [Processing plans](tennis_fh/processing.py)
- [Person detector](tennis_fh/detection.py)
- [Pose adapter](tennis_fh/pose/rtmpose_backend.py)
- [Player association](tennis_fh/identity.py)
- [Court mapping](tennis_fh/court.py)
- [Continuous court playback](tennis_fh/court_playback.py)
- [Body movement features](tennis_fh/movement.py)
- [Court movement and rubrics](tennis_fh/broadcast.py)
- [Automatic stroke overview](tennis_fh/stroke_scan.py)
- [Stroke counts and reviews](tennis_fh/strokes.py)
- [Detailed rally pipeline](tennis_fh/shot_review.py)
- [Outcome hypotheses](tennis_fh/shot_events.py)
- [Coaching rules](tennis_fh/coaching.py)
- [Body rating formulas](tennis_fh/ratings.py)
- [Team contribution/data policy](CONTRIBUTING.md)

### Primary external references

- [YOLOX official repository](https://github.com/Megvii-BaseDetection/YOLOX) — detector family and official source.
- [OpenMMLab RTMPose project](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) — pose model project.
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/) — inference runtime and execution providers.
- [TrackNet research paper](https://arxiv.org/abs/1907.03698) — temporal heatmap approach for tiny sports objects.
- [Unofficial checkpoint source used by the local installer](https://github.com/WhiteMasky/TrackNet) — provenance, separate from the paper's evaluation.

Published model results and examples from upstream projects are not this application's measured accuracy. When discussing current behaviour, use the source code, saved evidence and actual local validation results above.
