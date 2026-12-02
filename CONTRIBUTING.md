# Working on this project together

## Getting started

1. Clone the repository and create a virtual environment (see the README's Setup section).
2. Download the YOLOX model into `models/`. The RTMPose model downloads automatically.
3. Ask the project owner for the input clip. Put it at `data/videos/video_1.mp4` and check that its SHA-256 is `deaf8dd341001b605835b4205ff48ad407e76e5a0b994176fa9f59b777a8ee7c`.
4. Run `python -m pytest -q`. All tests should pass. They use synthetic data and need neither the clip nor the models.

## Branches and pull requests

- `main` is the shared, working version. Don't push to it directly.
- Create a branch per task: `git switch -c <your-name>/<short-topic>`, for example `asha/ball-labels`.
- Keep pull requests small and focused. Say what changed, how you tested it, and which run(s) you produced.
- Before opening a pull request, run `python -m pytest -q` and pull the latest `main` (`git pull origin main`).
- At least one teammate (or the TL) reviews each pull request before it is merged.

## Runs and outputs

- Use a **new run id** for every experiment (`--run-id <name>`). The pipeline refuses to overwrite existing runs. Include your initials in the id to avoid clashes, for example `ball03_asha_tiles512`.
- Commit the run's JSON and Markdown outputs if they matter for discussion. Videos (`*.mp4`) and frame images (`*.jpg`) are ignored by Git on purpose; share them through the team drive instead.
- Never edit files inside an existing run directory. Derive new files elsewhere.

## Data rules

- Keep raw outputs raw. Never smooth, interpolate or "fix" `pose_raw.json` or `ball_raw.json`; write derived data to separate files.
- Mark anything uncertain (`unverified`, `interpolated`, `candidate`) instead of presenting it as fact.
- Don't commit the broadcast video, frames from it, model weights, or credentials.
