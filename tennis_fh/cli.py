import argparse
import sys
from pathlib import Path

from .config import load_config
from .export import OutputExistsError
from .pipeline import run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tennis-fh", description="Video to pose JSON prototype (stages 1-4)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--metadata", type=str, default=None)
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--processing-mode", choices=["fast", "continuous", "full"], default=None)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--target", choices=["near", "far", "track_id", "seed_box", "appearance"], default=None)
    ap.add_argument("--track-id", type=int, default=None)
    ap.add_argument("--pose-backend", choices=["rtmpose", "none"], default=None)
    ap.add_argument("--pose-model", type=str, default=None)
    ap.add_argument("--pose-not-run-reason", type=str, default=None)
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    o = {"video": {}, "target": {}, "pose": {}, "overlay": {}}
    if a.video: o["video"]["path"] = a.video
    if a.stride: o["video"]["stride"] = a.stride
    if a.processing_mode:
        o["processing"] = {"mode": a.processing_mode}
        if a.processing_mode == "fast":
            o["overlay"]["enabled"] = False
    if a.start is not None: o["video"]["start_s"] = a.start
    if a.end is not None: o["video"]["end_s"] = a.end
    if a.metadata: o["metadata_file"] = a.metadata
    if a.output_dir: o["output_dir"] = a.output_dir
    if a.target: o["target"]["mode"] = a.target
    if a.track_id is not None: o["target"]["track_id"] = a.track_id
    if a.pose_backend: o["pose"]["backend"] = a.pose_backend
    if a.pose_model: o["pose"]["model"] = a.pose_model
    if a.pose_not_run_reason: o["pose"]["not_run_reason"] = a.pose_not_run_reason
    if a.device: o["pose"]["device"] = a.device
    if a.no_overlay: o["overlay"]["enabled"] = False
    if a.overwrite: o["overwrite"] = True
    cfg = load_config(a.config, o)
    try:
        run(cfg, base_dir=Path.cwd(), run_id=a.run_id)
    except OutputExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
