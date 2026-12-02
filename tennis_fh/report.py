def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def qc_markdown(qc, meta, raw):
    v = raw["video"]
    lines = [
        f"# QC report: {qc['video_id']} (run {qc['run_id']})",
        "",
        "## Video",
        f"- File: {v['filename']} ({v['width']}x{v['height']}, {v['fps']:.3f} fps, {v['frame_count']} frames, {v['duration_s']:.2f} s)",
        f"- Variable frame rate: {v['variable_frame_rate']}; frame interval range (s): {v['frame_interval_s']}",
        f"- Surface: {meta['surface']['value']} (status: {meta['surface']['status']}, confidence: {meta['surface'].get('confidence')})",
        f"- Surface policy: {meta['surface_policy']['classification']}",
        "",
        "## Models",
        f"- Detector: {raw['models']['detector']['file']} ({raw['models']['detector']['license']})",
        f"- Pose: {raw['models']['pose']['status']}" + (f" ({raw['models']['pose'].get('reason')})" if raw['models']['pose']['status'] != 'estimated' else f" ({raw['models']['pose'].get('model_reference')})"),
        "",
        "## Target and tracking",
        f"- Selection: {raw['target']['selection']}",
        f"- Seed track: {raw['target']['seed_track_id']}; track segments in chain: {qc['tracking']['n_track_segments']}",
        f"- Frames processed: {qc['frames_processed']}; target present: {qc['frames_with_target']} ({_pct(qc['target_presence_rate'])})",
    ]
    for link in qc["tracking"]["target_chain"]:
        lines.append(f"  - T{link['track_id']} frames {link['first_frame']}-{link['last_frame']} ({link['link']}) {link['evidence'] or ''}")
    lines.append(f"- Gaps without target: {len(qc['tracking']['gaps'])}")
    for g in qc["tracking"]["gaps"][:20]:
        lines.append(f"  - frames {g['start_frame']}-{g['end_frame']} ({g['start_s']:.2f}-{g['end_s']:.2f} s, {g['n_frames']} frames)")
    sz = qc["target_size_px"]
    if sz:
        lines.append(f"- Target box height px: min {sz['min']}, median {sz['median']}, max {sz['max']}; below {sz['reliable_threshold_px']} px: {sz['frames_below_reliable_threshold']} frames")
    sim = qc["identity_review"]["appearance_similarity"]
    lines.append(f"- Appearance similarity to reference: {sim}")
    lines.append(f"- Frames flagged for identity review: {len(qc['identity_review']['frames_flagged'])}")
    for fl in qc["identity_review"]["frames_flagged"][:20]:
        lines.append(f"  - frame {fl['frame_index']} ({fl['timestamp_s']:.2f} s): {', '.join(fl['flags'])}; similarity {fl['appearance_similarity']}")
    go = qc["broadcast_graphic_occlusion"]
    lines.append(f"- Frames where a broadcast graphic covers the target box: {go['n_frames']} (max fraction covered {go['max_box_fraction_covered']})")
    for g in go["segments"]:
        lines.append(f"  - frames {g['start_frame']}-{g['end_frame']} ({g['start_s']:.2f}-{g['end_s']:.2f} s)")
    lines += ["", "## Flag counts"]
    for k, n in qc["flag_counts"].items():
        lines.append(f"- {k}: {n} ({_pct(qc['flag_rates'][k])})")
    lines += ["", "## Pose"]
    if qc["pose"]["status"] != "estimated":
        lines.append(f"- Pose not run: {qc['pose']['reason']}")
    else:
        lines.append(f"- Frames with pose: {qc['pose']['frames_with_pose']}")
        lines.append("- Body groups (missing / low-confidence):")
        for g, s in qc["pose"]["per_body_group"].items():
            lines.append(f"  - {g}: {_pct(s['missing_rate'])} / {_pct(s['low_confidence_rate'])}")
        lines.append(f"- Worst joints by missing rate: {', '.join(qc['pose']['worst_joints_by_missing_rate'])}")
    lines += ["", "## Usable segments", f"- Criteria: {qc['usable_segments_criteria']}"]
    for s in qc["usable_segments"]:
        lines.append(f"- frames {s['start_frame']}-{s['end_frame']} ({s['start_s']:.2f}-{s['end_s']:.2f} s, {s['n_frames']} frames)")
    lines += ["", "Manual review status: pending. All flags are heuristics and require visual confirmation in overlay.mp4."]
    return "\n".join(lines) + "\n"
