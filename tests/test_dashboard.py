import io
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import pytest

from tennis_fh.dashboard import Workspace, ffmpeg_binary, make_server, youtube_id


@pytest.fixture
def dashboard(tmp_path):
    server = make_server(tmp_path, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.workspace.executor.shutdown(wait=True)
    server.workspace.preview_executor.shutdown(wait=True)
    server.workspace.shot_executor.shutdown(wait=True)
    server.workspace.stroke_executor.shutdown(wait=True)
    server.workspace.short_executor.shutdown(wait=True)
    server.server_close()
    thread.join()


def request(base, path, data=None, headers=None):
    encoded = None if data is None else json.dumps(data).encode()
    req = Request(base + path, data=encoded, headers={"Content-Type": "application/json", **(headers or {})})
    return urlopen(req, timeout=10)


@pytest.mark.parametrize("url", ["https://youtu.be/abcdefghijk?t=3", "https://www.youtube.com/watch?v=abcdefghijk",
                                      "https://youtube.com/shorts/abcdefghijk", "abcdefghijk"])
def test_youtube_urls(url):
    assert youtube_id(url) == "abcdefghijk"


@pytest.mark.parametrize("url", ["https://evil.example/watch?v=abcdefghijk", "https://youtube.com/watch?v=bad", "", "../secret"])
def test_rejects_invalid_sources(url):
    with pytest.raises(ValueError):
        youtube_id(url)


def test_local_import_streaming_and_cross_origin_protection(dashboard, synthetic_video):
    server, base = dashboard
    with request(base, "/api/import", {"path": str(synthetic_video), "title": "Practice"}) as response:
        video = json.load(response)
    with request(base, "/api/state") as response:
        state = json.load(response)
    assert state["videos"][0]["title"] == "Practice"
    assert "path" not in state["videos"][0]
    with request(base, "/media/" + video["id"], headers={"Range": "bytes=0-19"}) as response:
        assert response.status == 206
        assert response.read() == synthetic_video.read_bytes()[:20]
        assert response.headers["Content-Range"].startswith("bytes 0-19/")
    with pytest.raises(HTTPError) as blocked:
        request(base, "/api/import", {"path": str(synthetic_video)}, {"Origin": "https://evil.example"})
    assert blocked.value.code == 403
    with pytest.raises(HTTPError) as blocked:
        request(base, "/api/state", headers={"Host": "evil.example"})
    assert blocked.value.code == 403


def test_court_playback_and_calibration_are_available_without_rerunning_analysis(dashboard, synthetic_video):
    server, base = dashboard
    with request(base, "/api/import", {"path": str(synthetic_video)}) as response:
        video = json.load(response)
    run_id = "court_test/saved"
    directory = server.workspace.root / "runs" / run_id
    directory.mkdir(parents=True)
    raw = directory / "pose_raw.json"
    raw.write_text('{"preserved":true}')
    server.workspace.data["jobs"].append({"id": "saved", "kind": "pose", "status": "completed", "result_run": run_id, "video_id": video["id"]})
    server.workspace.save()
    with request(base, "/api/court-overlay?run=" + run_id + "&time=0") as response:
        result = json.load(response)
    assert result["fps"] == 5 and result["samples"]
    with pytest.raises(HTTPError):
        request(base, "/api/court-overlay?run=" + run_id + "&time=nan")
    with request(base, "/api/court-calibration", {"run": run_id, "frame_index": 0,
                 "points": [[80, 340], [560, 340], [410, 70], [230, 70]]}) as response:
        assert json.load(response)["saved"]
    assert json.loads(server.workspace.path.read_text())["court_calibrations"][run_id]["source"] == "manual"
    assert raw.read_text() == '{"preserved":true}'
    assert len(server.workspace.data["jobs"]) == 1


def test_shot_review_preserves_candidates_separates_human_counts_and_persists(dashboard, synthetic_video, monkeypatch):
    server, base = dashboard
    ws = server.workspace
    profile = ws.create_profile('Rally player')
    video = ws.add_video(str(synthetic_video), profile_id=profile['id'])
    run_id = 'rally/source'
    directory = ws.root / 'runs' / run_id
    directory.mkdir(parents=True)
    original = '{"frames":[]}'
    (directory / 'pose_raw.json').write_text(original)
    model = ws.root / 'test-ball.onnx'
    model.touch()
    monkeypatch.setattr(ws, 'ball_model', lambda: model)
    ws.data['jobs'].append({'id': 'source', 'kind': 'pose', 'status': 'completed', 'video_id': video['id'],
        'profile_id': profile['id'], 'result_run': run_id, 'player_selection': {'references': [{'frame_index': 0}]}})
    def complete(job, source):
        output = ws.directory / 'shot_reviews' / job['id']
        output.mkdir(parents=True)
        result = {'start_s': 0, 'end_s': 1, 'fps': 10, 'frames': [], 'contacts': [
            {'frame': 4, 'time': .4, 'actor': 'target', 'point': [100, 100]}], 'events': [
            {'id': 'candidate', 'time': .4, 'actor': 'selected', 'status': 'candidate', 'suggested_outcome': 'wide', 'cause_status': 'not_established'}]}
        (output / 'shot_analysis.json').write_text(json.dumps(result))
        with ws.lock:
            ws.data.setdefault('shot_analyses', {}).setdefault(run_id, []).append({'id': job['id'], 'start_s': 0, 'end_s': 1})
            ws.update_job(job['id'], status='completed', result_run=run_id)
    monkeypatch.setattr(ws, 'execute_job', complete)
    with pytest.raises(HTTPError):
        request(base, '/api/shot-analysis', {'run': run_id, 'start': 0, 'end': 100})
    with request(base, '/api/shot-analysis', {'run': run_id, 'start': 0, 'end': 1}) as response:
        job = json.load(response)
    for _ in range(100):
        if ws.item('jobs', job['id'])['status'] == 'completed': break
        time.sleep(.01)
    def read_review():
        with request(base, '/api/shot-analysis?run=' + run_id) as response:
            return json.load(response)
    result = read_review()
    assert result['reviewed_counts']['wide'] == 0 and result['automatic_miss_candidates'] == 1
    with request(base, '/api/shot-review', {'job': job['id'], 'event': 'candidate', 'status': 'confirmed', 'outcome': 'wide'}): pass
    result = read_review()
    assert result['reviewed_counts']['wide'] == 1
    assert result['events'][0]['cause_status'] == 'not_established'
    with request(base, '/api/shot-review', {'job': job['id'], 'event': 'candidate', 'status': 'rejected', 'outcome': 'wide'}): pass
    assert read_review()['reviewed_counts']['wide'] == 0
    with request(base, '/api/shot-review', {'job': job['id'], 'manual': True, 'time': .5, 'outcome': 'net', 'note': 'Visible net hit'}): pass
    with request(base, '/api/shot-review', {'job': job['id'], 'manual': True, 'actor': 'opponent', 'time': .6, 'outcome': 'long'}): pass
    result = read_review()
    assert result['reviewed_counts']['net'] == 1 and result['reviewed_counts']['long'] == 0
    assert any(e['status'] == 'user_marked' for e in result['events'])
    assert result['stroke_analysis']['unclassified_candidates'] == 1
    with request(base, '/api/stroke-review', {'job': job['id'], 'stroke': 'stroke_4', 'stroke_type': 'forehand'}): pass
    with request(base, '/api/stroke-review', {'job': job['id'], 'stroke': 'stroke_4', 'stroke_type': 'backhand'}): pass
    result = read_review()['stroke_analysis']
    assert result['reviewed_counts']['backhand'] == 1 and result['reviewed_counts']['forehand'] == 0
    with request(base, '/api/stroke-review', {'job': job['id'], 'manual': True, 'time': .8, 'stroke_type': 'volley'}): pass
    with pytest.raises(HTTPError):
        request(base, '/api/stroke-review', {'job': job['id'], 'manual': True, 'time': .81, 'stroke_type': 'smash'})
    for body in [{'stroke_type': 'serve', 'stroke': 'stroke_4'}, {'stroke_type': 'unknown', 'stroke': 'stroke_4'},
                 {'stroke_type': 'smash', 'manual': True, 'time': 1.1}, {'stroke_type': 'smash', 'stroke': 'other_player'}]:
        with pytest.raises(HTTPError):
            request(base, '/api/stroke-review', {'job': job['id'], **body})
    with pytest.raises(HTTPError):
        request(base, '/api/shot-review', {'job': job['id'], 'event': 'candidate', 'outcome': 'unknown'})
    with pytest.raises(HTTPError):
        request(base, '/api/shot-review', {'job': job['id'], 'manual': True, 'time': 1.5, 'outcome': 'net'})
    with pytest.raises(HTTPError):
        request(base, '/api/shot-artifact?job=' + job['id'] + '&file=../workspace.json')
    assert (directory / 'pose_raw.json').read_text() == original
    reopened = Workspace(ws.root)
    try:
        assert reopened.shot_analysis(run_id)['reviewed_counts']['net'] == 1
        assert reopened.shot_analysis(run_id)['stroke_analysis']['reviewed_counts'] == {'forehand': 0, 'backhand': 1, 'volley': 1, 'smash': 0}
    finally:
        reopened.executor.shutdown(); reopened.preview_executor.shutdown(); reopened.shot_executor.shutdown()
        reopened.stroke_executor.shutdown(wait=True)
        reopened.short_executor.shutdown(wait=True)


def test_saved_report_automatically_queues_stroke_overview_once_and_exports_reviews(dashboard, synthetic_video, monkeypatch):
    from tennis_fh.feedback import FEEDBACK_VERSION
    from tennis_fh.stroke_scan import SCAN_VERSION
    server, base = dashboard
    ws = server.workspace
    profile = ws.create_profile('Automatic strokes')
    video = ws.add_video(synthetic_video, profile_id=profile['id'])
    run_id = 'automatic/strokes'
    directory = ws.root / 'runs' / run_id
    directory.mkdir(parents=True)
    selection = {'references': [{'frame_index': 0}]}
    raw = json.dumps({'run': {'config': {'target': {'player_selection': selection}}}, 'frames': []})
    (directory / 'pose_raw.json').write_text(raw)
    (directory / 'tracks.json').write_text('{"frames":[]}')
    (directory / 'feedback.json').write_text(json.dumps({'schema_version': FEEDBACK_VERSION, 'handedness': 'right'}))
    (ws.root / 'models').mkdir()
    (ws.root / 'models/rtmpose-halpe26.onnx').touch()
    ws.data['jobs'].append({'id': 'source', 'kind': 'pose', 'status': 'completed', 'result_run': run_id,
        'video_id': video['id'], 'profile_id': profile['id'], 'handedness': 'right', 'created_at': '2026-12-07',
        'player_selection': selection})
    def complete(job, source):
        output = ws.directory / 'stroke_scans' / job['id']
        output.mkdir(parents=True)
        data = {'schema_version': SCAN_VERSION, 'fps': 10, 'start_s': 0, 'end_s': 1, 'frames': [],
                'pose_swing_candidates': [{'id': 'swing_4', 'frame': 4, 'time': .4, 'origin': 'pose_swing_candidate',
                    'suggested_type': 'forehand', 'reason': 'fixture', 'evidence': []}]}
        (output / 'stroke_analysis.json').write_text(json.dumps(data))
        ws.update_job(job['id'], status='completed', result_run=run_id)
    monkeypatch.setattr(ws, 'execute_job', complete)
    with request(base, '/api/feedback?id=' + run_id) as response:
        initial = json.load(response)
    job_id = initial['stroke_job']['id']
    for _ in range(100):
        if ws.item('jobs', job_id)['status'] == 'completed': break
        time.sleep(.01)
    with request(base, '/api/feedback?id=' + run_id) as response:
        report = json.load(response)
    assert report['stroke_overview']['stroke_analysis']['estimated_counts']['forehand'] == 1
    assert report['stroke_job']['id'] == job_id
    assert sum(j.get('kind') == 'strokes' for j in ws.data['jobs']) == 1
    with request(base, '/api/stroke-review', {'job': job_id, 'stroke': 'swing_4', 'stroke_type': 'backhand'}): pass
    with request(base, '/api/stroke-analysis?run=' + run_id) as response:
        counts = json.load(response)['stroke_analysis']['reviewed_counts']
    assert counts == {'forehand': 0, 'backhand': 1, 'volley': 0, 'smash': 0}
    assert (directory / 'pose_raw.json').read_text() == raw


def test_short_clip_starts_while_long_worker_is_busy_and_reuses_only_matching_detections(dashboard, synthetic_video, monkeypatch):
    server, _ = dashboard
    ws = server.workspace
    profile = ws.create_profile('Quick reel')
    video = ws.add_video(synthetic_video, profile_id=profile['id'])
    selection = {'video_sha256': 'same-source', 'references': [{'frame_index': 0}]}
    next(v for v in ws.data['videos'] if v['id'] == video['id'])['player_selection'] = selection
    (ws.root / 'models').mkdir()
    for model in ['yolox_m.onnx', 'rtmpose-halpe26.onnx']:
        (ws.root / 'models' / model).touch()
    from tennis_fh.processing import build_plan
    indices, _, plan = build_plan(video, 'fast')
    cached = ws.root / 'runs' / 'cached' / 'source'
    cached.mkdir(parents=True)
    original = json.dumps({'video': {'sha256': 'same-source'}, 'frames': [{'frame_index': i} for i in indices]})
    (cached / 'pose_raw.json').write_text(original)
    (cached / 'tracks.json').write_text('{"frames":[]}')
    ws.data['jobs'].append({'id': 'cached', 'kind': 'pose', 'status': 'completed', 'result_run': 'cached/source',
                           'player_selection': selection, 'processing_mode': 'fast', 'start': 0,
                           'end': video['duration_s'], 'stride': 1})
    release, started = threading.Event(), threading.Event()
    ws.executor.submit(release.wait)
    def complete(job, source):
        started.set()
        ws.update_job(job['id'], status='completed')
    monkeypatch.setattr(ws, 'execute_job', complete)
    try:
        job = ws.create_job({'video_id': video['id'], 'kind': 'pose', 'target': 'appearance', 'processing_mode': 'fast'})
        assert job['queue_lane'] == 'short' and started.wait(2)
        assert job['reuse_run'] == 'cached/source'
        assert job['reused_detection_samples'] == plan['planned_frames']
        second = ws.create_job({'video_id': video['id'], 'kind': 'pose', 'target': 'appearance', 'processing_mode': 'fast', 'end': video['duration_s'] / 2})
        assert 'reuse_run' not in second
        assert (cached / 'pose_raw.json').read_text() == original
    finally:
        release.set()


def test_upload_and_malformed_media(dashboard, synthetic_video):
    server, base = dashboard
    data = synthetic_video.read_bytes()
    req = Request(base + "/api/upload", data=data,
                  headers={"Content-Type": "application/octet-stream", "X-Filename": "test.mp4", "X-Title": "Uploaded%20practice"})
    with urlopen(req) as response:
        video = json.load(response)
    assert video["title"] == "Uploaded practice"
    assert Path(video["path"]).is_relative_to(server.workspace.directory)
    req = Request(base + "/api/upload", data=b"not a real mp4",
                  headers={"Content-Type": "application/octet-stream", "X-Filename": "invalid.mp4"})
    with pytest.raises(HTTPError) as invalid:
        urlopen(req)
    assert invalid.value.code == 400
    assert len(list((server.workspace.directory / "media").iterdir())) == 1


def test_persistence_sources_and_secret_free_export(dashboard):
    server, base = dashboard
    with request(base, "/api/sources", {"url": "https://youtu.be/abcdefghijk", "title": "Forehand study"}) as response:
        source = json.load(response)
    with request(base, "/api/sources", {"url": "https://youtu.be/abcdefghijk"}) as response:
        assert json.load(response)["id"] == source["id"]
    with request(base, "/api/settings", {"youtube_key": "private-api-key"}):
        pass
    with request(base, "/api/export") as response:
        raw = response.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as export:
        manifest = export.read("workspace.json")
        assert b"Forehand study" in manifest
        assert b"private-api-key" not in manifest
    assert "private-api-key" not in server.workspace.path.read_text()
    reopened = Workspace(server.workspace.root)
    assert reopened.data["sources"][0]["id"] == source["id"]
    reopened.executor.shutdown()


def test_run_path_and_artifact_traversal(dashboard):
    server, base = dashboard
    directory = server.workspace.root / "runs" / "video" / "run"
    directory.mkdir(parents=True)
    (directory / "qc_report.md").write_text("Raw output")
    with pytest.raises(ValueError):
        server.workspace.run_directory("../../")
    for path in ["/api/artifact?run=video/run&file=../../workspace.json", "/api/artifact?run=../../&file=workspace.json", "/.dashboard/workspace.json"]:
        with pytest.raises(HTTPError) as blocked:
            request(base, path)
        assert blocked.value.code == 404
    with request(base, "/api/review", {"id": "video/run", "status": "approved", "notes": "Checked visibility"}):
        pass
    assert (directory / "qc_report.md").read_text() == "Raw output"
    assert server.workspace.data["reviews"]["video/run"]["status"] == "approved"


def test_real_trim_and_invalid_bounds(dashboard, synthetic_video):
    if not ffmpeg_binary():
        pytest.skip("FFmpeg is optional; install requirements-dashboard.txt")
    server, base = dashboard
    video = server.workspace.add_video(synthetic_video)
    for start, end in [(-1, 2), (2, 1), (0, 99), (float("nan"), 2)]:
        with pytest.raises(ValueError):
            server.workspace.create_job({"kind": "trim", "video_id": video["id"], "start": start, "end": end})
    with request(base, "/api/jobs", {"kind": "trim", "video_id": video["id"], "start": .5, "end": 1.5,
                                      "title": "One second clip"}) as response:
        job = json.load(response)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        current = server.workspace.item("jobs", job["id"])
        if current["status"] not in {"queued", "running"}:
            break
        time.sleep(.05)
    assert current["status"] == "completed", current
    clip = server.workspace.data["clips"][0]
    assert abs(clip["duration_s"] - 1) < .15
    assert clip["frame_count"] == 10
    assert clip["title"] == "One second clip"
    assert synthetic_video.is_file()
    with request(base, "/api/review", {"id": clip["id"], "type": "clip", "status": "approved", "notes": "Usable framing"}):
        pass
    assert server.workspace.data["clips"][0]["status"] == "approved"


def test_restart_marks_incomplete_jobs_interrupted(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.data["jobs"] = [{"id": "unfinished", "status": "running"}]
    workspace.save()
    workspace.executor.shutdown()
    reopened = Workspace(tmp_path)
    assert reopened.data["jobs"][0]["status"] == "interrupted"
    reopened.executor.shutdown()


def test_surface_metadata_and_ball_windows_are_specific_to_input(tmp_path, synthetic_video):
    workspace = Workspace(tmp_path)
    video = workspace.add_video(synthetic_video, "Clay practice", surface="clay")
    config_path = workspace.job_configuration({"id": "new-ball-job", "kind": "ball"}, video)
    config = json.loads(config_path.read_text())
    metadata = json.loads(Path(config["metadata_file"]).read_text())
    assert config["frames"]["windows"] == []
    assert metadata["surface"]["value"] == "clay"
    assert metadata["surface"]["status"] == "reported"
    assert "clay_practice" in metadata["video_id"]
    with pytest.raises(ValueError):
        workspace.add_video(synthetic_video, surface="invented_surface")
    workspace.executor.shutdown()


def test_feedback_endpoint_is_derived_without_modifying_existing_outputs(dashboard):
    server, base = dashboard
    directory = server.workspace.root / "runs" / "video" / "pose_run"
    directory.mkdir(parents=True)
    original = json.dumps({"frames": [], "video": {"fps": 30}})
    (directory / "pose_raw.json").write_text(original)
    with request(base, "/api/feedback?id=video/pose_run&hand=left&view=side") as response:
        report = json.load(response)
    assert report["handedness"] == "left"
    assert report["camera_view"] == "side"
    assert report["summary"]["measured_categories"] == 0
    assert (directory / "pose_raw.json").read_text() == original
    assert not (directory / "feedback.json").exists()


def test_profiles_persist_and_uploads_belong_to_selected_player(dashboard, synthetic_video):
    server, base = dashboard
    with request(base, "/api/profiles", {"name": "  Alex   Rao  ", "handedness": "left"}) as response:
        alex = json.load(response)
    with request(base, "/api/profiles", {"name": "Sam", "handedness": "right"}) as response:
        sam = json.load(response)
    assert alex["name"] == "Alex Rao"
    assert alex["id"] != sam["id"]
    upload = Request(base + "/api/upload", data=synthetic_video.read_bytes(),
                     headers={"Content-Type": "application/octet-stream", "X-Filename": "practice.mp4", "X-Profile": alex["id"]})
    with urlopen(upload) as response:
        video = json.load(response)
    assert video["profile_id"] == alex["id"]
    with request(base, "/api/import", {"path": str(synthetic_video), "profile_id": sam["id"]}) as response:
        second = json.load(response)
    assert second["profile_id"] == sam["id"]
    reopened = Workspace(server.workspace.root)
    assert reopened.data["profiles"] == [alex, sam]
    assert reopened.item("videos", video["id"])["profile_id"] == alex["id"]
    reopened.executor.shutdown()
    for data in [{"name": "   "}, {"name": "X" * 81}, {"name": "Sam", "handedness": "invalid"}]:
        with pytest.raises(HTTPError) as invalid:
            request(base, "/api/profiles", data)
        assert invalid.value.code == 400
    with pytest.raises(HTTPError) as invalid:
        request(base, "/api/import", {"path": str(synthetic_video), "profile_id": "missing"})
    assert invalid.value.code == 400


def test_pose_sessions_use_video_owner_recording_date_and_near_player(tmp_path, synthetic_video, monkeypatch):
    workspace = Workspace(tmp_path)
    profile = workspace.create_profile("Alex", "left")
    other = workspace.create_profile("Sam")
    video = workspace.add_video(synthetic_video, profile_id=profile["id"])
    models = tmp_path / "models"
    models.mkdir()
    for name in ["yolox_m.onnx", "rtmpose-halpe26.onnx"]:
        (models / name).touch()
    # Test queued ownership and validation without starting a model subprocess.
    monkeypatch.setattr(workspace.executor, "submit", lambda *args: None)
    job = workspace.create_job({"video_id": video["id"], "profile_id": other["id"], "recorded_on": "2020-02-03"})
    assert job["profile_id"] == profile["id"]
    assert job["handedness"] == "left"
    assert job["target"] == "near"
    assert job["recorded_on"] == "2020-02-03"
    assert workspace.item("videos", video["id"])["recorded_on"] == "2020-02-03"
    for body in [{"target": "far"}, {"recorded_on": "2020-02-31"}]:
        with pytest.raises(ValueError):
            workspace.create_job({"video_id": video["id"], **body})
    unassigned = workspace.add_video(synthetic_video)
    with pytest.raises(ValueError, match="profile"):
        workspace.create_job({"video_id": unassigned["id"]})
    workspace.executor.shutdown()


def test_linking_earlier_video_preserves_original_reports(dashboard, synthetic_video):
    server, base = dashboard
    workspace = server.workspace
    video = workspace.add_video(synthetic_video)
    profile = workspace.create_profile("Alex")
    other = workspace.create_profile("Sam")
    directory = workspace.root / "runs" / "video" / "previous"
    directory.mkdir(parents=True)
    original = json.dumps({"kind": "movement_feedback", "handedness": "right"})
    (directory / "feedback.json").write_text(original)
    workspace.data["jobs"].append({"id": "old", "video_id": video["id"], "status": "completed",
                                   "kind": "pose", "created_at": "2019-01-02T10:00:00Z", "result_run": "video/previous"})
    workspace.save()
    with request(base, "/api/assign-video", {"video_id": video["id"], "profile_id": profile["id"]}):
        pass
    assert workspace.item("videos", video["id"])["profile_id"] == profile["id"]
    assert workspace.item("jobs", "old")["profile_id"] == profile["id"]
    with request(base, "/api/feedback?id=video/previous") as response:
        report = json.load(response)
    assert report["player"]["name"] == "Alex"
    assert (directory / "feedback.json").read_text() == original
    with pytest.raises(HTTPError) as blocked:
        request(base, "/api/assign-video", {"video_id": video["id"], "profile_id": other["id"]})
    assert blocked.value.code == 400


def test_existing_workspace_is_migrated_without_guessing_player(tmp_path):
    directory = tmp_path / ".dashboard"
    directory.mkdir()
    legacy = {"videos": [{"id": "old", "title": "Existing video"}], "sources": [], "clips": [], "jobs": [], "reviews": {}}
    (directory / "workspace.json").write_text(json.dumps(legacy))
    workspace = Workspace(tmp_path)
    assert workspace.data["profiles"] == []
    assert workspace.data["videos"] == legacy["videos"]
    workspace.executor.shutdown()


def test_old_feedback_refreshes_without_reprocessing_or_editing_source_files(dashboard):
    server, base = dashboard
    directory = server.workspace.root / "runs" / "video" / "old_report"
    directory.mkdir(parents=True)
    raw = json.dumps({"video": {"fps": 30}, "frames": []})
    saved = json.dumps({"schema_version": "feedback-0.1.0", "handedness": "right", "camera_view": "baseline"})
    (directory / "pose_raw.json").write_text(raw)
    (directory / "feedback.json").write_text(saved)
    for _ in range(2):
        with request(base, "/api/feedback?id=video/old_report") as response:
            report = json.load(response)
        assert report["schema_version"] == "feedback-0.6.2"
        assert report["coaching"]["priorities"]
    assert len(list((server.workspace.directory / "derived_reports").glob("*.json"))) == 1
    with request(base, "/api/feedback?id=video/old_report&hand=left") as response:
        assert json.load(response)["handedness"] == "left"
    assert len(list((server.workspace.directory / "derived_reports").glob("*.json"))) == 2
    assert (directory / "pose_raw.json").read_text() == raw
    assert (directory / "feedback.json").read_text() == saved


def test_enhanced_feedback_and_candidate_review_preserve_source_artifacts(dashboard):
    server, base = dashboard
    directory = server.workspace.root / "runs" / "video" / "pose"
    directory.mkdir(parents=True)
    original = json.dumps({"video": {"fps": 30}, "frames": []})
    (directory / "pose_raw.json").write_text(original)
    with request(base, "/api/feedback?id=video/pose") as response:
        assert json.load(response)["spatial"] is None
    enhanced = server.workspace.directory / "enhanced" / "test"
    enhanced.mkdir(parents=True)
    spatial = {"court": {}, "hits": {"candidates": [{"frame_interval": [10, 12]}], "candidate_count": 1}}
    artifact = json.dumps(spatial)
    (enhanced / "spatial_analysis.json").write_text(artifact)
    server.workspace.data["enhancements"]["video/pose"] = {"directory": "enhanced/test"}
    server.workspace.save()
    with request(base, "/api/feedback?id=video/pose") as response:
        report = json.load(response)
    assert report["spatial"]["hits"]["verified_count"] is None
    assert report["spatial"]["hits"]["candidates"][0]["review_key"] == "10:12"
    with request(base, "/api/hit-review", {"run": "video/pose", "key": "10:12", "status": "confirmed"}):
        pass
    with request(base, "/api/feedback?id=video/pose") as response:
        reviewed = json.load(response)
    assert reviewed["spatial"]["hits"]["verified_count"] == 1
    with request(base, "/api/hit-review", {"run": "video/pose", "key": "10:12", "status": "rejected"}):
        pass
    with request(base, "/api/feedback?id=video/pose") as response:
        assert json.load(response)["spatial"]["hits"]["verified_count"] == 0
    with pytest.raises(HTTPError):
        request(base, "/api/hit-review", {"run": "video/pose", "key": "99:99", "status": "confirmed"})
    for path in ["/api/enhanced-artifact?run=video/pose&file=../../workspace.json", "/api/enhanced-artifact?run=../../&file=spatial_analysis.json"]:
        with pytest.raises(HTTPError) as error:
            request(base, path)
        assert error.value.code == 404
    assert (directory / "pose_raw.json").read_text() == original
    assert (enhanced / "spatial_analysis.json").read_text() == artifact
    assert server.workspace.data["hit_reviews"]["video/pose"]["10:12"] == "rejected"


def test_player_preview_selection_and_profile_binding(dashboard, synthetic_video, monkeypatch):
    from conftest import FakeDetector
    from tennis_fh.identity import preview
    server, base = dashboard
    ws = server.workspace
    alex = ws.create_profile("Alex")
    sam = ws.create_profile("Sam")
    video = ws.add_video(synthetic_video, profile_id=alex["id"])
    identifier = "a" * 32
    preview(synthetic_video, None, ws.directory / "player_previews" / identifier, 0, FakeDetector())
    ws.data["jobs"].append({"id": identifier, "kind": "players", "video_id": video["id"], "status": "completed"})
    ws.save()
    with request(base, "/api/player-preview?id=" + identifier + "&description=black%20shirt") as response:
        result = json.load(response)
    assert len(result["candidates"]) == 2
    assert "descriptor" not in result["candidates"][0]
    assert result["color_hints"] == {"upper": "black"}
    with request(base, "/api/player-image?preview=" + identifier + "&file=player_0.jpg") as response:
        assert response.headers["Content-Type"] == "image/jpeg"
    with request(base, "/api/select-player", {"video_id": video["id"], "preview_id": identifier, "candidate_id": "0", "description": "black shirt"}):
        pass
    selection = ws.item("videos", video["id"])["player_selection"]
    assert selection["references"][0]["descriptor"]
    # Public state strips feature vectors; the backend retains the reference.
    with request(base, "/api/state") as response:
        assert "descriptor" not in json.load(response)["videos"][0]["player_selection"]["references"][0]
    models = ws.root / "models"
    models.mkdir()
    for name in ["yolox_m.onnx", "rtmpose-halpe26.onnx"]:
        (models / name).touch()
    monkeypatch.setattr(ws.executor, "submit", lambda *args: None)
    job = ws.create_job({"video_id": video["id"], "target": "appearance"})
    assert job["profile_id"] == alex["id"]
    assert job["player_selection"]["references"][0]["descriptor"]
    config = json.loads(ws.job_configuration(job, video).read_text())
    assert config["target"]["mode"] == "appearance"
    assert config["detector"]["min_box_height_px"] == 24
    ws.update_job(job["id"], status="completed")
    with request(base, "/api/player-profile", {"video_id": video["id"], "profile_id": sam["id"]}) as response:
        alias = json.load(response)
    assert alias["video_id"] != video["id"]
    other_video = ws.item("videos", alias["video_id"])
    assert other_video["path"] == video["path"]
    assert "player_selection" not in other_video
    with pytest.raises(ValueError, match="Select and confirm"):
        ws.create_job({"video_id": other_video["id"], "target": "appearance"})
    with request(base, "/api/select-player", {"video_id": other_video["id"], "preview_id": identifier, "candidate_id": "1"}):
        pass
    assert ws.item("videos", video["id"])["player_selection"] == selection
    assert ws.item("videos", other_video["id"])["player_selection"]["references"][0]["candidate_id"] == "1"
    for file in ["../../workspace.json", "players.json", "player_99.jpg"]:
        with pytest.raises(HTTPError):
            request(base, "/api/player-image?preview=" + identifier + "&file=" + file)
    with pytest.raises(HTTPError):
        request(base, "/api/select-player", {"video_id": other_video["id"], "preview_id": identifier, "box": [0, 0, 9999, 9999]})


def test_player_preview_does_not_wait_for_a_long_analysis(tmp_path, synthetic_video, monkeypatch):
    workspace = Workspace(tmp_path)
    video = workspace.add_video(synthetic_video)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "yolox_m.onnx").touch()
    release = threading.Event()
    workspace.executor.submit(release.wait)
    monkeypatch.setattr(workspace, "execute_job", lambda job, video: workspace.update_job(job["id"], status="completed"))
    try:
        job = workspace.create_player_preview({"video_id": video["id"], "frame_index": 0})
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and workspace.item("jobs", job["id"])["status"] != "completed":
            time.sleep(.01)
        assert workspace.item("jobs", job["id"])["status"] == "completed"
        assert not release.is_set()
    finally:
        release.set()
        workspace.executor.shutdown(wait=True)
        workspace.preview_executor.shutdown(wait=True)
        workspace.shot_executor.shutdown(wait=True)
        workspace.stroke_executor.shutdown(wait=True)
        workspace.short_executor.shutdown(wait=True)


def test_fast_restart_preserves_context_and_omits_automatic_rendering(tmp_path, synthetic_video, monkeypatch):
    workspace = Workspace(tmp_path)
    profile = workspace.create_profile("Fast player", "left")
    video = workspace.add_video(synthetic_video, profile_id=profile["id"])
    models = tmp_path / "models"
    models.mkdir()
    for name in ["yolox_m.onnx", "rtmpose-halpe26.onnx"]:
        (models / name).touch()
    monkeypatch.setattr(workspace.executor, "submit", lambda *args: None)
    original = workspace.create_job({"video_id": video["id"], "processing_mode": "full", "camera_view": "side", "recorded_on": "2020-01-02"})
    replacement = workspace.restart_fast(original["id"])
    assert workspace.item("jobs", original["id"])["status"] == "cancelled"
    assert replacement["processing_mode"] == "fast" and replacement["render_video"] is False
    assert replacement["profile_id"] == profile["id"]
    assert replacement["handedness"] == "left" and replacement["recorded_on"] == "2020-01-02"
    assert replacement["camera_view"] == "side"
    assert workspace.restart_fast(original["id"])["id"] == replacement["id"]
    config = json.loads(workspace.job_configuration(replacement, video).read_text())
    assert config["processing"]["mode"] == "fast" and config["overlay"]["enabled"] is False
    workspace.executor.shutdown()
    workspace.preview_executor.shutdown()
    workspace.shot_executor.shutdown()
    workspace.stroke_executor.shutdown(wait=True)
    workspace.short_executor.shutdown(wait=True)
