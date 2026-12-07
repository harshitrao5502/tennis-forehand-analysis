"""Check the upload → analyze → feedback UI using installed Chrome.

Screenshots use the running app; workflow mutations use an isolated workspace.
The synthetic test clip intentionally has no person, so inference must fail
honestly. Feedback rendering is checked against the repo's real pose outputs.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tennis_fh.dashboard import ffmpeg_binary, make_server
from tennis_fh.court import court_segments, mapping_from_points, project
from tennis_fh.keypoints import HALPE26_NAMES
from tennis_fh.video_io import sha256_file
from tennis_fh.identity import preview as identity_preview
from tennis_fh.processing import build_plan
from tennis_fh.shot_events import context_for_event


def create_test_video(directory):
    source, output = directory / "synthetic.avi", directory / "synthetic.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for i in range(20):
        frame = np.full((360, 640, 3), (50, 90, 65), np.uint8)
        cv2.circle(frame, (150 + i * 8, 120), 6, (100, 240, 215), -1)
        cv2.putText(frame, "SYNTHETIC UI TEST - NO PERSON", (100, 300), cv2.FONT_HERSHEY_SIMPLEX, .6, (200, 220, 180), 1)
        writer.write(frame)
    writer.release()
    subprocess.run([ffmpeg_binary(), "-hide_banner", "-loglevel", "error", "-i", str(source),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output)], check=True)
    return output


def verify_report(page):
    expect(page.locator('#report-shot-counts .stroke-count')).to_have_count(4)
    expect(page.locator('#report-shot-counts')).to_contain_text('source required')
    expect(page.locator('#report-shot-counts .stroke-count > strong').first).to_have_text('—')
    expect(page.locator('.rating-card')).to_have_count(9)
    expect(page.locator('.overall-rating')).to_contain_text('Experimental gameplay score')
    expect(page.locator('[data-rating-id=defence]')).to_contain_text('N/A')
    expect(page.locator('.priority-item').first).to_be_visible()
    expect(page.locator('[data-assessment-id=stance]')).to_contain_text('Your decision')
    expect(page.locator('[data-assessment-id=agility]')).to_contain_text('Your decision')
    expect(page.locator('[data-assessment-id=tactics]')).to_contain_text('Needs match context')
    expect(page.locator('[data-assessment-id=playing_nature]')).to_contain_text('Movement tendency')
    expect(page.locator('.game-plan-card')).to_have_count(3)
    expect(page.locator('.feedback-card')).to_have_count(4)
    expect(page.locator('.feedback-card').first).to_contain_text('Hitting-arm extension')
    expect(page.locator('.summary-panel')).to_contain_text('836')
    page.locator('[data-action="seek"]:visible').first.click()
    expect(page.locator('#frame-time')).not_to_have_text('0.00s')
    with page.expect_download() as info:
        page.get_by_role('link', name='Download report', exact=True).click()
    data = json.loads(Path(info.value.path()).read_text())
    assert data['kind'] == 'movement_feedback'
    assert data['summary']['frames'] == 836
    assert data['summary']['measured_categories'] == 4
    assert data['coaching']['priorities']
    assert data['coaching']['tactical_style']['value'] is None
    page.emulate_media(media='print')
    expect(page.locator('#report-shot-counts')).to_be_visible()
    page.emulate_media(media='screen')


def workflow(browser, errors):
    with tempfile.TemporaryDirectory(prefix='courtlab-feedback-browser-') as temporary:
        directory = Path(temporary)
        shutil.copytree(ROOT / 'runs' / 'trimmed_without_any_point_1', directory / 'runs' / 'trimmed_without_any_point_1')
        (directory / 'tennis_fh').symlink_to(ROOT / 'tennis_fh', target_is_directory=True)
        (directory / 'models').symlink_to(ROOT / 'models', target_is_directory=True)
        video = create_test_video(directory)
        server = make_server(directory, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        page.on('pageerror', lambda error: errors.append(str(error)))
        try:
            page.goto(f'http://localhost:{server.server_port}')
            page.get_by_role('button', name='Create player profile', exact=True).click()
            page.locator('#profile-form [name=name]').fill('Alex Rao')
            page.locator('#profile-form [name=handedness]').select_option('left')
            page.locator('#profile-form button[type=submit]').click()
            expect(page.locator('#profile-dialog')).not_to_be_visible()
            expect(page.locator('#player-profile option:checked')).to_have_text('Alex Rao')
            profile_id = server.workspace.data['profiles'][0]['id']
            expect(page.locator('#video-file')).to_have_count(1)
            page.locator('#video-file').set_input_files(str(video))
            expect(page.locator('#analysis-form')).to_be_visible()
            expect(page.locator('h1')).to_contain_text('A closer look')
            page.wait_for_function('() => document.querySelector("video").readyState >= 1')
            page.locator('#analysis-form [name=handedness]').select_option('left')
            page.locator('#analysis-form [name=recorded_on]').fill('2020-02-03')
            expect(page.locator('[name=target]')).to_have_count(0)
            page.locator('[name=camera_view]').select_option('side')
            expect(page.locator('#analysis-form button[type=submit]')).to_be_disabled()
            page.wait_for_function('() => document.querySelector("#player-selection-canvas")?.width === 640', timeout=30000)
            page.get_by_role('button', name='Draw a player box', exact=True).click()
            page.wait_for_function('() => document.querySelector("#player-selection-canvas")?.width === 640')
            bounds = page.locator('#player-selection-canvas').bounding_box()
            page.mouse.move(bounds['x'] + bounds['width'] * .2, bounds['y'] + bounds['height'] * .1)
            page.mouse.down()
            page.mouse.move(bounds['x'] + bounds['width'] * .6, bounds['y'] + bounds['height'] * .9)
            page.mouse.up()
            page.get_by_role('button', name='Confirm this player', exact=True).click()
            expect(page.locator('.player-confirmed')).to_be_visible()
            page.get_by_role('button', name='Analyze my video', exact=True).click()
            expect(page.locator('.progress-panel')).to_be_visible()
            expect(page.locator('.failure')).to_be_visible(timeout=60000)
            expect(page.locator('.failure')).to_contain_text('full body clearly visible')
            assert server.workspace.data['jobs'][0]['handedness'] == 'left'
            assert server.workspace.data['jobs'][0]['camera_view'] == 'side'
            assert server.workspace.data['jobs'][0]['status'] == 'failed'
            assert server.workspace.data['jobs'][0]['profile_id'] == profile_id
            assert server.workspace.data['jobs'][0]['target'] == 'appearance'
            assert server.workspace.data['jobs'][0]['recorded_on'] == '2020-02-03'
            page.get_by_role('button', name='Choose another video', exact=True).click()
            expect(page.locator('.profile-history')).to_contain_text('synthetic')
            page.get_by_role('button', name='New player', exact=True).click()
            page.locator('#profile-form [name=name]').fill('Sam Lee')
            page.locator('#profile-form button[type=submit]').click()
            expect(page.locator('#player-profile option:checked')).to_have_text('Sam Lee')
            expect(page.locator('.profile-history')).to_have_count(0)
            page.locator('#player-profile').select_option(profile_id)
            expect(page.locator('.profile-history')).to_contain_text('synthetic')
            page.reload()
            expect(page.locator('#player-profile')).to_have_value(profile_id)
            page.get_by_role('button', name='Analyze video', exact=True).click()
            expect(page.locator('#analysis-form [name=recorded_on]')).to_have_value('2020-02-03')
            expect(page.locator('#analysis-form [name=handedness]')).to_have_value('left')
            page.get_by_role('button', name='New analysis', exact=True).click()
            page.get_by_role('button', name='View sample report', exact=True).click()
            verify_report(page)
            print('Browser flows passed: player creation/switching/persistence, profile-specific video history, near-player analysis, recording dates, model error handling, sample feedback, seeking and download.', flush=True)
        finally:
            page.close()
            server.shutdown()
            server.workspace.executor.shutdown(wait=True)
            server.workspace.preview_executor.shutdown(wait=True)
            server.workspace.shot_executor.shutdown(wait=True)
            server.workspace.stroke_executor.shutdown(wait=True)
            server.workspace.short_executor.shutdown(wait=True)
            server.server_close()
            thread.join()


def identity_workflow(browser, errors):
    """Deterministic detection fixtures exercise choosing people and profiles."""
    with tempfile.TemporaryDirectory(prefix='courtlab-identity-browser-') as temporary:
        directory = Path(temporary)
        video = directory / 'synthetic-end-change.avi'
        near, far = [100, 170, 170, 340], [410, 50, 440, 120]
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (600, 400))
        for fi in range(24):
            image = np.full((400, 600, 3), (70, 110, 70), np.uint8)
            for box, color in [(near, (0, 0, 230) if fi < 12 else (230, 0, 0)), (far, (230, 0, 0) if fi < 12 else (0, 0, 230))]:
                x0, y0, x1, y1 = box
                cv2.rectangle(image, (x0, y0), (x1, y1), color, -1)
                cv2.rectangle(image, (x0, int(y0 + (y1 - y0) * .55)), (x1, y1), (15, 15, 15), -1)
            writer.write(image)
        writer.release()
        playable = directory / 'synthetic-end-change.mp4'
        subprocess.run([ffmpeg_binary(), '-hide_banner', '-loglevel', 'error', '-i', str(video), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(playable)], check=True)
        video = playable
        server = make_server(directory, 0)
        ws = server.workspace
        alex, sam = ws.create_profile('Alex identity test'), ws.create_profile('Sam identity test')
        imported = ws.add_video(video, profile_id=alex['id'])
        (directory / 'models').mkdir()
        for name in ['yolox_m.onnx', 'rtmpose-halpe26.onnx']:
            (directory / 'models' / name).touch()
        class FixtureDetector:
            def __call__(self, image):
                return np.array([near, far], float), [.9, .9]
        def fixture_preview(body):
            # Isolated UI fixture: pipeline tests exercise actual association.
            identifier = uuid.uuid4().hex
            current = ws.item('videos', body['video_id'])
            identity_preview(current['path'], None, ws.directory / 'player_previews' / identifier, body.get('frame_index', 0), FixtureDetector())
            job = {'id': identifier, 'kind': 'players', 'video_id': current['id'], 'status': 'completed',
                   'message': 'Choose your player', 'title': current['title'], 'created_at': '2026-12-07T00:00:00Z', 'logs': []}
            ws.data['jobs'].insert(0, job)
            ws.save()
            return job
        ws.create_player_preview = fixture_preview
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        page = browser.new_page(viewport={'width': 1440, 'height': 1000})
        page.on('pageerror', lambda error: errors.append(str(error)))
        try:
            page.goto(f'http://localhost:{server.server_port}')
            page.locator('#player-profile').select_option(alex['id'])
            page.get_by_role('button', name='Analyze video', exact=True).click()
            expect(page.locator('.player-candidate')).to_have_count(2, timeout=15000)
            expect(page.locator('#analysis-form button[type=submit]')).to_be_disabled()
            page.locator('#clothing-description').fill('red shirt, black shorts')
            page.get_by_role('button', name='Suggest from clothing colours', exact=True).click()
            expect(page.locator('.player-candidate').first).to_contain_text('Colour hint match')
            page.locator('.player-candidate').first.click()
            page.get_by_role('button', name='Confirm this player', exact=True).click()
            expect(page.locator('.player-confirmed')).to_contain_text('1 confirmed reference')
            expect(page.locator('#analysis-form button[type=submit]')).to_be_enabled()
            expect(page.locator('#processing-mode')).to_have_value('fast')
            expect(page.locator('[name=render_video]')).to_be_disabled()
            expect(page.locator('#processing-plan')).to_contain_text('not whole-match totals')
            page.evaluate('document.querySelector("#content video").currentTime = 1.5')
            page.get_by_role('button', name='Add another view of this player', exact=True).click()
            expect(page.locator('.player-candidate')).to_have_count(2)
            page.locator('.player-candidate').nth(1).click()
            page.get_by_role('button', name='Add this view of the same player', exact=True).click()
            expect(page.locator('.player-confirmed')).to_contain_text('2 confirmed reference')
            assert len(ws.item('videos', imported['id'])['player_selection']['references']) == 2
            page.set_viewport_size({'width': 390, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.locator('#analysis-profile').select_option(sam['id'])
            expect(page.locator('.player-confirmed')).to_have_count(0)
            expect(page.locator('.player-candidate')).to_have_count(2)
            page.locator('.player-candidate').nth(1).click()
            page.get_by_role('button', name='Confirm this player', exact=True).click()
            expect(page.locator('.player-confirmed')).to_contain_text('Sam identity test')
            aliases = [row for row in ws.data['videos'] if row['profile_id'] == sam['id']]
            assert len(aliases) == 1 and aliases[0]['path'] == imported['path']
            assert aliases[0]['player_selection']['references'][0]['candidate_id'] == '1'
            assert len(ws.item('videos', imported['id'])['player_selection']['references']) == 2
            # A saved fast report uses the original video and sparse pose canvas.
            alias = aliases[0]
            run_id = 'synthetic/fast_report'
            run = directory / 'runs' / run_id
            run.mkdir(parents=True)
            _, _, plan = build_plan(alias, 'fast')
            raw = {'video': {**alias, 'video_id': 'synthetic'}, 'run': {'run_id': 'fast_report'}, 'frame_selection': plan,
                   'keypoint_schema': {'names': HALPE26_NAMES, 'skeleton': []}, 'frames': [
                       {'frame_index': fi, 'timestamp_s': fi / 10, 'target': {'bbox_xyxy': far}, 'pose_status': 'estimated',
                        'pose': {'keypoints': [[425, 80, .9] for _ in HALPE26_NAMES]}} for fi in range(24)]}
            (run / 'pose_raw.json').write_text(json.dumps(raw))
            (run / 'qc_report.json').write_text(json.dumps({'target_presence_rate': 1, 'usable_segments': [{'start_frame': 0, 'end_frame': 23}]}))
            ws.data['jobs'].insert(0, {'id': 'fast-source', 'kind': 'pose', 'video_id': alias['id'], 'profile_id': sam['id'],
                                     'status': 'completed', 'created_at': '2026-12-07T00:00:00Z', 'recorded_on': '2026-12-07',
                                     'result_run': run_id, 'title': 'Synthetic fast overview'})
            ws.save()
            page.goto(f'http://localhost:{server.server_port}/#report=synthetic%2Ffast_report')
            expect(page.locator('.processing-scope')).to_contain_text('FAST OVERVIEW')
            expect(page.locator('#report-video')).to_have_attribute('data-original', '1')
            page.wait_for_function('() => document.querySelector("#report-video").readyState >= 1')
            page.locator('#frame-scrubber').fill('10')
            page.locator('#frame-scrubber').dispatch_event('input')
            page.wait_for_function('() => document.querySelector("#report-video").currentTime >= .9')
            assert page.locator('#pose-canvas').evaluate('(el) => el.width') == 600
            page.locator('.analysis-notes > summary').click()
            page.get_by_role('button', name='Analyse this moment in detail', exact=True).click()
            expect(page.locator('#processing-mode')).to_have_value('full')
            expect(page.locator('[name=render_video]')).to_be_checked()
            expect(page.locator('[name=end]')).to_have_value(str(alias['duration_s']))
            print('Identity browser flows passed: image selection, colour hints, multiple views, profile binding, independent player references and mobile layout.', flush=True)
        finally:
            page.close()
            server.shutdown()
            ws.executor.shutdown(wait=True)
            ws.preview_executor.shutdown(wait=True)
            ws.shot_executor.shutdown(wait=True)
            ws.stroke_executor.shutdown(wait=True)
            ws.short_executor.shutdown(wait=True)
            server.server_close()
            thread.join()


def court_workflow(browser, errors):
    """Real calibration/enrichment/render workflow using an isolated test court."""
    with tempfile.TemporaryDirectory(prefix='courtlab-court-browser-') as temporary:
        directory = Path(temporary)
        (directory / 'tennis_fh').symlink_to(ROOT / 'tennis_fh', target_is_directory=True)
        corners = [[80, 340], [560, 340], [410, 70], [230, 70]]
        matrix = mapping_from_points(corners)['world_to_image']
        video = directory / 'synthetic-court.avi'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (640, 360))
        frames = []
        for fi in range(25):
            image = np.full((360, 640, 3), (65, 100, 65), np.uint8)
            for segment in court_segments():
                a, b = project(segment, matrix).astype(int)
                cv2.line(image, tuple(a), tuple(b), (245, 245, 245), 2)
            feet = project([[-1 + fi * .05, 22]], matrix)[0]
            points = [[0, 0, 0] for _ in HALPE26_NAMES]
            for side, offset in [('left', -3), ('right', 3)]:
                points[HALPE26_NAMES.index(side + '_ankle')] = [float(feet[0] + offset), float(feet[1]), .9]
            frames.append({'frame_index': fi, 'timestamp_s': fi / 10, 'pose': {'keypoints': points},
                           'target': {'bbox_xyxy': [float(feet[0] - 10), float(feet[1] - 60), float(feet[0] + 10), float(feet[1] + 2)]}})
            writer.write(image)
        writer.release()
        server = make_server(directory, 0)
        ws = server.workspace
        profile = ws.create_profile('Synthetic court test')
        imported = ws.add_video(video, profile_id=profile['id'])
        run_id = 'synthetic/court_run'
        run = directory / 'runs' / run_id
        run.mkdir(parents=True)
        raw = {'video': {**imported, 'sha256': sha256_file(video), 'video_id': 'synthetic'}, 'frames': frames,
               'run': {'run_id': 'court_run'}, 'keypoint_schema': {'names': HALPE26_NAMES, 'skeleton': []}}
        (run / 'pose_raw.json').write_text(json.dumps(raw))
        (run / 'qc_report.json').write_text(json.dumps({'target_presence_rate': 1, 'usable_segments': [{'start_frame': 0, 'end_frame': 24}]}))
        (run / 'feedback.json').write_text(json.dumps({'schema_version': 'feedback-0.2.0', 'handedness': 'right', 'camera_view': 'baseline'}))
        ws.data['jobs'].append({'id': 'source', 'kind': 'pose', 'video_id': imported['id'], 'profile_id': profile['id'],
                                'status': 'completed', 'created_at': '2026-12-06T00:00:00Z', 'result_run': run_id, 'recorded_on': '2026-12-06', 'title': 'Synthetic court test'})
        ws.save()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://localhost:{server.server_port}'
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        page.on('pageerror', lambda error: errors.append(str(error)))
        try:
            page.goto(base + '/#report=synthetic%2Fcourt_run')
            page.locator('[data-action=calibrate]:visible').first.click()
            canvas = page.locator('#calibration-canvas')
            page.wait_for_function('() => document.querySelector("#calibration-canvas").width === 640')
            bounds = canvas.bounding_box()
            for x, y in corners:
                canvas.click(position={'x': x / 640 * bounds['width'], 'y': y / 360 * bounds['height']})
            expect(page.locator('#calibration-count')).to_contain_text('Four points marked')
            page.get_by_role('button', name='Apply & rebuild video', exact=True).click()
            expect(page.locator('#court-movement .court-map')).to_be_visible(timeout=30000)
            page.locator('#report-details > summary').click()
            expect(page.locator('.spatial-section')).to_be_visible()
            expect(page.locator('.spatial-section .court-map')).to_be_visible()
            expect(page.locator('.travel-stats')).not_to_contain_text('N/A')
            page.wait_for_function('() => document.querySelector("#report-video").readyState >= 1')
            expect(page.locator('#report-video')).to_have_attribute('src', re.compile('/media/|enhanced-artifact'))
            page.locator('#frame-scrubber').fill('10')
            page.locator('#frame-scrubber').dispatch_event('input')
            page.wait_for_function('() => document.querySelector("#report-video").currentTime > .8')
            with page.expect_download() as download:
                page.get_by_role('link', name='Download enhanced video').click()
            assert Path(download.value.path()).stat().st_size > 1000
            page.set_viewport_size({'width': 390, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            # Deterministic candidate fixture tests review UI, not ball detection.
            enhanced = ws.enhancement_directory(run_id)
            spatial = json.loads((enhanced / 'spatial_analysis.json').read_text())
            spatial['hits']['candidate_count'] = 1
            spatial['hits']['candidates'] = [{'time': .3, 'frame_interval': [2, 4], 'time_interval_s': [.2, .4]}]
            (enhanced / 'spatial_analysis.json').write_text(json.dumps(spatial))
            page.reload()
            page.locator('#report-details > summary').click()
            page.get_by_role('button', name='Confirm hit', exact=True).click()
            expect(page.locator('.hit-review')).to_contain_text('Confirmed by you: 1.')
            page.get_by_role('button', name='Reject candidate', exact=True).click()
            expect(page.locator('.hit-review')).to_contain_text('Confirmed by you: 0.')
            page.reload()
            page.locator('#report-details > summary').click()
            expect(page.locator('.hit-review')).to_contain_text('Confirmed by you: 0.')
            assert ws.data['hit_reviews'][run_id]['2:4'] == 'rejected'
            print('Court browser flows passed: four-point calibration, queued enrichment, perspective overlay, mapped travel, playback/scrubbing, video download, mobile layout and persistent contact review.', flush=True)
            shot_workflow(page, ws, run_id, enhanced / 'spatial_overlay.mp4')
        finally:
            page.close()
            server.shutdown()
            ws.executor.shutdown(wait=True)
            ws.preview_executor.shutdown(wait=True)
            ws.shot_executor.shutdown(wait=True)
            ws.stroke_executor.shutdown(wait=True)
            ws.short_executor.shutdown(wait=True)
            server.server_close()
            thread.join()


def shot_workflow(page, ws, run_id, video):
    """Isolated outcome fixtures exercise the UI, not model accuracy."""
    model = ws.root / 'fixture-ball.onnx'
    model.touch()
    ws.ball_model = lambda: model
    source = next(job for job in ws.data['jobs'] if job['id'] == 'source')
    source['player_selection'] = {'references': [{'frame_index': 0}]}
    ws.save()
    raw_path = ws.root / 'runs' / run_id / 'pose_raw.json'
    raw_before = raw_path.read_bytes()
    def complete(job, source_video):
        output = ws.directory / 'shot_reviews' / job['id']
        output.mkdir(parents=True)
        shutil.copyfile(video, output / 'tracked_rally.mp4')
        events = [{**context_for_event([], t), 'id': key, 'time': t, 'frame': round(t * 10),
                   'actor': 'selected', 'status': 'candidate' if outcome != 'unknown' else 'unknown',
                   'suggested_outcome': outcome, 'title': title, 'evidence': ['Synthetic UI fixture'],
                   'ambiguity': 'Outcome requires replay review.'}
                  for key, t, outcome, title in [('wide', .4, 'wide', 'Possible wide shot'), ('unclear', .8, 'unknown', 'Unclear ending')]]
        result = {'start_s': job['start'], 'end_s': job['end'], 'fps': 10,
                  'frames': [], 'events': events, 'contacts': [
                      {'frame': 4, 'time': .4, 'actor': 'target', 'point': [100, 100]},
                      {'frame': 8, 'time': .8, 'actor': 'target', 'point': [200, 100]}],
                  'coverage': {'ball_frames': 10, 'source_frames': 25,
                  'opponent_samples': 8, 'player_samples': 10}, 'artifacts': {'video': 'tracked_rally.mp4'},
                  'observations_scope': 'Synthetic fixture for workflow only.',
                  'outcome_scope': 'Candidates need review.', 'cause_scope': 'Cause is not established.'}
        (output / 'shot_analysis.json').write_text(json.dumps(result))
        with ws.lock:
            ws.data.setdefault('shot_analyses', {}).setdefault(run_id, []).append(
                {'id': job['id'], 'start_s': job['start'], 'end_s': job['end']})
            ws.update_job(job['id'], status='completed', result_run=run_id, message='Rally review ready')
    ws.execute_job = complete
    page.reload()
    page.locator('#rally-review > summary').click()
    page.get_by_role('button', name='Analyse this rally', exact=True).click()
    expect(page.locator('.shot-event')).to_have_count(2, timeout=15000)
    wide, unknown = page.locator('[data-shot-event=wide]'), page.locator('[data-shot-event=unclear]')
    expect(unknown.get_by_role('button', name='Confirm outcome', exact=True)).to_be_disabled()
    wide.get_by_role('button', name='Confirm outcome', exact=True).click()
    expect(page.locator('.shot-review-section')).to_contain_text('1 selected-player missed-shot outcomes confirmed by you')
    page.locator('[data-shot-event=wide]').get_by_role('button', name='Reject candidate', exact=True).click()
    expect(page.locator('.shot-review-section')).to_contain_text('0 selected-player missed-shot outcomes confirmed by you')
    unknown.locator('.shot-outcome-choice').select_option('in_play')
    expect(unknown.get_by_role('button', name='Confirm outcome', exact=True)).to_be_enabled()
    page.wait_for_function('() => document.querySelector("#report-video").readyState >= 1')
    page.evaluate('document.querySelector("#report-video").currentTime = .5')
    page.locator('.manual-shot summary').click()
    page.locator('#manual-shot-form [name=outcome]').select_option('net')
    page.locator('#manual-shot-form [name=note]').fill('Visible net hit - UI fixture')
    page.get_by_role('button', name='Mark at current playback time', exact=True).click()
    expect(page.locator('.shot-review-section')).to_contain_text('1 selected-player missed-shot outcomes confirmed by you')
    page.locator('.manual-shot summary').click()
    page.locator('#manual-shot-form [name=outcome]').select_option('long')
    page.locator('#manual-shot-form [name=actor]').select_option('opponent')
    page.get_by_role('button', name='Mark at current playback time', exact=True).click()
    expect(page.locator('.shot-event')).to_have_count(4)
    expect(page.locator('.shot-review-section')).to_contain_text('1 selected-player missed-shot outcomes confirmed by you')
    page.reload()
    page.locator('#rally-review > summary').click()
    expect(page.locator('.shot-review-section')).to_contain_text('Visible net hit - UI fixture')
    with page.expect_download() as download:
        page.get_by_role('link', name='Download reviewed report', exact=True).click()
    data = json.loads(Path(download.value.path()).read_text())
    assert data['reviewed_counts']['net'] == 1 and data['reviewed_counts']['long'] == 0
    assert data['events'][0]['cause_status'] == 'not_established'
    with page.expect_download() as download:
        page.get_by_role('link', name='Download tracked rally', exact=True).click()
    assert Path(download.value.path()).stat().st_size > 1000
    expect(page.locator('.stroke-count')).to_have_count(4)
    page.locator('.stroke-review > summary').click()
    stroke = page.locator('[data-stroke=stroke_4].stroke-event')
    expect(stroke.get_by_role('button', name='Confirm stroke', exact=True)).to_be_disabled()
    stroke.locator('.stroke-choice').select_option('forehand')
    stroke.get_by_role('button', name='Confirm stroke', exact=True).click()
    expect(page.locator('[data-stroke-type=forehand]')).to_contain_text('1 confirmed by you')
    page.locator('.stroke-review > summary').click()
    stroke.locator('.stroke-choice').select_option('backhand')
    stroke.get_by_role('button', name='Confirm stroke', exact=True).click()
    expect(page.locator('[data-stroke-type=forehand] p')).to_have_count(0)
    expect(page.locator('[data-stroke-type=backhand]')).to_contain_text('1 confirmed by you')
    page.locator('.stroke-review > summary').click()
    stroke.get_by_role('button', name='Exclude contact', exact=True).click()
    expect(page.locator('[data-stroke-type=backhand] p')).to_have_count(0)
    page.wait_for_function('() => document.querySelector("#report-video").readyState >= 1')
    page.evaluate('document.querySelector("#report-video").currentTime = 1.6')
    page.wait_for_function('() => document.querySelector("#report-video").currentTime > 1.5')
    page.locator('.manual-stroke > summary').click()
    page.locator('#manual-stroke-form [name=stroke_type]').select_option('volley')
    page.get_by_role('button', name="Mark selected player's stroke here", exact=True).click()
    expect(page.locator('[data-stroke-type=volley]')).to_contain_text('1 confirmed by you')
    page.locator('.stroke-review > summary').click()
    manual = page.locator('.stroke-event[data-stroke^=manual_stroke_]')
    manual.locator('.stroke-choice').select_option('smash')
    manual.get_by_role('button', name='Confirm stroke', exact=True).click()
    expect(page.locator('[data-stroke-type=volley] p')).to_have_count(0)
    expect(page.locator('[data-stroke-type=smash]')).to_contain_text('1 confirmed by you')
    page.reload()
    page.locator('#rally-review > summary').click()
    expect(page.locator('[data-stroke-type=smash]')).to_contain_text('1 confirmed by you')
    with page.expect_download() as download:
        page.get_by_role('link', name='Download reviewed report', exact=True).click()
    data = json.loads(Path(download.value.path()).read_text())
    assert data['stroke_analysis']['reviewed_counts'] == {'forehand': 0, 'backhand': 0, 'volley': 0, 'smash': 1}
    with page.expect_download() as download:
        page.get_by_role('link', name='Download report', exact=True).click()
    exported = json.loads(Path(download.value.path()).read_text())
    assert exported['shot_analysis']['stroke_analysis']['reviewed_counts'] == data['stroke_analysis']['reviewed_counts']
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert raw_path.read_bytes() == raw_before
    print('Shot-review browser flows passed: rally job, unknown outcome guard, confirmation/rejection, manual selected/opponent labels, scoped counts, persistence, report/video downloads and mobile layout.', flush=True)
    print('Stroke browser flows passed: four categories, unknown guard, correction without double counting, exclusion, manual volley/smash labels, persistence and exported counts.', flush=True)


def verify_automatic_overview(page, base, run, screenshots):
    from urllib.parse import quote
    page.goto(base + '/#report=' + quote(run, safe=''))
    page.wait_for_function('() => Boolean(report?.stroke_overview?.id)', timeout=60000)
    expect(page.locator('#report-shot-counts .stroke-count')).to_have_count(4)
    expect(page.get_by_role('button', name='Calculate shot counts', exact=True)).to_have_count(0)
    data = page.request.get(base + '/api/stroke-analysis?run=' + quote(run, safe='')).json()
    for kind, count in data['stroke_analysis']['estimated_counts'].items():
        expect(page.locator(f'#report-shot-counts [data-stroke-type={kind}] > strong')).to_have_text(str(count))
    page.locator('#report-shot-counts').screenshot(path=str(screenshots / 'automatic-shot-counts.png'))
    page.screenshot(path=str(screenshots / 'report-redesign.png'), full_page=True)
    assert not page.locator('#report-details').evaluate('el => el.open')
    assert not page.locator('.analysis-notes').evaluate('el => el.open')
    page.locator('.report-nav [data-section=practice-plan]').click()
    expect(page.locator('#practice-plan .practice-card').first).to_be_visible()
    page.locator('.report-nav [data-section=report-details]').click()
    assert page.locator('#report-details').evaluate('el => el.open')
    page.locator('#report-details > summary').click()
    with page.expect_download() as download:
        page.get_by_role('link', name='Download report', exact=True).click()
    exported = json.loads(Path(download.value.path()).read_text())
    assert exported['stroke_overview']['stroke_analysis']['estimated_counts'] == data['stroke_analysis']['estimated_counts']
    page.get_by_role('button', name='Review shot counts', exact=True).click()
    expect(page.locator('#overview-stroke-counts .stroke-event').first).to_be_visible()
    page.locator('#overview-stroke-counts [data-action=seek]').first.click()
    page.emulate_media(media='print')
    expect(page.locator('#report-shot-counts')).to_be_visible()
    page.emulate_media(media='screen')
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.evaluate('scrollTo(0, 0)')
    page.screenshot(path=str(screenshots / 'report-redesign-mobile.png'))
    page.reload()
    page.wait_for_function('() => Boolean(report?.stroke_overview?.id)')
    again = page.request.get(base + '/api/stroke-analysis?run=' + quote(run, safe='')).json()
    assert again['id'] == data['id']
    print('Automatic overview passed: report-triggered analysis, four numeric counts, evidence playback, print, export, mobile and cached reopen.', flush=True)
    print(json.dumps({'counts': data['stroke_analysis']['estimated_counts'], 'coverage': data['coverage'], 'elapsed_s': data['elapsed_s']}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://localhost:8765')
    parser.add_argument('--court-run', help='Saved source-video report to check continuous court playback')
    parser.add_argument('--court-times', type=float, nargs='+', default=[0, 10, 35, 85])
    parser.add_argument('--shot-run', help='Completed real rally to check saved results and overlays')
    parser.add_argument('--shots-only', action='store_true', help='Run only the isolated shot-review UI flow')
    parser.add_argument('--overview-run', help='Check automatic counting on a saved selected-player report')
    args = parser.parse_args()
    errors = []
    screenshots = ROOT / '.dashboard'
    screenshots.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=shutil.which('google-chrome') or shutil.which('chromium'),
                                              headless=True, args=['--no-sandbox'])
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        page.on('pageerror', lambda error: errors.append(str(error)))
        if args.overview_run:
            verify_automatic_overview(page, args.url, args.overview_run, screenshots)
            page.close()
            browser.close()
            assert not errors, errors
            return
        if args.shots_only:
            page.close()
            court_workflow(browser, errors)
            browser.close()
            assert not errors, errors
            print(json.dumps({'javascript_errors': errors}))
            return
        response = page.goto(args.url)
        assert response.status == 200
        expect(page.locator('h1')).to_contain_text('See your game.')
        expect(page.locator('.sidebar')).to_have_count(0)
        page.screenshot(path=str(screenshots / 'upload.png'), full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.set_viewport_size({'width': 390, 'height': 844})
        page.screenshot(path=str(screenshots / 'upload-mobile.png'), full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.set_viewport_size({'width': 1440, 'height': 1000})
        page.get_by_role('button', name='View sample report', exact=True).click()
        verify_report(page)
        page.screenshot(path=str(screenshots / 'feedback.png'), full_page=True)
        page.set_viewport_size({'width': 390, 'height': 844})
        page.screenshot(path=str(screenshots / 'feedback-mobile.png'), full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        current_state = page.request.get(args.url + '/api/state').json()
        latest = next((job for job in current_state['jobs'] if job.get('result_run') and job.get('kind') == 'pose' and job['status'] == 'completed'), None)
        if latest:
            from urllib.parse import quote
            page.set_viewport_size({'width': 1440, 'height': 1100})
            page.goto(args.url + '/#report=' + quote(latest['result_run'], safe=''))
            expect(page.locator('.report-header p')).to_contain_text(latest['title'])
            expect(page.locator('.priority-item').first).to_be_visible()
            refreshed = page.request.get(args.url + '/api/feedback?id=' + quote(latest['result_run'], safe='')).json()
            assert refreshed['schema_version'] == 'feedback-0.6.2'
            assert refreshed['coaching']['priorities']
            assert refreshed['coaching']['tactical_style']['value'] is None
            expect(page.locator('.rating-card')).to_have_count(len(refreshed['ratings']['categories']))
            if refreshed.get('broadcast'):
                expect(page.locator('.broadcast-panel .court-map')).to_be_visible()
                expect(page.locator('.summary-panel')).not_to_contain_text('Re-record')
                expect(page.locator('.summary-panel')).to_contain_text('Selected player in court views')
                assert refreshed['player_tracking']['court_coverage'] == refreshed['summary']['court_presence']
                expect(page.locator('.moments-panel')).to_contain_text('Widest observed court position')
                run_detail = page.request.get(args.url + '/api/run?id=' + quote(latest['result_run'], safe='')).json()
                measured = next(sample for sample in run_detail['samples'] if sample.get('court') and (sample.get('target') or {}).get('court_position'))
                page.wait_for_function('() => document.querySelector("#report-video").readyState >= 1')
                page.evaluate('(time) => { const video = document.querySelector("#report-video"); video.currentTime = time; video.dispatchEvent(new Event("timeupdate")); }', measured['time'])
                page.wait_for_function('() => { const c = document.querySelector("#pose-canvas"); return c.getContext("2d").getImageData(0, 0, c.width, c.height).data.some((v, i) => i % 4 === 3 && v > 0); }')
                page.evaluate('scrollTo(0, document.querySelector(".broadcast-panel").offsetTop - 25)')
                page.screenshot(path=str(screenshots / 'broadcast-current.png'))
                page.set_viewport_size({'width': 390, 'height': 844})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                page.screenshot(path=str(screenshots / 'broadcast-current-mobile.png'))
                page.set_viewport_size({'width': 1440, 'height': 1100})
            if refreshed.get('spatial'):
                page.locator('#report-details > summary').click()
                expect(page.locator('.spatial-section')).to_be_visible()
                page.wait_for_function('() => document.querySelector("#report-video").readyState >= 1')
                page.evaluate('scrollTo(0, document.querySelector(".spatial-section").offsetTop - 25)')
                page.screenshot(path=str(screenshots / 'court-current.png'))
                page.set_viewport_size({'width': 390, 'height': 844})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                page.screenshot(path=str(screenshots / 'court-current-mobile.png'))
                page.set_viewport_size({'width': 1440, 'height': 1100})
            page.evaluate('scrollTo(0, document.querySelector("#practice-plan").offsetTop - 25)')
            page.screenshot(path=str(screenshots / 'decisions-current.png'))
            print('Existing uploaded analysis refreshed to decision feedback without rerunning inference.', flush=True)
        if args.court_run:
            from urllib.parse import quote
            page.goto(args.url + '/#report=' + quote(args.court_run, safe=''))
            expect(page.locator('#court-zones-toggle')).to_be_checked()
            page.wait_for_function('() => document.querySelector("#report-video")?.readyState >= 2')
            for time in args.court_times:
                page.evaluate('(t) => { const v = document.querySelector("#report-video"); v.pause(); v.currentTime = t; }', time)
                page.wait_for_function('(t) => { const c = document.querySelector("#pose-canvas"); return c.dataset.courtMapped === "true" && Math.abs(Number(c.dataset.courtTime) - t) < .13; }', arg=time, timeout=20000)
            page.locator('#report-stage').screenshot(path=str(screenshots / 'continuous-court.png'))
            page.locator('#court-zone-side').select_option('far')
            expect(page.locator('#court-overlay-status')).to_contain_text('Far court half')
            page.locator('#court-zones-toggle').uncheck()
            expect(page.locator('#court-overlay-status')).to_have_text('Court zones off')
            page.locator('#court-zones-toggle').check()
            expect(page.locator('#court-overlay-status')).to_contain_text('Far court half')
            page.locator('#court-zone-side').select_option('auto')
            page.evaluate('document.querySelector("#report-video").play()')
            previous_time = args.court_times[-1]
            page.wait_for_function('(t) => Number(document.querySelector("#pose-canvas").dataset.courtTime) > t + 1.3 && document.querySelector("#pose-canvas").dataset.courtMapped === "true"', arg=previous_time, timeout=15000)
            page.evaluate('document.querySelector("#report-video").pause()')
            page.get_by_role('button', name='Fullscreen', exact=True).click()
            page.wait_for_function('() => document.fullscreenElement?.id === "report-stage"')
            page.evaluate('document.exitFullscreen()')
            page.set_viewport_size({'width': 390, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            print('Continuous court playback passed: mapped seeks, sample gaps, independent floor graphics, side selection, toggle, playback, fullscreen and mobile layout.', flush=True)
        if args.shot_run:
            from urllib.parse import quote
            page.set_viewport_size({'width': 1440, 'height': 1000})
            page.goto(args.url + '/#report=' + quote(args.shot_run, safe=''))
            page.locator('#rally-review > summary').click()
            expect(page.locator('.shot-summary')).to_be_visible()
            expect(page.locator('.stroke-count')).to_have_count(4)
            assert page.evaluate('Boolean(document.querySelector("#report-stage").compareDocumentPosition(document.querySelector("#report-shot-counts")) & Node.DOCUMENT_POSITION_FOLLOWING)')
            data = page.request.get(args.url + '/api/shot-analysis?run=' + quote(args.shot_run, safe='')).json()
            assert data and data['coverage']['ball_frames'] > 0
            page.wait_for_function('() => !strokeJob', timeout=60000)
            overview = page.request.get(args.url + '/api/stroke-analysis?run=' + quote(args.shot_run, safe='')).json()
            for kind, count in (overview or data)['stroke_analysis']['estimated_counts'].items():
                expect(page.locator(f'#report-shot-counts [data-stroke-type={kind}] > strong')).to_have_text(str(count))
            page.locator('#report-shot-counts').screenshot(path=str(screenshots / 'report-shot-counts.png'))
            page.emulate_media(media='print')
            expect(page.locator('#report-shot-counts')).to_be_visible()
            page.emulate_media(media='screen')
            page.wait_for_function('() => document.querySelector("#report-video").readyState >= 2')
            observed = next(row for row in data['frames'][5:] if row.get('ball') and row.get('target') and row.get('opponent'))
            page.locator('#court-zones-toggle').uncheck()
            page.evaluate('(t) => { const v = document.querySelector("#report-video"); v.pause(); v.currentTime = t; }', observed['time'])
            ball = observed['ball']
            page.wait_for_function('([x,y]) => { const c = document.querySelector("#pose-canvas"); const d = c.getContext("2d").getImageData(Math.floor(x)-6, Math.floor(y)-6, 13, 13).data; return d.some((v,i) => i%4===0 && v>230 && d[i+1]>170 && d[i+2]<100 && d[i+3]>150); }', arg=[ball['x'], ball['y']])
            page.locator('#report-stage').screenshot(path=str(screenshots / 'shot-tracking.png'))
            page.locator('#shot-tracking-toggle').uncheck()
            page.wait_for_function('([x,y]) => { const c = document.querySelector("#pose-canvas"); const d = c.getContext("2d").getImageData(Math.floor(x)-6, Math.floor(y)-6, 13, 13).data; return !d.some((v,i) => i%4===0 && v>230 && d[i+1]>170 && d[i+2]<100 && d[i+3]>150); }', arg=[ball['x'], ball['y']])
            page.locator('#shot-tracking-toggle').check()
            page.locator('#shot-review').scroll_into_view_if_needed()
            page.screenshot(path=str(screenshots / 'shot-feedback.png'))
            with page.expect_download() as download:
                page.get_by_role('link', name='Download tracked rally', exact=True).click()
            assert Path(download.value.path()).stat().st_size > 1000
            page.set_viewport_size({'width': 390, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            print('Real saved rally passed: accepted ball + both player overlays, toggle, downloaded tracked video, saved feedback and mobile layout.', flush=True)
        page.close()
        workflow(browser, errors)
        identity_workflow(browser, errors)
        court_workflow(browser, errors)
        browser.close()
    assert not errors, errors
    print(json.dumps({'javascript_errors': errors, 'screenshots': ['upload.png', 'feedback.png', 'upload-mobile.png', 'feedback-mobile.png']}))


if __name__ == '__main__':
    main()
