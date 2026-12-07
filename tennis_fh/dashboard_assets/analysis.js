'use strict';

const shotOutcomeNames = {unknown: 'Unclear / unknown', net: 'Into the net', wide: 'Wide', long: 'Long', unreturned: 'Ball not returned', in_play: 'Continued in play'};
const strokeNames = {forehand: 'Forehand', backhand: 'Backhand', volley: 'Volley', smash: 'Smash'};

function strokeOptions(value = 'unknown') {
  return `<option value="unknown" ${value === 'unknown' ? 'selected' : ''}>Unclassified</option>${Object.entries(strokeNames).map(([key, name]) => `<option value="${key}" ${key === value ? 'selected' : ''}>${name}</option>`).join('')}`;
}

function renderReportShotCounts(analysis) {
  analysis = report?.stroke_overview || analysis;
  const data = analysis?.stroke_analysis;
  const automatic = Boolean(report?.stroke_overview);
  const job = strokeJob || report?.stroke_job;
  const pending = job && ['queued', 'running'].includes(job.status);
  return `<section class="panel report-shot-counts" id="report-shot-counts" aria-labelledby="shot-counts-title"><div class="section-header"><div><div class="eyebrow">YOUR SELECTED PLAYER</div><h2 id="shot-counts-title">Shot counts</h2><p>${data ? `${automatic ? 'Automatic overview' : 'Analysed rally'}: ${seconds(analysis.start_s)}–${seconds(analysis.end_s)} · ${automatic ? 'Movement overview' : 'Rally breakdown'}` : pending ? 'Recognising strokes automatically from the selected player’s movement…' : 'Automatic stroke estimates need the source video and a confirmed player.'}</p></div><span class="badge">${pending ? 'ANALYSING SHOTS' : data ? 'ESTIMATED SHOTS' : 'SOURCE REQUIRED'}</span></div>
    <div class="stroke-grid">${Object.entries(strokeNames).map(([kind, name]) => `<div class="stroke-count" data-stroke-type="${kind}"><h3>${name}${kind === 'smash' ? 'es' : 's'}</h3><strong>${data ? data.estimated_counts[kind] : pending ? '<span class="spinner" aria-label="Processing"></span>' : '—'}</strong><span>${data ? 'shots' : pending ? 'recognising strokes' : 'source required'}</span>${data?.reviewed_counts[kind] ? `<p><b>${data.reviewed_counts[kind]}</b> confirmed by you</p>` : ''}</div>`).join('')}</div>
    <p class="measurement-note count-scope">${data ? `${automatic ? seconds(analysis.coverage.continuous_seconds) + ' tracked movement' : 'Selected rally'} · ${data.unclassified_candidates ? data.unclassified_candidates + ' to classify' : '4 shot types'} · one category per shot` : pending ? 'Your shot breakdown will appear here automatically.' : job && ['failed', 'interrupted', 'cancelled'].includes(job.status) ? esc(job.message) : 'Add the original video to recognise shot types.'}</p>
    <div class="report-stroke-actions">${data ? button('Review shot counts', 'show-stroke-review', 'eye', 'small') : !pending && detail.source_video_id ? button('Retry automatic shot analysis', 'retry-stroke-scan', 'activity', 'small') : ''}<span id="report-stroke-status" role="status">${pending ? esc(job.message) : ''}</span></div>
    ${automatic ? `<details class="automatic-stroke-evidence"><summary>Stroke evidence and corrections</summary>${renderStrokeCounts(analysis)}</details>` : ''}</section>`;
}

function renderStrokeCounts(analysis) {
  const data = analysis?.stroke_analysis;
  if (!data) return '';
  return `<section class="stroke-analysis" id="${report?.stroke_overview?.id === analysis.id ? 'overview-stroke-counts' : 'stroke-counts'}"><div class="eyebrow">CHECK THE FOUR SHOT TYPES</div><h3>Review forehands, backhands, volleys and smashes.</h3>
    <p><strong>${data.unclassified_candidates} proposed contacts still unclassified.</strong> Forehand/backhand counts mean groundstrokes; volleys from either side are grouped under volley. Serves are outside these four categories. The four counts at the top of this report update with your reviews.</p>
    <details class="stroke-review"><summary>Review ${data.strokes.length} proposed or marked shots</summary><p>${analysis.schema_version?.startsWith('stroke-scan') ? 'These estimates use continuous arm movements, preparation side and the selected playing hand.' : 'These estimates use visible ball/court cues and the selected playing hand.'} Review the replay before treating them as shot totals.</p>
      ${data.strokes.map(stroke => `<article class="stroke-event" data-stroke="${esc(stroke.id)}" data-stroke-job="${esc(analysis.id)}"><div class="feedback-heading"><h4>${esc(strokeNames[stroke.review_status === 'confirmed' ? stroke.reviewed_type : stroke.suggested_type] || 'Unclassified shot')}</h4><span class="badge">${stroke.review_status === 'confirmed' ? 'CONFIRMED BY YOU' : stroke.review_status === 'rejected' ? 'EXCLUDED' : stroke.suggested_type === 'unknown' ? 'UNCLASSIFIED' : 'ESTIMATE'}</span></div>${evidenceLinks([{time: stroke.time, label: 'Review this stroke'}])}<p>${esc(stroke.reason)}</p><details><summary>Evidence for this estimate</summary><ul>${stroke.evidence.map(text => `<li>${esc(text)}</li>`).join('')}</ul></details>${stroke.review_note ? `<p>Your note: ${esc(stroke.review_note)}</p>` : ''}
        <label class="field">Shot type<select class="stroke-choice">${strokeOptions(stroke.reviewed_type || stroke.suggested_type)}</select></label><div class="shot-actions">${button('Confirm stroke', 'review-stroke', 'check', 'small', `data-stroke="${esc(stroke.id)}" data-status="confirmed" ${(stroke.reviewed_type || stroke.suggested_type) === 'unknown' ? 'disabled' : ''}`)}${button('Exclude contact', 'review-stroke', '', 'small', `data-stroke="${esc(stroke.id)}" data-status="rejected"`)}${button('Reset stroke review', 'review-stroke', '', 'small', `data-stroke="${esc(stroke.id)}" data-status="unreviewed"`)}</div></article>`).join('') || '<p>No selected-player contact candidates were found. That does not establish that no strokes were played.</p>'}
    </details><details class="manual-stroke"><summary>Mark a stroke the tracker missed</summary><p>Pause at the selected player's shot inside this analysed rally. A shot already on a card should be corrected there to prevent double counting.</p><form id="manual-stroke-form" data-stroke-job="${esc(analysis.id)}"><label class="field">Shot type<select name="stroke_type" required><option value="" disabled selected>Choose one of the four shots</option>${Object.entries(strokeNames).map(([kind, name]) => `<option value="${kind}">${name}</option>`).join('')}</select></label><label class="field">Your observation (optional)<input class="input" name="note" maxlength="1000"></label><button class="button primary" type="submit">Mark selected player's stroke here</button></form></details>
    <details class="stroke-limits"><summary>Counting scope and method</summary><p>${esc(data.scope)}</p><p>${esc(data.method)}</p><p>Initial estimates stay separate from your confirmed counts. Excluding a false contact or serve removes it from reviewed totals without changing the original estimate.</p></details></section>`;
}

function renderShotReview(analysis) {
  if (!detail.source_video_id) return '';
  const ready = state.system.ball_tracker;
  const counts = analysis?.reviewed_counts || {};
  const misses = ['net', 'wide', 'long', 'unreturned'].reduce((sum, key) => sum + (counts[key] || 0), 0);
  return `<section class="panel shot-review-section" id="shot-review"><div class="section-header"><div><div class="eyebrow">BALL + OPPONENT CONTEXT</div><h2>Review the shots that need a second look.</h2><p>One player’s feedback, with the incoming ball and opposing player’s position for context.</p></div><span class="badge">OUTCOMES NEED REVIEW</span></div>
    <div class="shot-tools"><label>Rally window<select id="shot-duration"><option value="6">6 seconds · recommended</option><option value="12">12 seconds</option><option value="20">20 seconds</option></select></label>${button('Analyse this rally', 'analyse-rally', 'activity', 'primary', ready ? '' : 'disabled')}<span>Includes footage just before the current playback moment.</span></div><p class="measurement-note">Ball tracking checks source frames and takes longer than the fast movement overview. Start with six seconds; completed results and tracked videos stay saved. ${ready ? '' : 'The local ball model needs setup.'}</p><div id="shot-job-status" role="status"></div>
    ${analysis ? `<div class="shot-summary"><strong>${seconds(analysis.start_s)}–${seconds(analysis.end_s)} analysed</strong><span>${analysis.coverage.ball_frames}/${analysis.coverage.source_frames} frames with accepted ball observations</span><span>Opposing player context: ${analysis.coverage.opponent_samples}/${analysis.coverage.player_samples} detector samples</span></div>
      ${report.stroke_overview ? "" : renderStrokeCounts(analysis)}
      <p><strong>${analysis.automatic_miss_candidates} automatic missed-shot candidates · ${misses} selected-player missed-shot outcomes confirmed by you.</strong> These are partial counts for this interval. No confirmed misses does not establish error-free play.</p>
      <div class="shot-counts">${Object.entries(shotOutcomeNames).filter(([key]) => key !== 'unknown').map(([key, name]) => `<span>${esc(name)}: <strong>${counts[key] || 0}</strong> reviewed</span>`).join('')}</div>
      <div class="shot-tools">${button("Jump to analysed rally", "jump-rally", "play", "small")}<label>Saved rally<select id="shot-history">${(report.shot_history || []).map(row => `<option value="${esc(row.id)}" ${row.id === analysis.id ? 'selected' : ''}>${seconds(row.start_s)}–${seconds(row.end_s)}</option>`).join('')}</select></label><label><input id="shot-tracking-toggle" type="checkbox" ${shotOverlayEnabled ? 'checked' : ''}> Show ball + player overlays</label><a class="button small" download="rally-review.json" href="/api/shot-analysis?run=${encodeURIComponent(reportId)}&job=${encodeURIComponent(analysis.id)}">${icon('download')}Download reviewed report</a>${analysis.artifacts.video ? `<a class="button small" href="/api/shot-artifact?job=${encodeURIComponent(analysis.id)}&file=tracked_rally.mp4&download=1">${icon('video')}Download tracked rally</a>` : ''}</div>
      <p class="measurement-note">Yellow: observed ball trail. Green: selected player. Blue: opposing player candidate; their technique is not graded. Dashed boxes interpolate between detections. Overlays appear inside the analysed interval; a missing ball observation is not filled in.</p>
      <div class="shot-events">${analysis.events.map(event => `<article class="shot-event" data-shot-event="${esc(event.id)}"><div class="feedback-heading"><h3>${esc(event.title)}</h3><span class="badge">${event.review_status === 'confirmed' ? 'CONFIRMED BY YOU' : event.review_status === 'rejected' ? 'REJECTED' : event.suggested_outcome === 'unknown' ? 'UNKNOWN' : 'CANDIDATE'}</span></div>${evidenceLinks([{time: event.time, label: 'Review this shot'}])}
        <p class="subtle">Player: ${event.actor === "selected" ? "selected player" : event.actor === "opponent" ? "opponent" : "unclear"}</p><p class="shot-outcome"><strong>Outcome:</strong> ${event.review_status === 'confirmed' ? esc(shotOutcomeNames[event.reviewed_outcome]) + ' · your review' : esc(shotOutcomeNames[event.suggested_outcome]) + ' · unverified'}</p>
        <details><summary>Evidence for the outcome</summary><ul>${event.evidence.map(text => `<li>${esc(text)}</li>`).join('')}</ul><p>${esc(event.ambiguity)}</p></details>
        <h4>Observed movement context</h4><ul>${event.observations.map(text => `<li>${esc(text)}</li>`).join('')}</ul>
        <h4>What might have contributed?</h4>${event.possible_factors.length ? `<ul>${event.possible_factors.map(text => `<li>${esc(text)}</li>`).join('')}</ul>` : '<p>This footage does not establish a contributing movement factor.</p>'}<p class="measurement-note">The cause remains unestablished, including after an outcome is confirmed.</p><p><strong>Practice review:</strong> ${esc(event.practice_cue)}</p>${event.review_note ? `<p><strong>Your note:</strong> ${esc(event.review_note)}</p>` : ''}
        <label class="field">Observed outcome<select class="shot-outcome-choice">${Object.entries(shotOutcomeNames).map(([key, name]) => `<option value="${key}" ${(event.reviewed_outcome || event.suggested_outcome) === key ? 'selected' : ''}>${esc(name)}</option>`).join('')}</select></label>
        <div class="shot-actions">${button('Confirm outcome', 'review-shot', 'check', 'small', `data-event="${esc(event.id)}" data-status="confirmed" ${(event.reviewed_outcome || event.suggested_outcome) === 'unknown' ? 'disabled' : ''}`)}${button('Reject candidate', 'review-shot', '', 'small', `data-event="${esc(event.id)}" data-status="rejected"`)}${button('Reset review', 'review-shot', '', 'small', `data-event="${esc(event.id)}" data-status="unreviewed"`)}</div></article>`).join('')}</div>
      <details class="manual-shot"><summary>Mark an outcome the tracker missed</summary><p>Pause inside this analysed interval. Your label will be recorded as a human observation.</p><form id="manual-shot-form"><label class="field">Outcome<select name="outcome" required><option value="" disabled selected>Choose the observed outcome</option>${Object.entries(shotOutcomeNames).filter(([key]) => key !== 'unknown').map(([key, name]) => `<option value="${key}">${esc(name)}</option>`).join('')}</select></label><label class="field">Player<select name="actor"><option value="selected">Selected player</option><option value="opponent">Opponent</option><option value="unknown">Unclear player</option></select></label><label class="field">Your observation <span class="subtle">(optional)</span><input class="input" name="note" maxlength="1000" placeholder="What is clearly visible in the replay?"></label><button class="button primary" type="submit">Mark at current playback time</button></form></details>
      <details class="shot-limits"><summary>How to read these results</summary><p>${esc(analysis.observations_scope)}</p><p>${esc(analysis.outcome_scope)}</p><p>${esc(analysis.cause_scope)}</p><p>Model responses and tracking coverage are not accuracy percentages. Saved reviews update cards and the reviewed report; the initial tracked video retains its original model observations.</p></details>` : '<p>Analyse a short rally to get tracked playback and shot-outcome candidates. Unclear endings remain unknown; outcomes can be confirmed or corrected in replay.</p>'}
  </section>`;
}

function showShotProgress() {
  const label = document.querySelector('#shot-job-status');
  if (label) label.innerHTML = shotJob ? `<span class="spinner"></span> ${esc(shotJob.message)} ${shotJob.progress ? `<progress value="${shotJob.progress.processed}" max="${shotJob.progress.total}"></progress><span>${seconds(shotJob.progress.elapsed_s)} elapsed${shotJob.progress.eta_s !== null ? ' · about ' + seconds(shotJob.progress.eta_s) + ' remaining' : ''}</span>` : ''}${button('Cancel rally review', 'cancel-shot-review', 'stop', 'small')}` : '';
  document.querySelectorAll('[data-action=analyse-rally], [data-action=calculate-stroke-counts]').forEach(start => { start.disabled = Boolean(shotJob) || !state.system.ball_tracker; });
  const status = document.querySelector('#report-stroke-status');
  if (status) status.textContent = strokeJob?.message || (shotJob ? shotJob.message : '');
}

async function reloadShotReview(identifier = null) {
  const current = reportId;
  const loaded = await api('/api/shot-analysis?run=' + encodeURIComponent(current) + (identifier ? '&job=' + encodeURIComponent(identifier) : ''));
  if (mode !== 'report' || current !== reportId) return;
  report.shot_analysis = loaded;
  if (loaded && !(report.shot_history || []).some(row => row.id === loaded.id)) report.shot_history = [...(report.shot_history || []), {id: loaded.id, start_s: loaded.start_s, end_s: loaded.end_s}];
  document.querySelector('#shot-review').outerHTML = renderShotReview(loaded);
  document.querySelector('#report-shot-counts').outerHTML = renderReportShotCounts(loaded);
  showShotProgress(); drawFrame();
}

async function reloadStrokeOverview() {
  const current = reportId;
  const loaded = await api('/api/stroke-analysis?run=' + encodeURIComponent(current));
  if (mode !== 'report' || current !== reportId) return;
  report.stroke_overview = loaded;
  document.querySelector('#report-shot-counts').outerHTML = renderReportShotCounts(report.shot_analysis);
  const section = document.querySelector('#shot-review');
  if (section) section.outerHTML = renderShotReview(report.shot_analysis);
  showShotProgress();
}

async function startShotReview() {
  const video = document.querySelector('#report-video');
  const time = (video?.currentTime || 0) + videoStart();
  const duration = Number(document.querySelector('#shot-duration').value);
  const stop = Math.min(report.video.duration_s, Math.max(duration, time + duration * 2 / 3));
  const start = Math.max(0, stop - duration);
  shotJob = await api('/api/shot-analysis', {run: reportId, start, end: stop, render_video: true});
  showShotProgress();
}

function drawShotEvidence(ctx, time) {
  const analysis = report.shot_analysis;
  if (!shotOverlayEnabled || !analysis || time < analysis.start_s || time >= analysis.end_s) return;
  const frames = analysis.frames;
  let low = 0, high = frames.length;
  while (low < high) { const middle = (low + high) >> 1; if (frames[middle].time < time) low = middle + 1; else high = middle; }
  const index = Math.min(frames.length - 1, low && (low === frames.length || time - frames[low - 1].time < frames[low].time - time) ? low - 1 : low);
  const row = frames[index];
  if (!row || Math.abs(row.time - time) > 1.5 / analysis.fps) return;
  ctx.save();
  for (const [key, color, label] of [['target', '#74ed8e', 'Selected player'], ['opponent', '#69b5ff', 'Opponent context']]) {
    const actor = row[key]; if (!actor) continue;
    const [x0, y0, x1, y1] = actor.box;
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2;
    ctx.setLineDash(actor.origin === 'detected' ? [] : [5, 4]);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([]);
    ctx.font = `bold ${Math.max(10, ctx.canvas.width / 65)}px sans-serif`;
    ctx.fillText(label, x0, Math.max(28, y0 - 5));
  }
  if (row.ball) {
    const trail = [];
    for (let i = index; i >= Math.max(0, index - 7); i--) {
      if (!frames[i].ball || frames[i].ball.segment !== row.ball.segment) break;
      trail.unshift(frames[i].ball);
    }
    ctx.strokeStyle = '#ffdf38'; ctx.lineWidth = 2; ctx.beginPath();
    trail.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.stroke();
    ctx.beginPath(); ctx.arc(row.ball.x, row.ball.y, 4, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.restore();
  return row;
}

const paths = {
  upload: '<path d="M12 16V3m-5 5 5-5 5 5M4 15v5a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-5"/>',
  play: '<path d="m8 4 12 8-12 8z"/>',
  pause: '<path d="M8 4v16M16 4v16"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  video: '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="m10 9 5 3-5 3z"/>',
  person: '<circle cx="12" cy="5" r="2"/><path d="m5 10 7-2 7 2M12 8v7m-5 6 5-6 5 6"/>',
  activity: '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
  eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  lock: '<rect x="4" y="10" width="16" height="11" rx="2"/><path d="M8 10V6a4 4 0 0 1 8 0v4M12 14v3"/>',
  spark: '<path d="m12 2 2.7 7.3L22 12l-7.3 2.7L12 22l-2.7-7.3L2 12l7.3-2.7z"/>',
  file: '<path d="M14 2H5v20h14V7zM14 2v6h5M8 12h8M8 16h8"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7h.01"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="1"/>',
};
const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${paths[name] || paths.activity}</svg>`;
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const seconds = value => { const n = Number(value) || 0; return `${Math.floor(n / 60)}:${Math.floor(n % 60).toString().padStart(2, '0')}`; };
const pct = value => `${Math.round((value || 0) * 100)}%`;
const button = (text, action, ico = '', classes = '', extra = '') => `<button type="button" class="button ${classes}" data-action="${action}" ${extra}>${ico ? icon(ico) : ''}${text}</button>`;
const content = document.querySelector('#content');
let state = null;
let selected = null;
let mode = 'upload';
let activeJob = null;
let report = null;
let detail = null;
let reportId = null;
let frameIndex = 0;
let playbackTimer = null;
let busy = false;
let polling = false;
let toastTimer = null;
let enhancementJob = null;
let calibration = null;
let playerPreview = null;
let playerPreviewJob = null;
let chosenPlayer = null;
let manualPlayerBox = null;
let drawPlayerBox = false;
let appendPlayerView = false;
let playerSelectionDirty = true;
let clothingDescription = '';
let planRequest = 0;
let matchUpdateJob = null;
let courtOverlay = null;
let shotJob = null;
let strokeJob = null;
let shotOverlayEnabled = true;
let activeProfileId = localStorage.getItem('courtlab-profile-id') || '';

function playerProfile() {
  return (state?.profiles || []).find(profile => profile.id === activeProfileId) || null;
}

function selectProfile(identifier) {
  activeProfileId = identifier;
  if (identifier) localStorage.setItem('courtlab-profile-id', identifier);
  else localStorage.removeItem('courtlab-profile-id');
}

function restoreProfile() {
  if (!playerProfile()) selectProfile(state.profiles?.length === 1 ? state.profiles[0].id : '');
}

function profileDialog() {
  if (busy) return;
  const dialog = document.querySelector('#profile-dialog');
  dialog.innerHTML = `<form id="profile-form"><div class="eyebrow">YOUR PLAYER'S LONG-TERM HOME</div><h2 id="profile-dialog-title">Create a player profile.</h2><p>Keep their videos and analyses together as they keep playing.</p><label class="field">Player name<input class="input" name="name" maxlength="80" placeholder="e.g. Alex Rao" autocomplete="name" required></label><label class="field">Playing hand<select name="handedness"><option value="right">Right-handed</option><option value="left">Left-handed</option></select></label><div class="dialog-actions">${button('Cancel', 'close-profile')}<button class="button primary" type="submit">Create profile</button></div><div id="profile-error" role="alert"></div></form>`;
  dialog.showModal();
}

function profileBar() {
  const profile = playerProfile();
  const videos = state.videos.filter(video => video.profile_id === profile?.id);
  const sessions = state.jobs.filter(job => job.profile_id === profile?.id && job.status === 'completed' && job.kind === 'pose');
  return `<section class="profile-bar"><span class="player-avatar">${profile ? esc(profile.name.split(/\s+/).map(word => word[0]).slice(0, 2).join('').toUpperCase()) : icon('person')}</span><div class="profile-choice"><label for="player-profile">Player profile</label><select id="player-profile"><option value="">${state.profiles.length ? 'Select a player' : 'Create your first profile'}</option>${state.profiles.map(row => `<option value="${row.id}" ${row.id === activeProfileId ? 'selected' : ''}>${esc(row.name)}</option>`).join('')}</select></div><div class="profile-counts">${profile ? `${videos.length} video${videos.length === 1 ? '' : 's'} · ${sessions.length} completed ${sessions.length === 1 ? 'analysis' : 'analyses'}` : 'One place for each player’s videos and reports.'}</div>${button('New player', 'create-profile', 'person', profile ? 'small' : 'small primary')}</section>`;
}

function recordingDate() {
  const date = new Date();
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;
}

function sessionDate(job) {
  return job.recorded_on ? new Date(job.recorded_on + 'T12:00:00').toLocaleDateString(undefined, {year: 'numeric', month: 'short', day: 'numeric'}) : new Date(job.created_at).toLocaleDateString();
}

function profileHistory() {
  const profile = playerProfile();
  if (!profile) return '';
  const videos = state.videos.filter(video => video.profile_id === profile.id);
  const sessions = state.jobs.filter(job => job.profile_id === profile.id && job.kind === 'pose' && job.status === 'completed' && job.result_run)
    .sort((a, b) => (b.recorded_on || b.created_at).localeCompare(a.recorded_on || a.created_at) || b.created_at.localeCompare(a.created_at));
  const pending = videos.filter(video => !sessions.some(job => job.video_id === video.id));
  if (!videos.length) return '';
  return `<section class="profile-history"><div class="section-header"><div><h2>${esc(profile.name)}’s video history</h2><p>Videos and reports stay with this profile. Sessions are ordered by recording date.</p></div></div>${sessions.map(job => `<div class="history-item"><div><strong>${esc(job.title)}</strong><small>Recorded ${esc(sessionDate(job))} · Analyzed ${new Date(job.created_at).toLocaleDateString()}</small></div>${button('Open feedback', 'open-report', 'file', 'small', `data-id="${esc(job.result_run)}"`)}</div>`).join('')}${pending.map(video => `<div class="history-item"><div><strong>${esc(video.title)}</strong><small>${seconds(video.duration_s)} · No completed report</small></div>${button('Analyze video', 'analyze-saved', 'activity', 'small', `data-id="${video.id}" ${video.available ? '' : 'disabled'}`)}</div>`).join('')}</section>`;
}

function earlierUploads() {
  const videos = state.videos.filter(video => !video.profile_id);
  if (!videos.length) return '';
  const profile = playerProfile();
  return `<details class="history earlier-uploads"><summary>Earlier uploads without a profile (${videos.length})</summary><p>Choose a profile above, then add videos belonging to that player. Saved reports retain their original target settings; reanalyse to follow a selected person across end changes.</p>${videos.map(video => `<div class="history-item"><div><strong>${esc(video.title)}</strong><small>${seconds(video.duration_s)} · Not assigned to a profile</small></div>${button('Add to this profile', 'assign-video', 'person', 'small', `data-id="${video.id}" ${profile ? '' : 'disabled'}`)}</div>`).join('')}</details>`;
}

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {cache: 'no-store'} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The request could not be completed.');
  return data;
}

function notify(message) {
  const toast = document.querySelector('#toast');
  toast.textContent = message;
  toast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('visible'), 6500);
}

function updateHeader() {
  if (mode !== 'report' && courtOverlay) { courtOverlay.destroy(); courtOverlay = null; }
  document.querySelector('#new-button').hidden = mode === 'upload';
  document.querySelector('#engine-status').textContent = state?.system.detector && state?.system.pose ? 'Local model ready' : 'Model setup needed';
  const profile = playerProfile();
  const avatar = document.querySelector('#profile-avatar');
  avatar.textContent = profile ? profile.name.split(/\s+/).map(word => word[0]).slice(0, 2).join('').toUpperCase() : 'YOU';
  avatar.title = profile?.name || 'Select a player profile';
}

function introduction(title, description, kicker = 'A LITTLE MORE INSIGHT IN EVERY SHOT') {
  return `<div class="intro-line"><div><div class="eyebrow">${kicker}</div><h1>${title}</h1><p class="intro">${description}</p></div><div class="steps-label"><b>Upload</b><span></span>Analyze<span></span>Understand</div></div>`;
}

function landing() {
  mode = 'upload';
  updateHeader();
  const example = state.runs.find(run => run.kind === 'pose' && run.name === 'run03_rtmpose');
  const profile = playerProfile();
  content.innerHTML = introduction('See your game.<br><em>Find your next step.</em>', 'Upload a rally or match. Get your shot breakdown, court movement and a focused practice plan.', 'YOUR PERSONAL TENNIS WORKSPACE') + profileBar() + `
    <div class="upload-layout">
      <section class="panel upload-panel">
        <div class="panel-title"><h2>Let’s start with your video.</h2><span class="private-note">${icon('lock')}Just you and your game</span></div>
        <input type="file" id="video-file" accept="video/*,.mkv,.avi,.m4v" hidden>
        <div class="drop-zone" id="drop-zone" role="button" tabindex="0" aria-label="Choose a tennis video">
          <span class="upload-icon">${icon('upload')}</span><h3>${profile ? 'Drop your tennis video here' : 'Choose a player profile to start'}</h3><p>${profile ? `Video will be saved to ${esc(profile.name)}’s history` : 'Create a profile, then add their tennis videos.'}</p>
          ${profile ? button('Choose a video', 'choose-file', 'upload', 'primary') : button('Create player profile', 'create-profile', 'person', 'primary')}<p>MP4, MOV, WebM or AVI · up to 512 MB</p>
        </div>
        <div class="upload-bottom"><span>Your original video stays untouched.</span><button class="text-button" data-action="local-path">Import a larger local file</button></div>
        <div id="path-container"></div>
        <div class="capture-tip">${icon('eye')}<span>Keep both players visible where possible. Select your player after uploading; clothing matching can follow them across end changes and flags uncertain intervals for review.</span></div>
      </section>
      <aside class="panel coverage"><div class="eyebrow">BEYOND JUST WATCHING</div><h2>Understand the movement<br>behind your forehand.</h2><p>Real measurements. Clear observations.<br>Moments you can go back to.</p>
        ${[['person', 'Stance & footwork', 'Ready-base and footwork patterns linked to usable frames.'], ['activity', 'Decisions & practice', 'Prioritized actions, drills, and evidence for each conclusion.'], ['play', 'Match situation guide', 'When to defend, build, or attack, with context limits.']].map(([ico, title, text]) => `<div class="coverage-row">${icon(ico)}<div><h3>${title}</h3><p>${text}</p></div></div>`).join('')}
      </aside>
    </div>
    ${example ? `<section class="sample-bar"><div>${icon('file')}<div><strong>See what your feedback looks like.</strong><p>Explore a sample report from the repo’s recorded pose data.</p></div></div>${button('View sample report', 'sample', 'eye', 'small', `data-id="${esc(example.id)}"`)}</section>` : ''}
    ${profileHistory()}${earlierUploads()}
    <p class="model-note">Feedback uses visible court movement and readable body pose. Racket mechanics, exact ball contact, and a validated technique score are not assessed.</p>`;
}

function videoPanel(video, extra = '') {
  return `<section class="panel"><div class="preview"><video src="/media/${esc(video.id)}" controls preload="metadata" playsinline></video>${extra}</div><div class="video-caption"><div><strong>${esc(video.title)}</strong><p>${seconds(video.duration_s)} · ${video.width} × ${video.height} · ${Math.round(video.fps)} fps</p></div>${icon('video')}</div></section>`;
}

function ready(options = {}) {
  const profile = state.profiles.find(row => row.id === selected?.profile_id);
  if (!profile) { landing(); notify('Assign this video to a player profile first.'); return; }
  selectProfile(profile.id);
  mode = 'ready';
  playerPreview = null; playerPreviewJob = null; chosenPlayer = null; manualPlayerBox = null; drawPlayerBox = false; appendPlayerView = false;
  playerSelectionDirty = !selected.player_selection?.references?.length;
  clothingDescription = selected.player_selection?.description || '';
  updateHeader();
  content.innerHTML = introduction('A closer look<br>at <em>your game.</em>', 'Your video is ready. Confirm a few details, and let the model take a look.', 'READY FOR YOUR NEXT STEP') + `
    <div class="selected-layout"><div>${videoPanel(selected)}<div class="capture-tip">${icon('person')}<span>Link the person you choose to <strong>${esc(profile.name)}</strong>. Their position may change from near to far during the match. Clothing association is experimental; unclear frames are excluded.</span></div><section class="panel player-picker" id="player-picker"></section></div>
    <section class="panel form-panel"><h2>A little context helps.</h2><form id="analysis-form">
      <label class="field">Profile for this player<select name="profile_id" id="analysis-profile">${state.profiles.map(row => `<option value="${row.id}" ${row.id === profile.id ? 'selected' : ''}>${esc(row.name)}</option>`).join('')}</select><small>Match feedback will be saved to this profile. Each player can have their own analysis of the same video.</small></label>
      <label class="field">Playing hand<select name="handedness"><option value="right" ${profile.handedness === 'right' ? 'selected' : ''}>Right-handed</option><option value="left" ${profile.handedness === 'left' ? 'selected' : ''}>Left-handed</option></select></label>
      <label class="field">Date recorded<input class="input" type="date" name="recorded_on" value="${selected.recorded_on || recordingDate()}" required><small>Use the original recording date for older videos.</small></label>
      <label class="field">Camera view <span class="subtle">(optional)</span><select name="camera_view"><option value="unknown">Not sure</option><option value="side">Side view</option><option value="baseline">Behind the baseline</option><option value="front">Facing the player</option></select><small>2D measurements depend on the viewing angle.</small></label>
      <label class="field">Processing speed<select name="processing_mode" id="processing-mode"><option value="fast" ${options.mode !== 'full' && options.mode !== 'continuous' ? 'selected' : ''}>Fast overview · recommended</option><option value="continuous" ${options.mode === 'continuous' ? 'selected' : ''}>Continuous · about 10 fps</option><option value="full" ${options.mode === 'full' ? 'selected' : ''}>Every frame · slowest</option></select><small>Fast overview samples across the match and uses dense movement windows. Counts apply to sampled moments.</small></label>
      <div class="processing-plan" id="processing-plan" role="status">Calculating the work plan…</div>
      <details class="analysis-range"><summary>Choose an interval for detailed analysis</summary><label class="field">Start (seconds)<input class="input" type="number" name="start" min="0" max="${selected.duration_s}" step="any" value="${options.start ?? 0}" required></label><label class="field">End (seconds)<input class="input" type="number" name="end" min=".01" max="${selected.duration_s}" step="any" value="${options.end ?? selected.duration_s}" required></label></details>
      <label class="render-option"><input type="checkbox" name="render_video" value="1" ${options.render ? 'checked' : ''}> Generate an annotated video <small>Additional rendering time. Available for Continuous / Every frame; Fast overview plays your original video.</small></label>
      <button class="button primary" type="submit" ${state.system.detector && state.system.pose && !playerSelectionDirty ? '' : 'disabled'}>${icon('spark')}Analyze my video</button>
      <p class="model-note">Processed locally. Your video is not sent to an external AI service.</p>
    </form><div id="analysis-error"></div></section></div>`;
  renderPlayerPicker();
  updateProcessingPlan();
  if (state.system.detector) loadPlayerPreview().catch(error => { notify(error.message); });
}

async function updateProcessingPlan() {
  const form = document.querySelector('#analysis-form');
  if (!form || !selected) return;
  const currentRequest = ++planRequest;
  const data = new FormData(form), mode = data.get('processing_mode');
  const render = form.querySelector('[name=render_video]');
  render.disabled = mode === 'fast'; if (render.disabled) render.checked = false;
  try {
    const plan = await api('/api/processing-plan?video=' + selected.id + '&mode=' + mode + '&start=' + encodeURIComponent(data.get('start')) + '&end=' + encodeURIComponent(data.get('end')));
    if (currentRequest !== planRequest || !form.isConnected) return;
    document.querySelector('#processing-plan').innerHTML = `<strong>${plan.planned_frames.toLocaleString()} detection samples · up to ${plan.planned_pose_frames.toLocaleString()} pose samples</strong><span>${plan.frame_reduction > 1 ? plan.frame_reduction + '× fewer detection frames than every-frame analysis. ' : ''}${esc(plan.scope)}</span>${mode === 'fast' ? `<span>${seconds(plan.movement_seconds)} of movement windows across ${seconds(plan.source_seconds)} of source video. Detailed moments can be analysed separately.</span>` : ''}`;
  } catch (error) { if (currentRequest === planRequest && form.isConnected) document.querySelector('#processing-plan').textContent = error.message; }
}

function updateAnalysisReady() {
  const submit = document.querySelector('#analysis-form button[type=submit]');
  if (submit) submit.disabled = !state.system.detector || !state.system.pose || playerSelectionDirty || !selected.player_selection?.references?.length;
}

async function loadPlayerPreview() {
  const video = document.querySelector('#content video');
  const frame = Math.max(0, Math.min(selected.frame_count - 1, Math.floor((video?.currentTime || 0) * selected.fps)));
  const identifier = selected.id;
  chosenPlayer = null; manualPlayerBox = null; playerPreview = null; drawPlayerBox = false;
  playerPreviewJob = null;
  renderPlayerPicker();
  const job = await api('/api/player-preview', {video_id: identifier, frame_index: frame});
  if (mode !== 'ready' || selected.id !== identifier) return;
  playerPreviewJob = job;
  renderPlayerPicker();
}

function renderPlayerPicker() {
  const panel = document.querySelector('#player-picker');
  if (!panel) return;
  const references = selected.player_selection?.references || [];
  const bestHint = Math.max(0, ...(playerPreview?.candidates || []).map(row => row.hint_score || 0));
  panel.innerHTML = `<div class="eyebrow">FOLLOW ONE PLAYER THROUGH THE MATCH</div><h2>Which player are we analysing?</h2><p>Select their image or draw a full-body box. Confirm the person before starting the analysis.</p>
    ${references.length ? `<div class="player-confirmed">${icon('check')} ${references.length} confirmed reference view${references.length === 1 ? '' : 's'} for ${esc(playerProfile()?.name)}.<span>${references.map(row => (row.frame_index / selected.fps).toFixed(2) + 's').join(' · ')}</span></div><div class="player-tools">${button('Add another view of this player', 'add-player-view', 'person', 'small')}${button('Change selected player', 'change-player', 'eye', 'small')}</div>` : ''}
    <label class="field">Clothing description <span class="subtle">(optional)</span><input class="input" id="clothing-description" maxlength="300" value="${esc(clothingDescription)}" placeholder="e.g. red shirt, black shorts"><small>Basic shirt/shorts colours can suggest an image. Other details are saved as notes. Always confirm the person visually.</small></label>
    <div class="player-tools">${button('Show players at current video moment', 'preview-players', 'eye', 'small', playerPreviewJob ? 'disabled' : '')}${playerPreview ? button('Suggest from clothing colours', 'hint-player', 'spark', 'small') : ''}</div>
    ${playerPreviewJob ? `<p class="player-preview-status"><span class="spinner"></span><span id="player-preview-message">${esc(playerPreviewJob.message)}</span> ${button('Cancel preview', 'cancel-player-preview', 'stop', 'small')}</p>` : ''}
    ${playerPreview ? `<p class="measurement-note">Preview at ${playerPreview.timestamp_s.toFixed(2)}s. Detected people can include officials. Choose your player.</p><div class="player-candidates">${playerPreview.candidates.map((row, i) => `<button type="button" class="player-candidate ${chosenPlayer === row.id ? 'chosen' : ''}" data-action="choose-player" data-id="${row.id}" aria-pressed="${chosenPlayer === row.id}"><img src="/api/player-image?preview=${playerPreview.id}&file=${row.image}" alt="Detected person ${i + 1}: ${esc(row.colors.upper)} top and ${esc(row.colors.lower)} lower clothing"><strong>Person ${i + 1}</strong><span>${esc(row.colors.upper)} top · ${esc(row.colors.lower)} lower clothing</span>${row.hint_score !== null && row.hint_score === bestHint && bestHint >= .4 ? '<small>Colour hint match · confirm image</small>' : ''}</button>`).join('')}</div>${playerPreview.candidates.length ? '' : '<p>No readable person was detected at this moment. Seek to a clearer moment or draw a box below.</p>'}<canvas id="player-selection-canvas" aria-label="Player selection frame. Click a detected person or enable drawing and drag a full-body box."></canvas><div class="player-tools">${button(drawPlayerBox ? 'Drawing enabled: drag around the player' : 'Draw a player box', 'draw-player-box', 'person', 'small')}${button(appendPlayerView ? 'Add this view of the same player' : 'Confirm this player', 'confirm-player', 'check', 'primary', playerSelectionDirty && (chosenPlayer !== null || manualPlayerBox) ? '' : 'disabled')}</div><p class="measurement-note">Choose a clear view of the same player when adding references. Similar clothes and outfit changes can require reselection.</p>` : ''}`;
  const description = document.querySelector('#clothing-description');
  description.addEventListener('input', () => { clothingDescription = description.value; });
  if (playerPreview) drawPlayerSelection();
  updateAnalysisReady();
}

function drawPlayerSelection() {
  const canvas = document.querySelector('#player-selection-canvas');
  if (!canvas || !playerPreview) return;
  const previewId = playerPreview.id;
  const image = new Image();
  image.onload = () => {
    if (!document.contains(canvas) || playerPreview?.id !== previewId) return;
    canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
    const ctx = canvas.getContext('2d'); ctx.drawImage(image, 0, 0);
    const box = manualPlayerBox || playerPreview.candidates.find(row => row.id === chosenPlayer)?.box;
    playerPreview.candidates.forEach((row, i) => {
      ctx.strokeStyle = row.id === chosenPlayer ? '#dfff72' : '#ffffff'; ctx.lineWidth = Math.max(1, canvas.width / 350);
      const [x0, y0, x1, y1] = row.box; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.fillStyle = '#101f17'; ctx.fillRect(x0, Math.max(0, y0 - 22), 26, 22);
      ctx.font = 'bold 16px sans-serif'; ctx.fillStyle = 'white'; ctx.fillText(String(i + 1), x0 + 6, Math.max(17, y0 - 5));
    });
    if (box) { ctx.strokeStyle = '#dfff72'; ctx.lineWidth = 3; ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]); }
  };
  image.src = '/api/player-image?preview=' + previewId + '&file=frame.jpg';
  canvas.style.cursor = drawPlayerBox ? 'crosshair' : 'pointer';
  const point = event => { const rect = canvas.getBoundingClientRect(); return [Math.max(0, Math.min(canvas.width, (event.clientX - rect.left) / rect.width * canvas.width)), Math.max(0, Math.min(canvas.height, (event.clientY - rect.top) / rect.height * canvas.height))]; };
  let start = null;
  canvas.addEventListener('pointerdown', event => {
    if (drawPlayerBox) { start = point(event); canvas.setPointerCapture(event.pointerId); }
  });
  canvas.addEventListener('pointerup', event => {
    const end = point(event);
    if (drawPlayerBox && start) {
      const box = [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[0], end[0]), Math.max(start[1], end[1])];
      if (box[2] - box[0] < 8 || box[3] - box[1] < 24) { notify('Draw a larger box around the full player.'); return; }
      manualPlayerBox = box; chosenPlayer = null; playerSelectionDirty = true; start = null; drawPlayerBox = false;
    } else if (!drawPlayerBox) {
      const matches = playerPreview.candidates.filter(row => row.box[0] <= end[0] && end[0] <= row.box[2] && row.box[1] <= end[1] && end[1] <= row.box[3]);
      if (matches.length !== 1) return;
      chosenPlayer = matches[0].id; manualPlayerBox = null; playerSelectionDirty = true;
    }
    renderPlayerPicker();
  });
}

async function upload(file) {
  if (busy) return;
  const profile = playerProfile();
  if (!profile) { profileDialog(); notify('Create or select a player profile before adding a video.'); return; }
  if (file.size > 512 * 1024 * 1024) { notify('For files over 512 MB, choose “Import a larger local file”.'); return; }
  busy = true;
  document.querySelector('#player-profile').disabled = true;
  const zone = document.querySelector('#drop-zone');
  zone.innerHTML = `<span class="upload-icon"><span class="spinner"></span></span><h3>Bringing your video in…</h3><p>${esc(file.name)}</p><div class="upload-progress"><i id="upload-bar" style="width:0"></i></div><p id="upload-percent">0%</p>`;
  try {
    selected = await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/upload');
      xhr.setRequestHeader('Content-Type', 'application/octet-stream');
      xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));
      xhr.setRequestHeader('X-Profile', profile.id);
      xhr.upload.onprogress = event => {
        if (!event.lengthComputable) return;
        const value = Math.round(event.loaded / event.total * 100);
        const bar = document.querySelector('#upload-bar');
        if (bar) bar.style.width = value + '%';
        const label = document.querySelector('#upload-percent');
        if (label) label.textContent = value === 100 ? 'Checking video…' : value + '%';
      };
      xhr.onload = () => {
        try { const data = JSON.parse(xhr.responseText); if (xhr.status >= 400) reject(new Error(data.error)); else resolve(data); }
        catch (_) { reject(new Error('The upload could not be completed. Please try again.')); }
      };
      xhr.onerror = () => reject(new Error('The local server is unreachable. Please try again.'));
      xhr.send(file);
    });
    ready();
  } catch (error) { landing(); notify(error.message); }
  finally { busy = false; }
}

function phase(job) {
  const logs = (job.logs || []).join('\n');
  if (/Building your movement feedback|pass 2 done|done:/.test(logs + job.message)) return 2;
  return /pass 1 done|target seed/.test(logs) ? 1 : 0;
}

function progress() {
  mode = 'progress';
  updateHeader();
  const stage = phase(activeJob);
  content.innerHTML = introduction('Finding the details<br>in <em>your movement.</em>', 'Your model is analyzing the clip. Your feedback will open here when it’s ready.', 'ANALYSIS IN PROGRESS') + `
    <div class="selected-layout"><div>${selected ? videoPanel(selected) : '<section class="panel loading">Loading your video…</section>'}</div><section class="panel progress-panel"><span class="spinner"></span><h2 id="analysis-status-title">${activeJob.status === "queued" ? "Waiting to start" : "Analysing your game"}</h2><p>${activeJob.processing_mode === 'fast' ? 'Fast overview · bounded sample plan' : 'Measuring the requested frames.'}</p>${['Find and track your player', 'Measure body movement', 'Build your detailed feedback'].map((label, i) => `<div class="progress-line ${i === stage ? 'active' : i < stage ? 'done' : ''}">${icon(i < stage ? 'check' : i === stage ? 'activity' : 'clock')}${label}</div>`).join('')}<div id="work-progress"></div><span class="subtle">Processing continues on this computer. Estimates update from measured progress.</span>${activeJob.processing_mode !== 'fast' ? button('Switch this run to Fast overview', 'switch-fast', 'spark', 'small') : ''}${button('Cancel analysis', 'cancel', 'stop', 'small')}<div class="progress-message" id="progress-message"></div></section></div>`;
  document.querySelector('#progress-message').textContent = friendlyProgress(activeJob.message);
  updateWorkProgress();
}

function updateWorkProgress() {
  const el = document.querySelector('#work-progress'), work = activeJob?.progress;
  if (!el) return;
  const title = document.querySelector('#analysis-status-title');
  if (title) title.textContent = activeJob.status === 'queued' ? 'Waiting to start' : 'Analysing your game';
  if (activeJob.status === 'queued') {
    const lane = activeJob.queue_lane || 'standard';
    const ahead = (state.jobs || []).filter(j => j.id !== activeJob.id && ['running', 'queued'].includes(j.status) && (j.queue_lane || 'standard') === lane && j.created_at <= activeJob.created_at).length;
    el.innerHTML = `<div class="queue-status"><strong>${ahead ? ahead + ' analysis ahead' : 'Preparing the local worker'}</strong><p>${lane === 'short' ? 'Short clips have their own worker, so they can start while a long match is running.' : 'Your place is saved. Progress will appear as soon as processing starts.'}</p></div>`; return;
  }
  el.innerHTML = work ? `<progress max="${work.total}" value="${work.processed}"></progress><p>${work.processed.toLocaleString()} / ${work.total.toLocaleString()} inference steps · ${Math.round(work.processed / Math.max(1, work.total) * 100)}%</p><p>${work.eta_s === null ? 'Estimating remaining time…' : work.eta_s < 60 ? Math.max(1, Math.round(work.eta_s)) + ' sec remaining' : 'About ' + Math.ceil(work.eta_s / 60) + ' min remaining'} · ${seconds(work.elapsed_s)} elapsed</p>` : activeJob?.processing_plan ? `<p>Planned: ${activeJob.processing_plan.planned_frames.toLocaleString()} detection samples, up to ${activeJob.processing_plan.planned_pose_frames.toLocaleString()} poses.</p>` : '';
}

function friendlyProgress(message) {
  if (activeJob?.status === 'queued') return 'Waiting for the local analysis worker.';
  if (activeJob?.progress) return activeJob.progress.stage;
  if (/Court|Mapping court|Rendering court|Enhanced analysis/.test(message)) return message;
  if (/pass 1 \(detect\+track\)/.test(message)) return message.replace(/^\[[^\]]+\]\s*/, '').replace('pass 1 (detect+track):', 'Tracking:');
  if (/pass 2 \(pose\+overlay\)/.test(message)) return message.replace(/^\[[^\]]+\]\s*/, '').replace('pass 2 (pose+overlay):', 'Body movement:');
  return phase(activeJob) === 2 ? 'Putting the observations and review moments together.' : phase(activeJob) === 1 ? 'Measuring joints and preparing annotated playback.' : 'Finding the player and tracking their movement.';
}

function renderProcessingScope(plan) {
  if (!plan?.mode) return '';
  return `<section class="panel processing-scope"><div class="eyebrow">${plan.mode === 'fast' ? 'FAST OVERVIEW · SAMPLED EVIDENCE' : plan.mode === 'continuous' ? 'CONTINUOUS SAMPLING' : 'EVERY-FRAME ANALYSIS'}</div><h2>${plan.planned_frames.toLocaleString()} frames analysed across ${seconds(plan.source_seconds)} of video.</h2><p>${esc(plan.scope)}</p><p>Movement windows cover about ${seconds(plan.movement_seconds)}. ${plan.performance?.pose_calls ?? plan.planned_pose_frames} pose calls${plan.performance?.elapsed_s ? ' · processing took ' + seconds(plan.performance.elapsed_s) : ''}. ${plan.mode === 'fast' ? 'These ratings and counts describe the sampled evidence. They are not whole-match totals. Player markers and skeletons use measured samples; court graphics track independently during playback.' : ''}</p>${detail.source_video_id ? button('Analyse this moment in detail', 'detail-moment', 'spark', 'small') : ''}</section>`;
}

function renderPlayerIdentity(tracking) {
  if (!tracking) return `<section class="panel identity-report"><h2>This saved analysis used a court-side target.</h2><p>To follow one player across end changes, choose their reference images and run a new analysis.</p>${detail.source_video_id ? button('Select player & reanalyse', 'correct-player', 'person') : ''}</section>`;
  const intervals = tracking.review_intervals;
  if (tracking.mode === 'broadcast_court') return `<details class="panel identity-report"><summary>Player tracking · ${pct(tracking.court_coverage)} of readable court samples matched</summary><p>${tracking.court_matched_frames} of ${tracking.court_frames} readable court samples matched the selected player. ${pct(tracking.coverage)} of all sampled frames matched; ${tracking.non_court_frames} non-court views were excluded from movement analysis.</p><p>${tracking.reference_views_learned} outfit views learned automatically from stable on-court matches.</p><p>${esc(tracking.limits)}</p>${evidenceLinks(intervals.slice(0, 8).map(row => ({time: row.start_s, label: row.reason.replaceAll('_', ' ')})), 8)}</details>`;
  return `<section class="panel identity-report"><div class="section-header"><div><div class="eyebrow">YOUR SELECTED PLAYER</div><h2>${pct(tracking.coverage)} of analysed ${tracking.coverage_unit === 'sampled_frames' ? 'samples' : 'frames'} matched to this player.</h2></div><span class="badge">EXPERIMENTAL CLOTHING MATCHING</span></div><p>${esc(tracking.description || 'Selected from the confirmed reference images.')} · ${tracking.reference_frames.length} reference view${tracking.reference_frames.length === 1 ? '' : 's'}. ${tracking.total_frames - tracking.matched_frames} frames excluded from this player’s analysis.</p><p>${esc(tracking.limits)}</p>${intervals.length ? `<h3>Identity intervals to review</h3>${intervals.slice(0, 20).map(row => `<button class="moment" data-action="seek" data-time="${row.start_s}">${icon('play')}<span>${row.start_s.toFixed(2)}–${row.end_s.toFixed(2)}s · ${esc(row.reason.replaceAll('_', ' '))}</span><span>${row.n_frames} frames</span></button>`).join('')}${intervals.length > 20 ? `<p>${intervals.length - 20} further intervals are included in the downloaded report.</p>` : ''}` : '<p>No identity gaps were flagged. Inspect playback to check the match before using the feedback.</p>'}${detail.source_video_id ? button('Add reference / correct player & reanalyse', 'correct-player', 'person') : ''}</section>`;
}

function renderRatings(ratings) {
  if (!ratings) return '';
  return `<section class="ratings-section"><div class="section-header"><div><h2>Your gameplay, on a visible rubric.</h2><p>Experimental training scores. Every number comes with its evidence and next action.</p></div><span class="badge">${ratings.supported_categories} OF ${ratings.categories.length} CATEGORIES SUPPORTED</span></div>
    <div class="panel overall-rating"><div class="rating-dial"><strong>${ratings.score === null ? 'N/A' : ratings.score.toFixed(1)}</strong><span>${ratings.score === null ? 'needs more evidence' : 'out of 10'}</span></div><div><div class="eyebrow">${esc(ratings.title)}</div><h3>${report.broadcast ? 'Observed recovery pattern' : 'Movement readiness in this clip'}</h3><p>${esc(ratings.scope)}</p><details><summary>Overall score formula</summary><p>${esc(ratings.rubric)}</p></details></div></div>
    <div class="ratings-grid">${ratings.categories.map(row => `<article class="panel rating-card" data-rating-id="${row.id}"><div class="rating-top"><h3>${esc(row.title)}</h3><strong>${row.score === null ? 'N/A' : row.score.toFixed(1) + '<small>/10</small>'}</strong></div><span class="rating-kind">${row.score === null ? 'Awaiting evidence' : row.kind === 'descriptive_index' ? 'Descriptive index · higher ≠ better' : 'Experimental training proxy'}</span><div class="rating-track"><i style="width:${row.score === null ? 0 : row.score * 10}%"></i></div><p>${esc(row.evidence)}</p><div class="rating-action"><strong>Next decision</strong>${esc(row.decision)}</div><details><summary>Rubric & evidence limits</summary><p>${esc(row.rubric)}</p><p>${report.broadcast ? 'Matched court-view coverage' : 'Usable full-body coverage'}: ${pct(row.coverage)}.</p><p>${esc(row.limitation)}</p></details></article>`).join('')}</div><p class="measurement-note">${esc(ratings.notice)}</p></section>`;
}

function courtMap(spatial, pointId = 'court-current-point') {
  const path = spatial.path || [];
  const mapped = path.filter(row => row.world);
  if (!mapped.length) {
    const width = report.video.width || 1, height = report.video.height || 1;
    const segments = [];
    let current = [];
    for (const row of path) {
      if (!row.image) { if (current.length) segments.push(current); current = []; continue; }
      current.push(row);
    }
    if (current.length) segments.push(current);
    return `<div class="image-path"><svg viewBox="0 0 300 280" role="img" aria-label="Uncalibrated image-space positions of the player's feet"><rect x="1" y="1" width="298" height="278" rx="12" fill="#edf2e9"/>${segments.map(rows => `<polyline fill="none" stroke="#598063" stroke-width="2" points="${rows.map(row => `${10 + row.image[0] / width * 280},${10 + row.image[1] / height * 260}`).join(' ')}"/>`).join('')}</svg><p>Image-space foot positions only. Camera movement affects this trace; it is not a court map or distance.</p></div>`;
  }
  const x = value => 35 + (value + 5.485) / 10.97 * 230;
  const y = value => 15 + (value - 11.885) / (29.77 - 11.885) * 340;
  const groups = [];
  for (const row of path) {
    const previous = groups.at(-1)?.at(-1);
    if (!row.world) { if (previous) groups.push([]); continue; }
    if (!previous || previous.segment !== row.segment || row.time - previous.time > .25 ||
        Math.hypot(row.world[0] - previous.world[0], row.world[1] - previous.world[1]) / Math.max(.001, row.time - previous.time) > 8) groups.push([]);
    groups.at(-1).push(row);
  }
  const zones = spatial.court.zones.map(zone => `<rect x="35" y="${y(zone.start)}" width="230" height="${y(zone.end) - y(zone.start)}" fill="rgb(${[...zone.color].reverse().join(',')})" opacity=".28"/><text x="44" y="${y(zone.start) + 17}" class="court-zone-label">${zone.label}</text>`).join('');
  return `<svg class="court-map" viewBox="0 0 300 385" role="img" aria-label="Selected player’s half with travel and positional zones"><defs><clipPath id="${pointId}-clip"><rect x="15" y="0" width="270" height="365"/></clipPath></defs>${zones}<g stroke="#fafff5" stroke-width="2" fill="none"><rect x="35" y="15" width="230" height="${y(23.77) - 15}"/><path d="M${x(-4.115)} 15V${y(23.77)}M${x(4.115)} 15V${y(23.77)}M${x(-4.115)} ${y(18.285)}H${x(4.115)}M150 15V${y(18.285)}"/></g><g clip-path="url(#${pointId}-clip)">${groups.filter(rows => rows.length > 1).map(rows => `<polyline fill="none" stroke="#d6f581" stroke-width="2" opacity=".75" points="${rows.map(row => `${x(row.world[0])},${y(row.world[1])}`).join(' ')}"/>`).join('')}${mapped.filter((_, i) => i % Math.max(1, Math.ceil(mapped.length / 120)) === 0).map(row => `<circle cx="${x(row.world[0])}" cy="${y(row.world[1])}" r="3.5" fill="#d6f581" opacity=".65"><title>${row.time.toFixed(2)}s · ${row.zone}</title></circle>`).join('')}<circle id="${pointId}" cx="${x(mapped[0].world[0])}" cy="${y(mapped[0].world[1])}" r="6" fill="#e96b43" stroke="white" stroke-width="2"/></g><text x="150" y="378" text-anchor="middle" class="court-zone-label">SELECTED PLAYER · NET AT TOP</text></svg>`;
}

function renderBroadcast(match) {
  if (!match) return report.match_view && detail.source_video_id ? `<section class="panel broadcast-panel"><div class="eyebrow">MATCH FOOTAGE</div><h2>This view can support court-movement analysis.</h2><p>Update the saved analysis to identify the playing pair and use court positions. Existing detections are reused; another recording is not needed.</p>${button('Update broadcast match analysis', 'update-match', 'activity', 'primary')}<p id="match-update-status" role="status"></p></section>` : '';
  const total = Object.values(match.zone_samples).reduce((a, b) => a + b, 0);
  const returned = match.recoveries.filter(row => row.returned).length;
  return `<section class="broadcast-panel"><div class="section-header"><div><div class="eyebrow">BROADCAST MATCH ANALYSIS</div><h2>Position, movement and recovery.</h2><p>Court-level evidence from the footage you already uploaded.</p></div><span class="badge">AUTOMATIC COURT MAPPING</span></div><div class="spatial-layout"><section class="panel court-panel">${courtMap({path: match.positions, court: {zones: match.zones}}, 'broadcast-current-point')}<p class="measurement-note">The selected player's half is oriented with the net at the top, across both ends. Lines show continuous observed movement; separate observations are not joined.</p></section><section class="panel travel-panel"><div class="travel-stats"><div><strong>${match.travel_m.toFixed(1)}<small> m</small></strong><span>Approximate travel in ${match.continuous_seconds.toFixed(1)}s of continuous observed movement</span></div><div><strong>${Math.abs(match.median_baseline_depth_m).toFixed(1)}<small> m</small></strong><span>Typical position ${match.median_baseline_depth_m >= 0 ? 'behind' : 'inside'} the baseline</span></div><div><strong>${returned}/${match.recoveries.length}</strong><span>Wide windows with a centreward return</span></div></div><h3>Sampled court positions</h3>${match.zones.map(zone => `<div class="zone-row"><span class="zone-dot" style="background:rgb(${[...zone.color].reverse().join(',')})"></span><strong>${zone.label}</strong><span>${pct(match.zone_samples[zone.id] / Math.max(1, total))} · ${match.zone_seconds[zone.id].toFixed(1)}s continuous evidence</span></div>`).join('')}<p>${match.approaches.length} sustained forward entries in complete observed windows. These are positional entries, not a confirmed volley or attacking-shot count.</p><details><summary>How these measurements work</summary><p>${esc(match.method)}</p><p>${esc(match.limits)}</p></details></section></div></section>`;
}

function renderSummaryStats(summary) {
  if (report.broadcast) return `<div class="summary-row"><span>Selected player in court views</span><strong>${pct(summary.court_presence)}</strong></div><div class="summary-row"><span>Matched court positions</span><strong>${report.broadcast.matched_positions.toLocaleString()}</strong></div><div class="summary-row"><span>Continuous movement evidence</span><strong>${seconds(report.broadcast.continuous_seconds)}</strong></div><p class="measurement-note">Court movement is assessed from the player box and painted lines. Fine joint detail is separate.</p>`;
  return `<div class="summary-row"><span>Frames analyzed</span><strong>${summary.frames.toLocaleString()}</strong></div><div class="summary-row"><span>Player tracked</span><strong>${pct(summary.target_presence)}</strong></div><div class="summary-row"><span>Reliable hitting-arm frames</span><strong>${pct(summary.reliable_arm_rate)}</strong></div><div class="confidence-bar"><i style="width:${Math.min(100, summary.reliable_arm_rate * 100)}%"></i></div><p style="font-size:.75rem;margin-top:11px">Based on visible shoulder, elbow, and wrist estimates in usable intervals.</p>`;
}

function renderSpatial(spatial) {
  if (!spatial && report.processing?.mode === 'fast' && report.processing.source_seconds > 120) return `<section class="panel spatial-empty"><h2>Review the overview, then inspect a moment.</h2><p>This overview samples movement windows across the match. Full-length court rendering and ball tracking are skipped to keep processing bounded. Seek to a moment above, then analyse a short interval for court zones, ball candidates and an annotated video.</p>${button('Analyse this moment in detail', 'detail-moment', 'spark', 'primary')}</section>`;
  const action = detail.can_enhance ? button(spatial ? 'Rebuild court playback' : 'Generate court & ball analysis', 'enhance', 'activity', 'primary') : '';
  const calibrate = detail.can_enhance ? button('Calibrate court & rebuild video', 'calibrate', 'eye') : '';
  if (!spatial) return `<section class="panel spatial-empty"><div><div class="eyebrow">COURT & BALL EVIDENCE</div><h2>Add travel, zones & possible hits.</h2><p>${detail.can_enhance ? 'Generate an enhanced video from this saved analysis. You can mark court corners if automatic calibration cannot establish the floor plane.' : 'The original source video is needed for court mapping and ball observations. Upload the footage to analyse these.'}</p></div><div class="spatial-actions">${action}${calibrate}</div><p id="enhancement-status" role="status"></p></section>`;
  const court = spatial.court, hits = spatial.hits;
  const mapped = court.status === 'estimated';
  const total = Object.values(court.zone_seconds).reduce((a, b) => a + b, 0);
  const enhancedURL = '/api/enhanced-artifact?run=' + encodeURIComponent(reportId) + '&file=spatial_overlay.mp4&download=1';
  return `<section class="spatial-section"><div class="section-header"><div><h2>Where you moved. What needs review.</h2><p>Selected-player foot travel and ball-supported contact candidates, with coverage attached.</p></div><span class="badge">${mapped ? 'ESTIMATED COURT PLANE' : 'COURT CALIBRATION NEEDED'}</span></div><div class="spatial-layout"><section class="panel court-panel">${courtMap(spatial, 'detail-court-current-point')}<p class="measurement-note">${mapped ? `${pct(court.coverage)} mapped coverage · ${court.mapped_seconds.toFixed(1)} seconds · ${esc(court.calibration.replaceAll('_', ' '))}. Inspect the overlay lines before using distances.` : 'Court lines are insufficient or ambiguous in this view. Mark visible court corners, or use a wider baseline recording.'}</p></section><section class="panel travel-panel"><div class="travel-stats"><div><strong>${court.distance_m === null ? 'N/A' : court.distance_m.toFixed(1) + '<small> m</small>'}</strong><span>Approximate mapped travel</span></div><div><strong>${hits.candidate_count}</strong><span>Ball-supported hit candidates · unverified</span></div><div><strong>${hits.swing_like_bursts}</strong><span>Arm-motion bursts · not shot count</span></div></div><h3>Time in positional zones</h3>${court.zones.map(zone => `<div class="zone-row"><span class="zone-dot" style="background:rgb(${[...zone.color].reverse().join(',')})"></span><strong>${zone.label}</strong><span>${mapped ? court.zone_seconds[zone.id].toFixed(1) + 's · ' + pct(court.zone_seconds[zone.id] / Math.max(.001, total)) : 'Unmapped'}</span></div>`).join('')}<p>These bands describe where the feet are. They do not establish attacking intent, defensive success or a winner.</p><div class="spatial-actions">${calibrate}${action}<a class="button" href="${enhancedURL}">${icon('download')}Download enhanced video</a></div><p id="enhancement-status" role="status"></p></section></div><section class="panel hit-review"><h3>Balls hit: review the candidate intervals.</h3><p>${hits.candidate_count ? 'Possible contacts are listed below. Watch each interval, then confirm or reject it.' : 'No ball-supported hit interval passed the evidence checks. This does not mean the player hit zero balls.'} ${hits.supported_ball_frames} ball observations in supported tracks; the sports-ball detector sampled every ${hits.model_stride} frames.</p><p><strong>Confirmed by you: ${hits.verified_count === null ? 'not reviewed' : hits.verified_count}.</strong> ${hits.reviewed_count || 0} of ${hits.candidate_count} candidates reviewed. This remains a partial count; missed hits are not included. Video counters show generated candidates and do not change with review labels.</p>${hits.candidates.slice(0, 80).map(row => `<div class="hit-candidate"><button class="moment" data-action="seek" data-time="${row.time}">${icon('play')}<span>Possible ball hit · ${row.time_interval_s.map(t => t.toFixed(2) + 's').join('–')}</span><span class="badge">${esc(row.review_status || 'unreviewed')}</span></button><div class="hit-actions">${['confirmed', 'rejected', 'unreviewed'].map(status => button(status === 'confirmed' ? 'Confirm hit' : status === 'rejected' ? 'Reject candidate' : 'Reset review', 'review-hit', status === 'confirmed' ? 'check' : '', 'small', `data-key="${esc(row.review_key)}" data-status="${status}" ${row.review_status === status ? 'disabled' : ''}`)).join('')}</div></div>`).join('')}<details><summary>How the analysis works & what it can conclude</summary><ol>${spatial.how_it_works.map(line => `<li>${esc(line)}</li>`).join('')}</ol><p>${esc(court.method)}</p><p>${esc(court.limitations)}</p><p>${esc(hits.method)}</p><p>${esc(hits.limitations)}</p><ul>${spatial.limits.map(line => `<li>${esc(line)}</li>`).join('')}</ul></details></section></section>`;
}

async function startEnhancement(calibrationData = null) {
  enhancementJob = await api('/api/enhance', {run: reportId, calibration: calibrationData});
  document.querySelector('#calibration-dialog').close();
  showEnhancementStatus();
}

function showEnhancementStatus() {
  const label = document.querySelector('#enhancement-status');
  if (label && enhancementJob) label.innerHTML = `<span class="spinner"></span> ${esc(enhancementJob.message)} ${button('Cancel', 'cancel-enhancement', 'stop', 'small')}`;
  document.querySelectorAll('[data-action=enhance], [data-action=calibrate]').forEach(el => el.disabled = Boolean(enhancementJob));
}

async function calibrationDialog(overlayOnly = false) {
  const dialog = document.querySelector('#calibration-dialog');
  calibration = {points: [], image: new Image(), frame: detail.samples[frameIndex]?.frame || 0, run: reportId, overlayOnly};
  dialog.innerHTML = `<div class="eyebrow">MARK THE COURT FLOOR</div><h2 id="calibration-title">Calibrate the court.</h2><p>Choose a frame where all four corners of a known rectangle are visible. Mark painted floor intersections in the order below. For a cropped court, choose the left or right service-line rectangle.</p><label class="field">Rectangle<select id="calibration-preset"><option value="full">Full singles court</option><option value="near">Near service line to near baseline</option><option value="far">Far baseline to far service line</option><option value="right_service">Centre to right sideline, between service lines</option><option value="left_service">Left sideline to centre, between service lines</option></select></label><label class="field">Frame to calibrate<select id="calibration-frame">${detail.samples.map(row => `<option value="${row.frame}" ${row.frame === calibration.frame ? 'selected' : ''}>${row.time.toFixed(2)}s</option>`).join('')}</select></label><p id="calibration-instruction"></p><canvas id="calibration-canvas" aria-label="Click the four court corners in order"></canvas><p id="calibration-count" role="status"></p><div class="dialog-actions">${button('Close', 'close-calibration')}${button('Reset points', 'reset-calibration')}${button('Apply & rebuild video', 'apply-calibration', 'check', 'primary', 'disabled')}</div>`;
  dialog.showModal();
  if (overlayOnly) document.querySelector('[data-action=apply-calibration]').textContent = 'Save court mapping';
  document.querySelector('#calibration-canvas').addEventListener('click', event => {
    if (calibration.points.length >= 4 || !calibration.image.complete) return;
    const canvas = event.currentTarget, rect = canvas.getBoundingClientRect();
    calibration.points.push([(event.clientX - rect.left) / rect.width * canvas.width, (event.clientY - rect.top) / rect.height * canvas.height]);
    drawCalibration();
  });
  await loadCalibrationFrame();
}

async function loadCalibrationFrame() {
  calibration.points = [];
  calibration.frame = Number(document.querySelector('#calibration-frame').value);
  const image = new Image();
  calibration.image = image;
  image.onload = () => { if (calibration?.image === image) drawCalibration(); };
  image.onerror = () => notify('The calibration frame could not be loaded.');
  image.src = '/api/calibration-frame?run=' + encodeURIComponent(calibration.run) + '&frame=' + calibration.frame;
}

function drawCalibration() {
  const canvas = document.querySelector('#calibration-canvas');
  if (!canvas || !calibration.image.naturalWidth) return;
  canvas.width = calibration.image.naturalWidth; canvas.height = calibration.image.naturalHeight;
  const ctx = canvas.getContext('2d'); ctx.drawImage(calibration.image, 0, 0);
  calibration.points.forEach((p, i) => {
    ctx.fillStyle = '#e7fb7e'; ctx.beginPath(); ctx.arc(...p, Math.max(4, canvas.width / 110), 0, Math.PI * 2); ctx.fill();
    ctx.font = `bold ${Math.max(14, canvas.width / 48)}px sans-serif`; ctx.fillText(String(i + 1), p[0] + 9, p[1] - 8);
  });
  const preset = document.querySelector('#calibration-preset').value;
  const steps = {full: ['Near baseline left', 'Near baseline right', 'Far baseline right', 'Far baseline left'], near: ['Near service line left', 'Near service line right', 'Near baseline right', 'Near baseline left'], far: ['Far baseline left', 'Far baseline right', 'Far service line right', 'Far service line left'], right_service: ['Near service centre', 'Near service right', 'Far service right', 'Far service centre'], left_service: ['Near service left', 'Near service centre', 'Far service centre', 'Far service left']}[preset];
  document.querySelector('#calibration-instruction').textContent = steps.map((s, i) => `${i + 1}. ${s}`).join(' → ') + ' (singles sidelines)';
  document.querySelector('#calibration-count').textContent = calibration.points.length === 4 ? 'Four points marked. The mapping will track forward from this frame until the camera changes or line tracking is lost.' : `Next: ${steps[calibration.points.length]}. ${calibration.points.length}/4 marked.`;
  document.querySelector('[data-action=apply-calibration]').disabled = calibration.points.length !== 4;
}

function failed(job) {
  mode = 'failed';
  updateHeader();
  let message = job.message;
  if (/No track is present|selected player could not be matched/.test(message)) message = 'We couldn’t follow the selected player through enough frames. Try a clear reference with the full body clearly visible, or add another view of the same player.';
  content.innerHTML = introduction('Let’s get<br>a <em>clearer view.</em>', 'This clip could not produce a complete analysis.', 'ANALYSIS NEEDS ANOTHER LOOK') + `<section class="panel failure"><h2>Your video hasn’t been changed.</h2><p>${esc(message)}</p>${button('Try this video again', 'retry', 'activity', 'primary')} ${button('Choose another video', 'new', 'upload')}</section>`;
}

const decisionStatus = status => ({work_on:'Practice priority',maintain:'Keep this habit',practice:'Training focus',limited:'Limited evidence',context_needed:'Needs match context',capture_first:'Recording priority'})[status] || 'Practice cue';

function evidenceLinks(moments, max = 2) {
  return (moments || []).slice(0, max).map(moment => `<button type="button" class="text-button" data-action="seek" data-time="${moment.time}">${icon('play')}${esc(moment.label)} · ${Number(moment.time).toFixed(2)}s</button>`).join('');
}

function renderCoaching(coaching) {
  if (!coaching) return '<div class="report-description">Decision feedback is unavailable for this saved report. Reopen a report with stored pose data.</div>';
  return `<section class="decision-section" data-feedback-version="${esc(coaching.version)}">
    <div class="section-header"><div><h2>Your next practice priorities.</h2><p>What to do, why it matters, and how to practise it.</p></div><span class="badge">EVIDENCE-LINKED DECISIONS</span></div>
    <ol class="priority-plan">${coaching.priorities.map((row, index) => `<li class="priority-item"><span class="priority-number">${index + 1}</span><div><div class="priority-top"><span>${esc(row.title)}</span><span class="badge ${row.status}">${decisionStatus(row.status)}</span></div><h3>${esc(row.decision)}</h3><p><strong>Why this priority:</strong> ${esc(row.finding)}</p><div class="priority-drill"><strong>Your next session</strong>${esc(row.drill)}</div>${evidenceLinks(row.moments)}</div></li>`).join('')}</ol>
    <div class="section-header"><div><h2>Stance, movement & playing decisions.</h2><p>Every area has an action. Evidence limits stay attached to the conclusion.</p></div></div>
    <div class="assessment-grid">${coaching.assessments.map(row => `<article class="panel assessment-card" data-assessment-id="${row.id}"><div class="feedback-heading"><h3>${icon(row.id === 'stance' ? 'person' : row.id === 'tactics' ? 'spark' : 'activity')}${esc(row.title)}</h3><span class="badge ${row.status}">${decisionStatus(row.status)}</span></div><p class="assessment-finding">${esc(row.finding)}</p><div class="decision-box"><span>Your decision</span><strong>${esc(row.decision)}</strong><p>${esc(row.reason)}</p></div>${row.evidence.length ? `<div class="decision-evidence">${row.evidence.map(value => `<div><strong>${esc(value.value)}${esc(value.unit)}</strong><span>${esc(value.label)}</span></div>`).join('')}</div>` : ''}${row.situational_choice ? `<div class="stance-choice"><strong>Choosing a stance</strong><p>${esc(row.situational_choice)}</p></div>` : ''}<details class="practice-detail"><summary>Practice drill & next-session goal</summary><p>${esc(row.drill)}</p><p><strong>Goal:</strong> ${esc(row.next_session_goal)}</p></details>${evidenceLinks(row.moments)}<p class="measurement-note">Evidence support: ${esc(row.confidence)}. ${esc(row.limitation)}</p></article>`).join('')}</div>
    <section class="game-plan-section"><div class="section-header"><div><h2>Defend, build, or attack?</h2><p>${esc(coaching.game_plan_scope)}</p></div></div><div class="game-plan-grid">${coaching.game_plan.map(row => `<article class="panel game-plan-card"><span class="game-plan-label">${esc(row.category)}</span><h3>${esc(row.situation)}</h3><p><strong>Decision:</strong> ${esc(row.decision)}</p><p class="game-plan-reason">${esc(row.reason)}</p></article>`).join('')}</div></section>
    <details class="coaching-method"><summary>Coaching basis and evidence limits</summary><p>${esc(coaching.method)}</p><p>Practice volumes are session goals, not validated performance benchmarks. Tactical scenarios are general guidance, not events automatically identified in your clip.</p><ul>${coaching.references.map(source => `<li><a href="${esc(source.url)}" target="_blank" rel="noopener noreferrer">${esc(source.title)}</a></li>`).join('')}</ul></details>
  </section>`;
}

function renderPracticePlan(coaching) {
  const priorities = coaching?.priorities || [];
  return `<section class="practice-section" id="practice-plan"><div class="section-header"><div><div class="eyebrow">YOUR NEXT SESSION</div><h2>What to work on</h2></div><span class="section-meta">${priorities.length} priorities</span></div><ol class="practice-grid">${priorities.map((row, index) => `<li class="panel practice-card priority-item"><div class="practice-card-top"><span class="practice-index">0${index + 1}</span><span>${esc(row.title)}</span></div><h3>${esc(row.decision)}</h3><p>${esc(row.finding)}</p><details class="practice-exercise"><summary>Try this in practice</summary><p>${esc(row.drill)}</p><p><strong>Goal:</strong> ${esc(row.next_session_goal)}</p></details><div class="practice-replay">${evidenceLinks(row.moments, 1)}</div></li>`).join('') || '<li class="panel practice-card"><h3>Start with a clear rally</h3><p>Keep your player in view from preparation through recovery to build a focused practice plan.</p></li>'}</ol></section>`;
}

function renderCourtOverview() {
  const match = report.broadcast, spatial = report.spatial;
  const zones = match?.zones || spatial?.court?.zones || [];
  const values = match?.zone_samples || spatial?.court?.zone_seconds || {};
  const total = Object.values(values).reduce((sum, value) => sum + value, 0);
  const path = match?.positions || spatial?.path || [];
  const distance = match?.travel_m ?? spatial?.court?.distance_m;
  const recovery = match ? `${match.recoveries.filter(row => row.returned).length}/${match.recoveries.length}` : null;
  const mapped = path.some(row => row.world);
  return `<section class="court-overview broadcast-panel" id="court-movement"><div class="section-header"><div><div class="eyebrow">COURT VISION</div><h2>Where you play. How you move.</h2></div><span class="section-meta">Position & recovery</span></div><div class="court-overview-grid"><div class="panel court-visual">${path.length ? courtMap({path, court: {zones}}, match ? 'broadcast-current-point' : 'court-current-point') : `<div class="court-placeholder"><svg viewBox="0 0 240 300" aria-hidden="true"><rect x="30" y="20" width="180" height="260"/><path d="M50 20v260M190 20v260M30 150h180M50 80h140M50 220h140M120 80v140"/></svg><p>Calibrate your court to map movement.</p></div>`}<span class="court-map-caption">${mapped ? 'Player travel · net at the top' : 'Camera view · mapping available with calibration'}</span></div><div class="panel court-insights"><div class="court-stat-row"><div><span>Distance covered</span><strong>${distance == null ? '—' : distance.toFixed(1)}<small>${distance == null ? '' : ' m'}</small></strong></div><div><span>${match ? 'Recovery returns' : 'Court coverage'}</span><strong>${recovery || (spatial?.court?.coverage == null ? '—' : pct(spatial.court.coverage))}</strong></div></div><h3>Court position</h3><div class="court-zone-bars">${zones.map(zone => `<div class="court-zone-bar"><span class="zone-dot" style="background:rgb(${[...zone.color].reverse().join(',')})"></span><span>${esc(zone.label)}</span><div><i style="width:${total ? (values[zone.id] || 0) / total * 100 : 0}%;background:rgb(${[...zone.color].reverse().join(',')})"></i></div><strong>${total ? pct((values[zone.id] || 0) / total) : '—'}</strong></div>`).join('') || '<p class="empty-copy">Court positions will appear after the playing surface is mapped.</p>'}</div><p class="court-scope">Zones describe court position. Travel is estimated from tracked movement.</p><div class="spatial-actions">${detail.source_video_id ? button('Calibrate court', 'calibrate', 'eye', 'small') : ''}${!match && report.match_view && detail.source_video_id ? button('Update court analysis', 'update-match', 'activity', 'small') : ''}</div><p id="match-update-status" role="status"></p></div></div></section>`;
}

function renderReportPage({exampleReport, summary, job, run, reportURL, videoURL, enhanced, originalSource, hasVideo, identifier}) {
  const first = report.coaching?.priorities?.[0];
  const score = report.ratings?.score;
  const video = `<section class="panel report-video"><div class="preview ${hasVideo ? '' : 'empty'}" id="report-stage">${hasVideo ? `<video id="report-video" data-original="${originalSource ? '1' : '0'}" ${originalSource ? 'controlslist="nofullscreen" disablepictureinpicture' : ''} controls playsinline preload="metadata" src="${videoURL}"></video><span class="video-label">${originalSource ? 'COURT & PLAYER TRACKING' : 'ANALYSED PLAYBACK'}</span>` : '<span class="video-label">SAMPLE MOVEMENT PLAYBACK</span>'}<canvas id="pose-canvas" width="960" height="540" aria-label="Recorded body keypoints"></canvas></div><div class="playback">${button('', 'play-pose', 'play', 'small', 'aria-label="Play movement sequence"')}<input type="range" id="frame-scrubber" min="0" max="${Math.max(0, detail.samples.length - 1)}" step="1" value="0" aria-label="Review video frame"><span id="frame-time">0:00</span></div>${courtControls()}</section>`;
  return `<div class="report-top"><div class="report-header"><div class="eyebrow">${exampleReport ? 'SAMPLE REPORT' : esc(report.player?.name || 'YOUR GAME') + ' / SESSION REVIEW'}</div><h1>${exampleReport ? 'A closer look at your game.' : 'Your game, in focus.'}</h1><p>${esc(job?.title || run?.name || 'Recorded analysis')}<span class="meta-divider">/</span>${report.handedness === 'right' ? 'Right' : 'Left'}-handed${report.session?.recorded_on ? `<span class="meta-divider">/</span>${esc(sessionDate(job || report.session))}` : ''}</p></div><div class="report-actions"><a class="button" href="${reportURL}" download="courtlab-feedback.json">${icon('download')}Download report</a>${button('Print feedback', 'print', 'file')}</div></div>
    <nav class="report-nav" aria-label="Report sections">${[['report-overview', 'Overview'], ['report-shot-counts', 'Shots'], ['court-movement', 'Court movement'], ['practice-plan', 'Practice plan'], ['report-details', 'Full analysis']].map(([id, label], i) => `<button class="${i ? '' : 'active'}" data-action="report-section" data-section="${id}">${label}</button>`).join('')}<span class="estimate-chip">${icon('activity')}Training estimates</span></nav>
    <section class="report-layout" id="report-overview">${video}<aside class="panel summary-panel session-summary"><div class="eyebrow">SESSION SNAPSHOT</div><div class="session-score"><strong>${score == null ? '↗' : score.toFixed(1)}</strong><span>${score == null ? 'YOUR NEXT STEP' : '/ 10 · movement index'}</span></div><h2>${esc(first?.decision || summary.headline)}</h2><p>${esc(first?.title || 'Review your movement and build your next practice session.')}</p><div class="session-metrics">${renderSummaryStats(summary)}</div>${button('See practice plan', 'report-section', 'spark', 'lime', 'data-section="practice-plan"')}</aside></section>
    ${renderReportShotCounts(report.shot_analysis)}
    ${renderCourtOverview()}
    ${renderPracticePlan(report.coaching)}
    <details class="panel report-disclosure" id="rally-review"><summary><span>${icon('video')}Rally review</span><small>Ball tracking, outcomes & corrections</small></summary>${renderShotReview(report.shot_analysis)}</details>
    <section class="panel moments-panel"><div class="section-header"><div><div class="eyebrow">BACK TO THE VIDEO</div><h2>Key moments</h2></div></div><div class="moment-grid">${report.moments.slice(0, 6).map(moment => `<button class="moment" data-action="seek" data-time="${moment.time}">${icon('play')}<span>${esc(moment.label)}</span><span class="time">${Number(moment.time).toFixed(2)}s</span></button>`).join('') || '<p class="empty-copy">Your movement highlights will appear here.</p>'}</div></section>
    <details class="panel report-disclosure" id="report-details"><summary><span>${icon('activity')}Full analysis</span><small>Movement scores, technique & measurements</small></summary><div class="report-detail-content">${renderRatings(report.ratings)}${renderCoaching(report.coaching)}${renderSpatial(report.spatial)}${renderPlayerIdentity(report.player_tracking)}<details class="measurements-panel"><summary>Body measurements</summary><div class="feedback-grid">${report.cards.map(card => `<article class="panel feedback-card"><div class="feedback-heading"><h3>${esc(card.title)}</h3><span class="badge">${card.status === 'measured' ? 'Measured' : 'Limited view'}</span></div><p>${esc(card.observation)}</p><div class="metric-pair">${card.evidence.map(metric => `<div><strong>${metric.value === null ? '—' : Math.round(metric.value)}${esc(metric.unit)}</strong><span>${esc(metric.label)}</span></div>`).join('')}</div><div class="cue"><strong>Practice cue</strong>${esc(card.cue)}</div>${card.time !== null ? evidenceLinks([{time: card.time, label: 'Watch moment'}], 1) : ''}<details><summary>Measurement detail</summary><p>${esc(card.limitation)}</p></details></article>`).join('')}</div></details></div></details>
    <details class="panel report-disclosure analysis-notes"><summary><span>${icon('file')}About this analysis</span><small>Coverage, method & evidence notes</small></summary><div class="report-detail-content"><p>Counts and ratings are training estimates from the visible movement in this recording. Sampled footage may miss shots; pose-only labels do not verify ball contact.</p>${renderProcessingScope(report.processing)}<section class="quality-panel">${report.quality_notes.length ? `<ul>${report.quality_notes.map(note => `<li>${esc(note)}</li>`).join('')}</ul>` : ''}</section><p>${esc(report.method_notes)}</p><details><summary>What this recording cannot establish</summary><ul>${report.not_assessed.map(item => `<li>${esc(item)}</li>`).join('')}</ul></details>${exampleReport ? '<p>This sample uses saved pose estimates. Its original video is not included.</p>' : ''}${job?.enhancement_warning ? `<p>${esc(job.enhancement_warning)}</p>` : ''}</div></details>`;
}

async function openReport(identifier, example = false) {
  courtOverlay?.destroy(); courtOverlay = null;
  mode = 'report';
  reportId = identifier;
  updateHeader();
  stopPlayback();
  content.innerHTML = '<div class="loading"><span class="spinner"></span>Putting your feedback in focus…</div>';
  try {
    const [loadedReport, loadedDetail] = await Promise.all([api('/api/feedback?id=' + encodeURIComponent(identifier)), api('/api/run?id=' + encodeURIComponent(identifier))]);
    if (mode !== 'report' || reportId !== identifier) return;
    report = loadedReport;
    strokeJob = report.stroke_job && ["running", "queued"].includes(report.stroke_job.status) ? report.stroke_job : null;
    detail = loadedDetail;
    if (report.player?.id) selectProfile(report.player.id);
    updateHeader();
    const run = state.runs.find(row => row.id === identifier);
    const summary = report.summary;
    const job = state.jobs.find(job => job.kind === 'pose' && job.result_run === identifier);
    const replacement = state.jobs.find(row => row.id === job?.replacement_job_id);
    if (replacement?.status === 'completed' && replacement.result_run && replacement.result_run !== identifier) return openReport(replacement.result_run);
    matchUpdateJob = replacement && ['queued', 'running'].includes(replacement.status) ? replacement : null;
    const exampleReport = example || (!job && !report.player);
    frameIndex = 0;
    history.replaceState(null, '', '#report=' + encodeURIComponent(identifier));
    const reportURL = '/api/feedback?id=' + encodeURIComponent(identifier);
    const enhanced = detail.enhanced;
    const originalSource = Boolean(detail.source_video_id);
    const hasVideo = enhanced || run?.overlay || originalSource;
    const videoURL = originalSource ? '/media/' + detail.source_video_id : enhanced ? '/api/enhanced-artifact?run=' + encodeURIComponent(identifier) + '&file=spatial_overlay.mp4' : '/api/artifact?run=' + encodeURIComponent(identifier) + '&file=overlay.mp4';
    content.innerHTML = renderReportPage({exampleReport, summary, job, run, reportURL, videoURL, enhanced, originalSource, hasVideo, identifier});
    enhancementJob = state.jobs.find(row => row.kind === 'enhance' && row.source_run === identifier && ['queued', 'running'].includes(row.status)) || null;
    showEnhancementStatus();
    showMatchUpdate();
    shotJob = state.jobs.find(row => row.kind === 'shots' && row.source_run === identifier && ['queued', 'running'].includes(row.status)) || null;
    showShotProgress();
    drawFrame();
    const video = document.querySelector('#report-video');
    if (video && originalSource && detail.samples[0]?.time > 0) video.addEventListener('loadedmetadata', () => {
      if (video.dataset.original === '1') video.currentTime = detail.samples[0].time;
    }, {once: true});
    if (video && originalSource) video.addEventListener('error', () => {
      if (video.dataset.original !== '1') return;
      if (enhanced || run?.overlay) {
        courtOverlay?.destroy(); courtOverlay = null;
        video.dataset.original = '0'; video.removeAttribute('controlslist');
        video.src = enhanced ? '/api/enhanced-artifact?run=' + encodeURIComponent(identifier) + '&file=spatial_overlay.mp4' : '/api/artifact?run=' + encodeURIComponent(identifier) + '&file=overlay.mp4';
        document.querySelector('.court-controls').style.display = 'none';
        document.querySelector('.video-label').textContent = 'RENDERED ANALYSIS · SOURCE CODEC UNAVAILABLE IN THIS BROWSER';
        video.addEventListener('timeupdate', () => { frameIndex = nearestFrame(video.currentTime + videoStart()); drawFrame(); });
      } else {
        const label = document.querySelector('#court-overlay-status');
        if (label) { label.dataset.state = 'unavailable'; label.textContent = 'This browser cannot decode the source video. Use an H.264 MP4 or generate an annotated video for this interval.'; }
      }
    });
    if (video && originalSource && detail.court_playback) courtOverlay = new CourtOverlay({video, run: identifier, zones: detail.court_zones, start: videoStart, onFrame: () => { frameIndex = nearestFrame(video.currentTime); drawFrame(); }, onStatus: (text, status) => { const label = document.querySelector('#court-overlay-status'); if (label) { label.textContent = text; label.dataset.state = status; } }});
    if (video && !courtOverlay) video.addEventListener('timeupdate', () => {
      frameIndex = nearestFrame(video.currentTime + videoStart());
      drawFrame();
    });
    window.scrollTo(0, 0);
  } catch (error) { content.innerHTML = `<section class="panel failure"><h2>We couldn’t open this feedback.</h2><p>${esc(error.message)}</p>${button('Back to upload', 'new', 'upload', 'primary')}</section>`; }
}

function nearestFrame(time) {
  let low = 0, high = detail.samples.length;
  while (low < high) { const middle = (low + high) >> 1; if (detail.samples[middle].time < time) low = middle + 1; else high = middle; }
  if (!low) return 0;
  if (low === detail.samples.length) return low - 1;
  return time - detail.samples[low - 1].time <= detail.samples[low].time - time ? low - 1 : low;
}

function videoStart() { return document.querySelector('#report-video')?.dataset.original === '1' ? 0 : report.spatial?.start_s ?? detail.samples[0]?.time ?? 0; }

function showMatchUpdate() {
  const label = document.querySelector('#match-update-status');
  if (label) label.textContent = matchUpdateJob ? matchUpdateJob.message : '';
  const button = document.querySelector('[data-action=update-match]');
  if (button) button.disabled = Boolean(matchUpdateJob);
}

function courtControls() {
  if (!detail.source_video_id) return '';
  return `<div class="court-controls"><label><input id="court-zones-toggle" type="checkbox" checked> Court zones</label><label>Court half<select id="court-zone-side"><option value="auto">Selected player / both if unknown</option><option value="near">Near half</option><option value="far">Far half</option><option value="both">Both halves</option></select></label>${button('Calibrate court', 'calibrate-overlay', 'eye', 'small')}${button('Fullscreen', 'fullscreen-court', 'eye', 'small')}<p id="court-overlay-status" role="status" data-state="loading">Mapping court independently of player visibility…</p></div>`;
}

function drawPlayerSample(ctx, frame) {
  if (!frame.target) return;
  ctx.save(); ctx.strokeStyle = '#d9fa77'; ctx.lineWidth = 2;
  const [x0, y0, x1, y1] = frame.target.bbox_xyxy;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  ctx.fillStyle = '#d9fa77'; ctx.beginPath(); ctx.arc((x0 + x1) / 2, y1, 4, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
}

function drawFrame() {
  const canvas = document.querySelector('#pose-canvas');
  if (!canvas || !detail?.samples.length) return;
  const frame = detail.samples[frameIndex];
  const video = document.querySelector('#report-video');
  const sourceMode = video?.dataset.original === '1';
  if (sourceMode && canvas.width !== detail.video.width) { canvas.width = detail.video.width; canvas.height = detail.video.height; }
  const scrubber = document.querySelector('#frame-scrubber');
  if (scrubber) scrubber.value = frameIndex;
  document.querySelector('#frame-time').textContent = Number(sourceMode ? video.currentTime : frame.time).toFixed(2) + 's';
  const dot = document.querySelector('#court-current-point');
  if (dot && report.spatial?.path.length) {
    const position = report.spatial.path.reduce((a, b) => Math.abs(b.time - frame.time) < Math.abs(a.time - frame.time) ? b : a);
    dot.setAttribute('visibility', position.world ? 'visible' : 'hidden');
    if (position.world) { dot.setAttribute('cx', 35 + (position.world[0] + 5.485) / 10.97 * 230); dot.setAttribute('cy', 15 + (position.world[1] - 11.885) / (29.77 - 11.885) * 340); }
  }
  const broadcastDot = document.querySelector('#broadcast-current-point');
  if (broadcastDot && report.broadcast?.positions.length) {
    const time = sourceMode ? video.currentTime : frame.time;
    const point = report.broadcast.positions.reduce((a, b) => Math.abs(b.time - time) < Math.abs(a.time - time) ? b : a);
    broadcastDot.setAttribute('visibility', Math.abs(point.time - time) <= .2 ? 'visible' : 'hidden');
    broadcastDot.setAttribute('cx', 35 + (point.world[0] + 5.485) / 10.97 * 230);
    broadcastDot.setAttribute('cy', 15 + (point.world[1] - 11.885) / (29.77 - 11.885) * 340);
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // Rendered videos already contain the model overlay.
  if (sourceMode && courtOverlay) courtOverlay.draw(ctx, video.currentTime, Math.abs(video.currentTime - frame.time) <= .16 ? frame : null);
  const shotFrame = sourceMode ? drawShotEvidence(ctx, video.currentTime) : null;
  if (video && !sourceMode || sourceMode && Math.abs(video.currentTime - frame.time) > .16) return;
  if (sourceMode && !shotFrame?.target) drawPlayerSample(ctx, frame);
  const points = frame.keypoints;
  if (!points) return;
  const width = detail.video.width || 2560, height = detail.video.height || 1440;
  const box = frame.target?.bbox_xyxy;
  let cropX = 0, cropY = 0, cropWidth = width, cropHeight = height;
  if (box && !sourceMode) {
    const bodyHeight = box[3] - box[1];
    cropWidth = Math.max((box[2] - box[0]) * 2, bodyHeight);
    cropHeight = bodyHeight * 1.45;
    cropX = (box[0] + box[2] - cropWidth) / 2;
    cropY = (box[1] + box[3] - cropHeight) / 2;
  }
  const scale = Math.min(canvas.width / cropWidth, canvas.height / cropHeight);
  const offsetX = (canvas.width - cropWidth * scale) / 2, offsetY = (canvas.height - cropHeight * scale) / 2;
  const xy = point => [(point[0] - cropX) * scale + offsetX, (point[1] - cropY) * scale + offsetY];
  for (const [a, b] of detail.skeleton) {
    const p = points[a], q = points[b];
    if (!p || !q || Math.min(p[2], q[2]) < .3) continue;
    ctx.strokeStyle = Math.min(p[2], q[2]) < .5 ? '#d1b57c' : '#d6f581';
    ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(...xy(p)); ctx.lineTo(...xy(q)); ctx.stroke();
  }
  points.forEach(point => {
    if (point[2] < .3) return;
    ctx.fillStyle = point[2] < .5 ? '#d1b57c' : '#e7f8be';
    ctx.beginPath(); ctx.arc(...xy(point), 3, 0, Math.PI * 2); ctx.fill();
  });
}

function stopPlayback() {
  if (playbackTimer) clearInterval(playbackTimer);
  playbackTimer = null;
}

function seek(time) {
  frameIndex = nearestFrame(time);
  const video = document.querySelector('#report-video');
  if (video) { video.currentTime = Math.max(0, time - videoStart()); video.pause(); }
  stopPlayback();
  const play = document.querySelector('[data-action="play-pose"]');
  if (play) { play.innerHTML = icon('play'); play.setAttribute('aria-label', 'Play movement sequence'); }
  drawFrame();
  document.querySelector('#report-stage').scrollIntoView({behavior: 'smooth', block: 'center'});
}

document.addEventListener('click', async event => {
  const el = event.target.closest('[data-action]');
  if (!el) return;
  const action = el.dataset.action;
  try {
    if (action === 'new') {
      stopPlayback(); activeJob = null; selected = null;
      sessionStorage.removeItem('courtlab-active-job');
      history.replaceState(null, '', location.pathname);
      landing(); window.scrollTo(0, 0);
    } else if (action === 'choose-file') document.querySelector('#video-file').click();
    else if (action === 'preview-players') await loadPlayerPreview();
    else if (action === 'cancel-player-preview') {
      await api('/api/cancel', {id: playerPreviewJob.id}); playerPreviewJob = null; renderPlayerPicker();
    }
    else if (action === 'choose-player') { chosenPlayer = el.dataset.id; manualPlayerBox = null; playerSelectionDirty = true; renderPlayerPicker(); }
    else if (action === 'draw-player-box') { drawPlayerBox = true; renderPlayerPicker(); }
    else if (action === 'add-player-view' || action === 'change-player') {
      appendPlayerView = action === 'add-player-view'; playerSelectionDirty = true; await loadPlayerPreview();
    }
    else if (action === 'hint-player') {
      playerPreview = await api('/api/player-preview?id=' + playerPreview.id + '&description=' + encodeURIComponent(clothingDescription));
      if (!Object.keys(playerPreview.color_hints).length) notify('Use a basic colour before shirt/top or shorts, for example “red shirt, black shorts”, then confirm the image.');
      renderPlayerPicker();
    }
    else if (action === 'confirm-player') {
      el.disabled = true;
      try {
        await api('/api/select-player', {video_id: selected.id, preview_id: playerPreview.id, candidate_id: chosenPlayer,
          box: manualPlayerBox, description: clothingDescription, append: appendPlayerView});
        state = await api('/api/state'); selected = state.videos.find(row => row.id === selected.id);
        playerSelectionDirty = false; appendPlayerView = false; renderPlayerPicker();
        notify('Selected player linked to ' + playerProfile().name + '.');
      } finally { if (el.isConnected) el.disabled = false; }
    }
    else if (action === 'enhance') { el.disabled = true; try { await startEnhancement(); } finally { if (!enhancementJob) el.disabled = false; } }
    else if (action === 'jump-rally') { seek(report.shot_analysis.start_s); }
    else if (action === 'report-section') {
      const section = document.getElementById(el.dataset.section);
      if (section) { if (section.tagName === 'DETAILS') section.open = true; section.scrollIntoView({behavior: 'smooth', block: 'start'}); }
      document.querySelectorAll('.report-nav button').forEach(button => button.classList.toggle('active', button.dataset.section === el.dataset.section));
    }
    else if (action === 'show-stroke-review') {
      const section = document.querySelector(report.stroke_overview ? '#overview-stroke-counts' : '#stroke-counts');
      if (section) { for (let parent = section.parentElement; parent; parent = parent.parentElement) if (parent.tagName === 'DETAILS') parent.open = true; section.querySelector('.stroke-review').open = true; section.scrollIntoView({behavior: 'smooth', block: 'start'}); }
    }
    else if (action === 'retry-stroke-scan') {
      strokeJob = await api('/api/stroke-scan', {run: reportId});
      report.stroke_job = strokeJob;
      document.querySelector('#report-shot-counts').outerHTML = renderReportShotCounts(report.shot_analysis);
    }
    else if (action === 'analyse-rally' || action === 'calculate-stroke-counts') {
      el.disabled = true; try { await startShotReview(); } finally { if (el.isConnected && !shotJob) el.disabled = false; }
    }
    else if (action === 'cancel-shot-review') {
      await api('/api/cancel', {id: shotJob.id}); shotJob = null; showShotProgress();
    }
    else if (action === 'review-shot') {
      const outcome = el.closest('.shot-event').querySelector('.shot-outcome-choice').value;
      await api('/api/shot-review', {job: report.shot_analysis.id, event: el.dataset.event, status: el.dataset.status, outcome});
      await reloadShotReview(report.shot_analysis.id);
    }
    else if (action === 'review-stroke') {
      el.disabled = true;
      try {
        const card = el.closest('.stroke-event');
        const stroke_type = card.querySelector('.stroke-choice').value;
        await api('/api/stroke-review', {job: card.dataset.strokeJob, stroke: el.dataset.stroke, status: el.dataset.status, stroke_type});
        if (card.dataset.strokeJob === report.stroke_overview?.id) await reloadStrokeOverview();
        else await reloadShotReview(report.shot_analysis.id);
      } finally { if (el.isConnected) el.disabled = false; }
    }
    else if (action === 'calibrate') await calibrationDialog();
    else if (action === 'calibrate-overlay') await calibrationDialog(true);
    else if (action === 'fullscreen-court') {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.querySelector('#report-stage').requestFullscreen();
    }
    else if (action === 'correct-player') {
      const source = state.jobs.find(row => row.kind === 'pose' && row.result_run === reportId);
      selected = state.videos.find(row => row.id === (source?.video_id || detail.source_video_id));
      if (!selected) throw new Error('The source video is unavailable. Upload the match again to choose a player.');
      history.replaceState(null, '', location.pathname); stopPlayback(); ready(); window.scrollTo(0, 0);
    }
    else if (action === 'update-match') {
      el.disabled = true;
      try { matchUpdateJob = await api('/api/update-match', {run: reportId}); showMatchUpdate(); }
      finally { if (!matchUpdateJob && el.isConnected) el.disabled = false; }
    }
    else if (action === 'detail-moment') {
      const source = state.jobs.find(row => row.kind === 'pose' && row.result_run === reportId);
      const time = document.querySelector('#report-video')?.currentTime + videoStart() || detail.samples[frameIndex]?.time || 0;
      selected = state.videos.find(row => row.id === (source?.video_id || detail.source_video_id));
      if (!selected) throw new Error('The original source video is needed for detailed interval analysis.');
      const start = Math.max(0, Math.min(selected.duration_s - 20, time - 10));
      history.replaceState(null, '', location.pathname); stopPlayback();
      ready({start: Math.round(start * 100) / 100, end: Math.min(selected.duration_s, Math.round((start + 20) * 100) / 100), mode: 'full', render: true});
      window.scrollTo(0, 0);
    }
    else if (action === 'review-hit') {
      await api('/api/hit-review', {run: reportId, key: el.dataset.key, status: el.dataset.status});
      const fresh = await api('/api/feedback?id=' + encodeURIComponent(reportId));
      report.spatial = fresh.spatial;
      document.querySelector('.spatial-section').outerHTML = renderSpatial(report.spatial);
      showEnhancementStatus();
      drawFrame();
      notify('Candidate review saved.');
    }
    else if (action === 'close-calibration') document.querySelector('#calibration-dialog').close();
    else if (action === 'reset-calibration') { calibration.points = []; drawCalibration(); }
    else if (action === 'apply-calibration') {
      if (calibration.points.length !== 4 || calibration.run !== reportId) return;
      el.disabled = true;
      try {
        const data = {points: calibration.points, preset: document.querySelector('#calibration-preset').value, frame_index: calibration.frame};
        if (calibration.overlayOnly) {
          await api('/api/court-calibration', {run: reportId, ...data});
          document.querySelector('#calibration-dialog').close(); courtOverlay?.invalidate();
          notify('Court mapping saved. Playback tracks it without rerunning the player analysis.');
        } else await startEnhancement(data);
      }
      finally { el.disabled = false; }
    }
    else if (action === 'cancel-enhancement') {
      await api('/api/cancel', {id: enhancementJob.id}); enhancementJob = null; showEnhancementStatus();
      document.querySelector('#enhancement-status').textContent = 'Court analysis cancelled. Your saved report is available.';
    }
    else if (action === 'create-profile') profileDialog();
    else if (action === 'close-profile') document.querySelector('#profile-dialog').close();
    else if (action === 'assign-video') {
      const profile = playerProfile();
      if (!profile) { profileDialog(); return; }
      el.disabled = true;
      try {
        await api('/api/assign-video', {video_id: el.dataset.id, profile_id: profile.id});
        state = await api('/api/state'); landing();
        notify('Video and existing reports added to ' + profile.name + '’s history.');
      } finally { el.disabled = false; }
    } else if (action === 'analyze-saved') {
      selected = state.videos.find(video => video.id === el.dataset.id && video.profile_id === activeProfileId);
      if (selected) ready();
    }
    else if (action === 'local-path') {
      if (!playerProfile()) { profileDialog(); return; }
      document.querySelector('#path-container').innerHTML = '<form class="path-form" id="path-form"><input class="input" name="path" placeholder="/home/you/Videos/forehand.mp4" aria-label="Full local video path" required><button class="button" type="submit">Import video</button></form>';
      document.querySelector('#path-form input').focus();
    } else if (action === 'sample' || action === 'open-report') await openReport(el.dataset.id, action === 'sample');
    else if (action === 'retry') ready();
    else if (action === 'cancel') { await api('/api/cancel', {id: activeJob.id}); activeJob = null; sessionStorage.removeItem('courtlab-active-job'); ready(); notify('Analysis cancelled. Your video is still here.'); }
    else if (action === 'switch-fast') {
      el.disabled = true; activeJob = await api('/api/restart-fast', {id: activeJob.id});
      sessionStorage.setItem('courtlab-active-job', activeJob.id); progress();
    }
    else if (action === 'seek') seek(Number(el.dataset.time));
    else if (action === 'print') window.print();
    else if (action === 'play-pose') {
      const video = document.querySelector('#report-video');
      if (video) { if (video.paused) { await video.play(); el.innerHTML = icon('pause'); } else { video.pause(); el.innerHTML = icon('play'); } }
      else if (playbackTimer) { stopPlayback(); el.innerHTML = icon('play'); }
      else { el.innerHTML = icon('pause'); playbackTimer = setInterval(() => { frameIndex = (frameIndex + 1) % detail.samples.length; drawFrame(); }, 100); }
    }
  } catch (error) { notify(error.message); }
});

document.addEventListener('click', event => {
  if (event.target.closest('#drop-zone') && !event.target.closest('button') && !busy) document.querySelector('#video-file').click();
});
document.addEventListener('change', async event => {
  if (event.target.id === 'video-file' && event.target.files[0]) upload(event.target.files[0]);
  else if (event.target.id === 'player-profile') { selectProfile(event.target.value); landing(); }
  else if (event.target.id === 'analysis-profile') {
    const select = event.target; select.disabled = true;
    try {
      const result = await api('/api/player-profile', {video_id: selected.id, profile_id: select.value});
      state = await api('/api/state'); selected = state.videos.find(row => row.id === result.video_id); ready();
    } catch (error) { select.disabled = false; notify(error.message); }
  }
  else if (event.target.id === 'calibration-frame') loadCalibrationFrame();
  else if (event.target.id === 'calibration-preset') { calibration.points = []; drawCalibration(); }
  else if (event.target.id === 'court-zones-toggle' && courtOverlay) { courtOverlay.enabled = event.target.checked; courtOverlay.requestedBucket = null; drawFrame(); }
  else if (event.target.id === 'court-zone-side' && courtOverlay) { courtOverlay.side = event.target.value; drawFrame(); }
  else if (event.target.id === 'shot-tracking-toggle') { shotOverlayEnabled = event.target.checked; drawFrame(); }
  else if (event.target.id === 'shot-history') { try { await reloadShotReview(event.target.value); } catch (error) { notify(error.message); } }
  else if (event.target.classList.contains('shot-outcome-choice')) {
    event.target.closest('.shot-event').querySelector('[data-status=confirmed]').disabled = event.target.value === 'unknown';
  }
  else if (event.target.classList.contains('stroke-choice')) {
    event.target.closest('.stroke-event').querySelector('[data-status=confirmed]').disabled = event.target.value === 'unknown';
  }
  else if (event.target.id === 'processing-mode' || ['start', 'end'].includes(event.target.name)) updateProcessingPlan();
});
document.addEventListener('input', event => {
  if (event.target.id === 'frame-scrubber') {
    frameIndex = Number(event.target.value); drawFrame();
    const video = document.querySelector('#report-video');
    if (video) video.currentTime = Math.max(0, detail.samples[frameIndex].time - videoStart());
  }
});
document.addEventListener('dragover', event => { const zone = event.target.closest('#drop-zone'); if (zone) { event.preventDefault(); zone.classList.add('dragover'); } });
document.addEventListener('dragleave', event => event.target.closest('#drop-zone')?.classList.remove('dragover'));
document.addEventListener('drop', event => {
  if (event.target.closest('#drop-zone')) { event.preventDefault(); if (event.dataTransfer.files[0]) upload(event.dataTransfer.files[0]); }
});
document.addEventListener('keydown', event => { if (event.target.id === 'drop-zone' && ['Enter', ' '].includes(event.key)) { event.preventDefault(); document.querySelector('#video-file').click(); } });

document.addEventListener('submit', async event => {
  event.preventDefault();
  const form = event.target;
  const submit = form.querySelector('button[type="submit"]');
  const old = submit.innerHTML;
  submit.disabled = true; submit.innerHTML = '<span class="spinner"></span> Working…';
  try {
    const body = Object.fromEntries(new FormData(form));
    if (form.id === 'profile-form') {
      const profile = await api('/api/profiles', body);
      state = await api('/api/state'); selectProfile(profile.id);
      document.querySelector('#profile-dialog').close(); landing();
      notify(profile.name + '’s profile is ready.');
    } else if (form.id === 'path-form') {
      const profile = playerProfile();
      if (!profile) throw new Error('Select a player profile first.');
      selected = await api('/api/import', {...body, profile_id: profile.id}); ready();
    }
    else if (form.id === 'analysis-form') {
      if (playerSelectionDirty || !selected.player_selection?.references?.length) throw new Error('Choose and confirm your player before analysing the match.');
      activeJob = await api('/api/jobs', {...body, kind: 'pose', target: 'appearance', video_id: selected.id, start: Number(body.start), end: Number(body.end), render_video: body.render_video === '1', stride: 1});
      sessionStorage.setItem('courtlab-active-job', activeJob.id); progress();
    }
    else if (form.id === 'manual-shot-form') {
      const video = document.querySelector('#report-video');
      await api('/api/shot-review', {job: report.shot_analysis.id, manual: true, status: 'confirmed',
        outcome: body.outcome, actor: body.actor, note: body.note, time: video.currentTime + videoStart()});
      await reloadShotReview(report.shot_analysis.id);
    }
    else if (form.id === 'manual-stroke-form') {
      const video = document.querySelector('#report-video');
      await api('/api/stroke-review', {job: form.dataset.strokeJob, manual: true, stroke_type: body.stroke_type,
        note: body.note, time: video.currentTime + videoStart()});
      if (form.dataset.strokeJob === report.stroke_overview?.id) await reloadStrokeOverview();
      else await reloadShotReview(report.shot_analysis.id);
    }
  } catch (error) {
    if (form.id === 'profile-form') document.querySelector('#profile-error').innerHTML = `<div class="error">${esc(error.message)}</div>`;
    else notify(error.message);
  }
  finally { if (submit.isConnected) { submit.disabled = false; submit.innerHTML = old; if (form.id === 'analysis-form') updateAnalysisReady(); } }
});

async function poll() {
  if (polling) return;
  polling = true;
  try {
    state = await api('/api/state'); updateHeader();
    if (mode === 'report' && strokeJob) {
      const updated = state.jobs.find(row => row.id === strokeJob.id);
      if (updated) {
        report.stroke_job = updated;
        if (updated.status === 'completed') { strokeJob = null; await reloadStrokeOverview(); }
        else if (['failed', 'cancelled', 'interrupted'].includes(updated.status)) {
          strokeJob = null;
          document.querySelector('#report-shot-counts').outerHTML = renderReportShotCounts(report.shot_analysis);
        } else {
          strokeJob = updated;
          const status = document.querySelector('#report-stroke-status');
          if (status) status.textContent = updated.message + (updated.progress ? ` · ${updated.progress.processed}/${updated.progress.total} pose samples` : '');
        }
      }
    }
    if (mode === 'report' && shotJob) {
      const updated = state.jobs.find(row => row.id === shotJob.id);
      if (updated?.status === 'completed') { shotJob = null; await reloadShotReview(updated.id); }
      else if (updated && ['failed', 'cancelled', 'interrupted'].includes(updated.status)) { shotJob = null; showShotProgress(); notify(updated.message); }
      else if (updated) { shotJob = updated; showShotProgress(); }
    }
    if (mode === 'ready' && playerPreviewJob) {
      const updated = state.jobs.find(row => row.id === playerPreviewJob.id);
      if (updated?.status === 'completed') {
        const currentVideoId = selected.id;
        const loadedPreview = await api('/api/player-preview?id=' + updated.id + '&description=' + encodeURIComponent(clothingDescription));
        if (mode !== 'ready' || selected?.id !== currentVideoId || playerPreviewJob?.id !== updated.id) return;
        playerPreview = loadedPreview;
        playerPreviewJob = null; renderPlayerPicker();
      } else if (updated && ['failed', 'interrupted', 'cancelled'].includes(updated.status)) {
        playerPreviewJob = null; renderPlayerPicker(); notify(updated.message);
      } else if (updated) {
        playerPreviewJob = updated;
        const label = document.querySelector('#player-preview-message');
        if (label) label.textContent = updated.message;
      }
    }
    if (mode === 'report' && enhancementJob) {
      const updated = state.jobs.find(row => row.id === enhancementJob.id);
      if (updated?.status === 'completed') { enhancementJob = null; await openReport(reportId); }
      else if (updated && ['failed', 'cancelled', 'interrupted'].includes(updated.status)) {
        enhancementJob = null; showEnhancementStatus();
        const label = document.querySelector('#enhancement-status'); if (label) label.textContent = updated.message;
      } else if (updated) { enhancementJob = updated; showEnhancementStatus(); }
    }
    if (mode === 'report') {
      const source = state.jobs.find(row => row.kind === 'pose' && row.result_run === reportId);
      const updated = state.jobs.find(row => row.id === source?.replacement_job_id);
      if (updated?.status === 'completed' && updated.result_run !== reportId) { matchUpdateJob = null; await openReport(updated.result_run); }
      else if (updated && ['queued', 'running'].includes(updated.status)) { matchUpdateJob = updated; showMatchUpdate(); }
      else if (matchUpdateJob && updated && ['failed', 'cancelled', 'interrupted'].includes(updated.status)) { matchUpdateJob = null; showMatchUpdate(); notify(updated.message); }
    }
    if (mode !== 'progress' || !activeJob) return;
    const updated = state.jobs.find(job => job.id === activeJob.id);
    if (!updated) return;
    const oldPhase = phase(activeJob);
    activeJob = updated;
    const replacement = state.jobs.find(row => row.id === updated.replacement_job_id) ||
      (['cancelled', 'interrupted'].includes(updated.status) ? state.jobs.find(row => row.video_id === updated.video_id && row.kind === 'pose' && row.processing_mode === 'fast' && ['queued', 'running'].includes(row.status)) : null);
    if (replacement && replacement.id !== updated.id) {
      activeJob = replacement;
      sessionStorage.setItem('courtlab-active-job', activeJob.id); progress(); return;
    }
    if (updated.status === 'completed') {
      sessionStorage.removeItem('courtlab-active-job');
      if (updated.result_run) await openReport(updated.result_run);
      else failed({...updated, message: 'The analysis finished without a feedback report. Please run it again.'});
    } else if (['failed', 'interrupted', 'cancelled'].includes(updated.status)) {
      sessionStorage.removeItem('courtlab-active-job'); failed(updated);
    } else if (phase(updated) !== oldPhase) progress();
    else { const label = document.querySelector('#progress-message'); if (label) label.textContent = friendlyProgress(updated.message); }
    updateWorkProgress();
  } catch (_) { if (mode === 'progress') notify('The local engine is unreachable. Reconnecting…'); }
  finally { polling = false; }
}

async function init() {
  try {
    state = await api('/api/state');
    state.profiles ||= [];
    restoreProfile();
    const savedJob = sessionStorage.getItem('courtlab-active-job');
    let job = state.jobs.find(row => row.id === savedJob);
    for (let i = 0; i < 5 && job?.replacement_job_id; i++) job = state.jobs.find(row => row.id === job.replacement_job_id);
    if (job && ['cancelled', 'interrupted'].includes(job.status)) job = state.jobs.find(row => row.video_id === job.video_id && row.kind === 'pose' && row.processing_mode === 'fast' && ['queued', 'running'].includes(row.status)) || job;
    if (job && ['queued', 'running'].includes(job.status)) {
      if (job.profile_id) selectProfile(job.profile_id);
      activeJob = job; selected = state.videos.find(video => video.id === job.video_id); progress();
    } else if (job?.status === 'completed' && job.result_run) {
      sessionStorage.removeItem('courtlab-active-job');
      await openReport(job.result_run);
    } else if (location.hash.startsWith('#report=')) await openReport(decodeURIComponent(location.hash.slice(8)));
    else landing();
  } catch (_) { content.innerHTML = '<section class="panel failure"><h2>The local model is offline.</h2><p>Start the dashboard with ./start-dashboard.sh, then reload this page.</p></section>'; }
}
window.addEventListener('hashchange', () => {
  if (!state) return;
  if (!location.hash) { stopPlayback(); landing(); }
  else if (location.hash.startsWith('#report=')) {
    const identifier = decodeURIComponent(location.hash.slice(8));
    if (mode !== 'report' || reportId !== identifier) openReport(identifier);
  }
});
init();
setInterval(poll, 2000);
