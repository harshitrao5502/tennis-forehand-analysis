'use strict';

// Floor graphics have their own timeline. Player markers and measurements do
// not inherit the availability of these lightweight court-only observations.
window.CourtOverlay = class CourtOverlay {
  constructor({video, run, zones, start, onFrame, onStatus}) {
    Object.assign(this, {video, run, zones, start, onFrame, onStatus});
    this.enabled = true; this.side = 'auto'; this.end = null; this.endConfirmedAt = null;
    this.samples = []; this.pending = null; this.alive = true;
    this.lastTime = null; this.lastStatus = ''; this.requestedBucket = null;
    this.retryAt = 0; this.generation = 0;
    this.refresh = () => { if (this.alive) this.onFrame(); };
    this.seek = () => {
      this.end = null; this.lastTime = null; this.requestedBucket = null;
      this.generation += 1; this.pending?.abort(); this.pending = null;
      this.refresh();
    };
    for (const name of ['loadeddata', 'timeupdate', 'pause', 'seeked']) video.addEventListener(name, this.refresh);
    video.addEventListener('seeking', this.seek);
    this.loop = () => {
      if (!this.alive) return;
      this.refresh();
      if (video.requestVideoFrameCallback) this.frameHandle = video.requestVideoFrameCallback(this.loop);
      else this.frameHandle = requestAnimationFrame(this.loop);
    };
    this.loop();
    queueMicrotask(this.refresh);
  }

  destroy() {
    this.alive = false; this.pending?.abort();
    if (this.video.cancelVideoFrameCallback) this.video.cancelVideoFrameCallback(this.frameHandle);
    else cancelAnimationFrame(this.frameHandle);
    for (const name of ['loadeddata', 'timeupdate', 'pause', 'seeked']) this.video.removeEventListener(name, this.refresh);
    this.video.removeEventListener('seeking', this.seek);
  }

  invalidate() { this.samples = []; this.requestedBucket = null; this.seek(); }

  status(value, state) {
    if (value === this.lastStatus) return;
    this.lastStatus = value; this.onStatus(value, state);
  }

  async load(time) {
    if (!this.enabled || this.pending || !this.alive || performance.now() < this.retryAt) return;
    const last = this.samples.at(-1)?.time ?? -1;
    const inside = this.samples.length && time >= this.samples[0].time && time <= last;
    if (inside && (this.video.paused || last - time > .65)) return;
    const bucket = Math.floor(time);
    if (this.requestedBucket === bucket) return;
    this.requestedBucket = bucket;
    const controller = new AbortController(), generation = this.generation;
    this.pending = controller;
    try {
      const response = await fetch('/api/court-overlay?run=' + encodeURIComponent(this.run) + '&time=' + Math.max(0, time), {signal: controller.signal, cache: 'no-store'});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Court playback could not load.');
      if (!this.alive || generation !== this.generation) return;
      const current = this.video.currentTime + this.start();
      if (current < data.start_s - .3 || current > data.end_s + .3) { this.requestedBucket = null; return; }
      const merged = new Map(this.samples.map(row => [row.time, row]));
      data.samples.forEach(row => merged.set(row.time, row));
      this.samples = [...merged.values()].filter(row => row.time >= current - 2 && row.time <= current + 4).sort((a, b) => a.time - b.time);
      this.retryAt = 0;
    } catch (error) {
      if (error.name !== 'AbortError' && this.alive && generation === this.generation) {
        this.status(error.message, 'unavailable'); this.retryAt = performance.now() + 2500; this.requestedBucket = null;
      }
    } finally {
      if (this.pending === controller) this.pending = null;
      if (this.alive && generation === this.generation) this.refresh();
    }
  }

  mapping(time) {
    let before = null, after = null;
    for (const row of this.samples) {
      if (row.time <= time) before = row;
      if (row.time >= time) { after = row; break; }
    }
    if (before && after && before.court && after.court && after.time - before.time <= .25 &&
        before.court.segment === after.court.segment) {
      const mix = (time - before.time) / Math.max(.001, after.time - before.time);
      const a = before.court.world_to_image, b = after.court.world_to_image;
      return a.map((row, i) => row.map((v, j) => v / a[2][2] * (1 - mix) + b[i][j] / b[2][2] * mix));
    }
    // Do not hold a pre-cut plane through a missing/invalid observation.
    if (before && after && (!before.court || !after.court)) return null;
    const nearest = [before, after].filter(Boolean).sort((a, b) => Math.abs(a.time - time) - Math.abs(b.time - time))[0];
    return nearest?.court && Math.abs(nearest.time - time) <= .12 ? nearest.court.world_to_image : null;
  }

  draw(ctx, time, measuredFrame) {
    ctx.canvas.dataset.courtMapped = 'false'; ctx.canvas.dataset.courtTime = String(time);
    if (!this.enabled) { this.status('Court zones off', 'off'); return; }
    if (this.video.readyState < 2) { this.status('Loading video for court mapping…', 'loading'); return; }
    this.load(time);
    const matrix = this.mapping(time);
    if (!matrix) {
      this.end = null;
      this.status(this.pending ? 'Mapping this court view…' : 'Court not mapped in this view · use Calibrate court if needed', this.pending ? 'loading' : 'unavailable');
      return;
    }
    if (this.lastTime !== null && Math.abs(time - this.lastTime) > .6) this.end = null;
    this.lastTime = time;
    if (measuredFrame?.target) {
      let point = measuredFrame.target.court_position;
      if (!point) {
        const [x0, , x1, y] = measuredFrame.target.bbox_xyxy, x = (x0 + x1) / 2;
        const [a, b, c] = matrix;
        const p = a[0] - x * c[0], q = a[1] - x * c[1], r = x * c[2] - a[2];
        const s = b[0] - y * c[0], t = b[1] - y * c[1], u = y * c[2] - b[2];
        const determinant = p * t - q * s;
        if (Math.abs(determinant) > 1e-8) point = [(r * t - q * u) / determinant, (p * u - r * s) / determinant];
      }
      if (point && point.every(Number.isFinite) && Math.abs(point[0]) <= 9 && point[1] >= -8 && point[1] <= 32) {
        this.end = point[1] < 11.885 ? 'far' : 'near'; this.endConfirmedAt = time;
      }
    }
    if (this.endConfirmedAt !== null && Math.abs(time - this.endConfirmedAt) > 2.5) this.end = null;
    const side = this.side === 'auto' ? this.end || 'both' : this.side;
    for (const far of side === 'both' ? [false, true] : [side === 'far']) this.drawHalf(ctx, matrix, far);
    ctx.canvas.dataset.courtMapped = 'true';
    this.status((side === 'both' ? 'Both court halves' : side === 'far' ? 'Far court half' : 'Near court half') + ' · position zones · player markers use measured frames', 'mapped');
  }

  drawHalf(ctx, matrix, far) {
    const pixel = (x, y) => {
      if (far) { x = -x; y = 23.77 - y; }
      const d = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2];
      if (d <= 1e-5) return null;
      return [(matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / d, (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / d];
    };
    ctx.save();
    for (const zone of this.zones) {
      const points = [[-5.485, zone.start], [5.485, zone.start], [5.485, zone.end], [-5.485, zone.end]].map(p => pixel(...p));
      if (!points.every(p => p && p.every(Number.isFinite))) continue;
      ctx.globalAlpha = .19; ctx.fillStyle = `rgb(${[...zone.color].reverse().join(',')})`;
      ctx.beginPath(); ctx.moveTo(...points[0]); points.slice(1).forEach(p => ctx.lineTo(...p)); ctx.closePath(); ctx.fill();
      // Put text in the visible part of a band when the rest extends beyond
      // a cropped baseline. Tiny far-court bands keep their colour only.
      const visible = this.clipPolygon(points, ctx.canvas.width, ctx.canvas.height);
      if (visible.length < 3) continue;
      const font = Math.max(10, ctx.canvas.width / 51);
      const ys = visible.map(p => p[1]), xs = visible.map(p => p[0]);
      if (Math.max(...ys) - Math.min(...ys) < font * 1.1 || Math.max(...xs) - Math.min(...xs) < zone.label.length * font * .65) continue;
      const label = [visible.reduce((sum, p) => sum + p[0], 0) / visible.length, visible.reduce((sum, p) => sum + p[1], 0) / visible.length + font / 3];
      ctx.globalAlpha = .9; ctx.font = `bold ${font}px sans-serif`;
      ctx.textAlign = 'center'; ctx.lineWidth = 3; ctx.strokeStyle = '#ffffffaa'; ctx.fillStyle = '#172c24';
      ctx.strokeText(zone.label, label[0], label[1]); ctx.fillText(zone.label, label[0], label[1]);
    }
    ctx.restore();
  }

  clipPolygon(points, width, height) {
    let polygon = points;
    for (const [axis, bound, sign] of [[0, 3, 1], [0, width - 3, -1], [1, 8, 1], [1, height - 38, -1]]) {
      const result = [];
      for (let i = 0; i < polygon.length; i++) {
        const a = polygon[i], b = polygon[(i + 1) % polygon.length];
        const insideA = sign * (a[axis] - bound) >= 0, insideB = sign * (b[axis] - bound) >= 0;
        if (insideA) result.push(a);
        if (insideA !== insideB) {
          const mix = (bound - a[axis]) / (b[axis] - a[axis]);
          result.push([a[0] + mix * (b[0] - a[0]), a[1] + mix * (b[1] - a[1])]);
        }
      }
      polygon = result;
    }
    return polygon;
  }
};
