/**
 * Interactive HTML5 Canvas Piano Roll visualizer for generated MIDI events.
 */
class PianoRollCanvas {
  constructor(canvasEl, onSeek) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.onSeek = onSeek;
    this.events = [];
    this.duration = 0;
    this.currentTime = 0;
    this.minPitch = 48;
    this.maxPitch = 84;

    this._bindEvents();
    this.resize();
  }

  _bindEvents() {
    const ro = new ResizeObserver(() => this.resize());
    ro.observe(this.canvas.parentElement);

    this.canvas.addEventListener("click", (e) => {
      if (!this.duration || !this.onSeek) return;
      const rect = this.canvas.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      this.onSeek(ratio * this.duration);
    });
  }

  resize() {
    const parent = this.canvas.parentElement;
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(300, parent.clientWidth);
    const height = Math.max(200, parent.clientHeight);
    this.canvas.width = width * dpr;
    this.canvas.height = height * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.width = width;
    this.height = height;
    this.render();
  }

  setTrack(track) {
    this.events = Array.isArray(track?.events) ? track.events : [];
    this.duration = Number(track?.duration_sec || 0);
    this.currentTime = 0;

    if (this.events.length) {
      const pitches = this.events.map((e) => e.pitch);
      this.minPitch = Math.max(21, Math.min(...pitches) - 3);
      this.maxPitch = Math.min(108, Math.max(...pitches) + 3);
      if (this.maxPitch - this.minPitch < 16) {
        this.maxPitch = Math.min(108, this.minPitch + 16);
      }
    }
    this.render();
  }

  setPlayhead(seconds) {
    this.currentTime = Number(seconds || 0);
    this.render();
  }

  render() {
    const ctx = this.ctx;
    const w = this.width || 600;
    const h = this.height || 300;
    ctx.clearRect(0, 0, w, h);

    // Subtle horizontal pitch grid
    const pitchSpan = Math.max(12, this.maxPitch - this.minPitch + 1);
    const rowH = h / pitchSpan;

    for (let p = this.minPitch; p <= this.maxPitch; p++) {
      const y = h - (p - this.minPitch + 1) * rowH;
      const isOctaveC = p % 12 === 0;
      ctx.fillStyle = isOctaveC ? "rgba(56, 189, 248, 0.06)" : "rgba(148, 163, 184, 0.025)";
      ctx.fillRect(0, y, w, Math.max(1, rowH - 1));
    }

    if (!this.events.length || this.duration <= 0) {
      return;
    }

    // Vertical time grid lines every 2 seconds
    const stepSec = this.duration > 30 ? 4 : 2;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.09)";
    ctx.lineWidth = 1;
    for (let t = stepSec; t < this.duration; t += stepSec) {
      const x = (t / this.duration) * w;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Draw MIDI note blocks
    for (const ev of this.events) {
      const x = (ev.start_sec / this.duration) * w;
      const noteW = Math.max(4, (ev.duration_sec / this.duration) * w);
      const y = h - (ev.pitch - this.minPitch + 1) * rowH + 1;
      const noteH = Math.max(4, rowH - 2);

      const isActive =
        this.currentTime >= ev.start_sec &&
        this.currentTime <= ev.start_sec + ev.duration_sec;

      const grad = ctx.createLinearGradient(x, y, x + noteW, y);
      if (isActive) {
        grad.addColorStop(0, "#38bdf8");
        grad.addColorStop(1, "#e879f9");
        ctx.shadowColor = "rgba(56, 189, 248, 0.85)";
        ctx.shadowBlur = 12;
      } else {
        grad.addColorStop(0, "rgba(59, 130, 246, 0.82)");
        grad.addColorStop(1, "rgba(139, 92, 246, 0.82)");
        ctx.shadowBlur = 0;
      }

      ctx.fillStyle = grad;
      this._roundRect(ctx, x, y, noteW, noteH, 3);
      ctx.fill();
    }
    ctx.shadowBlur = 0;

    // Playhead cursor
    const playX = (this.currentTime / this.duration) * w;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.shadowColor = "#38bdf8";
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.moveTo(playX, 0);
    ctx.lineTo(playX, h);
    ctx.stroke();
    ctx.shadowBlur = 0;
  }

  _roundRect(ctx, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + width, y, x + width, y + height, r);
    ctx.arcTo(x + width, y + height, x, y + height, r);
    ctx.arcTo(x, y + height, x, y, r);
    ctx.arcTo(x, y, x + width, y, r);
    ctx.closePath();
  }
}

window.PianoRollCanvas = PianoRollCanvas;
