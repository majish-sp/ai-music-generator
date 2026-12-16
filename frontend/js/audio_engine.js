/**
 * Polyphonic Web Audio API Synthesizer for real-time preview of LSTM-generated MIDI events.
 */
class StudioAudioEngine {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.events = [];
    this.duration = 0;
    this.waveform = "triangle";
    this.instrument = "acoustic_grand_piano";
    this.volume = 0.75;
    this.loop = false;

    this.isPlaying = false;
    this.pauseOffset = 0;
    this.startTimestamp = 0;
    this.schedulerTimer = null;
    this.nextEventIndex = 0;
    this.activeVoices = new Set();
    this.onTimeUpdate = null;
    this.onEnded = null;
    this.rafId = null;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.volume;

      // Soft studio limiter/compressor to prevent clipping on dense chords
      const compressor = this.ctx.createDynamicsCompressor();
      compressor.threshold.value = -14;
      compressor.knee.value = 18;
      compressor.ratio.value = 6;
      this.masterGain.connect(compressor);
      compressor.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
  }

  loadTrack(track) {
    this.stop();
    this.events = Array.isArray(track.events) ? track.events : [];
    this.duration = Number(track.duration_sec || 0);
    this.waveform = track.synth_wave || "triangle";
    this.instrument = track.instrument || "acoustic_grand_piano";
    this.pauseOffset = 0;
    if (this.onTimeUpdate) {
      this.onTimeUpdate(0, this.duration);
    }
  }

  setVolume(val) {
    this.volume = Math.max(0, Math.min(1, Number(val)));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.02);
    }
  }

  setWaveform(wave) {
    this.waveform = wave || "triangle";
  }

  setInstrument(instrumentKey) {
    this.instrument = instrumentKey || "acoustic_grand_piano";
  }

  setLoop(enabled) {
    this.loop = Boolean(enabled);
  }

  getActiveVoiceCount() {
    return this.activeVoices.size;
  }

  midiToFreq(midi) {
    return 440 * Math.pow(2, (midi - 69) / 12);
  }

  play() {
    if (!this.events.length) return;
    this.ensureContext();
    if (this.isPlaying) return;

    if (this.pauseOffset >= this.duration) {
      this.pauseOffset = 0;
    }

    this.isPlaying = true;
    this.startTimestamp = this.ctx.currentTime - this.pauseOffset;
    this.nextEventIndex = this.events.findIndex((ev) => ev.start_sec >= this.pauseOffset);
    if (this.nextEventIndex === -1) {
      this.nextEventIndex = this.events.length;
    }

    this.schedulerTimer = window.setInterval(() => this._scheduleAhead(), 35);
    this._scheduleAhead();
    this._tickVisuals();
  }

  pause() {
    if (!this.isPlaying) return;
    this.pauseOffset = this.getCurrentTime();
    this._haltAudio();
  }

  stop() {
    this.pauseOffset = 0;
    this._haltAudio();
    if (this.onTimeUpdate) {
      this.onTimeUpdate(0, this.duration);
    }
  }

  seek(seconds) {
    const clamped = Math.max(0, Math.min(this.duration, Number(seconds)));
    const wasPlaying = this.isPlaying;
    this._haltAudio();
    this.pauseOffset = clamped;
    if (this.onTimeUpdate) {
      this.onTimeUpdate(clamped, this.duration);
    }
    if (wasPlaying) {
      this.play();
    }
  }

  getCurrentTime() {
    if (!this.isPlaying || !this.ctx) return this.pauseOffset;
    return Math.min(this.duration, Math.max(0, this.ctx.currentTime - this.startTimestamp));
  }

  _haltAudio() {
    this.isPlaying = false;
    if (this.schedulerTimer) {
      clearInterval(this.schedulerTimer);
      this.schedulerTimer = null;
    }
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    for (const voice of this.activeVoices) {
      try {
        voice.gain.gain.cancelScheduledValues(this.ctx.currentTime);
        voice.gain.gain.setTargetAtTime(0.0001, this.ctx.currentTime, 0.02);
        voice.osc.stop(this.ctx.currentTime + 0.06);
        if (voice.subOsc) {
          voice.subOsc.stop(this.ctx.currentTime + 0.06);
        }
      } catch (_) {
        // Ignore already-stopped nodes
      }
    }
    this.activeVoices.clear();
  }

  _scheduleAhead() {
    if (!this.isPlaying || !this.ctx) return;
    const nowOffset = this.ctx.currentTime - this.startTimestamp;
    const lookaheadEnd = nowOffset + 0.25;

    while (
      this.nextEventIndex < this.events.length &&
      this.events[this.nextEventIndex].start_sec <= lookaheadEnd
    ) {
      const ev = this.events[this.nextEventIndex];
      const audioStart = this.startTimestamp + ev.start_sec;
      const dur = Math.max(0.08, ev.duration_sec);
      this._triggerVoice(ev.pitch, audioStart, dur, ev.velocity || 85);
      this.nextEventIndex += 1;
    }
  }

  _triggerVoice(pitch, startTime, duration, velocity) {
    const freq = this.midiToFreq(pitch);
    const osc = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();

    const isPadOrStrings =
      this.instrument === "synth_pad" || this.instrument === "string_ensemble";
    const isEpOrMarimba =
      this.instrument === "electric_piano" || this.instrument === "marimba";

    osc.type = this.waveform;
    osc.frequency.setValueAtTime(freq, startTime);

    // Subtle second harmonic / detuned shimmer oscillator for richer studio tone
    const subOsc = this.ctx.createOscillator();
    const subGain = this.ctx.createGain();
    subOsc.type = isPadOrStrings ? "sawtooth" : "sine";
    subOsc.frequency.setValueAtTime(
      isPadOrStrings ? freq * 1.004 : freq * 2.0,
      startTime
    );
    subGain.gain.value = isPadOrStrings ? 0.35 : isEpOrMarimba ? 0.22 : 0.18;

    filter.type = "lowpass";
    const cutoff = isPadOrStrings
      ? 1800 + (velocity / 127) * 1400
      : 2400 + (velocity / 127) * 2600;
    filter.frequency.setValueAtTime(cutoff, startTime);

    const peak = Math.max(0.04, (velocity / 127) * 0.21);
    const attack = isPadOrStrings ? 0.08 : 0.014;
    const release = isPadOrStrings
      ? Math.min(0.28, duration * 0.45 + 0.08)
      : Math.min(0.18, duration * 0.35);

    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(peak, startTime + attack);
    gain.gain.exponentialRampToValueAtTime(
      Math.max(0.02, peak * (isPadOrStrings ? 0.78 : 0.52)),
      startTime + duration
    );
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration + release);

    osc.connect(filter);
    subOsc.connect(subGain);
    subGain.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);

    const voiceRef = { osc, subOsc, gain };
    this.activeVoices.add(voiceRef);
    osc.onended = () => this.activeVoices.delete(voiceRef);

    const stopAt = startTime + duration + release + 0.04;
    osc.start(startTime);
    subOsc.start(startTime);
    osc.stop(stopAt);
    subOsc.stop(stopAt);
  }

  _tickVisuals() {
    if (!this.isPlaying) return;
    const current = this.getCurrentTime();
    if (this.onTimeUpdate) {
      this.onTimeUpdate(current, this.duration);
    }
    if (current >= this.duration && this.duration > 0) {
      if (this.loop) {
        this.stop();
        this.play();
        return;
      }
      this.stop();
      if (this.onEnded) this.onEnded();
      return;
    }
    this.rafId = requestAnimationFrame(() => this._tickVisuals());
  }
}

window.StudioAudioEngine = StudioAudioEngine;
