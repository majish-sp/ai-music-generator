"""Pure-Python polyphonic WAV synthesizer for generated MIDI note timelines."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SAMPLE_RATE = 44100


def _synthesize_note_wave(
    freq: float,
    duration_sec: float,
    velocity: int,
    instrument_key: str,
) -> np.ndarray:
    """Synthesize a single expressive polyphonic voice in float32."""
    dur = max(0.06, float(duration_sec))

    if instrument_key in ("synth_pad", "string_ensemble"):
        attack_sec = 0.14 if instrument_key == "synth_pad" else 0.09
        release_sec = 0.30
    elif instrument_key == "marimba":
        attack_sec = 0.005
        release_sec = 0.12
    else:
        attack_sec = 0.012
        release_sec = 0.18

    total_sec = dur + release_sec
    n_samples = max(int(total_sec * SAMPLE_RATE), 1)
    t = np.linspace(0.0, total_sec, n_samples, endpoint=False, dtype=np.float32)

    two_pi_f = 2.0 * np.pi * freq

    if instrument_key == "acoustic_grand_piano":
        signal = (
            1.00 * np.sin(two_pi_f * t)
            + 0.42 * np.sin(2.0 * two_pi_f * t) * np.exp(-t * 3.5)
            + 0.18 * np.sin(3.0 * two_pi_f * t) * np.exp(-t * 5.0)
            + 0.07 * np.sin(4.0 * two_pi_f * t) * np.exp(-t * 7.0)
        )
        decay_env = np.exp(-t * 1.4)
    elif instrument_key == "electric_piano":
        signal = (
            1.00 * np.sin(two_pi_f * t)
            + 0.28 * np.sin(2.0 * two_pi_f * t) * np.exp(-t * 2.5)
            + 0.16 * np.sin(7.0 * two_pi_f * t) * np.exp(-t * 18.0)
        )
        decay_env = np.exp(-t * 1.1)
    elif instrument_key == "marimba":
        signal = (
            1.00 * np.sin(two_pi_f * t)
            + 0.35 * np.sin(4.0 * two_pi_f * t) * np.exp(-t * 24.0)
        )
        decay_env = np.exp(-t * 5.5)
    elif instrument_key == "acoustic_guitar":
        signal = (
            1.00 * np.sin(two_pi_f * t)
            + 0.48 * np.sin(2.0 * two_pi_f * t) * np.exp(-t * 4.0)
            + 0.22 * np.sin(3.0 * two_pi_f * t) * np.exp(-t * 6.5)
        )
        decay_env = np.exp(-t * 2.2)
    elif instrument_key == "string_ensemble":
        signal = (
            0.55 * np.sin(two_pi_f * t)
            + 0.45 * np.sin(two_pi_f * 1.003 * t)
            + 0.25 * np.sin(2.0 * two_pi_f * t)
            + 0.12 * np.sin(3.0 * two_pi_f * 0.998 * t)
        )
        decay_env = np.ones_like(t)
    elif instrument_key == "synth_pad":
        signal = (
            0.60 * np.sin(two_pi_f * t)
            + 0.40 * np.sin(two_pi_f * 1.004 * t)
            + 0.28 * np.sin(0.5 * two_pi_f * t)
            + 0.18 * np.sin(2.0 * two_pi_f * 0.997 * t)
        )
        decay_env = np.ones_like(t)
    else:  # lead_synth
        signal = (
            0.85 * np.sin(two_pi_f * t)
            + 0.32 * np.sin(3.0 * two_pi_f * t)
            + 0.16 * np.sin(5.0 * two_pi_f * t)
        )
        decay_env = np.exp(-t * 0.8)

    # Envelope: smooth linear attack + sustain/decay + release tail
    env = np.ones_like(t)
    att_samples = min(int(attack_sec * SAMPLE_RATE), n_samples)
    if att_samples > 0:
        env[:att_samples] = np.linspace(0.0, 1.0, att_samples, dtype=np.float32)

    rel_start = min(int(dur * SAMPLE_RATE), n_samples)
    if rel_start < n_samples:
        rel_len = n_samples - rel_start
        env[rel_start:] *= np.linspace(1.0, 0.0, rel_len, dtype=np.float32)

    amp = (max(20, min(127, int(velocity))) / 127.0) * 0.22
    return (signal * decay_env * env * amp).astype(np.float32)


def render_events_to_wav(
    events: List[Dict[str, Any]],
    output_wav_path: Path,
    instrument_key: str = "acoustic_grand_piano",
) -> Path:
    """Render generated note events into a stereo 16-bit PCM WAV file."""
    if not events:
        raise ValueError("Cannot render WAV audio from empty note events.")

    max_end = max(
        float(ev["start_sec"]) + max(0.06, float(ev["duration_sec"])) for ev in events
    )
    tail_sec = 0.45
    total_samples = int(np.ceil((max_end + tail_sec) * SAMPLE_RATE))
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    for ev in events:
        pitch = int(ev["pitch"])
        freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        voice = _synthesize_note_wave(
            freq=freq,
            duration_sec=float(ev["duration_sec"]),
            velocity=int(ev.get("velocity", 85)),
            instrument_key=instrument_key,
        )

        start_idx = max(0, int(round(float(ev["start_sec"]) * SAMPLE_RATE)))
        end_idx = min(total_samples, start_idx + len(voice))
        if end_idx <= start_idx:
            continue

        segment = voice[: end_idx - start_idx]
        # Subtle stereo spread across piano register
        pan = 0.5 + ((pitch - 60) / 48.0) * 0.16
        pan = max(0.28, min(0.72, pan))
        left_gain = float(np.sqrt(1.0 - pan))
        right_gain = float(np.sqrt(pan))

        stereo[start_idx:end_idx, 0] += segment * left_gain
        stereo[start_idx:end_idx, 1] += segment * right_gain

    # Soft limiting + peak normalization (-1 dBFS)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        if peak > 0.95:
            stereo = np.tanh(stereo / max(peak, 1.0) * 1.35)
            peak = float(np.max(np.abs(stereo)))
        stereo = stereo * (0.89 / max(peak, 1e-6))

    pcm16 = np.clip(stereo * 32767.0, -32767, 32767).astype("<i2")

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    return output_wav_path
