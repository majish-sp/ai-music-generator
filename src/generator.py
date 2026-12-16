"""Autoregressive LSTM music generation, MIDI export, and track library management."""

from __future__ import annotations

import json
import math
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mido
import numpy as np

from config import GENERATED_DIR, INSTRUMENT_PRESETS, MOOD_PRESETS
from src.audio_export import render_events_to_wav
from src.dataset import sanitize_genre
from src.model import get_model_status, keras, load_model_artifacts

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_pitch_to_name(pitch: int) -> str:
    """Convert a MIDI pitch number (0-127) to scientific pitch notation (e.g., C4)."""
    octave = (pitch // 12) - 1
    return f"{NOTE_NAMES[pitch % 12]}{octave}"


def resolve_model_genre(requested_genre: str) -> str:
    """Resolve which trained model directory to use without faking missing models."""
    normalized = sanitize_genre(requested_genre)
    if get_model_status(normalized)["trained"]:
        return normalized
    if normalized != "all" and get_model_status("all")["trained"]:
        return "all"
    raise FileNotFoundError(
        f"No trained LSTM model found for '{normalized}' (or 'all'). "
        "Please prepare a MIDI dataset and train the model first."
    )


def select_seed_sequence(
    seeds: List[Dict[str, Any]],
    mood: str,
    rng: random.Random,
) -> Tuple[List[int], Dict[str, Any]]:
    """Select an authentic corpus seed sequence aligned with the requested mood."""
    if not seeds:
        raise ValueError("Model has no seed sequences available in seeds.json.")

    preset = MOOD_PRESETS.get(mood, MOOD_PRESETS["uplifting"])
    preferred_mode = preset["preferred_mode"]
    density_target = preset["density_target"]

    densities = sorted(float(s.get("density", 1.0)) for s in seeds)
    low_q = densities[len(densities) // 3]
    high_q = densities[(2 * len(densities)) // 3]

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for seed in seeds:
        score = 0.0
        if seed.get("mode") == preferred_mode:
            score += 2.0
        d = float(seed.get("density", 1.0))
        if density_target == "low" and d <= low_q:
            score += 1.5
        elif density_target == "medium" and low_q <= d <= high_q:
            score += 1.5
        elif density_target == "high" and d >= high_q:
            score += 1.5
        # Small jitter so repeated generations start from varied musical phrases
        score += rng.uniform(0.0, 0.9)
        scored.append((score, seed))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_pool = [item[1] for item in scored[: max(1, min(8, len(scored)))]]
    chosen = rng.choice(top_pool)
    return list(chosen["tokens"]), chosen


def sample_next_token(
    probabilities: np.ndarray,
    temperature: float,
    recent_tokens: List[int],
    top_k: int = 28,
    top_p: float = 0.92,
) -> int:
    """Sample a token index from LSTM softmax probabilities using temperature, top-k, and top-p."""
    probs = np.asarray(probabilities, dtype=np.float64).copy()

    # Never sample <PAD> (0) or <UNK> (1)
    if len(probs) > 2:
        probs[0] = 0.0
        probs[1] = 0.0

    # Mild repetition penalty for tokens repeated heavily in recent window
    if recent_tokens:
        tail = recent_tokens[-6:]
        for tok_id in set(tail):
            count = tail.count(tok_id)
            if count >= 2 and 0 <= tok_id < len(probs):
                probs[tok_id] *= 0.45 ** (count - 1)

    total = probs.sum()
    if total <= 0.0 or not np.isfinite(total):
        valid_ids = np.arange(2, len(probs)) if len(probs) > 2 else np.arange(len(probs))
        return int(np.random.choice(valid_ids))

    probs /= total

    # Apply temperature in log-probability space
    safe_temp = max(0.25, min(float(temperature), 2.0))
    logits = np.log(np.maximum(probs, 1e-12)) / safe_temp
    logits -= np.max(logits)
    exp_probs = np.exp(logits)
    exp_probs /= exp_probs.sum()

    # Top-K filtering
    k = min(max(1, int(top_k)), len(exp_probs))
    if k < len(exp_probs):
        top_indices = np.argpartition(exp_probs, -k)[-k:]
        mask = np.zeros_like(exp_probs, dtype=bool)
        mask[top_indices] = True
        exp_probs = np.where(mask, exp_probs, 0.0)

    # Nucleus (Top-P) filtering
    sorted_idx = np.argsort(exp_probs)[::-1]
    sorted_probs = exp_probs[sorted_idx]
    cumulative = np.cumsum(sorted_probs)
    cutoff_idx = int(np.searchsorted(cumulative, top_p, side="right")) + 1
    keep_idx = sorted_idx[: max(1, cutoff_idx)]
    filtered = np.zeros_like(exp_probs)
    filtered[keep_idx] = exp_probs[keep_idx]

    filtered_sum = filtered.sum()
    if filtered_sum <= 0.0 or not np.isfinite(filtered_sum):
        return int(sorted_idx[0])
    filtered /= filtered_sum

    return int(np.random.choice(len(filtered), p=filtered))


def parse_token(token: str) -> Optional[Tuple[List[int], float, float]]:
    """Decode a compound token '<pitches>|<dur>|<delta>' into MIDI pitches and beat timings."""
    parts = token.split("|")
    if len(parts) != 3:
        return None
    pitch_part, dur_part, delta_part = parts
    try:
        pitches = [
            max(21, min(108, int(p)))
            for p in pitch_part.split(".")
            if p.strip()
        ]
        duration = max(0.25, float(dur_part))
        step_delta = max(0.25, float(delta_part))
        if not pitches:
            return None
        return pitches, duration, step_delta
    except ValueError:
        return None


def tokens_to_midi_and_events(
    tokens: List[str],
    output_midi_path: Path,
    bpm: int = 110,
    instrument_key: str = "acoustic_grand_piano",
    mood: str = "uplifting",
) -> Tuple[List[Dict[str, Any]], float]:
    """Convert generated tokens into a Standard MIDI File (.mid) and JSON note-event timeline."""
    instrument = INSTRUMENT_PRESETS.get(
        instrument_key, INSTRUMENT_PRESETS["acoustic_grand_piano"]
    )
    mood_preset = MOOD_PRESETS.get(mood, MOOD_PRESETS["uplifting"])
    vel_min, vel_max = mood_preset["velocity_range"]
    vel_mid = (vel_min + vel_max) / 2.0
    vel_amp = (vel_max - vel_min) / 2.0

    ticks_per_beat = 480
    sec_per_beat = 60.0 / max(40, min(220, int(bpm)))

    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    track.append(mido.MetaMessage("track_name", name="AI Music Generator", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(int(bpm)), time=0))
    track.append(
        mido.Message("program_change", program=int(instrument["program"]), channel=0, time=0)
    )

    scheduled_messages: List[Tuple[int, int, mido.Message]] = []
    events: List[Dict[str, Any]] = []
    current_beat = 0.0
    max_end_beat = 0.0

    for step_idx, token in enumerate(tokens):
        parsed = parse_token(token)
        if parsed is None:
            continue
        pitches, duration_beats, step_delta = parsed

        if step_idx > 0:
            current_beat += step_delta

        # Subtle expressive dynamics wave across musical phrases
        phrase_wave = math.sin(step_idx * 0.35)
        beat_accent = 5 if (round(current_beat * 4) % 4 == 0) else -2
        velocity = int(max(30, min(127, vel_mid + vel_amp * 0.65 * phrase_wave + beat_accent)))

        start_tick = int(round(current_beat * ticks_per_beat))
        dur_ticks = max(60, int(round(duration_beats * ticks_per_beat)))
        end_tick = start_tick + dur_ticks

        start_sec = round(current_beat * sec_per_beat, 4)
        dur_sec = round(duration_beats * sec_per_beat, 4)
        max_end_beat = max(max_end_beat, current_beat + duration_beats)

        for pitch in pitches:
            # Sort priority: note_off (0) before note_on (1) if occurring at exact same tick
            scheduled_messages.append(
                (
                    start_tick,
                    1,
                    mido.Message("note_on", note=pitch, velocity=velocity, channel=0, time=0),
                )
            )
            scheduled_messages.append(
                (
                    end_tick,
                    0,
                    mido.Message("note_off", note=pitch, velocity=0, channel=0, time=0),
                )
            )
            events.append(
                {
                    "pitch": pitch,
                    "note_name": midi_pitch_to_name(pitch),
                    "start_beat": round(current_beat, 3),
                    "duration_beat": round(duration_beats, 3),
                    "start_sec": start_sec,
                    "duration_sec": dur_sec,
                    "velocity": velocity,
                }
            )

    scheduled_messages.sort(key=lambda item: (item[0], item[1]))
    last_tick = 0
    for tick, _, msg in scheduled_messages:
        delta_tick = max(0, tick - last_tick)
        track.append(msg.copy(time=delta_tick))
        last_tick = tick

    track.append(mido.MetaMessage("end_of_track", time=ticks_per_beat))
    output_midi_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(output_midi_path))

    total_duration_sec = round(max_end_beat * sec_per_beat, 2)
    events.sort(key=lambda e: (e["start_sec"], e["pitch"]))
    return events, total_duration_sec


def generate_music(
    genre: str = "classical",
    mood: str = "uplifting",
    instrument: str = "acoustic_grand_piano",
    length: int = 160,
    temperature: float = 0.85,
    bpm: Optional[int] = None,
    seed: Optional[int] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Generate a new musical sequence with the trained LSTM model and export a MIDI file."""
    requested_genre = sanitize_genre(genre)
    mood_key = mood.strip().lower() if mood else "uplifting"
    if mood_key not in MOOD_PRESETS:
        mood_key = "uplifting"

    instrument_key = instrument.strip().lower() if instrument else "acoustic_grand_piano"
    if instrument_key not in INSTRUMENT_PRESETS:
        instrument_key = "acoustic_grand_piano"

    effective_bpm = int(bpm) if bpm else int(MOOD_PRESETS[mood_key]["default_bpm"])
    effective_bpm = max(50, min(200, effective_bpm))

    # Apply subtle mood temperature bias while honoring user slider
    effective_temp = max(
        0.3,
        min(1.6, float(temperature) + float(MOOD_PRESETS[mood_key]["temperature_bias"]) * 0.5),
    )

    if progress_callback:
        progress_callback(
            {
                "stage": "loading_model",
                "percent": 5.0,
                "message": "Loading trained LSTM neural network & vocabulary...",
            }
        )

    model_genre = resolve_model_genre(requested_genre)
    model, vocab, seeds = load_model_artifacts(model_genre)

    seq_length = int(vocab["sequence_length"])
    id_to_token: List[str] = vocab["id_to_token"]

    rng = random.Random(seed)
    if seed is not None:
        np.random.seed(seed)

    seed_tokens, seed_meta = select_seed_sequence(seeds, mood_key, rng)
    pattern = list(seed_tokens[-seq_length:])
    generated_ids: List[int] = []

    target_steps = max(32, min(512, int(length)))

    for step in range(target_steps):
        input_arr = np.array([pattern], dtype=np.int32)
        preds = keras.ops.convert_to_numpy(model(input_arr, training=False))[0]
        next_id = sample_next_token(
            preds,
            temperature=effective_temp,
            recent_tokens=generated_ids,
        )
        generated_ids.append(next_id)
        pattern.append(next_id)
        pattern = pattern[1:]

        if step % 4 == 0:
            time.sleep(0.001)

        if progress_callback and (step % 4 == 0 or step + 1 == target_steps):
            percent = 10.0 + ((step + 1) / target_steps) * 82.0
            progress_callback(
                {
                    "stage": "generating",
                    "step": step + 1,
                    "total_steps": target_steps,
                    "percent": round(percent, 1),
                    "message": f"Generating musical events with LSTM ({step + 1}/{target_steps})...",
                }
            )

    generated_tokens = [
        id_to_token[idx] for idx in generated_ids if 0 <= idx < len(id_to_token)
    ]

    if progress_callback:
        progress_callback(
            {
                "stage": "exporting",
                "percent": 95.0,
                "message": "Encoding polyphonic MIDI & WAV audio...",
            }
        )

    track_id = f"ai_music_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    midi_filename = f"{track_id}.mid"
    wav_filename = f"{track_id}.wav"
    midi_path = GENERATED_DIR / midi_filename
    wav_path = GENERATED_DIR / wav_filename
    meta_path = GENERATED_DIR / f"{track_id}.json"

    events, duration_sec = tokens_to_midi_and_events(
        tokens=generated_tokens,
        output_midi_path=midi_path,
        bpm=effective_bpm,
        instrument_key=instrument_key,
        mood=mood_key,
    )

    if not events:
        raise RuntimeError(
            "Model generation produced no playable notes. Try retraining with more MIDI data."
        )

    render_events_to_wav(
        events=events,
        output_wav_path=wav_path,
        instrument_key=instrument_key,
    )

    track_record: Dict[str, Any] = {
        "track_id": track_id,
        "title": f"{requested_genre.title()} · {MOOD_PRESETS[mood_key]['label']}",
        "genre": requested_genre,
        "model_used": model_genre,
        "mood": mood_key,
        "mood_label": MOOD_PRESETS[mood_key]["label"],
        "instrument": instrument_key,
        "instrument_label": INSTRUMENT_PRESETS[instrument_key]["label"],
        "synth_wave": INSTRUMENT_PRESETS[instrument_key]["synth_wave"],
        "bpm": effective_bpm,
        "temperature": round(float(temperature), 2),
        "length_steps": target_steps,
        "note_count": len(events),
        "duration_sec": duration_sec,
        "seed_source": seed_meta.get("source_file"),
        "midi_filename": midi_filename,
        "wav_filename": wav_filename,
        "download_url": f"/api/tracks/{track_id}/download",
        "wav_download_url": f"/api/tracks/{track_id}/download-wav",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "events": events,
    }

    meta_path.write_text(json.dumps(track_record, indent=2), encoding="utf-8")

    if progress_callback:
        progress_callback(
            {
                "stage": "completed",
                "percent": 100.0,
                "track": track_record,
                "message": "Composition ready!",
            }
        )

    return track_record


def _enrich_track_urls(data: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure older track metadata also includes WAV download fields."""
    track_id = data.get("track_id", "")
    if track_id:
        data.setdefault("wav_filename", f"{track_id}.wav")
        data.setdefault("wav_download_url", f"/api/tracks/{track_id}/download-wav")
    return data


def list_generated_tracks(include_events: bool = False) -> List[Dict[str, Any]]:
    """Return metadata for all generated tracks ordered newest first."""
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    tracks: List[Dict[str, Any]] = []

    for json_file in sorted(GENERATED_DIR.glob("*.json"), reverse=True):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            midi_file = GENERATED_DIR / data.get("midi_filename", "")
            if not midi_file.exists():
                continue
            data = _enrich_track_urls(data)
            if not include_events:
                data = {k: v for k, v in data.items() if k != "events"}
            tracks.append(data)
        except Exception:
            continue

    tracks.sort(key=lambda t: t.get("created_at", ""), reverse=True)
    return tracks


def get_track_metadata(track_id: str) -> Dict[str, Any]:
    """Load full track metadata including note events for a specific generated composition."""
    safe_id = Path(track_id).name
    meta_path = GENERATED_DIR / f"{safe_id}.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Generated track '{safe_id}' not found.")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    return _enrich_track_urls(data)


def get_track_midi_path(track_id: str) -> Path:
    """Return the path to the generated .mid file for download."""
    meta = get_track_metadata(track_id)
    midi_path = GENERATED_DIR / meta["midi_filename"]
    if not midi_path.exists():
        raise FileNotFoundError(f"MIDI file for track '{track_id}' is missing.")
    return midi_path


def get_track_wav_path(track_id: str) -> Path:
    """Return the path to the generated .wav file, synthesizing on-demand if needed."""
    meta = get_track_metadata(track_id)
    wav_filename = meta.get("wav_filename") or f"{meta['track_id']}.wav"
    wav_path = GENERATED_DIR / wav_filename
    if not wav_path.exists():
        render_events_to_wav(
            events=meta.get("events", []),
            output_wav_path=wav_path,
            instrument_key=meta.get("instrument", "acoustic_grand_piano"),
        )
    return wav_path


def delete_track(track_id: str) -> None:
    """Delete a generated track's JSON metadata, MIDI file, and WAV audio."""
    safe_id = Path(track_id).name
    for ext in (".json", ".mid", ".wav"):
        target = GENERATED_DIR / f"{safe_id}{ext}"
        if target.exists():
            target.unlink()
