"""MIDI preprocessing pipeline: parses MIDI files into quantized polyphonic sequences."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from music21 import chord, converter, note

from config import (
    DEFAULT_SEQUENCE_LENGTH,
    MAX_DURATION_BEATS,
    MAX_STEP_DELTA_BEATS,
    MIN_TOKEN_FREQUENCY,
    MODELS_DIR,
    QUANTIZE_GRID,
)
from src.dataset import list_midi_files, sanitize_genre

logger = logging.getLogger(__name__)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

ALLOWED_QUANT_VALUES = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]


def quantize_value(value: float, max_value: float, allow_zero: bool = False) -> float:
    """Snap a duration or step delta in beats to the nearest musical grid value."""
    clamped = max(0.0 if allow_zero else QUANTIZE_GRID, min(float(value), max_value))
    candidates = ([0.0] if allow_zero else []) + [
        v for v in ALLOWED_QUANT_VALUES if v <= max_value
    ]
    if not candidates:
        candidates = [QUANTIZE_GRID]
    return min(candidates, key=lambda c: abs(c - clamped))


def _format_duration(val: float) -> str:
    return f"{val:.2f}".rstrip("0").rstrip(".") or "0"


def extract_events_from_midi(midi_path: Path) -> Tuple[List[str], Dict[str, object]]:
    """Parse a single MIDI file into quantized polyphonic event tokens and musical metadata.

    Each token has the format:
        "<sorted_midi_pitches>|<duration_beats>|<step_delta_beats>"
    Example:
        "60.64.67|1|0.5"
    """
    score = converter.parse(str(midi_path))

    # Estimate musical mode (major/minor) for mood-aligned seed selection
    mode = "major"
    try:
        analyzed_key = score.analyze("key")
        if analyzed_key and analyzed_key.mode in ("major", "minor"):
            mode = analyzed_key.mode
    except Exception:
        pass

    flat_notes = score.flatten().notes
    grouped: Dict[float, List[Tuple[int, float]]] = defaultdict(list)

    for element in flat_notes:
        q_offset = round(float(element.offset) / QUANTIZE_GRID) * QUANTIZE_GRID
        raw_dur = float(element.quarterLength) if element.quarterLength else QUANTIZE_GRID
        q_dur = quantize_value(raw_dur, MAX_DURATION_BEATS, allow_zero=False)

        if isinstance(element, note.Note):
            midi_pitch = int(element.pitch.midi)
            if 21 <= midi_pitch <= 108:
                grouped[q_offset].append((midi_pitch, q_dur))
        elif isinstance(element, chord.Chord):
            for p in element.pitches:
                midi_pitch = int(p.midi)
                if 21 <= midi_pitch <= 108:
                    grouped[q_offset].append((midi_pitch, q_dur))

    if not grouped:
        return [], {"mode": mode, "density": 0.0, "avg_pitch": 60.0}

    sorted_offsets = sorted(grouped.keys())
    tokens: List[str] = []
    all_pitches: List[int] = []
    prev_offset = sorted_offsets[0]

    for idx, offset in enumerate(sorted_offsets):
        items = grouped[offset]
        unique_pitches = sorted({pitch for pitch, _ in items})[:4]
        if not unique_pitches:
            continue

        # Representative duration for the simultaneous note/chord group
        durations = [dur for _, dur in items]
        rep_dur = quantize_value(float(np.median(durations)), MAX_DURATION_BEATS, allow_zero=False)

        if idx == 0:
            step_delta = 0.25
        else:
            raw_delta = offset - prev_offset
            step_delta = quantize_value(raw_delta, MAX_STEP_DELTA_BEATS, allow_zero=False)
        prev_offset = offset

        pitch_str = ".".join(str(p) for p in unique_pitches)
        token = f"{pitch_str}|{_format_duration(rep_dur)}|{_format_duration(step_delta)}"
        tokens.append(token)
        all_pitches.extend(unique_pitches)

    total_beats = max((sorted_offsets[-1] - sorted_offsets[0]), 1.0)
    density = len(tokens) / total_beats
    avg_pitch = float(np.mean(all_pitches)) if all_pitches else 60.0

    metadata = {
        "mode": mode,
        "density": round(density, 3),
        "avg_pitch": round(avg_pitch, 2),
        "source_file": midi_path.name,
    }
    return tokens, metadata


def preprocess_dataset(
    genre: str = "all",
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """Preprocess all MIDI files for a genre into training sequences, vocabulary, and seeds."""
    normalized_genre = sanitize_genre(genre)
    midi_files = list_midi_files(normalized_genre)

    if not midi_files:
        raise FileNotFoundError(
            f"No MIDI files found for genre '{normalized_genre}'. "
            "Upload .mid files or prepare the built-in corpus first."
        )

    song_streams: List[Tuple[List[str], Dict[str, object]]] = []
    failed_files: List[Dict[str, str]] = []
    total_files = len(midi_files)

    for idx, midi_path in enumerate(midi_files, start=1):
        try:
            tokens, meta = extract_events_from_midi(midi_path)
            if len(tokens) >= 8:
                song_streams.append((tokens, meta))
            else:
                failed_files.append(
                    {"file": midi_path.name, "reason": "Fewer than 8 valid musical events"}
                )
        except Exception as exc:
            logger.warning("Failed parsing %s: %s", midi_path, exc)
            failed_files.append({"file": midi_path.name, "reason": str(exc)})

        if progress_callback:
            progress_callback(
                {
                    "stage": "preprocessing",
                    "current": idx,
                    "total": total_files,
                    "percent": round((idx / total_files) * 100, 1),
                    "message": f"Parsing MIDI {idx}/{total_files}: {midi_path.name}",
                }
            )

    if not song_streams:
        raise ValueError(
            f"Could not extract usable note sequences from any MIDI files in '{normalized_genre}'."
        )

    # Build vocabulary
    token_counts = Counter()
    for tokens, _ in song_streams:
        token_counts.update(tokens)

    min_freq = MIN_TOKEN_FREQUENCY if len(token_counts) > 120 else 1
    kept_tokens = sorted(
        tok for tok, count in token_counts.items() if count >= min_freq
    )
    if len(kept_tokens) < 12:
        kept_tokens = sorted(token_counts.keys())

    id_to_token = [PAD_TOKEN, UNK_TOKEN] + kept_tokens
    token_to_id = {tok: idx for idx, tok in enumerate(id_to_token)}
    unk_id = token_to_id[UNK_TOKEN]

    # Determine effective sequence length (gracefully adapt if dataset songs are short)
    max_song_len = max(len(tokens) for tokens, _ in song_streams)
    effective_seq_len = min(int(sequence_length), max(4, max_song_len - 1))

    sequences_x: List[List[int]] = []
    targets_y: List[int] = []
    seeds: List[Dict[str, object]] = []

    for tokens, meta in song_streams:
        encoded = [token_to_id.get(tok, unk_id) for tok in tokens]
        if len(encoded) <= effective_seq_len:
            continue

        # Collect genuine seed phrase(s) from the opening/middle of this real piece
        if len(seeds) < 180:
            seeds.append(
                {
                    "tokens": encoded[:effective_seq_len],
                    "mode": meta["mode"],
                    "density": meta["density"],
                    "avg_pitch": meta["avg_pitch"],
                    "source_file": meta["source_file"],
                }
            )

        for i in range(0, len(encoded) - effective_seq_len):
            target = encoded[i + effective_seq_len]
            if target == unk_id:
                continue
            window = encoded[i : i + effective_seq_len]
            sequences_x.append(window)
            targets_y.append(target)

    if not sequences_x:
        raise ValueError(
            "Not enough consecutive tokens to create training sequences. "
            "Add longer or additional MIDI files."
        )

    x_arr = np.array(sequences_x, dtype=np.int32)
    y_arr = np.array(targets_y, dtype=np.int32)

    model_dir = MODELS_DIR / normalized_genre
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab_payload = {
        "genre": normalized_genre,
        "sequence_length": effective_seq_len,
        "vocab_size": len(id_to_token),
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
    }
    (model_dir / "vocab.json").write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")
    (model_dir / "seeds.json").write_text(json.dumps(seeds, indent=2), encoding="utf-8")
    np.savez_compressed(model_dir / "sequences.npz", X=x_arr, y=y_arr)

    meta_payload = {
        "genre": normalized_genre,
        "files_found": total_files,
        "files_parsed": len(song_streams),
        "files_failed": len(failed_files),
        "failed_details": failed_files[:20],
        "total_tokens": sum(len(t) for t, _ in song_streams),
        "vocab_size": len(id_to_token),
        "sequence_length": effective_seq_len,
        "num_sequences": int(len(x_arr)),
        "num_seeds": len(seeds),
    }
    (model_dir / "preprocess_meta.json").write_text(
        json.dumps(meta_payload, indent=2), encoding="utf-8"
    )
    return meta_payload
