"""Centralized configuration, directory paths, and musical presets for AI Music Generator."""

from pathlib import Path
from typing import Dict, Any

from src.backend_env import configure_runtime_paths

# Project root & directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MIDI_DIR = DATA_DIR / "midi"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
GENERATED_DIR = OUTPUTS_DIR / "generated"
FRONTEND_DIR = BASE_DIR / "frontend"

# Ensure base directories exist
for _directory in (MIDI_DIR, MODELS_DIR, GENERATED_DIR, FRONTEND_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

configure_runtime_paths(DATA_DIR)

# Supported genres (subdirectories inside data/midi/)
GENRES = [
    "classical",
    "jazz",
    "ambient",
    "electronic",
    "lofi",
    "all",
]

# Mood presets guide genuine seed selection from corpus metadata & LSTM sampling parameters
MOOD_PRESETS: Dict[str, Dict[str, Any]] = {
    "energetic": {
        "label": "Energetic",
        "description": "High note density, brisk tempo, bright dynamics",
        "default_bpm": 132,
        "temperature_bias": 0.08,
        "preferred_mode": "major",
        "density_target": "high",
        "velocity_range": (82, 118),
    },
    "melancholic": {
        "label": "Melancholic",
        "description": "Minor-key phrasing, expressive sostenuto intervals",
        "default_bpm": 76,
        "temperature_bias": -0.05,
        "preferred_mode": "minor",
        "density_target": "low",
        "velocity_range": (55, 88),
    },
    "calm": {
        "label": "Calm",
        "description": "Smooth harmonic flow, gentle pacing and soft touch",
        "default_bpm": 84,
        "temperature_bias": -0.10,
        "preferred_mode": "major",
        "density_target": "low",
        "velocity_range": (48, 78),
    },
    "dramatic": {
        "label": "Dramatic",
        "description": "Wide pitch leaps, rich chords, bold dynamic contrast",
        "default_bpm": 108,
        "temperature_bias": 0.12,
        "preferred_mode": "minor",
        "density_target": "medium",
        "velocity_range": (68, 120),
    },
    "uplifting": {
        "label": "Uplifting",
        "description": "Warm major harmonies, flowing rhythmic momentum",
        "default_bpm": 116,
        "temperature_bias": 0.02,
        "preferred_mode": "major",
        "density_target": "medium",
        "velocity_range": (72, 106),
    },
}

# General MIDI instrument presets
INSTRUMENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "acoustic_grand_piano": {"label": "Acoustic Grand Piano", "program": 0, "synth_wave": "triangle"},
    "electric_piano": {"label": "Electric Piano (Rhodes)", "program": 4, "synth_wave": "sine"},
    "marimba": {"label": "Studio Marimba", "program": 12, "synth_wave": "sine"},
    "acoustic_guitar": {"label": "Nylon Acoustic Guitar", "program": 24, "synth_wave": "triangle"},
    "string_ensemble": {"label": "Warm String Ensemble", "program": 48, "synth_wave": "sawtooth"},
    "synth_pad": {"label": "Futuristic Synth Pad", "program": 89, "synth_wave": "sawtooth"},
    "lead_synth": {"label": "Neon Poly Lead", "program": 81, "synth_wave": "square"},
}

# Preprocessing & Model Hyperparameters
DEFAULT_SEQUENCE_LENGTH = 64
QUANTIZE_GRID = 0.25  # 16th-note resolution in quarter-note beats
MAX_DURATION_BEATS = 4.0
MAX_STEP_DELTA_BEATS = 4.0
MIN_TOKEN_FREQUENCY = 2

DEFAULT_EMBEDDING_DIM = 128
DEFAULT_LSTM_UNITS = (256, 256, 128)
DEFAULT_DROPOUT = 0.30
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 30
