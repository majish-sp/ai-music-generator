"""TensorFlow/Keras stacked LSTM architecture and model registry helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from config import (
    DEFAULT_DROPOUT,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LSTM_UNITS,
    GENRES,
    MODELS_DIR,
)
from src.backend_env import can_use_h5py, configure_keras_backend

configure_keras_backend()

import keras
from keras import layers

from src.dataset import sanitize_genre


def build_lstm_model(
    vocab_size: int,
    sequence_length: int,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    lstm_units: Tuple[int, int, int] = DEFAULT_LSTM_UNITS,
    dropout: float = DEFAULT_DROPOUT,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> keras.Model:
    """Build and compile a stacked LSTM network for polyphonic MIDI sequence modeling."""
    inputs = keras.Input(shape=(sequence_length,), dtype="int32", name="token_sequence")

    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        name="musical_embedding",
    )(inputs)
    x = layers.SpatialDropout1D(0.15)(x)

    x = layers.LSTM(lstm_units[0], return_sequences=True, name="lstm_1")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(dropout)(x)

    x = layers.LSTM(lstm_units[1], return_sequences=True, name="lstm_2")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(dropout)(x)

    x = layers.LSTM(lstm_units[2], return_sequences=False, name="lstm_3")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(dropout)(x)

    x = layers.Dense(256, activation="relu", name="projection_dense")(x)
    x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(vocab_size, activation="softmax", name="next_token_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="ai_music_lstm")
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_dir(genre: str) -> Path:
    """Return the model artifact directory for a given genre."""
    return MODELS_DIR / sanitize_genre(genre)


def save_model_artifacts(model: keras.Model, model_dir: Path) -> Path:
    """Save Keras model architecture & weights cleanly (with HDF5-free fallback)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    config_path = model_dir / "model_config.json"
    weights_path = model_dir / "model_weights.npz"

    config_path.write_text(model.to_json(), encoding="utf-8")
    np.savez_compressed(weights_path, *model.get_weights())

    keras_path = model_dir / "model.keras"
    if can_use_h5py():
        try:
            model.save(keras_path)
            return keras_path
        except (ImportError, OSError):
            pass
    return weights_path


def get_model_status(genre: str) -> Dict[str, Any]:
    """Inspect whether a trained model and preprocessing artifacts exist for a genre."""
    normalized = sanitize_genre(genre)
    model_dir = get_model_dir(normalized)
    model_path = model_dir / "model.keras"
    config_path = model_dir / "model_config.json"
    weights_path = model_dir / "model_weights.npz"
    vocab_path = model_dir / "vocab.json"
    seeds_path = model_dir / "seeds.json"
    meta_path = model_dir / "model_meta.json"
    history_path = model_dir / "history.json"

    has_keras = model_path.exists() and can_use_h5py()
    has_npz = config_path.exists() and weights_path.exists()
    trained = (has_keras or has_npz) and vocab_path.exists() and seeds_path.exists()
    meta: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception:
            history = []

    resolved_path = (
        str(model_path) if has_keras else (str(weights_path) if has_npz else None)
    )
    return {
        "genre": normalized,
        "trained": trained,
        "model_path": resolved_path,
        "meta": meta,
        "history": history,
    }


def list_trained_models() -> Dict[str, Dict[str, Any]]:
    """Return status for all standard genres plus any custom trained genre folders."""
    statuses: Dict[str, Dict[str, Any]] = {}
    seen = set()

    for genre in GENRES:
        statuses[genre] = get_model_status(genre)
        seen.add(genre)

    if MODELS_DIR.exists():
        for child in sorted(MODELS_DIR.iterdir()):
            if child.is_dir() and child.name not in seen:
                statuses[child.name] = get_model_status(child.name)

    return statuses


_MODEL_CACHE: Dict[str, Tuple[float, keras.Model, Dict[str, Any], List[Dict[str, Any]]]] = {}


def load_model_artifacts(genre: str) -> Tuple[keras.Model, Dict[str, Any], List[Dict[str, Any]]]:
    """Load a trained Keras model, vocabulary dictionary, and corpus seed phrases."""
    normalized = sanitize_genre(genre)
    model_dir = get_model_dir(normalized)
    model_path = model_dir / "model.keras"
    config_path = model_dir / "model_config.json"
    weights_path = model_dir / "model_weights.npz"
    vocab_path = model_dir / "vocab.json"
    seeds_path = model_dir / "seeds.json"

    has_keras = model_path.exists() and can_use_h5py()
    has_npz = weights_path.exists() and (config_path.exists() or vocab_path.exists())

    if not (has_keras or has_npz) or not vocab_path.exists() or not seeds_path.exists():
        raise FileNotFoundError(
            f"No trained LSTM model found for genre '{normalized}'. "
            "Please train the model on a MIDI dataset first."
        )

    artifact_mtime = (model_path if has_keras else weights_path).stat().st_mtime
    cached = _MODEL_CACHE.get(normalized)
    if cached and cached[0] == artifact_mtime:
        return cached[1], cached[2], cached[3]

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    seeds = json.loads(seeds_path.read_text(encoding="utf-8"))

    if has_npz:
        with np.load(weights_path) as data:
            weights = [data[f"arr_{i}"] for i in range(len(data.files))]
        try:
            model = build_lstm_model(
                vocab_size=int(vocab["vocab_size"]),
                sequence_length=int(vocab["sequence_length"]),
            )
            model.set_weights(weights)
        except Exception:
            model = keras.models.model_from_json(config_path.read_text(encoding="utf-8"))
            model.set_weights(weights)
    else:
        model = keras.models.load_model(model_path)

    _MODEL_CACHE[normalized] = (artifact_mtime, model, vocab, seeds)
    return model, vocab, seeds
