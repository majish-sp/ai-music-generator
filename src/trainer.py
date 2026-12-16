"""Model training pipeline with live epoch/batch callbacks and checkpointing."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEQUENCE_LENGTH,
)
from src.backend_env import configure_keras_backend

ACTIVE_BACKEND = configure_keras_backend()

import keras

from src.dataset import sanitize_genre
from src.model import build_lstm_model, get_model_dir, save_model_artifacts
from src.preprocess import preprocess_dataset


class _StudioProgressCallback(keras.callbacks.Callback):
    """Stream real-time Keras training progress and epoch metrics to the Studio UI."""

    def __init__(
        self,
        total_epochs: int,
        model_dir: Path,
        monitor_metric: str = "val_loss",
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self.total_epochs = total_epochs
        self.model_dir = model_dir
        self.monitor_metric = monitor_metric
        self.best_metric = float("inf")
        self.progress_callback = progress_callback
        self.cancel_event = cancel_event
        self.history_records: List[Dict[str, Any]] = []
        self.start_time = time.time()
        self.total_batches = 1
        self._current_epoch = 0

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None) -> None:
        self.start_time = time.time()

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        self._current_epoch = epoch
        self.total_batches = max(int(self.params.get("steps") or 1), 1)
        if self.cancel_event and self.cancel_event.is_set() and self.model is not None:
            self.model.stop_training = True

    def on_train_batch_end(self, batch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if self.cancel_event and self.cancel_event.is_set():
            if self.model is not None:
                self.model.stop_training = True
            return

        if not self.progress_callback:
            return

        # Throttle batch updates to avoid excessive lock contention
        if batch % max(1, self.total_batches // 8) != 0 and batch + 1 < self.total_batches:
            return

        logs = logs or {}
        current_epoch = getattr(self, "_current_epoch", 0)
        frac_epoch = current_epoch + ((batch + 1) / self.total_batches)
        # Preprocessing takes 0-15%, training takes 15-98%
        percent = 15.0 + (frac_epoch / max(self.total_epochs, 1)) * 83.0

        elapsed = time.time() - self.start_time
        eta_seconds = None
        if frac_epoch > 0.05:
            total_est = elapsed / (frac_epoch / max(self.total_epochs, 1))
            eta_seconds = max(0, int(total_est - elapsed))

        self.progress_callback(
            {
                "stage": "training",
                "epoch": current_epoch + 1,
                "total_epochs": self.total_epochs,
                "batch": batch + 1,
                "total_batches": self.total_batches,
                "loss": round(float(logs.get("loss", 0.0)), 4),
                "accuracy": round(float(logs.get("accuracy", 0.0)), 4),
                "percent": round(min(percent, 98.0), 1),
                "eta_seconds": eta_seconds,
                "history": list(self.history_records),
                "message": (
                    f"Epoch {current_epoch + 1}/{self.total_epochs} · "
                    f"loss={logs.get('loss', 0.0):.4f} · acc={logs.get('accuracy', 0.0):.3f}"
                ),
            }
        )

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        self._current_epoch = epoch + 1
        logs = logs or {}
        record: Dict[str, Any] = {
            "epoch": epoch + 1,
            "loss": round(float(logs.get("loss", 0.0)), 4),
            "accuracy": round(float(logs.get("accuracy", 0.0)), 4),
        }
        if "val_loss" in logs:
            record["val_loss"] = round(float(logs["val_loss"]), 4)
        if "val_accuracy" in logs:
            record["val_accuracy"] = round(float(logs["val_accuracy"]), 4)

        self.history_records.append(record)

        metric_val = float(logs.get(self.monitor_metric, logs.get("loss", float("inf"))))
        if self.model is not None and metric_val < self.best_metric:
            self.best_metric = metric_val
            save_model_artifacts(self.model, self.model_dir)

        if self.progress_callback:
            percent = 15.0 + ((epoch + 1) / max(self.total_epochs, 1)) * 83.0
            elapsed = time.time() - self.start_time
            eta_seconds = None
            if epoch + 1 > 0:
                eta_seconds = max(
                    0,
                    int((elapsed / (epoch + 1)) * (self.total_epochs - (epoch + 1))),
                )
            self.progress_callback(
                {
                    "stage": "training",
                    "epoch": epoch + 1,
                    "total_epochs": self.total_epochs,
                    "loss": record["loss"],
                    "accuracy": record["accuracy"],
                    "val_loss": record.get("val_loss"),
                    "val_accuracy": record.get("val_accuracy"),
                    "percent": round(min(percent, 98.0), 1),
                    "eta_seconds": eta_seconds,
                    "history": list(self.history_records),
                    "message": (
                        f"Completed epoch {epoch + 1}/{self.total_epochs} · "
                        f"loss={record['loss']:.4f} · acc={record['accuracy']:.3f}"
                    ),
                }
            )


def train_music_model(
    genre: str = "all",
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    force_preprocess: bool = True,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Preprocess MIDI dataset (if needed) and train the TensorFlow LSTM model."""
    normalized_genre = sanitize_genre(genre)
    model_dir = get_model_dir(normalized_genre)
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = model_dir / "vocab.json"
    seq_path = model_dir / "sequences.npz"

    def _emit_preprocess(payload: Dict[str, Any]) -> None:
        if progress_callback:
            scaled = round((float(payload.get("percent", 0)) / 100.0) * 15.0, 1)
            progress_callback({**payload, "percent": scaled})

    if force_preprocess or not vocab_path.exists() or not seq_path.exists():
        preprocess_meta = preprocess_dataset(
            genre=normalized_genre,
            sequence_length=sequence_length,
            progress_callback=_emit_preprocess,
        )
    else:
        meta_path = model_dir / "preprocess_meta.json"
        preprocess_meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else {}
        )

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Training cancelled before model fit started.")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    data = np.load(seq_path)
    x_data = data["X"]
    y_data = data["y"]

    num_samples = len(x_data)
    if num_samples < 4:
        raise ValueError(
            "Dataset produced fewer than 4 training sequences. Please add more MIDI files."
        )

    # Shuffle deterministically before splitting train/validation
    rng = np.random.default_rng(seed=42)
    indices = rng.permutation(num_samples)
    x_data = x_data[indices]
    y_data = y_data[indices]

    use_validation = num_samples >= 25
    val_split = 0.1 if use_validation else 0.0
    monitor_metric = "val_loss" if use_validation else "loss"

    effective_batch = min(int(batch_size), max(4, num_samples // 2))
    effective_seq_len = int(vocab["sequence_length"])
    vocab_size = int(vocab["vocab_size"])

    model = build_lstm_model(
        vocab_size=vocab_size,
        sequence_length=effective_seq_len,
        learning_rate=learning_rate,
    )

    studio_cb = _StudioProgressCallback(
        total_epochs=int(epochs),
        model_dir=model_dir,
        monitor_metric=monitor_metric,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )

    callbacks = [
        studio_cb,
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor_metric,
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=8,
            restore_best_weights=True,
            verbose=0,
        ),
    ]

    if progress_callback:
        progress_callback(
            {
                "stage": "training",
                "epoch": 0,
                "total_epochs": int(epochs),
                "percent": 15.0,
                "message": (
                    f"Starting LSTM training on {num_samples:,} sequences "
                    f"(vocab={vocab_size}, seq_len={effective_seq_len})"
                ),
            }
        )

    fit_start = time.time()
    model.fit(
        x_data,
        y_data,
        epochs=int(epochs),
        batch_size=effective_batch,
        validation_split=val_split,
        callbacks=callbacks,
        verbose=0,
    )
    duration_sec = round(time.time() - fit_start, 2)

    # Save final/restored best weights cleanly
    save_model_artifacts(model, model_dir)

    history = studio_cb.history_records
    (model_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    best_loss = min((h["loss"] for h in history), default=None)
    best_acc = max((h["accuracy"] for h in history), default=None)

    model_meta = {
        "genre": normalized_genre,
        "keras_backend": ACTIVE_BACKEND,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "epochs_requested": int(epochs),
        "epochs_completed": len(history),
        "batch_size": effective_batch,
        "sequence_length": effective_seq_len,
        "vocab_size": vocab_size,
        "num_sequences": int(num_samples),
        "files_parsed": preprocess_meta.get("files_parsed"),
        "training_seconds": duration_sec,
        "final_loss": history[-1]["loss"] if history else None,
        "final_accuracy": history[-1]["accuracy"] if history else None,
        "best_loss": best_loss,
        "best_accuracy": best_acc,
        "cancelled": bool(cancel_event and cancel_event.is_set()),
    }
    (model_dir / "model_meta.json").write_text(
        json.dumps(model_meta, indent=2), encoding="utf-8"
    )

    if progress_callback:
        progress_callback(
            {
                "stage": "completed",
                "percent": 100.0,
                "history": history,
                "model_meta": model_meta,
                "message": f"Training complete in {duration_sec}s!",
            }
        )

    return {
        "model_meta": model_meta,
        "history": history,
        "preprocess_meta": preprocess_meta,
    }
