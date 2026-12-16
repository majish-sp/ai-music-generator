"""CLI entrypoint for preparing MIDI datasets, preprocessing, and training the LSTM model."""

from __future__ import annotations

import argparse
import sys

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEQUENCE_LENGTH,
)
from src.dataset import prepare_builtin_corpus
from src.trainer import train_music_model


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess MIDI files and train the AI Music Generator LSTM model."
    )
    parser.add_argument(
        "--prepare-corpus",
        action="store_true",
        help="Export real classical/jazz/ambient MIDI files from music21's built-in corpus.",
    )
    parser.add_argument(
        "--genre",
        type=str,
        default="all",
        help="Genre folder under data/midi/ to train on (default: all).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Training batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=DEFAULT_SEQUENCE_LENGTH,
        help=f"Input sequence length in musical tokens (default: {DEFAULT_SEQUENCE_LENGTH}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=f"Adam learning rate (default: {DEFAULT_LEARNING_RATE}).",
    )
    args = parser.parse_args()

    if args.prepare_corpus:
        print("[1/2] Exporting real MIDI corpus files...")
        res = prepare_builtin_corpus(
            progress_callback=lambda p: print(f"  {p['message']}", flush=True)
        )
        print(
            f"Corpus ready: exported={res['exported']}, skipped={res['skipped']}, "
            f"total_files={res['summary']['total_files']}"
        )

    last_msg = {"text": ""}

    def on_progress(payload: dict) -> None:
        msg = payload.get("message", "")
        if payload.get("stage") == "training" and "epoch" in payload:
            # Print concise epoch updates
            if payload.get("batch") is None and msg != last_msg["text"]:
                print(f"  [{payload.get('percent', 0):5.1f}%] {msg}", flush=True)
                last_msg["text"] = msg
        elif msg and msg != last_msg["text"]:
            print(f"  [{payload.get('percent', 0):5.1f}%] {msg}", flush=True)
            last_msg["text"] = msg

    print(f"[Training] Genre='{args.genre}', epochs={args.epochs}, batch_size={args.batch_size}")
    try:
        result = train_music_model(
            genre=args.genre,
            epochs=args.epochs,
            batch_size=args.batch_size,
            sequence_length=args.seq_length,
            learning_rate=args.lr,
            force_preprocess=True,
            progress_callback=on_progress,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    meta = result["model_meta"]
    print(
        f"Training finished! Genre={meta['genre']} | Sequences={meta['num_sequences']} | "
        f"Vocab={meta['vocab_size']} | Best Loss={meta['best_loss']} | Best Acc={meta['best_accuracy']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
