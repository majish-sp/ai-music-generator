"""CLI entrypoint for generating new MIDI compositions with a trained LSTM model."""

from __future__ import annotations

import argparse
import sys

from config import INSTRUMENT_PRESETS, MOOD_PRESETS
from src.generator import generate_music


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a new MIDI track using a trained AI Music Generator LSTM model."
    )
    parser.add_argument("--genre", type=str, default="classical", help="Target genre.")
    parser.add_argument(
        "--mood",
        type=str,
        default="uplifting",
        choices=list(MOOD_PRESETS.keys()),
        help="Musical mood preset.",
    )
    parser.add_argument(
        "--instrument",
        type=str,
        default="acoustic_grand_piano",
        choices=list(INSTRUMENT_PRESETS.keys()),
        help="General MIDI instrument preset.",
    )
    parser.add_argument("--length", type=int, default=160, help="Number of generated steps.")
    parser.add_argument("--temperature", type=float, default=0.85, help="Sampling temperature.")
    parser.add_argument("--bpm", type=int, default=None, help="Tempo in BPM.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed.")
    args = parser.parse_args()

    try:
        track = generate_music(
            genre=args.genre,
            mood=args.mood,
            instrument=args.instrument,
            length=args.length,
            temperature=args.temperature,
            bpm=args.bpm,
            seed=args.seed,
            progress_callback=lambda p: print(
                f"  [{p.get('percent', 0):5.1f}%] {p.get('message', '')}", flush=True
            ),
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nGenerated Track: {track['title']}")
    print(f"  Model Used : {track['model_used']}")
    print(f"  Duration   : {track['duration_sec']}s ({track['note_count']} notes @ {track['bpm']} BPM)")
    print(f"  MIDI File  : outputs/generated/{track['midi_filename']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
