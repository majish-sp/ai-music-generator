"""MIDI dataset management, upload validation, and real music21 corpus export."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import mido

from config import GENRES, MIDI_DIR

logger = logging.getLogger(__name__)

VALID_MIDI_EXTENSIONS = {".mid", ".midi"}

# Mapping of studio genres to real built-in music21 corpus composers/collections
CORPUS_SOURCES: Dict[str, List[Tuple[str, int]]] = {
    "classical": [
        ("bach", 16),
        ("mozart", 4),
        ("beethoven", 4),
        ("chopin", 1),
    ],
    "jazz": [
        ("joplin", 1),
    ],
    "ambient": [
        ("palestrina", 12),
        ("essenFolksong", 2),
    ],
}


def sanitize_genre(genre: str) -> str:
    """Normalize and validate a genre directory name."""
    cleaned = re.sub(r"[^a-z0-9_-]", "", (genre or "all").strip().lower())
    if not cleaned:
        return "all"
    return cleaned


def ensure_genre_dirs() -> None:
    """Ensure standard genre subdirectories exist under data/midi."""
    for genre in GENRES:
        if genre != "all":
            (MIDI_DIR / genre).mkdir(parents=True, exist_ok=True)


def list_midi_files(genre: str = "all") -> List[Path]:
    """Return sorted list of MIDI files for a specific genre or across all genres."""
    ensure_genre_dirs()
    normalized = sanitize_genre(genre)

    if normalized == "all":
        files = [
            p
            for p in MIDI_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_MIDI_EXTENSIONS
        ]
    else:
        genre_dir = MIDI_DIR / normalized
        if not genre_dir.exists():
            return []
        files = [
            p
            for p in genre_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_MIDI_EXTENSIONS
        ]

    return sorted(set(files))


def get_dataset_summary() -> Dict[str, object]:
    """Summarize MIDI file counts per genre and overall."""
    ensure_genre_dirs()
    by_genre: Dict[str, int] = {}

    for genre in GENRES:
        if genre == "all":
            continue
        by_genre[genre] = len(list_midi_files(genre))

    # Include any custom genre folders created by the user
    for child in sorted(MIDI_DIR.iterdir()):
        if child.is_dir() and child.name not in by_genre:
            by_genre[child.name] = len(list_midi_files(child.name))

    all_files = list_midi_files("all")
    return {
        "total_files": len(all_files),
        "by_genre": by_genre,
        "midi_dir": str(MIDI_DIR),
    }


def validate_midi_bytes(content: bytes) -> bool:
    """Validate that raw bytes represent a parseable MIDI file."""
    if not content or len(content) < 14:
        return False
    if not content.startswith(b"MThd"):
        return False
    try:
        from io import BytesIO

        mid = mido.MidiFile(file=BytesIO(content))
        return len(mid.tracks) > 0
    except Exception:
        return False


def save_uploaded_midi(filename: str, content: bytes, genre: str = "classical") -> Path:
    """Validate and save an uploaded MIDI file into the specified genre folder."""
    normalized_genre = sanitize_genre(genre)
    if normalized_genre == "all":
        normalized_genre = "classical"

    safe_name = Path(filename).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", safe_name)
    if Path(safe_name).suffix.lower() not in VALID_MIDI_EXTENSIONS:
        raise ValueError("Only .mid and .midi files are supported.")

    if not validate_midi_bytes(content):
        raise ValueError(f"'{filename}' is not a valid MIDI file.")

    target_dir = MIDI_DIR / normalized_genre
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name

    # Avoid silent overwrites by appending an index if file already exists
    if target_path.exists():
        stem = target_path.stem
        suffix = target_path.suffix
        counter = 1
        while target_path.exists():
            target_path = target_dir / f"{stem}_{counter}{suffix}"
            counter += 1

    target_path.write_bytes(content)
    return target_path


def prepare_builtin_corpus(
    genres: Optional[List[str]] = None,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """Export real musical scores from music21's built-in corpus to MIDI files.

    This provides authentic, non-synthetic MIDI datasets for immediate training
    even when the user has not yet added custom .mid files.
    """
    from music21 import corpus

    ensure_genre_dirs()
    selected_genres = [
        sanitize_genre(g) for g in (genres or list(CORPUS_SOURCES.keys()))
    ]
    selected_genres = [g for g in selected_genres if g in CORPUS_SOURCES]
    if not selected_genres:
        selected_genres = list(CORPUS_SOURCES.keys())

    tasks: List[Tuple[str, str, Union[str, Path]]] = []
    for genre in selected_genres:
        for composer, limit in CORPUS_SOURCES[genre]:
            try:
                paths = corpus.getComposer(composer)
            except Exception as exc:
                logger.warning("Could not query music21 corpus for %s: %s", composer, exc)
                continue
            for item in paths[:limit]:
                tasks.append((genre, composer, item))

    exported = 0
    skipped = 0
    failed = 0
    total = len(tasks)

    for idx, (genre, composer, corpus_item) in enumerate(tasks, start=1):
        target_dir = MIDI_DIR / genre
        target_dir.mkdir(parents=True, exist_ok=True)
        raw_name = Path(str(corpus_item)).stem
        safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
        out_path = target_dir / f"{composer}_{safe_stem}.mid"

        if out_path.exists() and out_path.stat().st_size > 0:
            skipped += 1
        else:
            try:
                score = corpus.parse(corpus_item)
                score.write("midi", fp=str(out_path))
                exported += 1
            except Exception as exc:
                logger.warning("Failed exporting corpus item %s: %s", corpus_item, exc)
                failed += 1

        if progress_callback:
            progress_callback(
                {
                    "current": idx,
                    "total": total,
                    "percent": round((idx / max(total, 1)) * 100, 1),
                    "exported": exported,
                    "skipped": skipped,
                    "failed": failed,
                    "message": f"Exporting {genre}/{composer} ({idx}/{total})",
                }
            )

    return {
        "exported": exported,
        "skipped": skipped,
        "failed": failed,
        "total_processed": total,
        "summary": get_dataset_summary(),
    }
