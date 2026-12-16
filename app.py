"""FastAPI web server for AI Music Generator Studio."""

from __future__ import annotations

import logging
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEQUENCE_LENGTH,
    FRONTEND_DIR,
    GENRES,
    INSTRUMENT_PRESETS,
    MOOD_PRESETS,
)
from src.dataset import (
    get_dataset_summary,
    list_midi_files,
    prepare_builtin_corpus,
    sanitize_genre,
    save_uploaded_midi,
)
from src.generator import (
    delete_track,
    generate_music,
    get_track_metadata,
    get_track_midi_path,
    get_track_wav_path,
    list_generated_tracks,
    resolve_model_genre,
)
from src.job_manager import job_manager
from src.model import list_trained_models
from src.trainer import train_music_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="AI Music Generator",
    description="Deep Learning LSTM MIDI Music Generation Studio",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class PrepareCorpusRequest(BaseModel):
    genres: Optional[List[str]] = None


class TrainRequest(BaseModel):
    genre: str = Field(default="all")
    epochs: int = Field(default=DEFAULT_EPOCHS, ge=1, le=200)
    batch_size: int = Field(default=DEFAULT_BATCH_SIZE, ge=4, le=512)
    sequence_length: int = Field(default=DEFAULT_SEQUENCE_LENGTH, ge=8, le=256)
    learning_rate: float = Field(default=DEFAULT_LEARNING_RATE, gt=1e-6, le=0.1)
    force_preprocess: bool = True


class GenerateRequest(BaseModel):
    genre: str = Field(default="classical")
    mood: str = Field(default="uplifting")
    instrument: str = Field(default="acoustic_grand_piano")
    length: int = Field(default=160, ge=32, le=512)
    temperature: float = Field(default=0.85, ge=0.3, le=1.6)
    bpm: Optional[int] = Field(default=None, ge=50, le=200)
    seed: Optional[int] = None


@app.get("/", response_class=HTMLResponse)
async def serve_studio() -> HTMLResponse:
    """Serve the dark futuristic Music Studio web dashboard."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/status")
async def api_status() -> dict:
    """Return studio configuration, dataset counts, trained models, and active jobs."""
    return {
        "genres": GENRES,
        "moods": MOOD_PRESETS,
        "instruments": INSTRUMENT_PRESETS,
        "dataset": get_dataset_summary(),
        "models": list_trained_models(),
        "active_jobs": job_manager.get_active_jobs(),
    }


@app.post("/api/dataset/prepare")
async def api_prepare_corpus(payload: PrepareCorpusRequest) -> dict:
    """Export real classical/ragtime/ambient MIDI files from music21's corpus."""
    active = job_manager.get_active_jobs()
    if any(j["type"] == "corpus" for j in active.values()):
        raise HTTPException(
            status_code=409, detail="A dataset preparation job is already running."
        )

    job_id = job_manager.start_job(
        job_type="corpus",
        target=prepare_builtin_corpus,
        kwargs={"genres": payload.genres},
    )
    return {"job_id": job_id, "message": "Started MIDI corpus preparation."}


@app.post("/api/dataset/upload")
async def api_upload_midi(
    genre: str = Form(default="classical"),
    files: List[UploadFile] = File(...),
) -> dict:
    """Upload one or more custom .mid / .midi files into a genre dataset folder."""
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    saved: List[str] = []
    rejected: List[dict] = []

    for upload in files:
        filename = upload.filename or "untitled.mid"
        try:
            content = await upload.read()
            saved_path = save_uploaded_midi(filename, content, genre=genre)
            saved.append(saved_path.name)
        except Exception as exc:
            rejected.append({"filename": filename, "reason": str(exc)})

    if not saved and rejected:
        raise HTTPException(
            status_code=400,
            detail=f"All uploaded files failed validation: {rejected[0]['reason']}",
        )

    return {
        "genre": sanitize_genre(genre),
        "saved": saved,
        "rejected": rejected,
        "dataset": get_dataset_summary(),
    }


@app.post("/api/train")
async def api_train(payload: TrainRequest) -> dict:
    """Preprocess MIDI files and train the TensorFlow LSTM model asynchronously."""
    active = job_manager.get_active_jobs()
    if any(j["type"] == "train" for j in active.values()):
        raise HTTPException(
            status_code=409,
            detail="A model training job is already in progress.",
        )

    genre = sanitize_genre(payload.genre)
    midi_files = list_midi_files(genre)
    if not midi_files:
        raise HTTPException(
            status_code=400,
            detail=(
                f"No MIDI files found for genre '{genre}'. "
                "Upload .mid files or click 'Load Built-in MIDI Corpus' first."
            ),
        )

    job_id = job_manager.start_job(
        job_type="train",
        target=train_music_model,
        kwargs={
            "genre": genre,
            "epochs": payload.epochs,
            "batch_size": payload.batch_size,
            "sequence_length": payload.sequence_length,
            "learning_rate": payload.learning_rate,
            "force_preprocess": payload.force_preprocess,
        },
    )
    return {
        "job_id": job_id,
        "genre": genre,
        "files_queued": len(midi_files),
        "message": f"Started LSTM training for '{genre}' ({len(midi_files)} MIDI files).",
    }


@app.post("/api/generate")
async def api_generate(payload: GenerateRequest) -> dict:
    """Generate a new musical sequence using the trained LSTM model."""
    try:
        resolved_genre = resolve_model_genre(payload.genre)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    job_id = job_manager.start_job(
        job_type="generate",
        target=generate_music,
        kwargs={
            "genre": payload.genre,
            "mood": payload.mood,
            "instrument": payload.instrument,
            "length": payload.length,
            "temperature": payload.temperature,
            "bpm": payload.bpm,
            "seed": payload.seed,
        },
    )
    return {
        "job_id": job_id,
        "model_used": resolved_genre,
        "message": "Started AI music generation.",
    }


@app.get("/api/jobs/{job_id}")
async def api_get_job(job_id: str) -> dict:
    """Poll the live progress and result of a background job."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.post("/api/jobs/{job_id}/cancel")
async def api_cancel_job(job_id: str) -> dict:
    """Request cancellation of a running training job."""
    ok = job_manager.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return {"job_id": job_id, "cancelled": True}


@app.get("/api/tracks")
async def api_list_tracks() -> dict:
    """List all generated compositions."""
    return {"tracks": list_generated_tracks(include_events=False)}


@app.get("/api/tracks/{track_id}")
async def api_get_track(track_id: str) -> dict:
    """Get full generated track details including note events for playback & Piano Roll."""
    try:
        return get_track_metadata(track_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/tracks/{track_id}/download")
async def api_download_track(track_id: str) -> FileResponse:
    """Download a generated composition as a Standard MIDI (.mid) file."""
    try:
        midi_path = get_track_midi_path(track_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return FileResponse(
        path=str(midi_path),
        media_type="audio/midi",
        filename=midi_path.name,
    )


@app.get("/api/tracks/{track_id}/download-wav")
async def api_download_track_wav(track_id: str) -> FileResponse:
    """Download a generated composition synthesized as a 16-bit PCM WAV (.wav) file."""
    try:
        wav_path = get_track_wav_path(track_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        filename=wav_path.name,
    )


@app.delete("/api/tracks/{track_id}")
async def api_delete_track(track_id: str) -> dict:
    """Delete a generated track and its MIDI file."""
    delete_track(track_id)
    return {"deleted": track_id}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
