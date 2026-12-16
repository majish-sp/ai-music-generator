"""Thread-safe background job manager for corpus prep, model training, and music generation."""

from __future__ import annotations

import inspect
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional


class JobManager:
    """Manages asynchronous background tasks with live progress updates."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}

    def start_job(
        self,
        job_type: str,
        target: Callable[..., Any],
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Spawn a background thread for a long-running task and return its job ID."""
        job_id = f"{job_type}_{uuid.uuid4().hex[:8]}"
        cancel_event = threading.Event()

        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "type": job_type,
                "status": "running",
                "percent": 0.0,
                "stage": "initializing",
                "message": f"Starting {job_type}...",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "result": None,
                "error": None,
            }
            self._cancel_events[job_id] = cancel_event

        def _update_progress(payload: Dict[str, Any]) -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                for key, val in payload.items():
                    job[key] = val
                job["updated_at"] = datetime.now(timezone.utc).isoformat()

        def _runner() -> None:
            try:
                call_kwargs = dict(kwargs or {})
                call_kwargs["progress_callback"] = _update_progress
                if "cancel_event" in inspect.signature(target).parameters:
                    call_kwargs["cancel_event"] = cancel_event

                result = target(**call_kwargs)
                with self._lock:
                    job = self._jobs[job_id]
                    if cancel_event.is_set():
                        job["status"] = "cancelled"
                        job["message"] = "Task cancelled by user."
                    else:
                        job["status"] = "completed"
                        job["percent"] = 100.0
                        job["result"] = result
                    job["updated_at"] = datetime.now(timezone.utc).isoformat()
            except InterruptedError as exc:
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "cancelled"
                    job["message"] = str(exc)
                    job["updated_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "failed"
                    job["error"] = str(exc)
                    job["message"] = f"Error: {exc}"
                    job["updated_at"] = datetime.now(timezone.utc).isoformat()

        thread = threading.Thread(target=_runner, daemon=True)
        thread.start()
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return a snapshot of a job's current state and progress."""
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def cancel_job(self, job_id: str) -> bool:
        """Signal a running job to cancel if supported."""
        with self._lock:
            event = self._cancel_events.get(job_id)
            if not event:
                return False
            event.set()
            return True

    def get_active_jobs(self) -> Dict[str, Dict[str, Any]]:
        """Return currently running jobs."""
        with self._lock:
            return {
                jid: dict(j)
                for jid, j in self._jobs.items()
                if j["status"] == "running"
            }


job_manager = JobManager()
