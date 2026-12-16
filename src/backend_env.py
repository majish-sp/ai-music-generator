"""Environment setup for writable cache paths and Keras backend selection."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_BACKEND_CONFIGURED = False
ACTIVE_BACKEND = "tensorflow"
_H5PY_AVAILABLE: bool | None = None
_CACHE_DIR: Path | None = None


def can_use_h5py() -> bool:
    """Return True when h5py native binaries load cleanly on the host OS."""
    global _H5PY_AVAILABLE
    if _H5PY_AVAILABLE is not None:
        return _H5PY_AVAILABLE
    try:
        import h5py  # noqa: F401

        _H5PY_AVAILABLE = True
    except (ImportError, OSError):
        _H5PY_AVAILABLE = False
    return _H5PY_AVAILABLE


def configure_runtime_paths(data_dir: Path) -> None:
    """Ensure Matplotlib and music21 have writable config directories."""
    global _CACHE_DIR
    cache_root = data_dir / ".cache"
    _CACHE_DIR = cache_root
    mpl_dir = cache_root / "matplotlib"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    # If system APPDATA is inaccessible (e.g. sandboxed environments), redirect to local cache
    appdata = os.environ.get("APPDATA", "")
    appdata_ok = False
    if appdata:
        try:
            test_path = Path(appdata)
            appdata_ok = test_path.exists() and os.access(test_path, os.W_OK)
        except OSError:
            appdata_ok = False
    if not appdata_ok:
        local_appdata = cache_root / "appdata"
        local_appdata.mkdir(parents=True, exist_ok=True)
        os.environ["APPDATA"] = str(local_appdata)

    # Ensure KERAS_HOME points to an accessible directory
    if not os.environ.get("KERAS_HOME"):
        keras_dir = Path.home() / ".keras"
        keras_cfg = keras_dir / "keras.json"
        keras_ok = False
        try:
            if keras_cfg.exists():
                keras_cfg.read_text(encoding="utf-8")
                keras_ok = os.access(keras_dir, os.W_OK)
            elif keras_dir.exists():
                keras_ok = os.access(keras_dir, os.W_OK)
        except OSError:
            keras_ok = False
        if not keras_ok:
            local_keras = cache_root / "keras"
            local_keras.mkdir(parents=True, exist_ok=True)
            os.environ["KERAS_HOME"] = str(local_keras)


def _get_tf_pyd_fingerprint() -> dict | None:
    """Inspect TensorFlow's native binary path/mtime without importing all of TF."""
    spec = importlib.util.find_spec("tensorflow")
    if not spec or not spec.origin:
        return None
    pyd_path = Path(spec.origin).parent / "python" / "_pywrap_tensorflow_internal.pyd"
    if not pyd_path.exists():
        return {"origin": spec.origin, "exists": False}
    stat = pyd_path.stat()
    return {"origin": spec.origin, "exists": True, "mtime": stat.st_mtime, "size": stat.st_size}


def configure_keras_backend() -> str:
    """Select TensorFlow for Keras 3, falling back to PyTorch if TensorFlow DLLs are blocked."""
    global _BACKEND_CONFIGURED, ACTIVE_BACKEND
    if _BACKEND_CONFIGURED:
        return ACTIVE_BACKEND

    requested = os.environ.get("KERAS_BACKEND")
    if requested:
        ACTIVE_BACKEND = requested
        _BACKEND_CONFIGURED = True
        return ACTIVE_BACKEND

    probe_file = (_CACHE_DIR / "backend_probe.json") if _CACHE_DIR else None
    tf_fp = _get_tf_pyd_fingerprint()

    if probe_file and probe_file.exists() and tf_fp is not None:
        try:
            cached = json.loads(probe_file.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == tf_fp and cached.get("backend") == "torch":
                os.environ["KERAS_BACKEND"] = "torch"
                ACTIVE_BACKEND = "torch"
                _BACKEND_CONFIGURED = True
                logger.info("Using cached Keras PyTorch backend (TensorFlow native binary unavailable).")
                return ACTIVE_BACKEND
        except Exception:
            pass

    try:
        import tensorflow  # noqa: F401

        os.environ["KERAS_BACKEND"] = "tensorflow"
        ACTIVE_BACKEND = "tensorflow"
    except (ImportError, OSError) as tf_err:
        logger.warning(
            "TensorFlow native runtime unavailable (%s). Falling back to Keras PyTorch backend.",
            tf_err,
        )
        os.environ["KERAS_BACKEND"] = "torch"
        ACTIVE_BACKEND = "torch"
        if probe_file and tf_fp is not None:
            try:
                probe_file.parent.mkdir(parents=True, exist_ok=True)
                probe_file.write_text(
                    json.dumps({"backend": "torch", "fingerprint": tf_fp}, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass

    _BACKEND_CONFIGURED = True
    return ACTIVE_BACKEND
