import json
import logging
import os
import queue
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_HF_REPO_ID = "nexusai-meghana/nexus-ai-assets"
ASSETS_DIR = Path(os.getenv("DEPLOYMENT_ASSETS_DIR", str(BASE_DIR / "deployment_assets")))

_download_lock = threading.Lock()
_ml_process_lock = threading.Lock()
_worker_lock = threading.Lock()
_active_worker_kind = None
_active_worker_proc = None


def get_ml_process_lock():
    """Return process-wide lock to prevent concurrent heavy ML subprocesses from exceeding 512 MB RAM."""
    return _ml_process_lock


def _stop_active_worker_locked():
    """Terminate the currently active persistent ML worker process to free all its RAM."""
    global _active_worker_kind, _active_worker_proc

    proc = _active_worker_proc
    _active_worker_proc = None
    _active_worker_kind = None

    if proc is None:
        return

    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    except OSError:
        pass

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    try:
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()
    except OSError:
        pass


def _ensure_worker_locked(worker_kind, module_name):
    """Ensure the requested persistent ML worker is running, stopping any other heavy worker first."""
    global _active_worker_kind, _active_worker_proc

    if (
        _active_worker_kind == worker_kind
        and _active_worker_proc is not None
        and _active_worker_proc.poll() is None
    ):
        return _active_worker_proc

    _stop_active_worker_locked()

    proc = subprocess.Popen(
        [sys.executable, "-m", module_name, "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        bufsize=1,
        cwd=str(BASE_DIR),
    )
    _active_worker_kind = worker_kind
    _active_worker_proc = proc
    return proc


def _wait_for_sentinel(proc, sentinel, timeout):
    """Wait for a line containing `sentinel` from `proc.stdout` with timeout protection."""
    line_queue = queue.Queue()

    def _reader():
        try:
            for line in proc.stdout:
                line_queue.put(line)
                if sentinel in line:
                    return
        except Exception:
            pass
        finally:
            line_queue.put(None)

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()

    while True:
        try:
            line = line_queue.get(timeout=timeout)
        except queue.Empty:
            return False

        if line is None:
            return False
        if sentinel in line:
            return True


def run_ml_worker_task(worker_kind, module_name, request_payload, timeout=90):
    """Run one inference job on a persistent swapping ML worker (only one model family in RAM at a time)."""
    with _ml_process_lock:
        req_id = uuid.uuid4().hex
        sentinel = f"NEXUS_DONE:{req_id}"
        message = dict(request_payload)
        message["id"] = req_id

        with _worker_lock:
            proc = _ensure_worker_locked(worker_kind, module_name)
            try:
                proc.stdin.write(json.dumps(message) + "\n")
                proc.stdin.flush()
            except OSError:
                _stop_active_worker_locked()
                proc = _ensure_worker_locked(worker_kind, module_name)
                proc.stdin.write(json.dumps(message) + "\n")
                proc.stdin.flush()

            completed = _wait_for_sentinel(proc, sentinel, timeout=timeout)
            if not completed:
                exit_code = proc.poll()
                _stop_active_worker_locked()
                if exit_code is None:
                    raise RuntimeError("ML worker timed out on server.")
                raise RuntimeError(f"ML worker exited unexpectedly (exit code {exit_code}).")


def prewarm_yolo_worker():
    """Download core weights quickly and warm the YOLO daemon so user detections respond in seconds."""
    try:
        ensure_asset("yolo_model")
        ensure_asset("lstm_model")
        ensure_asset("scaler")
        run_ml_worker_task(
            "yolo",
            "backend.services.vehicle_detection",
            {"mode": "warmup"},
            timeout=90,
        )
    except Exception as exc:
        logger.warning("Background YOLO prewarm skipped: %s", exc)


def _clean_env(name, default=""):
    """Read an environment variable and strip accidental whitespace or wrapping quotes."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip(" \t\r\n\"'")

ASSET_SPECS = {
    "lstm_model": {
        "local_path": BASE_DIR / "NEXUS_AI" / "models" / "metr_la_lstm.keras",
        "hf_candidates": ("metr_la_lstm.keras", "models/metr_la_lstm.keras"),
    },
    "scaler": {
        "local_path": BASE_DIR / "NEXUS_AI" / "models" / "metr_la_scaler.pkl",
        "hf_candidates": ("metr_la_scaler.pkl", "models/metr_la_scaler.pkl"),
    },
    "yolo_model": {
        "local_path": BASE_DIR / "NEXUS_AI" / "models" / "vehicle_detection_best.pt",
        "hf_candidates": ("vehicle_detection_best.pt", "models/vehicle_detection_best.pt"),
    },
    "dataset": {
        "local_path": BASE_DIR / "NEXUS_AI" / "datasets" / "METR-LA.csv",
        "hf_candidates": ("METR-LA.csv", "datasets/METR-LA.csv"),
    },
}


def _find_cached_deployment_file(hf_candidates):
    """Return an existing downloaded deployment file if present."""
    for candidate in hf_candidates:
        candidate_path = ASSETS_DIR / candidate
        if candidate_path.is_file() and candidate_path.stat().st_size > 0:
            return candidate_path
    return None


def _download_with_hf_hub(repo_id, filename, repo_type, token):
    """Download an asset using huggingface_hub when installed."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

    try:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            token=token,
            local_dir=str(ASSETS_DIR),
        )
        return Path(downloaded)
    except EntryNotFoundError:
        return None
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise RuntimeError(
            f"Failed to download '{filename}' from Hugging Face repo '{repo_id}' (HTTP {status})."
        ) from None


def _download_with_requests(repo_id, filename, repo_type, token):
    """Fallback streaming download from Hugging Face Hub if huggingface_hub is unavailable."""
    prefix = "datasets/" if repo_type == "dataset" else ("spaces/" if repo_type == "space" else "")
    url = f"https://huggingface.co/{prefix}{repo_id}/resolve/main/{filename}"
    target_path = ASSETS_DIR / filename
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(target_path.suffix + ".part")

    try:
        with requests.get(
            url,
            headers={"Authorization": f"Bearer {token}"},
            stream=True,
            timeout=120,
        ) as response:
            if response.status_code == 404:
                return None
            if not response.ok:
                raise RuntimeError(
                    f"Failed to download '{filename}' from Hugging Face repo '{repo_id}' "
                    f"(HTTP {response.status_code})."
                )
            with open(temp_path, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        temp_path.replace(target_path)
        return target_path
    except requests.RequestException as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Network error downloading '{filename}' from Hugging Face repo '{repo_id}': {type(exc).__name__}"
        ) from None


def ensure_asset(asset_key, download=True):
    """
    Resolve a required model or dataset path.

    Checks original local NEXUS_AI paths first (read-only), then cached
    deployment_assets/, and downloads from the private Hugging Face repo
    using HF_TOKEN when needed.
    """
    if asset_key not in ASSET_SPECS:
        raise KeyError(f"Unknown asset key: {asset_key}")

    spec = ASSET_SPECS[asset_key]
    local_path = spec["local_path"]
    if local_path.is_file():
        return local_path

    hf_candidates = spec["hf_candidates"]
    cached = _find_cached_deployment_file(hf_candidates)
    if cached is not None:
        return cached

    if not download:
        return None

    with _download_lock:
        cached = _find_cached_deployment_file(hf_candidates)
        if cached is not None:
            return cached

        token = _clean_env("HF_TOKEN")
        if not token:
            raise RuntimeError(
                f"Required asset '{asset_key}' is not available locally and HF_TOKEN is not set."
            )

        repo_id = _clean_env("HF_REPO_ID", DEFAULT_HF_REPO_ID)
        repo_type = _clean_env("HF_REPO_TYPE", "model")
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)

        # Prefer lightweight direct HTTP streaming first (much faster than importing huggingface_hub on low CPU);
        # fall back to huggingface_hub if streaming fails or returns None.
        downloaders = [_download_with_requests]
        try:
            import huggingface_hub  # noqa: F401
            downloaders.append(_download_with_hf_hub)
        except ImportError:
            pass

        last_error = None
        for downloader in downloaders:
            for candidate in hf_candidates:
                try:
                    resolved = downloader(repo_id, candidate, repo_type, token)
                except RuntimeError as exc:
                    last_error = exc
                    logger.warning("Asset download failed for %s (%s): %s", asset_key, candidate, exc)
                    continue
                except Exception as exc:
                    last_error = RuntimeError(
                        f"Failed to download '{candidate}' from Hugging Face repo '{repo_id}': {type(exc).__name__}"
                    )
                    logger.warning("Asset download failed for %s (%s): %s", asset_key, candidate, type(exc).__name__)
                    continue

                if resolved is not None and resolved.is_file() and resolved.stat().st_size > 0:
                    return resolved

        if last_error is not None:
            raise last_error

        raise FileNotFoundError(
            f"Asset '{asset_key}' was not found in Hugging Face repo '{repo_id}' "
            f"(checked: {', '.join(hf_candidates)})."
        )


def get_model_status():
    """Return availability status for YOLO, LSTM, and Scaler without loading them into RAM."""
    model_keys = {
        "YOLO": "yolo_model",
        "LSTM": "lstm_model",
        "Scaler": "scaler",
    }
    statuses = {}
    for label, key in model_keys.items():
        try:
            path = ensure_asset(key, download=bool(_clean_env("HF_TOKEN")))
            statuses[label] = "Available" if path and path.is_file() else "Missing"
        except Exception as exc:
            logger.warning("Model status check failed for %s: %s", label, exc)
            statuses[label] = "Missing"
    return statuses
