"""Bounded local worker for Large-profile preview and analysis on Linux."""

from io import BytesIO
from pathlib import Path
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
from threading import BoundedSemaphore, Event
import time

from PIL import Image

from .schemas import CachedCrops
from .options import LARGE, MIB, InputError, InputLimitError


WORKER_SUPPORTED = sys.platform.startswith("linux")
_SLOTS = BoundedSemaphore(1)
OUTPUT_LIMIT = 192 * MIB
CROPS_LIMIT = 64 * MIB
PROGRESS_INTERVAL = .10


def _cache_crops(result):
    reader = result.crop_source
    if reader is None:
        return
    crops = {}
    retained = 0
    for candidate in result.candidates:
        box = tuple(candidate["crop_raster_px"])
        if box not in crops:
            stream = BytesIO()
            Image.fromarray(reader(box)).save(stream, format="PNG", compress_level=1)
            raw = stream.getvalue()
            retained += len(raw)
            if retained > CROPS_LIMIT:
                raise InputLimitError("The inspected crop bundle exceeds 64 MiB. Select a smaller region or raise confidence.")
            crops[box] = raw
    result.crop_source = CachedCrops(crops)


class WorkerBusy(InputLimitError):
    """The local expanded worker slot is occupied."""


def run_worker(source, *, options, page=1, mode=None, models=None, references=None,
               native_mask=False, cancel=None, progress=None, timeout=None, scratch=None, wait_for_slot=0):
    """Run a Large-profile operation in one killable worker with private scratch."""
    if not WORKER_SUPPORTED:
        raise InputLimitError("The bounded Large drawing worker requires Linux.")
    if options.profile != LARGE.name:
        raise ValueError("The bounded worker is for the Large drawing profile.")
    if not _SLOTS.acquire(timeout=wait_for_slot):
        raise WorkerBusy("Another Large drawing job is running. Try again when it finishes.")
    try:
        temporary_root = scratch or os.environ.get("ESR_WORKER_TMPDIR")
        with tempfile.TemporaryDirectory(prefix="esr-worker-", dir=temporary_root) as folder:
            root = Path(folder)
            if isinstance(source, bytes):
                if len(source) > LARGE.upload:
                    raise InputLimitError("The drawing exceeds 40 MiB.")
                source_path = root / "input"
                source_path.write_bytes(source)
            else:
                source_path = Path(source).resolve()
            request = (source_path, options, page, mode, models, references, native_mask)
            encoded = pickle.dumps(request, protocol=5)
            if len(encoded) > 4 * MIB:
                raise InputLimitError("Supply the local reference library as a registry path.")
            (root / "request").write_bytes(encoded)
            environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4",
                           "OPENBLAS_NUM_THREADS": "1", "PYTHONNOUSERSITE": "1", "TMPDIR": folder}
            limit = (30 if mode is None else LARGE.seconds) if timeout is None else timeout
            deadline = time.monotonic() + limit
            cancellation = cancel if cancel is not None else Event()
            with (root / "worker.log").open("wb") as log:
                process = subprocess.Popen([sys.executable, "-B", "-m", "engineering_symbol_recognition.worker", folder],
                                           stdout=log, stderr=subprocess.STDOUT, env=environment,
                                           start_new_session=True)
                latest = None
                try:
                    while process.poll() is None:
                        if cancellation.is_set():
                            raise InputError("Large drawing processing cancelled.")
                        if time.monotonic() >= deadline:
                            raise InputLimitError(f"The Large drawing worker reached its hard {limit:g}-second limit.")
                        indicator = root / "progress.json"
                        if progress is not None and indicator.is_file():
                            current = tuple(json.loads(indicator.read_bytes()))
                            if current != latest:
                                progress(*current)
                                latest = current
                        cancellation.wait(PROGRESS_INTERVAL)
                finally:
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
            response = root / "result"
            if process.returncode or not response.is_file() or response.stat().st_size > OUTPUT_LIMIT:
                raise InputLimitError("The Large drawing worker stopped within its resource limits. Try a smaller region.")
            with response.open("rb") as stream:
                status, result = pickle.load(stream)
            if status == "limit":
                raise InputLimitError(result)
            if status == "error":
                raise InputError(result)
            if progress is not None:
                progress(1., "Processing complete")
            return result
    finally:
        _SLOTS.release()


def _main(root):
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (LARGE.memory, LARGE.memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    def progress(value, message):
        temporary = root / "progress.tmp"
        temporary.write_text(json.dumps((value, message)), encoding="utf-8")
        temporary.replace(root / "progress.json")

    with (root / "request").open("rb") as stream:
        source, options, page, mode, models, references, native_mask = pickle.load(stream)
    try:
        from .document import preview_document
        from .models import ModelIntegrityError, ModelUnavailableError
        from .pipeline import Engine
        from .references import ReferenceLibraryError
        if mode is None:
            result = preview_document(source, page, options=options)
        else:
            result = Engine(models).analyze(source, page=page, mode=mode, references=references,
                                            native_mask=native_mask, progress=progress, options=options)
            _cache_crops(result)
            result.configuration["worker_peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        payload = ("ok", result)
    except (InputLimitError, MemoryError) as exc:
        payload = ("limit", str(exc) or "The worker reached its memory limit.")
    except (InputError, ModelUnavailableError, ModelIntegrityError, ReferenceLibraryError) as exc:
        payload = ("error", str(exc))
    with (root / "result").open("wb") as stream:
        pickle.dump(payload, stream, protocol=5)


if __name__ == "__main__":
    _main(Path(sys.argv[1]))
