"""Shared GPU plumbing for the local models."""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_done = False

# One piece of GPU work at a time. Measured on the RTX 2060: Whisper alone ~122 ms and a
# 3-image VLM prefill alone ~97 ms, but run together they took 187-278 ms and 136-208 ms.
# Taking turns is faster for both. Whisper is on the critical path (the user has just
# paused), so it is "urgent": the VLM's decode loop steps aside between tokens while it waits.
LOCK = threading.Lock()
_urgent = 0
_urgent_lock = threading.Lock()


@contextmanager
def urgent():
    """Holds the GPU for latency-critical work; other users yield to it at their next step."""
    global _urgent
    with _urgent_lock:
        _urgent += 1
    try:
        with LOCK:
            yield
    finally:
        with _urgent_lock:
            _urgent -= 1


def yield_to_urgent() -> None:
    """Called by long GPU loops between steps: waits while urgent work wants the GPU."""
    while _urgent:
        time.sleep(0.001)


def add_cuda_dlls() -> None:
    """Makes the CUDA, cuBLAS and cuDNN DLLs that ship inside PyTorch visible to CTranslate2.

    faster-whisper needs cuBLAS 12 and cuDNN 9; the PyTorch CUDA 12.1 wheel already contains
    both, so no separate NVIDIA download is needed. On Linux the loader finds them by itself.
    """
    global _done
    if _done or sys.platform != "win32":
        return
    _done = True
    try:
        import torch  # noqa: F401  (loading torch registers its lib folder on Windows)

        lib = Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            os.add_dll_directory(str(lib))
            os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass


_burst_lock = None
_stop = None
_last_start = 0.0


def warm_up(seconds: float = 0.4) -> None:
    """Raises the GPU's clocks before the user's turn ends, in a background thread.

    A laptop GPU drops to low clocks within seconds of idling. Measured on the test laptop's
    RTX 2060: Whisper on a 2 s question takes ~113 ms back to back but ~420 ms after 10 s idle.
    Light periodic work does not bring the clocks back; a burst of heavy matrix multiplies does,
    and the effect lasts about a second. The session fires a burst when the user starts speaking
    and again every ~1.2 s while they speak, and stops it as soon as transcription begins.
    """
    global _burst_lock, _stop, _last_start
    if _burst_lock is None:
        _burst_lock, _stop = threading.Lock(), threading.Event()
    if not _burst_lock.acquire(blocking=False):
        return  # a burst is already running
    _stop.clear()
    _last_start = time.perf_counter()

    def run() -> None:
        try:
            import torch

            m = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
            end = time.perf_counter() + seconds
            while time.perf_counter() < end and not _stop.is_set():
                if _urgent or not LOCK.acquire(blocking=False):
                    time.sleep(0.005)  # real work has the GPU: it keeps the clocks up anyway
                    continue
                try:
                    m @ m  # ~20 ms each on the RTX 2060, so real work waits at most ~20 ms
                    torch.cuda.synchronize()
                finally:
                    LOCK.release()
            del m
        except Exception:
            pass
        finally:
            _burst_lock.release()

    threading.Thread(target=run, daemon=True).start()


def since_last_warm_up() -> float:
    return time.perf_counter() - _last_start


def stop_warm_up() -> None:
    """Ends a running burst so it does not compete with real GPU work."""
    if _stop is not None:
        _stop.set()
