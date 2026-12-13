"""Request-level protection for the public API: a concurrency cap and a per-request time limit."""
import os
import threading
import time
from contextlib import contextmanager

from fastapi import HTTPException

TIME_LIMIT_SECONDS = float(os.environ.get("REQUEST_TIME_LIMIT_SECONDS", "60"))
MAX_CONCURRENT_SOLVES = int(os.environ.get("MAX_CONCURRENT_SOLVES", "2"))
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_SOLVES)


class TimeLimitExceeded(Exception):
    pass


class Deadline:
    """Checked cooperatively inside solver loops; a running NumPy call cannot be interrupted."""

    def __init__(self, seconds: float):
        self._end = time.monotonic() + seconds

    def check(self) -> None:
        if time.monotonic() > self._end:
            raise TimeLimitExceeded


@contextmanager
def solve_slot():
    """Reserve one of the solve slots (503 when all are busy) and enforce the time limit (504)."""
    if not _slots.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="The server is busy with other solves. Try again in a few seconds.",
            headers={"Retry-After": "5"},
        )
    try:
        yield Deadline(TIME_LIMIT_SECONDS)
    except TimeLimitExceeded:
        raise HTTPException(
            status_code=504,
            detail=f"The solve exceeded the {TIME_LIMIT_SECONDS:.0f} s time limit. Use fewer restarts, a lower p or a smaller graph.",
        )
    finally:
        _slots.release()
