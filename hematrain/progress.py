"""Worker-to-node progress notifications for the launcher's watchdog.

Only the local node supervisor receives the read end. No descriptor is sent
over SSH. Standalone workers have no progress descriptor.
"""

from __future__ import annotations

import os
import time

_ENV = "HEMATRAIN_PROGRESS_FD"


def pulse() -> None:
    """Report actual worker progress. Call at startup and committed work boundaries."""
    value = os.environ.get(_ENV)
    if value is None:
        return
    fd = int(value)
    if fd < 3:
        raise ValueError("invalid worker progress descriptor")
    # Do not leak the worker's watchdog descriptor into later execs.
    os.set_inheritable(fd, False)
    try:
        os.write(fd, b"\x01")
    except BlockingIOError:
        # A full pipe already contains progress notifications.
        pass


_last_report = 0.0


def progressed() -> None:
    """Rate-limit progress from byte scans, decode and microbatches to one per second."""
    global _last_report
    now = time.monotonic()
    if now - _last_report >= 1:
        pulse()
        _last_report = now
