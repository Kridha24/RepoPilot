"""Lightweight process memory and performance measurement helpers."""

from __future__ import annotations

import resource
import sys


def get_process_memory_mb() -> float:
    """Return peak resident set size (RSS) of the current Python process in MiB."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)
