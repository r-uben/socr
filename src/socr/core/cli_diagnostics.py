"""Leaf CLI diagnostic formatting helpers shared across layers.

Lives in ``socr.core`` so runtime packages (e.g. ``socr.pipeline``) can format
CLI summary fragments without importing upward from ``socr.cli``.
"""

from __future__ import annotations


def format_timings_summary_line(timings_s: dict | None) -> str:
    """CLI summary fragment for VI-B1 exclusive stage wall-clock.

    Empty when no page recorded timings. Prefixed with `` | `` so it appends
    to the existing ``Success | engine | Ns`` line.
    """
    from socr.core.manifest import PAGE_TIMING_EXCLUSIVE_KEYS

    if not timings_s:
        return ""
    parts = [
        f"{key}={float(timings_s.get(key, 0.0) or 0.0):.1f}s" for key in PAGE_TIMING_EXCLUSIVE_KEYS
    ]
    total = float(timings_s.get("total", 0.0) or 0.0)
    return " | " + " ".join(parts) + f" total={total:.1f}s"
