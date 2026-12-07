"""Stdlib-only checkout root finder and isolated child runner for devtools."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def find_checkout_root(
    *,
    files: tuple[str, ...] = (),
    dirs: tuple[str, ...] = (),
    error_type: type[BaseException] = RuntimeError,
    error_message: str,
) -> Path:
    """Return the first ancestor of ``cwd`` containing every required file and directory."""
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if all((candidate / rel).is_file() for rel in files) and all(
            (candidate / rel).is_dir() for rel in dirs
        ):
            return candidate
    raise error_type(error_message)


def run_isolated_json(
    runner: str,
    *args: str,
    env: Mapping[str, str] | None = None,
    error_type: type[BaseException] = RuntimeError,
    label: str = "capture",
    last_line_only: bool = False,
) -> dict[str, Any]:
    """Execute *runner* in ``python -I`` with *args* and return its JSON payload."""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", runner, *args],
        capture_output=True,
        text=True,
        check=False,
        env=dict(env) if env is not None else None,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "no diagnostic output"
        raise error_type(f"{label} failed with exit {proc.returncode}: {detail}")
    output = proc.stdout.strip()
    if not output:
        raise error_type(f"{label} produced no JSON output")
    payload = output.splitlines()[-1] if last_line_only else proc.stdout
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise error_type(f"{label} produced invalid JSON: {output!r}") from exc
