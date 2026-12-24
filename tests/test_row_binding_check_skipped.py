"""A failed page write must not cancel the row-binding check (#1267).

The check decides whether a table whose labels sit beside the wrong values may ship. It ran
inside the ``try`` that writes the provisional page files, after two steps that can raise.
When one did, the handler logged at DEBUG and moved on, and assemble shipped the table with
no check, no mark and no event.

Every failing arm is compared with the same run without the failure: the failure may cost
the provisional files, which assemble rewrites, and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest
import test_gh1267_row_binding_pipeline as pipeline_support
from test_gh1267_row_binding_pipeline import (
    CLEAN_ROWS,
    CONTRADICTED_KIND,
    LINK,
    MARKER,
    SHIFTED_ROWS,
    WITHHELD_KIND,
    _assembled,
    _events,
    _fragment,
    _run,
    _sidecar,
    _stable,
)
from test_gh1282_point_repair_pipeline import DISPLACED, DROPPED, NATIVE, _noop

from socr.core import manifest
from socr.pipeline.orchestrator import UnifiedPipeline

_no_words_check = pipeline_support._no_words_check


def _failing(real: Callable, times: int | None) -> Callable:
    """*real*, raising on its first *times* calls (``None``: on every call)."""
    calls = 0

    def _call(*args, **kwargs):
        nonlocal calls
        calls += 1
        if times is None or calls <= times:
            raise RuntimeError("injected failure")
        return real(*args, **kwargs)

    return _call


_FAILURES = {
    "finalize-once": lambda: patch.object(
        manifest, "finalized_page_record", _failing(manifest.finalized_page_record, 1)
    ),
    "finalize-always": lambda: patch.object(
        manifest, "finalized_page_record", _failing(manifest.finalized_page_record, None)
    ),
    "text-coverage": lambda: patch.object(
        UnifiedPipeline,
        "_apply_text_coverage",
        _failing(UnifiedPipeline._apply_text_coverage, 1),
    ),
}


def _shipped(out_dir: Path) -> tuple:
    # A one-page document whose table is withheld has no assembled file, only the page.
    texts = {
        str(path.relative_to(out_dir)): path.read_text(encoding="utf-8")
        for path in out_dir.rglob("*.md")
    }
    return texts, _stable(_sidecar(out_dir))


@pytest.mark.parametrize("failure", _FAILURES)
@pytest.mark.parametrize("rows", [SHIFTED_ROWS, CLEAN_ROWS], ids=["shifted", "clean"])
def test_a_failed_step_before_the_check_changes_nothing_that_ships(
    tmp_path: Path, rows: list, failure: str
) -> None:
    *_, normal_dir, pdf = _run(tmp_path, rows, 0, check_runs=True, out_name="normal")
    with _FAILURES[failure]():
        *_, failed_dir, _ = _run(tmp_path, rows, 0, check_runs=True, out_name="failed", pdf=pdf)

    assert len(_events(failed_dir, CONTRADICTED_KIND)) == len(
        _events(normal_dir, CONTRADICTED_KIND)
    )
    if failure == "finalize-always" and rows is SHIFTED_ROWS:
        # The page can never be rendered in the loop, and assemble writes no page files for a
        # document whose every page is withheld: nothing ships, and the audit log says why.
        assert list(failed_dir.rglob("*.md")) == []
        assert len(_events(failed_dir, WITHHELD_KIND)) == 1
        return
    assert _shipped(failed_dir) == _shipped(normal_dir)
    if rows is SHIFTED_ROWS:
        body = _fragment(failed_dir)
        assert MARKER in body and LINK in body
        assert "Final sales" not in body


def test_a_check_that_cannot_run_at_all_marks_the_page(tmp_path: Path) -> None:
    """The check turns its own failures into a mark. This one raises before it gets there."""
    *_, normal_dir, pdf = _run(tmp_path, CLEAN_ROWS, 0, check_runs=True, out_name="normal")
    with (
        patch.object(
            UnifiedPipeline, "_row_binding_applies", side_effect=RuntimeError("injected failure")
        ),
        patch.object(UnifiedPipeline, "_repair_dropped_points", return_value=0),
    ):
        *_, failed_dir, _ = _run(
            tmp_path, CLEAN_ROWS, 0, check_runs=True, out_name="failed", pdf=pdf
        )

    normal, failed = _sidecar(normal_dir), _sidecar(failed_dir)
    assert failed["failure_mode"] == "table_unverified" != normal["failure_mode"]
    assert "unverified" in _assembled(failed_dir).lower()
    assert "unverified" not in _assembled(normal_dir).lower()
    [event] = _events(failed_dir, "table_row_binding_unverifiable")
    assert "RuntimeError" in event["detail"]


def test_the_failure_is_logged_where_an_operator_sees_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"), _FAILURES["finalize-once"]():
        _run(tmp_path, CLEAN_ROWS, 0, check_runs=True, out_name="failed")
    assert any("injected failure" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("rows", [DROPPED, DISPLACED], ids=["dropped-point", "contradicted"])
def test_a_check_of_undone_repairs_does_not_stand(tmp_path: Path, rows: list) -> None:
    """The check passed the repaired table, then a crash undid the repair (#1282).

    What ships is the unrepaired table, so the page must equal one that was never repaired.
    """
    with patch.object(UnifiedPipeline, "_repair_dropped_points", _noop):
        *_, unrepaired_dir, pdf = _run(
            tmp_path, rows, 0, check_runs=True, out_name="unrepaired", native=NATIVE
        )
    with patch.object(
        UnifiedPipeline, "_commit_point_repairs", side_effect=RuntimeError("injected failure")
    ) as commit:
        *_, failed_dir, _ = _run(
            tmp_path, rows, 0, check_runs=True, out_name="failed", pdf=pdf, native=NATIVE
        )

    assert commit.called
    assert _shipped(failed_dir) == _shipped(unrepaired_dir)
    failed, unrepaired = _sidecar(failed_dir), _sidecar(unrepaired_dir)
    assert failed["row_binding"] == unrepaired["row_binding"]
    assert failed["row_binding"]["p1-t0"]["outcome"] != "bound"
