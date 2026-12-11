"""Marker rung failure modes (#1243)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from socr.core.config import PipelineConfig
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.engines.marker import MarkerEngine


def test_marker_exit_zero_without_output_is_cli_error(tmp_path: Path) -> None:
    engine = MarkerEngine()
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    with patch("socr.engines.marker.subprocess.run") as run:
        run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        with patch("socr.core.pdf.open_pdf") as open_pdf:
            doc = MagicMock()
            open_pdf.return_value.__enter__.return_value = doc
            with patch("fitz.open") as fitz_open:
                single = MagicMock()
                fitz_open.return_value = single
                outs = engine.process_pages(pdf, [1], PipelineConfig(), dpi=200)

    assert len(outs) == 1
    assert outs[0].status is PageStatus.ERROR
    assert outs[0].failure_mode is FailureMode.CLI_ERROR
    assert (
        "exit 0" in (outs[0].error or "").lower() or "no markdown" in (outs[0].error or "").lower()
    )


def test_marker_missing_cli_logs_and_is_unavailable(caplog: pytest.LogCaptureFixture) -> None:
    engine = MarkerEngine()
    with patch.object(MarkerEngine, "_warned_missing_cli", False):
        with patch(
            "socr.engines.base.subprocess.run",
            side_effect=FileNotFoundError("marker-ocr"),
        ):
            assert engine.is_available() is False
    assert any("marker-ocr CLI not found" in r.message for r in caplog.records)


_CANONICAL = "canonical"
_ALTERNATE = "alternate"


def _run_marker_with_output(
    tmp_path: Path,
    markdown: str,
    layout: str,
    *,
    returncode: int = 0,
    stderr: str = "",
) -> PageOutput:
    """Drive ``process_pages`` for one page; the fake CLI writes ``markdown`` at ``layout``."""
    engine = MarkerEngine()
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    def fake_run(cmd: list[str], **_: object) -> MagicMock:
        out_dir = Path(cmd[cmd.index("-o") + 1])
        stem = Path(cmd[1]).stem
        if layout == _CANONICAL:
            target = out_dir / f"{stem}_png" / f"{stem}.md"
        else:
            target = out_dir / f"{stem}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
        return MagicMock(returncode=returncode, stdout="", stderr=stderr)

    with patch("socr.engines.marker.subprocess.run", side_effect=fake_run):
        with patch("socr.core.pdf.open_pdf") as open_pdf:
            open_pdf.return_value.__enter__.return_value = MagicMock()
            with patch("fitz.open") as fitz_open:
                fitz_open.return_value = MagicMock()
                outs = engine.process_pages(pdf, [1], PipelineConfig(), dpi=200)
    assert len(outs) == 1
    return outs[0]


# Raw text that is itself a placeholder line: caught by the raw-text check.
_RAW_PLACEHOLDER = "*[OCR failed for page 1]*\n"
# Raw text that is NOT a placeholder line until Marker's artifact is stripped: only the
# cleaned-text check catches it (``[MISSING_PAGE_POST:1]`` is removed by _clean_output).
_CLEANED_PLACEHOLDER = "[MISSING_PAGE_POST:1] *[OCR failed for page 1]*\n"


@pytest.mark.parametrize("layout", [_CANONICAL, _ALTERNATE])
@pytest.mark.parametrize("markdown", [_RAW_PLACEHOLDER, _CLEANED_PLACEHOLDER])
def test_marker_cli_failure_placeholder_is_error_not_success(
    tmp_path: Path, layout: str, markdown: str
) -> None:
    out = _run_marker_with_output(tmp_path, markdown, layout)
    assert out.status is PageStatus.ERROR
    assert out.failure_mode is FailureMode.CLI_ERROR
    assert out.audit_passed is False
    assert not out.text


@pytest.mark.parametrize("layout", [_CANONICAL, _ALTERNATE])
def test_marker_frontmatter_only_output_is_error_not_success(tmp_path: Path, layout: str) -> None:
    out = _run_marker_with_output(tmp_path, "---\ntitle: scan\n---\n", layout)
    assert out.status is PageStatus.ERROR
    assert out.failure_mode is FailureMode.EMPTY_OUTPUT
    assert out.audit_passed is False
    assert not (out.text or "").strip()


@pytest.mark.parametrize("layout", [_CANONICAL, _ALTERNATE])
def test_marker_blank_page_sentinel_is_not_failed_as_empty(tmp_path: Path, layout: str) -> None:
    # Marker's own "this page is empty" reading: cleans to nothing, but is exempt from
    # EMPTY_OUTPUT, exactly as BaseEngine.process_pages exempts it (base.py:502-506).
    out = _run_marker_with_output(tmp_path, "[MISSING_PAGE_EMPTY:1]\n", layout)
    assert out.failure_mode is not FailureMode.EMPTY_OUTPUT
    assert out.status is not PageStatus.ERROR


@pytest.mark.parametrize("layout", [_CANONICAL, _ALTERNATE])
def test_marker_nonzero_exit_with_page_file_is_not_clean_success(
    tmp_path: Path, layout: str
) -> None:
    """GH-1458: non-zero CLI exit with a non-empty page file must not ship clean SUCCESS."""
    out = _run_marker_with_output(
        tmp_path,
        "Partial OCR text from marker",
        layout,
        returncode=1,
        stderr="Surya CUDA OOM",
    )
    assert out.status is PageStatus.WARNING
    assert out.audit_passed is False
    assert out.failure_mode is FailureMode.CLI_ERROR
    assert "Partial OCR text from marker" in out.text
    assert "exit 1" in (out.error or "")
    assert "Surya CUDA OOM" in (out.error or "")


@pytest.mark.parametrize("layout", [_CANONICAL, _ALTERNATE])
def test_marker_nonzero_exit_frontmatter_only_carries_cli_note(tmp_path: Path, layout: str) -> None:
    """GH-1458: post-clean EMPTY_OUTPUT on a non-zero exit must name the CLI failure."""
    out = _run_marker_with_output(
        tmp_path,
        "---\ntitle: scan\n---\n",
        layout,
        returncode=1,
        stderr="Surya CUDA OOM",
    )
    assert out.status is PageStatus.ERROR
    assert out.failure_mode is FailureMode.EMPTY_OUTPUT
    assert out.audit_passed is False
    assert "held no text after cleaning" in (out.error or "")
    assert "exit 1" in (out.error or "")
    assert "Surya CUDA OOM" in (out.error or "")


@pytest.mark.parametrize("layout", [_CANONICAL, _ALTERNATE])
def test_marker_nonzero_exit_blank_sentinel_is_cli_error(tmp_path: Path, layout: str) -> None:
    """GH-1458: a blank-page sentinel from a crashed CLI run cannot ship as SUCCESS."""
    out = _run_marker_with_output(
        tmp_path,
        "[MISSING_PAGE_EMPTY:1]\n",
        layout,
        returncode=1,
        stderr="Surya CUDA OOM",
    )
    assert out.status is PageStatus.ERROR
    assert out.failure_mode is FailureMode.CLI_ERROR
    assert out.audit_passed is False
    assert "Surya CUDA OOM" in (out.error or "")
