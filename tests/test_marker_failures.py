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


def _run_marker_with_output(tmp_path: Path, markdown: str, layout: str) -> PageOutput:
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
        return MagicMock(returncode=0, stdout="", stderr="")

    with patch("socr.engines.marker.subprocess.run", side_effect=fake_run):
        with patch("socr.core.pdf.open_pdf") as open_pdf:
            open_pdf.return_value.__enter__.return_value = MagicMock()
            with patch("fitz.open") as fitz_open:
                fitz_open.return_value = MagicMock()
                outs = engine.process_pages(pdf, [1], PipelineConfig(), dpi=200)
    assert len(outs) == 1
    return outs[0]


@pytest.mark.parametrize("layout", [_CANONICAL, _ALTERNATE])
def test_marker_cli_failure_placeholder_is_error_not_success(tmp_path: Path, layout: str) -> None:
    out = _run_marker_with_output(tmp_path, "*[OCR failed for page 1]*\n", layout)
    assert out.status is PageStatus.ERROR
    assert out.audit_passed is False
    assert not out.text


@pytest.mark.parametrize("layout", [_CANONICAL, _ALTERNATE])
def test_marker_frontmatter_only_output_is_error_not_success(tmp_path: Path, layout: str) -> None:
    out = _run_marker_with_output(tmp_path, "---\ntitle: scan\n---\n", layout)
    assert out.status is PageStatus.ERROR
    assert out.audit_passed is False
    assert not (out.text or "").strip()
