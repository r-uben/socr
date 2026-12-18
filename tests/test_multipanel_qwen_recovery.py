"""Tests for Qwen multi-panel LaTeX \\multicolumn normalization and bisect-retry."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import fitz

from socr.core.config import PipelineConfig
from socr.core.normalizer import OutputNormalizer
from socr.core.result import FailureMode, PageStatus
from socr.engines.qwen import QwenEngine
from socr.routing.panel_crops import bisect_crop_upright
from socr.tables.reconcile import TABLE_EMISSION_NONE, find_table_blocks, table_emission_defect
from socr.tables.structure_check import check_grid


def test_clean_qwen_expands_multicolumn_and_trailing_latex_row_break():
    raw = (
        "| Price Tercile | \\multicolumn{5}{c}{\\textit{Crisis Frequency}} "
        "| \\multicolumn{5}{c}{\\textit{Diff. from Median}} \\\\\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
        "| | \\multicolumn{5}{|c|}{Debt Quintile} | \\multicolumn{5}{c}{Debt Quintile} \\\\\n"
        "| | 1 | 2 | 3 | 4 | 5 | 1 | 2 | 3 | 4 | 5 |\n"
        "| **One-Year Horizon** | | | | | | | | | | |\n"
        "| 1 | 1.4 | 2.4 | 0.0 | 3.5 | 6.4 | -3.1 | -2.1 | -4.5 | -1.0 | 1.9 |\n"
        "| **Two-Year Horizon** | | | | | | | | | | |\n"
        "| | \\multicolumn{5}{c}{\\textit{Crisis Frequency}} "
        "| \\multicolumn{5}{c}{\\textit{Diff. from Median}} \\\\\n"
        "| | 1 | 2 | 3 | 4 | 5 | 1 | 2 | 3 | 4 | 5 |\n"
        "| 1 | 1.4 | 4.9 | 2.7 | 4.7 | 14.7 | -5.4 | -1.9 | -4.1 | -2.1 | 7.9 |\n"
    )
    cleaned = OutputNormalizer().normalize(raw, engine="qwen")
    assert r"\multicolumn" not in cleaned
    assert r"\\" not in cleaned
    assert "*Crisis Frequency*" in cleaned
    assert "*Diff. from Median*" in cleaned
    assert table_emission_defect(cleaned) == TABLE_EMISSION_NONE

    blocks = find_table_blocks(cleaned)
    assert len(blocks) == 1
    report = check_grid(blocks[0].grid)
    assert not report.ragged
    assert report.detached_label_rows == ()
    assert set(report.row_widths) == {11}


def test_clean_qwen_leaves_non_pipe_prose_and_other_engines_untouched():
    prose = r"In LaTeX, \multicolumn{2}{c}{foo} spans two columns."
    assert OutputNormalizer().normalize(prose, engine="qwen") == prose

    pipe = r"| A | \multicolumn{2}{c}{B} |"
    assert r"\multicolumn" in OutputNormalizer().normalize(pipe, engine="mistral")


def test_bisect_crop_upright_splits_at_whitespace_gap_portrait_and_landscape(tmp_path: Path):
    pdf_path = tmp_path / "two_subtables.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=500)
    # Top sub-table: y=40..170
    for y in (50, 90, 130, 160):
        page.insert_text((30, y), f"Top row {y}")
    # Wide gap between y=170 and y=310
    # Bottom sub-table: y=320..440
    for y in (320, 360, 400, 440):
        page.insert_text((30, y), f"Bottom row {y}")
    doc.save(pdf_path)
    doc.close()

    with fitz.open(pdf_path) as d:
        p = d[0]
        halves = bisect_crop_upright(p, p.rect, rotation=0)
        assert halves is not None
        top_r, bot_r = halves
        # Split should land inside the wide gap (170..320), not through a text row.
        assert 170.0 <= top_r.y1 <= 320.0
        assert abs(top_r.y1 - bot_r.y0) < 0.01

        # Short crop refuses bisection.
        assert bisect_crop_upright(p, fitz.Rect(0, 0, 400, 100), rotation=0) is None


def test_multipanel_bisect_retry_recovers_token_repeat_abort_and_fails_closed(tmp_path: Path):
    pdf_path = tmp_path / "panels.pdf"
    doc = fitz.open()
    page = doc.new_page(width=480, height=700)
    page.insert_text((30, 60), "Panel A: First")
    page.insert_text((30, 200), "Panel B: Second")
    for y in (230, 260, 290, 460, 490, 520):
        page.insert_text((30, y), f"Row {y}")
    doc.save(pdf_path)
    doc.close()

    clips = [
        ("panel_A", fitz.Rect(0, 40, 480, 180)),
        ("panel_B", fitz.Rect(0, 190, 480, 680)),
    ]
    cfg = PipelineConfig(render_dpi=250, strict_local=True)
    eng = QwenEngine()

    def _fake_run_recover(cmd, capture_output=True, text=True, timeout=None):
        in_dir = Path(cmd[2])
        out_dir = Path(cmd[4])
        stems = sorted(p.stem for p in in_dir.glob("*.png"))
        if len(stems) == 2 and stems[0].endswith("panel_A"):
            # Panel A succeeds, Panel B hits Ollama token repeat limit.
            d = out_dir / f"{stems[0]}_png"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{stems[0]}.md").write_text("## Page 1\n\nPanel A content")
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr='HTTP 500: {"error":{"message":"prediction aborted, token repeat limit reached"}}',
            )
        # Retry pass receives panel_B_a and panel_B_b.
        assert len(stems) == 2
        assert stems[0].endswith("panel_B_a")
        assert stems[1].endswith("panel_B_b")
        for st in stems:
            d = out_dir / f"{st}_png"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{st}.md").write_text(f"Content for {st}")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("subprocess.run", side_effect=_fake_run_recover):
        res = eng._process_multipanel_page(
            pdf_path, 1, clips, 0, cfg, dpi=250, subprocess_timeout=60.0
        )
    assert res.status == PageStatus.SUCCESS
    assert "Panel A content" in res.text
    assert "panel_B_a" in res.text
    assert "panel_B_b" in res.text

    # Fail-closed: if one bisected half still fails, page must return ERROR.
    def _fake_run_half_fails(cmd, capture_output=True, text=True, timeout=None):
        in_dir = Path(cmd[2])
        out_dir = Path(cmd[4])
        stems = sorted(p.stem for p in in_dir.glob("*.png"))
        if stems[0].endswith("panel_A"):
            d = out_dir / f"{stems[0]}_png"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{stems[0]}.md").write_text("Panel A content")
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="token repeat limit reached"
            )
        # Only _a succeeds; _b fails.
        d = out_dir / f"{stems[0]}_png"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{stems[0]}.md").write_text("Only top half")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="failed")

    with patch("subprocess.run", side_effect=_fake_run_half_fails):
        res_fail = eng._process_multipanel_page(
            pdf_path, 1, clips, 0, cfg, dpi=250, subprocess_timeout=60.0
        )
    assert res_fail.status == PageStatus.ERROR
    assert res_fail.failure_mode == FailureMode.CLI_ERROR


def test_multipanel_qwen_rejects_failed_placeholder_and_nonzero_exit(tmp_path: Path) -> None:
    """P0-4 regression guard: a panel emitting ``*[OCR failed for page N]*`` or
    an unexplained non-zero CLI exit (e.g. 137) must never ship as SUCCESS."""
    pdf_path = tmp_path / "panels_p04.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "Panel A: Top", fontsize=12)
    page.insert_text((72, 420), "Panel B: Bottom", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    clips = [
        ("panel_A", fitz.Rect(0, 0, 612, 396)),
        ("panel_B", fitz.Rect(0, 396, 612, 792)),
    ]
    cfg = PipelineConfig(render_dpi=250, strict_local=True)
    eng = QwenEngine()

    # Case 1: Panel B writes *[OCR failed for page 1]* (both initial and retry).
    def _fake_run_placeholder(cmd, capture_output=True, text=True, timeout=None):
        in_dir = Path(cmd[2])
        out_dir = Path(cmd[4])
        stems = sorted(p.stem for p in in_dir.glob("*.png"))
        for i, st in enumerate(stems):
            d = out_dir / f"{st}_png"
            d.mkdir(parents=True, exist_ok=True)
            if st.endswith("panel_A"):
                (d / f"{st}.md").write_text("Panel A content")
            else:
                (d / f"{st}.md").write_text("*[OCR failed for page 1]*")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("subprocess.run", side_effect=_fake_run_placeholder):
        res_ph = eng._process_multipanel_page(
            pdf_path, 1, clips, 0, cfg, dpi=250, subprocess_timeout=60.0
        )
    assert res_ph.status == PageStatus.ERROR
    assert "*[OCR failed" not in (res_ph.text or "")

    # Case 2: CLI exits 137 even though both panel files were written.
    def _fake_run_exit_137(cmd, capture_output=True, text=True, timeout=None):
        in_dir = Path(cmd[2])
        out_dir = Path(cmd[4])
        for st in sorted(p.stem for p in in_dir.glob("*.png")):
            d = out_dir / f"{st}_png"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{st}.md").write_text(f"Partial content for {st}")
        return subprocess.CompletedProcess(cmd, 137, stdout="", stderr="Killed")

    with patch("subprocess.run", side_effect=_fake_run_exit_137):
        res_137 = eng._process_multipanel_page(
            pdf_path, 1, clips, 0, cfg, dpi=250, subprocess_timeout=60.0
        )
    assert res_137.status == PageStatus.ERROR
    assert res_137.failure_mode == FailureMode.CLI_ERROR
