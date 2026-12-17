"""Unit & regression tests for perpendicular margin-stamp stripping and multi-panel table crops."""

from __future__ import annotations

import subprocess
from pathlib import Path

import fitz
import pytest

from socr.core.config import PipelineConfig
from socr.core.margin_stamps import perpendicular_margin_stamp_rects, strip_margin_stamp_words
from socr.core.result import PageStatus
from socr.engines.qwen import QwenEngine
from socr.routing.panel_crops import plan_multipanel_crops


def _make_portrait_multipanel_with_stamp_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=486, height=720)
    page.insert_text(fitz.Point(180, 60), "Table III", fontsize=11)
    page.insert_text(
        fitz.Point(60, 90),
        "Panel A presents the distribution of observations across quantiles.",
        fontsize=9,
    )
    page.insert_text(fitz.Point(80, 220), "Panel A: Distribution of Observations", fontsize=10)
    page.insert_text(fitz.Point(80, 245), "Row 1   10.1   20.2   30.3", fontsize=9)
    page.insert_text(fitz.Point(80, 340), "Panel B: Crisis Probabilities (%)", fontsize=10)
    page.insert_text(fitz.Point(80, 365), "Row 1    1.2    2.3    3.4", fontsize=9)
    # Vertical Wiley/OUP download stamp along the right edge (x=472)
    page.insert_text(
        fitz.Point(472, 650),
        "Downloaded from https://onlinelibrary.wiley.com/terms-and-conditions on 2026-12-15",
        fontsize=7,
        rotate=90,
    )
    doc.save(path)
    doc.close()
    return path


def _make_landscape_side_by_side_multipanel_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=486, height=720)
    # Sideways landscape page (rotate=90 CCW -> upright_rotation_for == 90 CW).
    # In upright space, smaller PDF x is higher (top), larger PDF y is left.
    page.insert_text(fitz.Point(100, 500), "Table VIII", fontsize=11, rotate=90)
    page.insert_text(
        fitz.Point(125, 600),
        "Panel A presents severe economic decline probabilities for business debt.",
        fontsize=9,
        rotate=90,
    )
    page.insert_text(
        fitz.Point(195, 600),
        "Panel A: Business Debt and Equity",
        fontsize=10,
        rotate=90,
    )
    page.insert_text(
        fitz.Point(195, 290),
        "Panel B: Household Debt and Housing",
        fontsize=10,
        rotate=90,
    )
    for row in range(4):
        page.insert_text(
            fitz.Point(230 + row * 25, 600), f"A-Row {row}  1.1  2.2", fontsize=9, rotate=90
        )
        page.insert_text(
            fitz.Point(230 + row * 25, 290), f"B-Row {row}  3.3  4.4", fontsize=9, rotate=90
        )
    doc.save(path)
    doc.close()
    return path


def test_margin_stamp_detected_and_stripped_from_words(tmp_path: Path) -> None:
    pdf = _make_portrait_multipanel_with_stamp_pdf(tmp_path / "stamp.pdf")
    with fitz.open(pdf) as doc:
        page = doc[0]
        stamps = perpendicular_margin_stamp_rects(page)
        assert len(stamps) == 1
        assert stamps[0].x0 > 450

        raw_words = page.get_text("words")
        cleaned_words = strip_margin_stamp_words(page, raw_words)
        assert len(cleaned_words) < len(raw_words)
        joined = " ".join(w[4] for w in cleaned_words)
        assert "onlinelibrary.wiley.com" not in joined
        assert "Table III" in joined
        assert "Distribution" in joined


def test_plan_multipanel_crops_stacked_and_trims_stamp(tmp_path: Path) -> None:
    pdf = _make_portrait_multipanel_with_stamp_pdf(tmp_path / "stacked.pdf")
    with fitz.open(pdf) as doc:
        clips = plan_multipanel_crops(doc[0])
    assert clips is not None
    assert [lbl for lbl, _ in clips] == ["header", "panel_A", "panel_B"]
    # Right-margin Wiley stamp at x=472 is trimmed off every clip
    for _lbl, rect in clips:
        assert rect.x1 < 470


def test_plan_multipanel_crops_side_by_side_landscape(tmp_path: Path) -> None:
    pdf = _make_landscape_side_by_side_multipanel_pdf(tmp_path / "landscape.pdf")
    with fitz.open(pdf) as doc:
        clips = plan_multipanel_crops(doc[0])
    assert clips is not None
    assert [lbl for lbl, _ in clips] == ["header", "panel_A", "panel_B"]
    # On 90-CW upright page, Panel A is left (larger PDF y) and Panel B is right (smaller PDF y)
    rect_a = dict(clips)["panel_A"]
    rect_b = dict(clips)["panel_B"]
    assert rect_a.y0 > rect_b.y0


def test_plan_multipanel_crops_ignores_prose_references(tmp_path: Path) -> None:
    pdf = tmp_path / "prose.pdf"
    doc = fitz.open()
    page = doc.new_page(width=486, height=720)
    page.insert_text(fitz.Point(60, 120), "Panel A presents our baseline estimates.", fontsize=10)
    page.insert_text(fitz.Point(60, 220), "Panel B shows the robustness checks.", fontsize=10)
    doc.save(pdf)
    doc.close()

    with fitz.open(pdf) as opened:
        assert plan_multipanel_crops(opened[0]) is None


def test_qwen_process_pages_splits_multipanel_and_merges_crops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_portrait_multipanel_with_stamp_pdf(tmp_path / "qwen_mp.pdf")
    seen_pngs: list[str] = []

    def fake_run(cmd, *, capture_output=True, text=True, timeout=None):
        in_dir = Path(cmd[2])
        out_dir = Path(cmd[4])
        out_dir.mkdir(parents=True, exist_ok=True)
        pngs = sorted(in_dir.glob("*.png"))
        seen_pngs.extend(p.name for p in pngs)
        agg_dir = out_dir / in_dir.name
        agg_dir.mkdir(parents=True, exist_ok=True)
        pages_md = "\n\n".join(
            f"## Page {idx}\n\nOCR for {p.stem}" for idx, p in enumerate(pngs, start=1)
        )
        (agg_dir / f"{in_dir.name}.md").write_text(pages_md, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)
    out = QwenEngine().process_pages(pdf, [1], PipelineConfig(), dpi=200, subprocess_timeout=60.0)

    assert len(out) == 1
    assert out[0].status == PageStatus.SUCCESS
    assert len(seen_pngs) == 3
    assert "header" in seen_pngs[0]
    assert "panel_A" in seen_pngs[1]
    assert "panel_B" in seen_pngs[2]
    assert "OCR for page_0001_01_header" in out[0].text
    assert "OCR for page_0001_02_panel_A" in out[0].text
    assert "OCR for page_0001_03_panel_B" in out[0].text


def test_qwen_process_pages_reads_canonical_per_stem_crop_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canonical qwen-ocr 0.1.0 layout writes <stem>_png/<stem>.md per crop."""
    pdf = _make_portrait_multipanel_with_stamp_pdf(tmp_path / "qwen_canon.pdf")

    def fake_run(cmd, *, capture_output=True, text=True, timeout=None):
        in_dir = Path(cmd[2])
        out_dir = Path(cmd[4])
        for p in sorted(in_dir.glob("*.png")):
            d = out_dir / f"{p.stem}_png"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{p.stem}.md").write_text(f"Canonical {p.stem}", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)
    out = QwenEngine().process_pages(pdf, [1], PipelineConfig(), dpi=200, subprocess_timeout=60.0)

    assert len(out) == 1
    assert out[0].status == PageStatus.SUCCESS
    assert "Canonical page_0001_01_header" in out[0].text
    assert "Canonical page_0001_02_panel_A" in out[0].text
    assert "Canonical page_0001_03_panel_B" in out[0].text
