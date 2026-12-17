"""Tests for table-scoped native numeric defect admission."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import fitz

from socr.core.native_numeric_defects import (
    NativeNumericDefect,
    NativeNumericDefectReport,
    detect_native_numeric_defects,
    table_layer_is_admissible_evidence,
)
from socr.core.state import layer_is_admissible_evidence


@dataclass
class _StubPageState:
    prior_ocr_layer_suspect: bool = False
    native_numeric_defect_scan_failed: bool = False
    native_numeric_defects: list[dict] = field(default_factory=list)


def _make_ruled_table_pdf(
    tmp_path: Path,
    *,
    defect_y: float = 70.0,
    defect_x: float = 120.0,
    defect_font: str = "cour",
    table_uses_defect_font: bool = False,
) -> Path:
    """Create a PDF with a ruled table (y=150..260) and one detached sign."""
    pdf_path = tmp_path / "scoped.pdf"
    doc = fitz.open()
    page = doc.new_page(width=420, height=400)

    # Digit in an earlier PDF text block; detached sign inserted AFTER the table
    # so PyMuPDF keeps the sign on its own physical line (sign_line=True).
    page.insert_text((defect_x + 5.5, defect_y), "1", fontname="helv", fontsize=10)

    # Ruled table from y=150 to y=260, x=40 to x=360.
    shape = page.new_shape()
    for y in (150, 175, 260):
        shape.draw_line((40, y), (360, y))
    for x in (40, 360):
        shape.draw_line((x, 150), (x, 260))
    shape.finish(color=(0, 0, 0), width=0.8)
    shape.commit()

    tbl_font = defect_font if table_uses_defect_font else "helv"
    page.insert_text((50, 166), "Var", fontname="helv", fontsize=10)
    page.insert_text((150, 166), "Col1", fontname="helv", fontsize=10)
    page.insert_text((250, 166), "Col2", fontname="helv", fontsize=10)
    page.insert_text((50, 195), "Alpha", fontname="helv", fontsize=10)
    page.insert_text((150, 195), "-2.8", fontname=tbl_font, fontsize=10)
    page.insert_text((250, 195), "0.98", fontname=tbl_font, fontsize=10)
    page.insert_text((50, 220), "Beta", fontname="helv", fontsize=10)
    page.insert_text((150, 220), "-15", fontname=tbl_font, fontsize=10)
    page.insert_text((250, 220), "0.84", fontname=tbl_font, fontsize=10)
    page.insert_text((defect_x, defect_y), "-", fontname=defect_font, fontsize=10)

    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_scoped_admission_allows_clean_table_when_defect_is_in_subtitle(tmp_path: Path):
    pdf = _make_ruled_table_pdf(tmp_path, defect_y=70.0, defect_x=120.0, defect_font="cour")
    with fitz.open(pdf) as doc:
        page = doc[0]
        report = detect_native_numeric_defects(page)
        assert report.has_unresolved
        assert report.defects[0].bbox is not None
        assert NativeNumericDefectReport.from_dicts(report.to_dicts()) == report

        ps = _StubPageState(native_numeric_defects=report.to_dicts())
        # Page-wide predicate MUST remain False (equation warning survives).
        assert layer_is_admissible_evidence(ps) is False
        # Table-scoped predicate admits the clean table's native layer.
        assert table_layer_is_admissible_evidence(ps, page) is True


def test_scoped_admission_fails_closed_when_defect_is_at_table_edge(tmp_path: Path):
    # Place detached sign just outside the left border (x=36, within 10pt font margin of x=40).
    pdf = _make_ruled_table_pdf(tmp_path, defect_y=195.0, defect_x=36.0, defect_font="cour")
    with fitz.open(pdf) as doc:
        page = doc[0]
        report = detect_native_numeric_defects(page)
        assert report.has_unresolved
        ps = _StubPageState(native_numeric_defects=report.to_dicts())
        assert table_layer_is_admissible_evidence(ps, page) is False


def test_scoped_admission_fails_closed_when_table_shares_defect_font_and_sign(tmp_path: Path):
    pdf = _make_ruled_table_pdf(
        tmp_path,
        defect_y=70.0,
        defect_x=120.0,
        defect_font="cour",
        table_uses_defect_font=True,
    )
    with fitz.open(pdf) as doc:
        page = doc[0]
        report = detect_native_numeric_defects(page)
        assert report.has_unresolved
        ps = _StubPageState(native_numeric_defects=report.to_dicts())
        assert table_layer_is_admissible_evidence(ps, page) is False


def test_scoped_admission_preserves_page_wide_vetoes_and_unlocatable_defects(tmp_path: Path):
    pdf = _make_ruled_table_pdf(tmp_path, defect_y=70.0, defect_x=120.0, defect_font="cour")
    with fitz.open(pdf) as doc:
        page = doc[0]
        report = detect_native_numeric_defects(page)
        dicts = report.to_dicts()

        # prior_ocr_layer_suspect stays page-wide veto.
        assert (
            table_layer_is_admissible_evidence(
                _StubPageState(prior_ocr_layer_suspect=True, native_numeric_defects=dicts), page
            )
            is False
        )
        # scan_failed stays page-wide veto.
        assert (
            table_layer_is_admissible_evidence(
                _StubPageState(
                    native_numeric_defect_scan_failed=True, native_numeric_defects=dicts
                ),
                page,
            )
            is False
        )
        # Unlocatable defect (bbox=None) fails closed.
        unlocatable = [NativeNumericDefect("stacked_fraction", "unresolved", "block 0", "no bbox")]
        assert (
            table_layer_is_admissible_evidence(
                _StubPageState(
                    native_numeric_defects=NativeNumericDefectReport(tuple(unlocatable)).to_dicts()
                ),
                page,
            )
            is False
        )
