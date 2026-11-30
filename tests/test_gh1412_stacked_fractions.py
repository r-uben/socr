"""Tests for Issue #1412 native fraction/symbol defect detection."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import fitz
import pytest

from socr.core.native_fraction_defects import (
    FractionDefect,
    detect_doubled_vulgar_fractions,
    detect_native_fraction_defects,
    detect_stacked_fractions,
    detect_unmapped_wp_symbol_fonts,
)

PDF_DIR = Path(
    os.environ.get("SOCR_FED_PDF_DIR", "/Volumes/Main/Library/Databases/socr/inputs/fed/pdfs")
)
FED_PDFS = PDF_DIR
SCAN_PATH = Path(
    os.environ.get(
        "SOCR_SCAN_PATTERNS_PATH",
        "/Volumes/Main/Library/socr-work/fullrun/audit/handcheck150/scan_patterns.json",
    )
)


def _new_page() -> tuple[fitz.Document, fitz.Page]:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    return doc, page


def _insert_stacked(
    page: fitz.Page,
    num: str,
    den: str,
    x: float = 140.0,
    y: float = 100.0,
    den_dx: float = 0.0,
    host_size: float = 10.0,
    small_size: float = 7.0,
) -> None:
    """Insert prose with a stacked small fraction at (x, y)."""
    page.insert_text((72.0, y), "fall about ", fontsize=host_size, fontname="helv")
    page.insert_text((x, y - 8.0), num, fontsize=small_size, fontname="helv")
    page.insert_text((x + den_dx, y), den, fontsize=small_size, fontname="helv")
    page.insert_text((x + 12.0, y), " percent.", fontsize=host_size, fontname="helv")
    page.draw_line((x, y - 4.5), (x + 5.0, y - 4.5), color=(0, 0, 0), width=0.5)


def _insert_doubled(
    page: fitz.Page,
    glyph: str,
    x: float = 140.0,
    y: float = 100.0,
    host_size: float = 10.0,
    small_size: float = 7.0,
) -> None:
    page.insert_text((72.0, y), "growth is 2 ", fontsize=host_size, fontname="helv")
    page.insert_text((x, y - 8.0), glyph, fontsize=small_size, fontname="helv")
    page.insert_text((x, y), glyph, fontsize=small_size, fontname="helv")
    page.insert_text((x + 12.0, y), " percent.", fontsize=host_size, fontname="helv")
    page.draw_line((x, y - 4.5), (x + 5.0, y - 4.5), color=(0, 0, 0), width=0.5)


def _glyph_xref(page, basefont: str) -> int:
    for entry in page.get_fonts(full=True):
        if entry[3] == basefont:
            return entry[0]
    raise AssertionError(f"{basefont} not in {page.get_fonts(full=True)}")


def _page_with_font(basefont: str, text: str = "a"):
    """Page with prose around a renamed glyph in numeric context."""
    doc, page = _new_page()
    left = "the value is "
    right = " percentage point"
    page.insert_text((72.0, 100.0), left, fontsize=12.0, fontname="tibo")
    w = fitz.get_text_length(left, fontname="tibo", fontsize=12.0)
    x = 72.0 + w
    page.insert_text((x, 100.0), text, fontsize=12.0, fontname="helv")
    page.insert_text((x + 8.0, 100.0), right, fontsize=12.0, fontname="tibo")
    xref = _glyph_xref(page, "Helvetica")
    obj = doc.xref_object(xref)
    assert "/BaseFont /Helvetica" in obj
    doc.update_object(xref, obj.replace("/BaseFont /Helvetica", f"/BaseFont /{basefont}"))
    data = doc.tobytes()
    doc.close()
    doc2 = fitz.open(stream=data, filetype="pdf")
    return doc2, doc2[0]


def _page_with_wp_context(basefont: str, glyph: str = "a"):
    """Page with prose around a WP glyph in numeric context."""
    return _page_with_font(basefont, text=glyph)


_CMAPP = (
    b"/CIDInit /ProcSet findresource begin\n12 dict begin\n"
    b"begincmap\n/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
    b"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
    b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
    b"1 beginbfchar\n<61> <0061>\nendbfchar\nendcmap\n"
    b"CMapName currentdict /CMap defineresource pop\nend\nend\n"
)


def _attach_cmap(doc: fitz.Document, font_xref: int) -> int:
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(tu_xref, _CMAPP)
    obj = doc.xref_object(font_xref)
    doc.update_object(
        font_xref,
        obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"),
    )
    return tu_xref


def _page_with_font_mapped(basefont: str = "ABCDEF+WPTypographicSymbols"):
    doc, page = _page_with_font(basefont, text="a")
    _attach_cmap(doc, _glyph_xref(page, basefont))
    return doc, page


def _rotate_point(pt, cx, cy, rot):
    x, y = pt
    rx, ry = x - cx, y - cy
    if rot == 90:
        rx, ry = ry, -rx
    elif rot == 180:
        rx, ry = -rx, -ry
    elif rot == 270:
        rx, ry = -ry, rx
    return (cx + rx, cy + ry)


# ---------------------------------------------------------------------------
# Form A synthetic
# ---------------------------------------------------------------------------


def test_synthetic_stacked_fraction_positive():
    doc, page = _new_page()
    _insert_stacked(page, "1", "2")
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert hits[0].code == "stacked_fraction"
    assert hits[0].disposition == "unresolved"
    assert "'1'/'2'" in hits[0].detail
    assert "10.0pt" in hits[0].detail
    doc.close()


def test_synthetic_stacked_fraction_offset_denominator():
    doc, page = _new_page()
    _insert_stacked(page, "1", "2", den_dx=1.0)
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    doc.close()


def test_synthetic_two_fractions_one_line():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "to rise 1", fontsize=10.0, fontname="helv")
    w1 = fitz.get_text_length("to rise 1", fontname="helv", fontsize=10.0)
    x1 = 72.0 + w1 + 2.0
    page.insert_text((x1, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x1, 100.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((x1 + 6.0, 100.0), " percent - ", fontsize=10.0, fontname="helv")
    w2 = fitz.get_text_length(" percent - ", fontname="helv", fontsize=10.0)
    x2 = x1 + 6.0 + w2 + 2.0
    page.insert_text((x2, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 100.0), "2", fontsize=7.0, fontname="helv")
    page.insert_text((x2 + 6.0, 100.0), "% done", fontsize=10.0, fontname="helv")
    page.draw_line((x1, 95.5), (x1 + 5.0, 95.5), color=(0, 0, 0), width=0.5)
    page.draw_line((x2, 95.5), (x2 + 5.0, 95.5), color=(0, 0, 0), width=0.5)
    hits = detect_stacked_fractions(page)
    assert len(hits) == 2
    pairs = sorted((h.detail for h in hits))
    assert any("'1'/'4'" in d for d in pairs)
    assert any("'1'/'2'" in d for d in pairs)
    doc.close()


def test_synthetic_stacked_fraction_two_digit_runs():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "about ", fontsize=10.0, fontname="helv")
    page.insert_text((140.0, 92.0), "10", fontsize=7.0, fontname="helv")
    page.insert_text((140.0, 100.0), "16", fontsize=7.0, fontname="helv")
    page.insert_text((155.0, 100.0), " percent.", fontsize=10.0, fontname="helv")
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert "'10'/'16'" in hits[0].detail
    doc.close()


def test_synthetic_footnote_superscript_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "substantially cut back.", fontsize=12.0, fontname="helv")
    page.insert_text((240.0, 94.0), "4", fontsize=6.5, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_footnote_labels_margin_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "loss to installers.", fontsize=12.0, fontname="helv")
    page.insert_text((60.0, 140.0), "3", fontsize=6.5, fontname="helv")
    page.insert_text((60.0, 165.0), "4", fontsize=6.5, fontname="helv")
    page.insert_text((72.0, 165.0), " Last summer Chrysler.", fontsize=12.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_consecutive_footnote_lines_no_fire():
    # Each digit starts its own 10pt prose line at the margin with a full
    # line pitch between centres: footnotes, not one inline fraction slot.
    doc, page = _new_page()
    for idx, (digit, text) in enumerate(
        [
            ("2", " Attended through the discussion. "),
            ("3", " Attended through the discussion. "),
            ("4", " Attended the discussion."),
        ]
    ):
        y = 100.0 + idx * 11.5
        page.insert_text((72.0, y), digit, fontsize=6.5, fontname="helv")
        page.insert_text((75.2, y), text, fontsize=10.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    assert detect_native_fraction_defects(page) == ()
    doc.close()


def test_synthetic_table_digits_body_size_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "Values for this year.", fontsize=10.0, fontname="helv")
    page.insert_text((100.0, 130.0), "1", fontsize=10.0, fontname="helv")
    page.insert_text((100.0, 143.0), "2", fontsize=10.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_clean_page_no_fire():
    doc, page = _new_page()
    page.insert_text(
        (72.0, 100.0), "growth will rise 2 percent in 2012.", fontsize=10.0, fontname="helv"
    )
    assert detect_stacked_fractions(page) == ()
    doc.close()


# ---------------------------------------------------------------------------
# Form B synthetic
# ---------------------------------------------------------------------------


def test_synthetic_doubled_vulgar_positive():
    doc, page = _new_page()
    _insert_doubled(page, "½")
    hits = detect_doubled_vulgar_fractions(page)
    assert len(hits) == 1
    assert hits[0].code == "doubled_vulgar_fraction"
    assert hits[0].disposition == "unresolved"
    assert "½" in hits[0].detail
    doc.close()


def test_synthetic_single_vulgar_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "index edged up ¼ percent.", fontsize=10.0, fontname="helv")
    assert detect_doubled_vulgar_fractions(page) == ()
    doc.close()


def test_synthetic_horizontal_repeated_vulgar_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "rates ¼ and ", fontsize=10.0, fontname="helv")
    page.insert_text((140.0, 100.0), "¼", fontsize=7.0, fontname="helv")
    page.insert_text((160.0, 100.0), "¼", fontsize=7.0, fontname="helv")
    page.insert_text((175.0, 100.0), " percent.", fontsize=10.0, fontname="helv")
    assert detect_doubled_vulgar_fractions(page) == ()
    doc.close()


def test_synthetic_mixed_numbers_horizontal_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "growth 2½ to 2½ percent.", fontsize=10.0, fontname="helv")
    assert detect_doubled_vulgar_fractions(page) == ()
    doc.close()


def test_synthetic_table_vulgar_rows_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "Values for this year.", fontsize=10.0, fontname="helv")
    page.insert_text((100.0, 130.0), "½", fontsize=10.0, fontname="helv")
    page.insert_text((100.0, 145.0), "½", fontsize=10.0, fontname="helv")
    assert detect_doubled_vulgar_fractions(page) == ()
    doc.close()


def test_synthetic_distinct_vulgar_stacked_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "growth is 2 ", fontsize=10.0, fontname="helv")
    page.insert_text((140.0, 92.0), "½", fontsize=7.0, fontname="helv")
    page.insert_text((140.0, 100.0), "¾", fontsize=7.0, fontname="helv")
    page.insert_text((152.0, 100.0), " percent.", fontsize=10.0, fontname="helv")
    assert detect_doubled_vulgar_fractions(page) == ()
    doc.close()


# ---------------------------------------------------------------------------
# Form C synthetic
# ---------------------------------------------------------------------------


def test_synthetic_wp_typographic_positive():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    assert (
        doc.xref_get_key(_glyph_xref(page, "EOLLFN+WPTypographicSymbols"), "ToUnicode")[0] == "null"
    )
    hits = detect_unmapped_wp_symbol_fonts(page)
    assert len(hits) == 1
    assert hits[0].code == "unmapped_wp_symbol_font"
    assert hits[0].disposition == "unresolved"
    assert "WPTypographicSymbols" in hits[0].detail
    assert "'a'" in hits[0].detail
    doc.close()


@pytest.mark.parametrize(
    "basefont",
    ["PUTJXV+WPGreekCentury,Italic", "CVPVWN+WPMathA,Italic"],
)
def test_synthetic_wp_families_positive(basefont):
    doc, page = _page_with_font(basefont, text="B")
    hits = detect_unmapped_wp_symbol_fonts(page)
    assert len(hits) == 1
    doc.close()


def test_synthetic_wp_subset_prefix_trap_no_fire():
    doc, page = _page_with_font("XYZWPA+TimesNewRoman", text="a")
    assert detect_unmapped_wp_symbol_fonts(page) == ()
    doc.close()


def test_synthetic_lcnwpq_cairo_no_fire():
    doc, page = _page_with_font("LCNWPQ+CairoFont-2-0", text="a")
    assert detect_unmapped_wp_symbol_fonts(page) == ()
    doc.close()


def test_synthetic_wp_whitespace_only_no_fire():
    doc, page = _page_with_font("EOLLFN+WPTypographicSymbols", text=" ")
    assert detect_unmapped_wp_symbol_fonts(page) == ()
    doc.close()


def test_synthetic_wp_with_tounicode_no_fire():
    doc, page = _page_with_font_mapped()
    tu = doc.xref_get_key(_glyph_xref(page, "ABCDEF+WPTypographicSymbols"), "ToUnicode")
    assert tu[0] == "xref"
    assert detect_unmapped_wp_symbol_fonts(page) == ()
    doc.close()


def test_synthetic_ordinary_font_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "plain text page.", fontsize=12.0, fontname="helv")
    assert detect_unmapped_wp_symbol_fonts(page) == ()
    doc.close()


def test_combined_api_shape_and_frozen():
    doc, page = _new_page()
    _insert_stacked(page, "1", "2")
    hits = detect_native_fraction_defects(page)
    assert len(hits) == 1
    hit = hits[0]
    assert isinstance(hit, FractionDefect)
    assert hit.code in ("stacked_fraction", "doubled_vulgar_fraction", "unmapped_wp_symbol_font")
    assert hit.disposition in ("unresolved", "scan_failed")
    assert hit.locator.startswith("y=")
    assert " x=" in hit.locator
    assert hit.detail
    with pytest.raises(dataclasses.FrozenInstanceError):
        hit.code = "other"  # type: ignore[misc]
    doc.close()


def test_combined_detects_stacked_fraction():
    doc, page = _new_page()
    _insert_stacked(page, "1", "2")
    hits = detect_native_fraction_defects(page)
    assert len(hits) == 1
    assert hits[0].code == "stacked_fraction"
    assert "'1'/'2'" in hits[0].detail
    doc.close()


def test_combined_detects_doubled_vulgar_fraction():
    doc, page = _new_page()
    _insert_doubled(page, "½")
    hits = detect_native_fraction_defects(page)
    assert len(hits) == 1
    assert hits[0].code == "doubled_vulgar_fraction"
    assert "½" in hits[0].detail
    doc.close()


def test_combined_detects_unmapped_wp_symbol_font():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    hits = detect_native_fraction_defects(page)
    assert len(hits) == 1
    assert hits[0].code == "unmapped_wp_symbol_font"
    assert "WPTypographicSymbols" in hits[0].detail
    doc.close()


def test_per_form_helpers_only_their_code():
    doc, page = _new_page()
    _insert_stacked(page, "1", "2")
    assert {h.code for h in detect_stacked_fractions(page)} == {"stacked_fraction"}
    assert detect_doubled_vulgar_fractions(page) == ()
    assert detect_unmapped_wp_symbol_fonts(page) == ()
    doc.close()


def test_wp_get_fonts_runtime_error_propagates(monkeypatch):
    doc, page = _page_with_font("EOLLFN+WPTypographicSymbols", text="a")

    def _boom(full=True):
        raise RuntimeError("scan exploded")

    monkeypatch.setattr(page, "get_fonts", _boom)
    with pytest.raises(RuntimeError, match="scan exploded"):
        detect_unmapped_wp_symbol_fonts(page)
    doc.close()


def test_wp_xref_runtime_error_propagates(monkeypatch):
    doc, page = _page_with_font("EOLLFN+WPTypographicSymbols", text="a")

    def _boom(xref, name):
        raise RuntimeError("xref exploded")

    monkeypatch.setattr(doc, "xref_get_key", _boom)
    with pytest.raises(RuntimeError, match="xref exploded"):
        detect_unmapped_wp_symbol_fonts(page)
    doc.close()


def test_synthetic_inline_numerator_with_rule():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "rose 1 percentage point", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("rose ", fontname="helv", fontsize=10.0)
    x = 72.0 + w
    page.insert_text((x, 108.0), "4", fontsize=7.0, fontname="helv")
    page.draw_line((x, 102.0), (x + 5.0, 102.0), color=(0, 0, 0), width=0.5)
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert "'1'/'4'" in hits[0].detail
    doc.close()


def test_synthetic_ruled_1_over_100():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "about ", fontsize=10.0, fontname="helv")
    page.insert_text((140.0, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((140.0, 100.0), "100", fontsize=7.0, fontname="helv")
    page.insert_text((156.0, 100.0), " percent.", fontsize=10.0, fontname="helv")
    page.draw_line((140.0, 95.0), (144.0, 95.0), color=(0, 0, 0), width=0.5)
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert "'1'/'100'" in hits[0].detail
    doc.close()


@pytest.mark.parametrize("rot", [90, 180])
def test_synthetic_rotation_true_1_over_4(rot):
    doc = fitz.open()
    page = doc.new_page(width=800, height=800)
    cx, cy = 300.0, 300.0
    left = _rotate_point((200.0, 300.0), cx, cy, rot)
    num = _rotate_point((300.0, 292.0), cx, cy, rot)
    den = _rotate_point((300.0, 300.0), cx, cy, rot)
    right = _rotate_point((310.0, 300.0), cx, cy, rot)
    page.insert_text(left, "fall about ", fontsize=10.0, fontname="helv", rotate=rot)
    page.insert_text(num, "1", fontsize=7.0, fontname="helv", rotate=rot)
    page.insert_text(den, "4", fontsize=7.0, fontname="helv", rotate=rot)
    page.insert_text(right, " percent.", fontsize=10.0, fontname="helv", rotate=rot)
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert "'1'/'4'" in hits[0].detail
    doc.close()


def test_synthetic_mixed_numbers_no_letters():
    doc, page = _new_page()
    page.insert_text((100.0, 150.0), "1", fontsize=10.0, fontname="helv")
    page.insert_text((107.0, 142.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((107.0, 150.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((115.0, 150.0), "% - ", fontsize=10.0, fontname="helv")
    page.insert_text((140.0, 150.0), "1", fontsize=10.0, fontname="helv")
    page.insert_text((147.0, 142.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((147.0, 150.0), "2", fontsize=7.0, fontname="helv")
    page.insert_text((155.0, 150.0), "%", fontsize=10.0, fontname="helv")
    page.draw_line((107.0, 145.0), (112.0, 145.0), color=(0, 0, 0), width=0.5)
    page.draw_line((147.0, 145.0), (152.0, 145.0), color=(0, 0, 0), width=0.5)
    hits = detect_stacked_fractions(page)
    assert len(hits) == 2
    assert any("'1'/'4'" in h.detail for h in hits)
    assert any("'1'/'2'" in h.detail for h in hits)
    doc.close()


def test_synthetic_wp_bogus_tounicode_fires():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", "/ToUnicode /Bogus /Encoding"))
    assert doc.xref_get_key(xref, "ToUnicode")[0] == "name"
    hits = detect_unmapped_wp_symbol_fonts(page)
    assert len(hits) == 1
    doc.close()


def test_wp_missing_parent_raises():
    doc, page = _page_with_font("EOLLFN+WPTypographicSymbols", text="a")
    fonts = page.get_fonts(full=True)

    class _FakePage:
        parent = None

        def get_fonts(self, full=True):
            return fonts

    with pytest.raises(RuntimeError):
        detect_unmapped_wp_symbol_fonts(_FakePage())
    doc.close()


def test_wp_stream_read_error_propagates(monkeypatch):
    doc, page = _page_with_font_mapped()
    real_stream = doc.xref_stream
    monkeypatch.setattr(
        doc,
        "xref_stream",
        lambda xref: (_ for _ in ()).throw(RuntimeError("stream exploded")),
    )
    with pytest.raises(RuntimeError, match="stream exploded"):
        detect_unmapped_wp_symbol_fonts(page)
    monkeypatch.setattr(doc, "xref_stream", real_stream)
    doc.close()


def test_synthetic_series_footnotes_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "Series A", fontsize=12.0, fontname="helv")
    w = fitz.get_text_length("Series A", fontname="helv", fontsize=12.0)
    page.insert_text((72.0 + w + 1.0, 96.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((72.0, 111.0), "Series B", fontsize=12.0, fontname="helv")
    page.insert_text((72.0 + w + 1.0, 107.0), "2", fontsize=7.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_math_super_subscript_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "The variable ", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("The variable ", fontname="helv", fontsize=10.0)
    page.insert_text((72.0 + w, 100.0), "X", fontsize=10.0, fontname="helv")
    page.insert_text((72.0 + w + 7.0, 93.0), "2", fontsize=7.0, fontname="helv")
    page.insert_text((72.0 + w + 7.0, 100.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((72.0 + w + 14.0, 100.0), " is here.", fontsize=10.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_consecutive_footnotes_tight_pitch_no_fire():
    doc, page = _new_page()
    for idx, (digit, text) in enumerate(
        [("2", " Attended through. "), ("3", " Attended through. "), ("4", " Attended the.")]
    ):
        y = 100.0 + idx * 10.0
        page.insert_text((72.0, y), digit, fontsize=6.5, fontname="helv")
        page.insert_text((75.2, y), text, fontsize=12.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_compact_table_digits_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "Category", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("Category", fontname="helv", fontsize=10.0)
    x1 = 72.0 + w + 5.0
    x2 = x1 + 30.0
    page.insert_text((x1, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 92.0), "3", fontsize=7.0, fontname="helv")
    page.insert_text((x1, 100.0), "2", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 100.0), "4", fontsize=7.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_compact_table_vulgar_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "Category", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("Category", fontname="helv", fontsize=10.0)
    x1 = 72.0 + w + 5.0
    x2 = x1 + 30.0
    page.insert_text((x1, 92.0), "½", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 92.0), "3", fontsize=7.0, fontname="helv")
    page.insert_text((x1, 100.0), "½", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 100.0), "4", fontsize=7.0, fontname="helv")
    assert detect_doubled_vulgar_fractions(page) == ()
    doc.close()


def test_synthetic_mapped_drawn_unused_unmapped_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "a", fontsize=12.0, fontname="helv")
    page.insert_font(fontname="tibo")
    fonts = page.get_fonts(full=True)
    assert len(fonts) == 2
    helv_xref = fonts[0][0]
    tibo_xref = fonts[1][0]
    obj = doc.xref_object(helv_xref)
    doc.update_object(
        helv_xref, obj.replace("/BaseFont /Helvetica", "/BaseFont /ABCDEF+WPTypographicSymbols")
    )
    _attach_cmap(doc, helv_xref)
    tibo_obj = doc.xref_object(tibo_xref)
    doc.update_object(
        tibo_xref,
        tibo_obj.replace("/BaseFont /Times-Bold", "/BaseFont /GHIJKL+WPTypographicSymbols"),
    )
    assert detect_unmapped_wp_symbol_fonts(page) == ()
    doc.close()


def test_synthetic_unmapped_helv_drawn_unused_mapped_no_suppress():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "the value is ", fontsize=12.0, fontname="tiit")
    w = fitz.get_text_length("the value is ", fontname="tiit", fontsize=12.0)
    page.insert_text((72.0 + w, 100.0), "a", fontsize=12.0, fontname="helv")
    page.insert_text((72.0 + w + 8.0, 100.0), " percentage point", fontsize=12.0, fontname="tiit")
    page.insert_font(fontname="tibo")
    fonts = page.get_fonts(full=True)
    assert len(fonts) == 3
    helv_xref = [f[0] for f in fonts if f[4] == "helv"][0]
    tibo_xref = [f[0] for f in fonts if f[4] == "tibo"][0]
    obj = doc.xref_object(helv_xref)
    doc.update_object(
        helv_xref, obj.replace("/BaseFont /Helvetica", "/BaseFont /ABCDEF+WPTypographicSymbols")
    )
    tibo_obj = doc.xref_object(tibo_xref)
    doc.update_object(
        tibo_xref,
        tibo_obj.replace("/BaseFont /Times-Bold", "/BaseFont /GHIJKL+WPTypographicSymbols"),
    )
    _attach_cmap(doc, tibo_xref)
    data = doc.tobytes()
    doc.close()
    doc2 = fitz.open(stream=data, filetype="pdf")
    hits = detect_native_fraction_defects(doc2[0])
    assert len(hits) == 1
    assert hits[0].code == "unmapped_wp_symbol_font"
    doc2.close()


def test_synthetic_wp_comment_only_cmap_fires():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(tu_xref, b"% begincmap\n% beginbfchar\n% endbfchar\n")
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    hits = detect_unmapped_wp_symbol_fonts(page)
    assert len(hits) == 1
    doc.close()


def test_synthetic_wp_wrong_code_cmap_fires():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(
        tu_xref,
        b"begincmap\n1 beginbfchar\n<62> <0062>\nendbfchar\nendcmap\n",
    )
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    hits = detect_unmapped_wp_symbol_fonts(page)
    assert len(hits) == 1
    doc.close()


def test_wp_read_contents_error_fails_closed(monkeypatch):
    """Gitty 6105851531 #1: swallowing read_contents() TypeError must NOT fail open
    when a wrong-code CMap (<62> -> <0061>) happens to contain the drawn char."""
    from socr.core.native_numeric_defects import detect_native_numeric_defects

    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(
        tu_xref,
        b"begincmap\n1 beginbfchar\n<62> <0061>\nendbfchar\nendcmap\n",
    )
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    assert len(detect_unmapped_wp_symbol_fonts(page)) == 1

    def boom():
        raise TypeError("simulated content-stream read failure")

    monkeypatch.setattr(page, "read_contents", boom)
    report = detect_native_numeric_defects(page)
    assert report.scan_failed is True
    doc.close()


def test_synthetic_filled_bar_fraction():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "rose 1 percentage point", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("rose ", fontname="helv", fontsize=10.0)
    x = 72.0 + w
    page.insert_text((x, 108.0), "4", fontsize=7.0, fontname="helv")
    page.draw_rect(fitz.Rect(x, 101.5, x + 5.0, 102.0), color=None, fill=(0, 0, 0), width=0)
    hits = detect_native_fraction_defects(page)
    assert len(hits) == 1
    assert hits[0].code == "stacked_fraction"
    assert "'1'/'4'" in hits[0].detail
    doc.close()


def test_synthetic_about_gap_fraction_fires():
    doc, page = _new_page()
    page.insert_text((100.0, 100.0), "about", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("about", fontname="helv", fontsize=10.0)
    x = 100.0 + w + 3.0
    page.insert_text((x, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x, 100.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((x + 7.0, 100.0), " percent.", fontsize=10.0, fontname="helv")
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert "'1'/'4'" in hits[0].detail
    doc.close()


def test_synthetic_digits_first_footnotes_no_fire():
    doc, page = _new_page()
    page.insert_text((110.0, 96.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((110.0, 107.0), "2", fontsize=7.0, fontname="helv")
    page.insert_text((72.0, 100.0), "Series A", fontsize=12.0, fontname="helv")
    page.insert_text((72.0, 111.0), "Series B", fontsize=12.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_table_both_labels_digits_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "Category", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("Category", fontname="helv", fontsize=10.0)
    x1 = 72.0 + w + 5.0
    x2 = x1 + 30.0
    page.insert_text((x1, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 92.0), "3", fontsize=7.0, fontname="helv")
    page.insert_text((x1, 100.0), "2", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 100.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((x2 + 8.0, 100.0), "Total", fontsize=10.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_table_both_labels_vulgar_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "Category", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("Category", fontname="helv", fontsize=10.0)
    x1 = 72.0 + w + 5.0
    x2 = x1 + 30.0
    page.insert_text((x1, 92.0), "½", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 92.0), "3", fontsize=7.0, fontname="helv")
    page.insert_text((x1, 100.0), "½", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 100.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((x2 + 8.0, 100.0), "Total", fontsize=10.0, fontname="helv")
    assert detect_doubled_vulgar_fractions(page) == ()
    doc.close()


def test_synthetic_indirect_resources_xobject():
    inner = fitz.open()
    inner_page = inner.new_page(width=612, height=792)
    inner_page.insert_text((72.0, 100.0), "the value is ", fontsize=12.0, fontname="tiit")
    w = fitz.get_text_length("the value is ", fontname="tiit", fontsize=12.0)
    inner_page.insert_text((72.0 + w, 100.0), "a", fontsize=12.0, fontname="helv")
    inner_page.insert_text(
        (72.0 + w + 8.0, 100.0), " percentage point", fontsize=12.0, fontname="tiit"
    )
    inner_page.insert_font(fontname="tibo")
    inner_fonts = inner_page.get_fonts(full=True)
    assert len(inner_fonts) == 3
    helv_xref = [f[0] for f in inner_fonts if f[4] == "helv"][0]
    tibo_xref = [f[0] for f in inner_fonts if f[4] == "tibo"][0]
    obj = inner.xref_object(helv_xref)
    inner.update_object(
        helv_xref, obj.replace("/BaseFont /Helvetica", "/BaseFont /ABCDEF+WPTypographicSymbols")
    )
    tibo_obj = inner.xref_object(tibo_xref)
    inner.update_object(
        tibo_xref,
        tibo_obj.replace("/BaseFont /Times-Bold", "/BaseFont /GHIJKL+WPTypographicSymbols"),
    )
    _attach_cmap(inner, tibo_xref)
    outer = fitz.open()
    outer_page = outer.new_page(width=612, height=792)
    outer_page.insert_text((72.0, 50.0), "outer", fontsize=10.0, fontname="helv")
    outer_page.show_pdf_page(fitz.Rect(100.0, 100.0, 300.0, 200.0), inner, 0)
    hits = detect_native_fraction_defects(outer_page)
    assert any(h.code == "unmapped_wp_symbol_font" for h in hits)
    inner.close()
    outer.close()


def test_synthetic_wp_empty_bfrange_fires():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(tu_xref, b"begincmap\n1 beginbfrange\n<61> <61> []\nendbfrange\nendcmap\n")
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    hits = detect_native_fraction_defects(page)
    assert any(h.code == "unmapped_wp_symbol_font" for h in hits)
    doc.close()


def test_synthetic_wp_mapped_third_no_fire():
    doc, page = _page_with_font("EOLLFN+WPTypographicSymbols", text="a")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(tu_xref, b"begincmap\n1 beginbfchar\n<61> <2153>\nendbfchar\nendcmap\n")
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    assert detect_native_fraction_defects(page) == ()
    doc.close()


def test_synthetic_unrelated_prose_keeps_ruled_fraction():
    doc, page = _new_page()
    _insert_stacked(page, "1", "4")
    page.insert_text((440.0, 94.0), "Unrelated", fontsize=10.0, fontname="helv")
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert "'1'/'4'" in hits[0].detail
    doc.close()


def test_synthetic_distant_digits_keep_prose_fraction():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "growth of about ", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("growth of about ", fontname="helv", fontsize=10.0)
    x = 72.0 + w
    page.insert_text((x, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x, 100.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((475.0, 92.0), "7", fontsize=7.0, fontname="helv")
    page.insert_text((475.0, 100.0), "8", fontsize=7.0, fontname="helv")
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert "'1'/'4'" in hits[0].detail
    doc.close()


def test_synthetic_inline_indirect_font_xobject():
    inner = fitz.open()
    inner_page = inner.new_page(width=612, height=792)
    inner_page.insert_text((72.0, 100.0), "the value is ", fontsize=12.0, fontname="tiit")
    w = fitz.get_text_length("the value is ", fontname="tiit", fontsize=12.0)
    x = 72.0 + w
    inner_page.insert_text((x, 100.0), "a", fontsize=12.0, fontname="helv")
    inner_page.insert_text((x + 8.0, 100.0), "a", fontsize=12.0, fontname="tibo")
    inner_page.insert_text((x + 16.0, 100.0), " percentage point", fontsize=12.0, fontname="tiit")
    inner_fonts = inner_page.get_fonts(full=True)
    assert len(inner_fonts) == 3
    helv_xref = [f[0] for f in inner_fonts if f[4] == "helv"][0]
    tibo_xref = [f[0] for f in inner_fonts if f[4] == "tibo"][0]
    obj = inner.xref_object(helv_xref)
    inner.update_object(
        helv_xref, obj.replace("/BaseFont /Helvetica", "/BaseFont /ABCDEF+WPTypographicSymbols")
    )
    tibo_obj = inner.xref_object(tibo_xref)
    inner.update_object(
        tibo_xref,
        tibo_obj.replace("/BaseFont /Times-Bold", "/BaseFont /GHIJKL+WPTypographicSymbols"),
    )
    _attach_cmap(inner, tibo_xref)
    outer = fitz.open()
    outer_page = outer.new_page(width=612, height=792)
    outer_page.insert_text((72.0, 50.0), "outer", fontsize=10.0, fontname="helv")
    outer_page.show_pdf_page(fitz.Rect(100.0, 100.0, 300.0, 200.0), inner, 0)
    target: int | None = None
    for entry in outer_page.get_xobjects():
        if b"helv" in (outer.xref_stream(entry[0]) or b""):
            target = entry[0]
            break
    assert target is not None
    outer_fonts = outer_page.get_fonts(full=True)
    helv_outer = [e[0] for e in outer_fonts if e[3] == "ABCDEF+WPTypographicSymbols"][0]
    tibo_outer = [e[0] for e in outer_fonts if e[3] == "GHIJKL+WPTypographicSymbols"][0]
    tiit_outer = [e[0] for e in outer_fonts if e[4] == "tiit"][0]
    font_dict = outer.get_new_xref()
    outer.update_object(
        font_dict, f"<< /helv {helv_outer} 0 R /tibo {tibo_outer} 0 R /tiit {tiit_outer} 0 R >>"
    )
    target_obj = outer.xref_object(target)
    res_kind, res_val = outer.xref_get_key(target, "Resources")
    assert res_kind == "xref", (res_kind, res_val)
    old_res = f"/Resources {res_val}"
    assert old_res in target_obj
    new_obj = target_obj.replace(old_res, f"/Resources << /Font {font_dict} 0 R >>")
    assert new_obj != target_obj
    outer.update_object(target, new_obj)
    hits = detect_native_fraction_defects(outer_page)
    assert any(h.code == "unmapped_wp_symbol_font" for h in hits)
    inner.close()
    outer.close()


def test_synthetic_wp_mapped_third_comment_still_mapped():
    doc, page = _page_with_font("EOLLFN+WPTypographicSymbols", text="a")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(tu_xref, b"begincmap\n1 beginbfchar\n<61> <2153>\nendbfchar\nendcmap\n")
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    content_xref = page.get_contents()[0]
    doc.update_stream(content_xref, doc.xref_stream(content_xref) + b"\n% (note)\n")
    assert detect_native_fraction_defects(page) == ()
    doc.close()


def test_synthetic_wp_oversized_bfrange_fires():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(
        tu_xref, b"begincmap\n1 beginbfrange\n<0000> <FFFFF> <0041>\nendbfrange\nendcmap\n"
    )
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    hits = detect_native_fraction_defects(page)
    assert any(h.code == "unmapped_wp_symbol_font" for h in hits)
    doc.close()


def test_synthetic_wp_wrapped_bfrange_usable():
    doc, page = _page_with_font("EOLLFN+WPTypographicSymbols", text="a")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(
        tu_xref, b"begincmap\n1 beginbfrange\n<61>\n<61> <0061>\nendbfrange\nendcmap\n"
    )
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    assert detect_native_fraction_defects(page) == ()
    doc.close()


@pytest.mark.parametrize(
    "block",
    [b"BT /helv 12 Tf (a) ' ET", b'BT /helv 12 Tf 0 0 (a) " ET'],
)
def test_synthetic_wp_quote_operators_invoke(block):
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "x", fontsize=12.0, fontname="helv")
    page.insert_font(fontname="tibo")
    fonts = page.get_fonts(full=True)
    assert len(fonts) == 2
    helv_xref = fonts[0][0]
    tibo_xref = fonts[1][0]
    obj = doc.xref_object(helv_xref)
    doc.update_object(
        helv_xref, obj.replace("/BaseFont /Helvetica", "/BaseFont /PUTJXV+WPGreekCentury,Italic")
    )
    tibo_obj = doc.xref_object(tibo_xref)
    doc.update_object(
        tibo_xref,
        tibo_obj.replace("/BaseFont /Times-Bold", "/BaseFont /CVPVWN+WPGreekCentury,Italic"),
    )
    _attach_cmap(doc, tibo_xref)
    content_xref = page.get_contents()[0]
    doc.update_stream(content_xref, block)
    hits = detect_native_fraction_defects(page)
    assert any(h.code == "unmapped_wp_symbol_font" for h in hits)
    doc.close()


def test_synthetic_wp_intraword_apostrophe_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "Committee", fontsize=12.0, fontname="helv")
    w = fitz.get_text_length("Committee", fontname="helv", fontsize=12.0)
    page.insert_text((72.0 + w, 100.0), "=", fontsize=12.0, fontname="tibo")
    page.insert_text((72.0 + w + 4.0, 100.0), "s continued here", fontsize=12.0, fontname="helv")
    fonts = page.get_fonts(full=True)
    tibo_xref = [f[0] for f in fonts if f[4] == "tibo"][0]
    obj = doc.xref_object(tibo_xref)
    doc.update_object(
        tibo_xref,
        obj.replace("/BaseFont /Times-Bold", "/BaseFont /EOLLFN+WPTypographicSymbols"),
    )
    data = doc.tobytes()
    doc.close()
    doc2 = fitz.open(stream=data, filetype="pdf")
    assert detect_unmapped_wp_symbol_fonts(doc2[0]) == ()
    doc2.close()


def test_synthetic_wp_plain_prose_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "plain prose ", fontsize=12.0, fontname="helv")
    w = fitz.get_text_length("plain prose ", fontname="helv", fontsize=12.0)
    page.insert_text((72.0 + w, 100.0), "A", fontsize=12.0, fontname="tibo")
    page.insert_text((72.0 + w + 8.0, 100.0), " more prose here", fontsize=12.0, fontname="helv")
    fonts = page.get_fonts(full=True)
    tibo_xref = [f[0] for f in fonts if f[4] == "tibo"][0]
    obj = doc.xref_object(tibo_xref)
    doc.update_object(
        tibo_xref,
        obj.replace("/BaseFont /Times-Bold", "/BaseFont /EOLLFN+WPTypographicSymbols"),
    )
    data = doc.tobytes()
    doc.close()
    doc2 = fitz.open(stream=data, filetype="pdf")
    assert detect_unmapped_wp_symbol_fonts(doc2[0]) == ()
    doc2.close()


@pytest.mark.parametrize("prefix", ["(1 + g) ", "E(x) ", "x[t] "])
def test_synthetic_bracket_math_no_fire(prefix):
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), prefix, fontsize=10.0, fontname="helv")
    w = fitz.get_text_length(prefix, fontname="helv", fontsize=10.0)
    x = 72.0 + w
    page.insert_text((x, 92.0), "2", fontsize=7.0, fontname="helv")
    page.insert_text((x, 100.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x + 8.0, 100.0), " percent.", fontsize=10.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


@pytest.mark.parametrize("prefix", ["(1 + g) ", "E(x) ", "x[t] "])
def test_synthetic_bracket_ruled_fraction_fires(prefix):
    """Pins `if has_rule: return False` in _is_math_super_subscript: a ruled
    fraction after a closing bracket must NOT be exempted as superscript/subscript."""
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), prefix, fontsize=10.0, fontname="helv")
    w = fitz.get_text_length(prefix, fontname="helv", fontsize=10.0)
    x = 72.0 + w
    page.insert_text((x, 92.0), "2", fontsize=7.0, fontname="helv")
    page.insert_text((x, 100.0), "1", fontsize=7.0, fontname="helv")
    page.draw_line((x, 95.5), (x + 5.0, 95.5), color=(0, 0, 0), width=0.5)
    page.insert_text((x + 8.0, 100.0), " percent.", fontsize=10.0, fontname="helv")
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    assert hits[0].code == "stacked_fraction"
    doc.close()


def test_timing_dense_integer_grid():
    import time

    doc = fitz.open()
    page = doc.new_page(width=3200, height=800)
    page.insert_text((40.0, 60.0), "Row 1", fontsize=10.0, fontname="helv")
    for row in range(16):
        y = 60.0 + row * 15.0
        page.insert_text((40.0, y), f"R{row}", fontsize=10.0, fontname="helv")
        for col in range(110):
            page.insert_text(
                (80.0 + col * 25.0, y), str(row * 110 + col + 1), fontsize=7.0, fontname="helv"
            )
    started = time.perf_counter()
    detect_native_fraction_defects(page)
    assert time.perf_counter() - started < 5.0
    doc.close()


def test_timing_decimal_grid():
    import time

    doc = fitz.open()
    page = doc.new_page(width=3200, height=800)
    for row in range(10):
        y = 60.0 + row * 18.0
        page.insert_text((40.0, y), f"R{row}", fontsize=10.0, fontname="helv")
        for col in range(60):
            page.insert_text((80.0 + col * 35.0, y), f"{col}.{row}", fontsize=8.0, fontname="helv")
    started = time.perf_counter()
    detect_native_fraction_defects(page)
    assert time.perf_counter() - started < 5.0
    doc.close()


def test_timing_integer_op_count():
    import socr.core.native_fraction_defects as mod

    doc = fitz.open()
    page = doc.new_page(width=3200, height=800)
    for row in range(16):
        y = 60.0 + row * 15.0
        page.insert_text((40.0, y), f"R{row}", fontsize=10.0, fontname="helv")
        for col in range(110):
            page.insert_text(
                (80.0 + col * 25.0, y), str(row * 110 + col + 1), fontsize=7.0, fontname="helv"
            )
    calls = [0]
    real = mod._x_overlap_ok

    def _counting(a, b):
        calls[0] += 1
        return real(a, b)

    mod._x_overlap_ok = _counting
    try:
        detect_native_fraction_defects(page)
    finally:
        mod._x_overlap_ok = real
    assert calls[0] < 4000
    doc.close()


def test_synthetic_actualtext_doubled_vulgar():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72.0, 100.0), "the value is ", fontsize=10.0, fontname="helv")
    page.insert_font(fontname="tibo")
    w = fitz.get_text_length("the value is ", fontname="helv", fontsize=10.0)
    x = 72.0 + w
    content_xref = page.get_contents()[0]
    stream = (
        b"q\nBT /helv 10 Tf 1 0 0 1 72 692 Tm (the value is ) Tj ET\n"
        b"/Span <</ActualText <FEFF00BD>>> BDC\n"
        b"BT /tibo 7 Tf 1 0 0 1 " + str(x).encode() + b" 700 Tm (1) Tj ET\nEMC\n"
        b"/Span <</ActualText <FEFF00BD>>> BDC\n"
        b"BT /tibo 7 Tf 1 0 0 1 " + str(x).encode() + b" 692 Tm (2) Tj ET\nEMC\n"
        b"BT /helv 10 Tf 1 0 0 1 " + str(x + 8.0).encode() + b" 692 Tm ( percent here) Tj ET\nQ\n"
    )
    doc.update_stream(content_xref, stream)
    data = doc.tobytes()
    doc.close()
    doc2 = fitz.open(stream=data, filetype="pdf")
    hits = detect_native_fraction_defects(doc2[0])
    assert any(h.code == "doubled_vulgar_fraction" for h in hits)
    doc2.close()


def test_synthetic_close_mates_with_sentence_fires():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "growth of about ", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("growth of about ", fontname="helv", fontsize=10.0)
    x1 = 72.0 + w
    page.insert_text((x1, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x1, 100.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((x1 + 8.0, 100.0), " percent - ", fontsize=10.0, fontname="helv")
    w2 = fitz.get_text_length(" percent - ", fontname="helv", fontsize=10.0)
    x2 = x1 + 8.0 + w2 + 2.0
    page.insert_text((x2, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 100.0), "2", fontsize=7.0, fontname="helv")
    hits = detect_stacked_fractions(page)
    assert len(hits) == 2
    doc.close()


def test_synthetic_intervening_prose_fires():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "about ", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("about ", fontname="helv", fontsize=10.0)
    x1 = 72.0 + w
    page.insert_text((x1, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x1, 100.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((x1 + 8.0, 100.0), " percent here ", fontsize=10.0, fontname="helv")
    w2 = fitz.get_text_length(" percent here ", fontname="helv", fontsize=10.0)
    x2 = x1 + 8.0 + w2
    page.insert_text((x2, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x2, 100.0), "2", fontsize=7.0, fontname="helv")
    hits = detect_stacked_fractions(page)
    assert len(hits) == 2
    doc.close()


def test_synthetic_center_over_host_no_fire():
    doc, page = _new_page()
    page.insert_text((100.0, 100.0), "about ", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("about ", fontname="helv", fontsize=10.0)
    x = 100.0 + w
    page.insert_text((x, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x, 105.0), "4", fontsize=7.0, fontname="helv")
    assert detect_stacked_fractions(page) == ()
    doc.close()


def test_synthetic_wp_byte_coverage_only_fires():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(tu_xref, b"begincmap\n1 beginbfchar\n<62> <0061>\nendbfchar\nendcmap\n")
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    hits = detect_native_fraction_defects(page)
    assert any(h.code == "unmapped_wp_symbol_font" for h in hits)
    doc.close()


def test_synthetic_wp_char_coverage_multichar_fires():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(tu_xref, b"begincmap\n1 beginbfchar\n<61> <00610062>\nendbfchar\nendcmap\n")
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    hits = detect_native_fraction_defects(page)
    assert any(h.code == "unmapped_wp_symbol_font" for h in hits)
    doc.close()


def test_synthetic_wp_family_fallback_flags():
    class _Doc:
        def xref_get_key(self, xref, name):
            return ("null", "null")

        def xref_is_stream(self, xref):
            return False

        def xref_stream(self, xref):
            return None

        def xref_object(self, xref):
            return ""

    class _FakePage:
        parent = _Doc()

        def get_fonts(self, full=True):
            return [
                (
                    5,
                    "n/a",
                    "Type1",
                    "ABCDEF+WPTypographicSymbols,Bold",
                    "helv",
                    "WinAnsiEncoding",
                    0,
                )
            ]

        def get_text(self, mode):
            assert mode == "dict"
            return {
                "blocks": [
                    {
                        "type": 0,
                        "lines": [
                            {
                                "dir": (1.0, 0.0),
                                "spans": [
                                    {
                                        "text": "the value is ",
                                        "size": 12.0,
                                        "font": "Times-Bold",
                                        "bbox": (72.0, 87.4, 130.0, 103.4),
                                    },
                                    {
                                        "text": "a",
                                        "size": 12.0,
                                        "font": "WPTypographicSymbols",
                                        "bbox": (130.0, 87.4, 137.3, 103.4),
                                    },
                                    {
                                        "text": " percentage point",
                                        "size": 12.0,
                                        "font": "Times-Bold",
                                        "bbox": (137.3, 87.4, 220.0, 103.4),
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }

        def read_contents(self):
            return b""

        def get_xobjects(self):
            return []

    hits = detect_unmapped_wp_symbol_fonts(_FakePage())
    assert len(hits) == 1
    assert hits[0].code == "unmapped_wp_symbol_font"


def test_synthetic_wp_nonascii_bfrange_skipped():
    doc, page = _page_with_wp_context("EOLLFN+WPTypographicSymbols")
    xref = _glyph_xref(page, "EOLLFN+WPTypographicSymbols")
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<< /Length 0 >>")
    doc.update_stream(
        tu_xref,
        b"begincmap\n1 beginbfchar\n<61> <0061>\nendbfchar\n1 beginbfrange\n<62> <62> [<ff> <0062>]\nendbfrange\nendcmap\n",
    )
    obj = doc.xref_object(xref)
    doc.update_object(xref, obj.replace("/Encoding", f"/ToUnicode {tu_xref} 0 R /Encoding"))
    assert detect_native_fraction_defects(page) == ()
    doc.close()


def test_synthetic_wp_punct_without_digit_no_fire():
    for left, right in [("said. ", " here"), ("outlook, ", " here")]:
        doc, page = _new_page()
        page.insert_text((72.0, 100.0), left, fontsize=12.0, fontname="helv")
        w = fitz.get_text_length(left, fontname="helv", fontsize=12.0)
        x = 72.0 + w
        page.insert_text((x, 100.0), "a", fontsize=12.0, fontname="tibo")
        page.insert_text((x + 8.0, 100.0), right, fontsize=12.0, fontname="helv")
        fonts = page.get_fonts(full=True)
        tibo_xref = [f[0] for f in fonts if f[4] == "tibo"][0]
        obj = doc.xref_object(tibo_xref)
        doc.update_object(
            tibo_xref,
            obj.replace("/BaseFont /Times-Bold", "/BaseFont /EOLLFN+WPTypographicSymbols"),
        )
        data = doc.tobytes()
        doc.close()
        doc2 = fitz.open(stream=data, filetype="pdf")
        assert detect_unmapped_wp_symbol_fonts(doc2[0]) == ()
        doc2.close()


def test_synthetic_wp_of_phrase_no_fire():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "description ", fontsize=12.0, fontname="helv")
    w = fitz.get_text_length("description ", fontname="helv", fontsize=12.0)
    x = 72.0 + w
    page.insert_text((x, 100.0), "a", fontsize=12.0, fontname="tibo")
    page.insert_text((x + 8.0, 100.0), " of the method", fontsize=12.0, fontname="helv")
    fonts = page.get_fonts(full=True)
    tibo_xref = [f[0] for f in fonts if f[4] == "tibo"][0]
    obj = doc.xref_object(tibo_xref)
    doc.update_object(
        tibo_xref,
        obj.replace("/BaseFont /Times-Bold", "/BaseFont /EOLLFN+WPTypographicSymbols"),
    )
    data = doc.tobytes()
    doc.close()
    doc2 = fitz.open(stream=data, filetype="pdf")
    assert detect_unmapped_wp_symbol_fonts(doc2[0]) == ()
    doc2.close()


def test_synthetic_merged_shape_bar_fires():
    doc, page = _new_page()
    page.insert_text((72.0, 100.0), "the value is ", fontsize=10.0, fontname="helv")
    w = fitz.get_text_length("the value is ", fontname="helv", fontsize=10.0)
    x = 72.0 + w
    page.insert_text((x, 92.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x, 100.0), "4", fontsize=7.0, fontname="helv")
    page.insert_text((x + 8.0, 100.0), " percent here", fontsize=10.0, fontname="helv")
    shape = page.new_shape()
    shape.draw_line((x, 95.5), (x + 5.0, 95.5))
    shape.draw_line((72.0, 700.0), (500.0, 700.0))
    shape.draw_line((72.0, 720.0), (500.0, 720.0))
    shape.finish(color=(0, 0, 0), width=0.5)
    shape.commit()
    hits = detect_native_fraction_defects(page)
    assert len([h for h in hits if h.code == "stacked_fraction"]) == 1
    doc.close()


def test_separate_try_keeps_detached_when_fraction_fails(monkeypatch):
    import socr.core.native_fraction_defects as frac
    from socr.core.native_numeric_defects import detect_native_numeric_defects

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((105, 100), ".5", fontsize=10)
    page.insert_text((102.22, 100), "-", fontsize=10)
    monkeypatch.setattr(
        frac,
        "detect_native_fraction_defects",
        lambda page: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    report = detect_native_numeric_defects(page)
    assert report.scan_failed is True
    assert any(d.code == "detached_sign_unary" for d in report.defects)
    doc.close()


def test_combined_collects_spans_once(monkeypatch):
    import socr.core.native_fraction_defects as mod

    doc, page = _new_page()
    _insert_stacked(page, "1", "2")
    real_collect = mod._collect_spans
    calls: list[int] = []

    def _counting(p):
        calls.append(1)
        return real_collect(p)

    monkeypatch.setattr(mod, "_collect_spans", _counting)
    hits = detect_native_fraction_defects(page)
    assert len(hits) == 1
    assert len(calls) == 1
    doc.close()


# ---------------------------------------------------------------------------
# Real-PDF integration (skipped when corpus absent)
# ---------------------------------------------------------------------------

NEEDS_FED = pytest.mark.skipif(not FED_PDFS.exists(), reason="Fed PDF corpus absent")


def _open_page(fname: str, index: int) -> tuple[fitz.Document, fitz.Page]:
    doc = fitz.open(str(FED_PDFS / fname))
    return doc, doc[index]


@NEEDS_FED
def test_real_2012_projections_p28_all_fractions():
    doc, page = _open_page("fed-meetings-2012-2012-06-2012-06-20-projections.pdf", 27)
    hits = detect_stacked_fractions(page)
    assert len(hits) == 7
    assert all(h.code == "stacked_fraction" for h in hits)
    locs = {h.locator for h in hits}
    assert "y=611.7..626.0 x=336.9..340.9" in locs
    pairs = sorted(h.detail for h in hits)
    assert pairs.count("stacked digits '1'/'2' in 10.0pt prose") == 4
    doc.close()


@NEEDS_FED
@pytest.mark.parametrize("index", [31, 33, 37])
def test_real_2012_projections_stacked_pages(index):
    doc, page = _open_page("fed-meetings-2012-2012-06-2012-06-20-projections.pdf", index)
    hits = detect_stacked_fractions(page)
    assert len(hits) == 1
    doc.close()


@NEEDS_FED
def test_real_2008_projections_doubled_p23():
    doc, page = _open_page("fed-meetings-2008-2008-06-2008-06-25-projections.pdf", 22)
    hits = detect_doubled_vulgar_fractions(page)
    assert len(hits) == 2
    glyphs = sorted(h.detail for h in hits)
    assert any("½" in g for g in glyphs)
    assert any("¾" in g for g in glyphs)
    doc.close()


@NEEDS_FED
def test_real_2008_projections_doubled_p27():
    doc, page = _open_page("fed-meetings-2008-2008-06-2008-06-25-projections.pdf", 26)
    hits = detect_doubled_vulgar_fractions(page)
    assert len(hits) == 1
    doc.close()


@NEEDS_FED
def test_real_2002_greenbook_wp_p31():
    doc, page = _open_page("fed-meetings-2002-2002-12-2002-12-10-greenbook-part1.pdf", 30)
    hits = detect_unmapped_wp_symbol_fonts(page)
    assert len(hits) == 1
    assert "WPTypographicSymbols" in hits[0].detail
    assert "'a'" in hits[0].detail
    doc.close()


@NEEDS_FED
def test_real_footnote_control_zero():
    doc, page = _open_page("fed-meetings-2008-2008-10-2008-10-29-greenbook-part2.pdf", 14)
    assert detect_native_fraction_defects(page) == ()
    doc.close()


@NEEDS_FED
def test_real_consecutive_footnotes_2020_zero():
    doc, page = _open_page(
        "fed-meetings-2020-2020-07-2020-07-29-transcript-presentation-materials-95893612.pdf",
        1,
    )
    assert detect_stacked_fractions(page) == ()
    assert detect_native_fraction_defects(page) == ()
    doc.close()


@NEEDS_FED
def test_real_tealbook_clean_zero():
    for fname, index in [
        ("fed-meetings-2016-2016-06-2016-06-15-tealbook-parta.pdf", 44),
        ("fed-meetings-2010-2010-06-2010-06-23-tealbook-parta.pdf", 43),
    ]:
        doc, page = _open_page(fname, index)
        assert detect_native_fraction_defects(page) == ()
        doc.close()


@NEEDS_FED
def test_real_lcnwpq_cairo_zero_wp():
    doc, page = _open_page("fed-meetings-2016-2016-06-2016-06-15-tealbook-parta.pdf", 68)
    assert detect_unmapped_wp_symbol_fonts(page) == ()
    assert detect_native_fraction_defects(page) == ()
    doc.close()


@NEEDS_FED
def test_real_scan_dg_pages():
    if not SCAN_PATH.exists():
        pytest.skip("scan_patterns.json not mounted")
    data = json.loads(SCAN_PATH.read_text())
    dg = data["dg"]
    firing: list[str] = []
    quiet: list[str] = []
    scanned = 0
    for stem, page1, _n in dg:
        fname = stem + ".pdf"
        path = FED_PDFS / fname
        if not path.exists():
            continue
        scanned += 1
        doc = fitz.open(str(path))
        hits = detect_native_fraction_defects(doc[page1 - 1])
        if hits:
            firing.append(f"{stem} p{page1}")
        else:
            quiet.append(f"{stem} p{page1}")
        doc.close()
    assert scanned > 0
    # Only the LaTeX projections pages fire; footnotes/page numbers stay quiet.
    expected_firing = [f for f in firing + quiet if "2012-06-20-projections" in f]
    assert firing == expected_firing
    assert len(quiet) == scanned - len(expected_firing)


def test_preceding_sentence_prevents_adjacent_unruled_fractions_from_suppressing_each_other():
    """Pins _has_preceding_sentence: two adjacent unruled inline stacked fractions
    following a multi-word sentence with no intervening alphabetic prose must not
    treat each other as table row-mates."""
    doc, page = _new_page()
    y = 120.0
    prefix = "The estimate was "
    page.insert_text((72.0, y), prefix, fontsize=10.0, fontname="helv")
    x1 = 72.0 + fitz.get_text_length(prefix, fontsize=10.0, fontname="helv")
    page.insert_text((x1, y - 5.0), "1", fontsize=7.0, fontname="helv")
    page.insert_text((x1, y + 1.5), "2", fontsize=7.0, fontname="helv")
    x2 = x1 + 16.0
    page.insert_text((x2, y - 5.0), "3", fontsize=7.0, fontname="helv")
    page.insert_text((x2, y + 1.5), "4", fontsize=7.0, fontname="helv")
    hits = detect_native_fraction_defects(page)
    assert any(h.code == "stacked_fraction" and "'1'/'2'" in h.detail for h in hits)
    doc.close()


# ---------------------------------------------------------------------------
# Hermetic end-to-end shipping-boundary tests (always run in CI)
# ---------------------------------------------------------------------------


def _e2e_stacked_pdf(path, line, **kwargs):
    from test_gh960_garbled_math import _PROSE

    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for _ in range(8):
        page.insert_text((72, y), _PROSE, fontname="helv", fontsize=10)
        y += 14
    ly = y + 10
    page.insert_text((72, ly), "the value is ", fontname="helv", fontsize=10)
    x = 72 + fitz.get_text_length("the value is ", fontname="helv", fontsize=10)
    page.insert_text((x, ly - 8), "1", fontname="helv", fontsize=7)
    page.insert_text((x, ly), "2", fontname="helv", fontsize=7)
    page.insert_text((x + 8, ly), " percent here", fontname="helv", fontsize=10)
    page.draw_line((x, ly - 4.5), (x + 5, ly - 4.5), color=(0, 0, 0), width=0.5)
    doc.save(path)
    doc.close()
    return path


def _e2e_doubled_pdf(path, line, **kwargs):
    from test_gh960_garbled_math import _PROSE

    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for _ in range(8):
        page.insert_text((72, y), _PROSE, fontname="helv", fontsize=10)
        y += 14
    ly = y + 10
    page.insert_text((72, ly), "the value is ", fontname="helv", fontsize=10)
    x = 72 + fitz.get_text_length("the value is ", fontname="helv", fontsize=10)
    page.insert_text((x, ly - 8), "½", fontname="helv", fontsize=7)
    page.insert_text((x, ly), "½", fontname="helv", fontsize=7)
    page.insert_text((x + 8, ly), " percent here", fontname="helv", fontsize=10)
    page.draw_line((x, ly - 4.5), (x + 5, ly - 4.5), color=(0, 0, 0), width=0.5)
    doc.save(path)
    doc.close()
    return path


def _e2e_wp_pdf(path, line, **kwargs):
    from test_gh960_garbled_math import _PROSE

    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for _ in range(8):
        page.insert_text((72, y), _PROSE, fontname="helv", fontsize=10)
        y += 14
    ly = y + 10
    page.insert_text((72, ly), "the value is ", fontname="helv", fontsize=10)
    x = 72 + fitz.get_text_length("the value is ", fontname="helv", fontsize=10)
    page.insert_text((x, ly), "a", fontname="tibo", fontsize=12)
    page.insert_text((x + 8, ly), " percentage point", fontname="helv", fontsize=10)
    fonts = page.get_fonts(full=True)
    tibo_xref = [f[0] for f in fonts if f[4] == "tibo"][0]
    obj = doc.xref_object(tibo_xref)
    doc.update_object(
        tibo_xref,
        obj.replace("/BaseFont /Times-Bold", "/BaseFont /EOLLFN+WPTypographicSymbols"),
    )
    doc.save(path)
    doc.close()
    return path


def _assert_retained(tmp_path, tag):
    import json as _json

    import test_gh960_garbled_math as template
    from socr.core.result import DocumentStatus

    side = template._sidecar(tmp_path, tag)
    assert side["status"] != "success"
    assert side["failure_mode"] == "native_numeric_defect"
    assert "native_numeric_defect=FAIL" in template._page_text(tmp_path, tag)
    assert "native_numeric_defect_retained" in template._audit_kinds(tmp_path, tag)
    assert any(c["check"] == "native_numeric_defect" for c in side["verdict"]["clauses"])
    assert "native_numeric_defect" in _json.dumps(side)
    metadata = list((tmp_path / f"out-{tag}").rglob("metadata.json"))
    assert metadata and any(_json.loads(p.read_text()).get("status") == "partial" for p in metadata)
    return side


def test_e2e_stacked_fraction_retained(tmp_path, monkeypatch):
    import test_gh960_garbled_math as template

    monkeypatch.setattr(template, "_page_pdf", _e2e_stacked_pdf)
    result, engine = template._e2e(
        tmp_path, "stacked", monkeypatch, provider=False, line=template.CONTROL
    )
    from socr.core.result import DocumentStatus

    assert result.status is not DocumentStatus.SUCCESS
    assert engine.calls == 0
    _assert_retained(tmp_path, "stacked")


def test_e2e_doubled_vulgar_retained(tmp_path, monkeypatch):
    import test_gh960_garbled_math as template

    monkeypatch.setattr(template, "_page_pdf", _e2e_doubled_pdf)
    result, engine = template._e2e(
        tmp_path, "doubled", monkeypatch, provider=False, line=template.CONTROL
    )
    from socr.core.result import DocumentStatus

    assert result.status is not DocumentStatus.SUCCESS
    assert engine.calls == 0
    _assert_retained(tmp_path, "doubled")


def test_e2e_wp_symbol_retained(tmp_path, monkeypatch):
    import test_gh960_garbled_math as template

    monkeypatch.setattr(template, "_page_pdf", _e2e_wp_pdf)
    result, engine = template._e2e(
        tmp_path, "wp", monkeypatch, provider=False, line=template.CONTROL
    )
    from socr.core.result import DocumentStatus

    assert result.status is not DocumentStatus.SUCCESS
    assert engine.calls == 0
    _assert_retained(tmp_path, "wp")


def test_e2e_clean_page_ships_success(tmp_path, monkeypatch):
    import test_gh960_garbled_math as template

    result, _ = template._e2e(tmp_path, "clean", monkeypatch, provider=False, line=template.CONTROL)
    side = template._sidecar(tmp_path, "clean")
    assert side["status"] == "success"
    assert "native_numeric_defect=FAIL" not in template._page_text(tmp_path, "clean")
    from socr.core.result import DocumentStatus

    assert result.status is DocumentStatus.SUCCESS
