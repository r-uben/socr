"""Regression tests for booktabs table bbox fallback preserving surrounding prose."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import fitz

from socr.core.born_digital import BornDigitalDetector
from socr.core.manifest import structure_class_floor_text, withheld_table_floor_text


def _make_booktabs_table_with_prose_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=540, height=720)
    # Booktabs table at top: toprule, midrule, bottomrule (no vertical lines -> find_tables() == 0)
    page.draw_line(fitz.Point(60, 100), fitz.Point(480, 100), width=1.0)
    page.insert_text(fitz.Point(70, 116), "Variable", fontsize=10)
    page.insert_text(fitz.Point(210, 116), "First", fontsize=10)
    page.insert_text(fitz.Point(310, 116), "Second", fontsize=10)
    page.insert_text(fitz.Point(410, 116), "Third", fontsize=10)
    page.draw_line(fitz.Point(60, 124), fitz.Point(480, 124), width=0.6)
    rows = [
        ("Private", "1.23", "4.56", "7.89"),
        ("Business", "2.34", "5.67", "8.90"),
        ("Household", "3.45", "6.78", "9.01"),
        ("Aggregate", "4.56", "7.89", "1.12"),
    ]
    y = 142
    for label, c1, c2, c3 in rows:
        page.insert_text(fitz.Point(70, y), label, fontsize=10)
        page.insert_text(fitz.Point(210, y), c1, fontsize=10)
        page.insert_text(fitz.Point(310, y), c2, fontsize=10)
        page.insert_text(fitz.Point(410, y), c3, fontsize=10)
        y += 18
    page.draw_line(fitz.Point(60, y), fitz.Point(480, y), width=1.0)

    # Clean prose paragraphs well below the booktabs table.
    prose_y = 320
    prose_lines = [
        "Section 5.2 discusses the economic performance of alternative monetary policy rules.",
        "When the central bank follows a strict inflation targeting regime, financial crises",
        "occur more frequently during credit booms because interest rates remain too low.",
        "By contrast, an augmented Taylor rule that leans against credit growth reduces tail",
        "risk substantially without sacrificing macroeconomic stability in normal times.",
    ]
    for line in prose_lines:
        page.insert_text(fitz.Point(60, prose_y), line, fontsize=11)
        prose_y += 16

    doc.save(path)
    doc.close()
    return path


def _make_prose_only_with_rules_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=540, height=720)
    # Two decorative horizontal rules around plain prose (no table structure).
    page.draw_line(fitz.Point(60, 90), fitz.Point(480, 90), width=0.8)
    page.insert_text(
        fitz.Point(60, 120),
        "This header banner sits between two decorative rules on a pure prose page.",
        fontsize=11,
    )
    page.draw_line(fitz.Point(60, 140), fitz.Point(480, 140), width=0.8)
    page.insert_text(
        fitz.Point(60, 200),
        "The rest of the page contains only ordinary narrative sentences with no grid.",
        fontsize=11,
    )
    doc.save(path)
    doc.close()
    return path


def test_booktabs_table_populates_detected_boxes_and_preserves_prose(tmp_path: Path) -> None:
    pdf = _make_booktabs_table_with_prose_pdf(tmp_path / "booktabs.pdf")
    detector = BornDigitalDetector()
    with fitz.open(pdf) as doc:
        page = doc[0]
        assert len(getattr(page.find_tables(), "tables", []) or []) == 0
        words = page.get_text("words")
        native_text = page.get_text("text")
    assessment = detector.detect(pdf).pages[0]

    assert assessment.is_born_digital is True
    assert assessment.has_tables is True
    assert assessment.detected_table_count >= 1
    assert len(assessment.detected_table_bboxes) == assessment.detected_table_count

    page_state = SimpleNamespace(
        is_born_digital=True,
        native_text=native_text,
        native_words=words,
        detected_table_count=assessment.detected_table_count,
        detected_table_bboxes=assessment.detected_table_bboxes,
        native_table_region_count=0,
        page_rotation=assessment.page_rotation,
        d3_floor_png_ref="![p1](page_0001.png)",
    )
    floor = structure_class_floor_text(page_state, 1, chart_floor_offered=False)
    withheld = withheld_table_floor_text(page_state, 1)

    for body in (floor, withheld):
        # Surrounding prose survives withholding
        assert "alternative monetary policy rules" in body
        assert "augmented Taylor rule" in body
        # Table numeric cells are withheld behind the unverifiable-table marker
        assert "[page 1 failed: unverifiable table — see image]" in body
        assert "4.56" not in body
        assert "8.90" not in body


def test_prose_only_page_with_horizontal_rules_is_not_promoted(tmp_path: Path) -> None:
    pdf = _make_prose_only_with_rules_pdf(tmp_path / "prose_rules.pdf")
    detector = BornDigitalDetector()
    assessment = detector.detect(pdf).pages[0]

    assert assessment.has_tables is False
    assert assessment.detected_table_count == 0
    assert assessment.detected_table_bboxes == []
