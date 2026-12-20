"""Tests for neighbor-anchored silent word edit detection and restoration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pymupdf

from socr.core.state import DocumentState, PageState
from socr.engines.base import PageOutput
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.tables.layer_words import (
    find_silent_word_edits,
    restore_native_word_spellings,
)


def _pad_prose(core: str) -> str:
    """Pad a sentence to at least 20 alphabetic words so the native-length guard passes."""
    filler = (
        "This paragraph provides sufficient surrounding born digital prose context "
        "for the spelling restoration routine to verify flanking words accurately. "
    )
    return filler + core + " " + filler


def test_restores_author_typos_and_vlm_misspellings() -> None:
    native = _pad_prose(
        "The money Eular equation with homogenous cost simplify follows "
        "Gilchrist and Zakrašjek bank credit, Table Hakkio Keeton, "
        "bankers Khang Krishnamurthy, and light of the untestable nature."
    )
    markdown = _pad_prose(
        "The money Euler equation with homogeneous cost simplify follows "
        "Gilchrist and Zakrajšek bank credit, Table Hakio Keeton, "
        "bankers Klang Krishnamurthy, and light of the unstable nature."
    )

    edits = find_silent_word_edits(markdown, native)
    pairs = {(e.model_word, e.native_word) for e in edits}
    assert ("Euler", "Eular") in pairs
    assert ("homogeneous", "homogenous") in pairs
    assert ("Zakrajšek", "Zakrašjek") in pairs
    assert ("Hakio", "Hakkio") in pairs
    assert ("Klang", "Khang") in pairs
    assert ("unstable", "untestable") in pairs

    restored = restore_native_word_spellings(markdown, native)
    assert "money Eular equation" in restored
    assert "homogenous cost" in restored
    assert "Zakrašjek bank" in restored
    assert "Table Hakkio Keeton" in restored
    assert "bankers Khang Krishnamurthy" in restored
    assert "untestable nature" in restored


def test_never_reverts_broken_ligatures_detached_accents_or_glued_chars() -> None:
    native = _pad_prose(
        "The global nancial crisis had ective policy under Sebasti and "
        "Gali while uller wrote that odrives both Starti figure."
    )
    markdown = _pad_prose(
        "The global financial crisis had effective policy under Sebastiá and "
        "Galí while Müller wrote that drives both Start figure."
    )

    assert find_silent_word_edits(markdown, native) == []
    assert restore_native_word_spellings(markdown, native) == markdown


def test_skips_protected_math_code_table_and_url_spans() -> None:
    native = _pad_prose(
        "The money Eular equation appears in prose and also in formulas "
        "such as money Eular equation inside math and tables."
    )
    markdown = _pad_prose(
        "The money Euler equation appears in prose and also in formulas "
        "$$\\text{money Euler equation}$$ and $money Euler equation$ and "
        "https://example.com/money/Euler/equation.\n"
        "| money | Euler | equation |\n"
    )

    restored = restore_native_word_spellings(markdown, native)
    assert "The money Eular equation appears in prose" in restored
    assert "$$\\text{money Euler equation}$$" in restored
    assert "$money Euler equation$" in restored
    assert "| money | Euler | equation |" in restored
    assert "https://example.com/money/Euler/equation" in restored


def test_skips_damaged_or_short_native_text() -> None:
    assert find_silent_word_edits("The money Euler equation.", "The money Eular equation.") == []
    damaged_native = _pad_prose("The money Eular equation with \ufffd replacement.")
    markdown = _pad_prose("The money Euler equation with replacement.")
    assert find_silent_word_edits(markdown, damaged_native) == []


def test_orchestrator_restores_born_digital_and_skips_prior_ocr(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    for _ in range(2):
        page = doc.new_page()
        page.insert_textbox(
            pymupdf.Rect(72, 72, 540, 720),
            _pad_prose("The money Eular equation and light of the untestable nature."),
        )
    doc.save(pdf_path)
    doc.close()

    handle = SimpleNamespace(path=pdf_path, page_count=2)
    state = DocumentState(
        handle=handle,  # type: ignore[arg-type]
        pages={
            1: PageState(page_num=1, prior_ocr_layer=False),
            2: PageState(page_num=2, prior_ocr_layer=True),
        },
    )
    body = _pad_prose("The money Euler equation and light of the unstable nature.")
    pre_records = [
        SimpleNamespace(output=PageOutput(page_num=1, text=body, engine="qwen")),
        SimpleNamespace(output=PageOutput(page_num=2, text=body, engine="qwen")),
    ]

    orch = UnifiedPipeline.__new__(UnifiedPipeline)
    updated = orch._restore_native_word_spellings(state, [body, body], pre_records)

    assert "money Eular equation" in updated[0]
    assert "untestable nature" in updated[0]
    # Page 2 has prior_ocr_layer=True -> must remain untouched.
    assert updated[1] == body
