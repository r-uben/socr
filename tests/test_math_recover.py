"""Math recovery: retained crops, syntax gating, and byte-preserving splice."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import fitz
import pytest

from socr.math import recover as recover_module
from socr.math.detect_equations import EquationDetectionResult, EquationRegion
from socr.math.recover import (
    CorruptMathRegion,
    clean_latex,
    corrupt_math_line_rects,
    recover_math_regions,
    splice_math,
)

# '=' -> '¼', '(' -> 'ð', ')' -> 'Þ', '+' -> 'þ'
_EQ = "PðA or BÞ ¼ PðAÞ þ PðBÞ"


def _page(lines: list[tuple[float, str]]):
    """Build a page; each (y, text) is one line at x=72."""
    doc = fitz.open()
    page = doc.new_page()
    for y, text in lines:
        page.insert_text((72, y), text, fontsize=10)
    return doc, page


def _region(
    source: str,
    latex: str,
    crop: str | None = "equations/crop.png",
    equation_label: str = "",
):
    return CorruptMathRegion(
        rect=fitz.Rect(1, 1, 2, 2),
        source_text=source,
        crop_path=crop,
        raw_latex=latex,
        validation_ok=bool(latex),
        validation_reason="ok" if latex else "engine returned empty output",
        model_id="fixture-model",
        equation_label=equation_label,
        attempts=1,
    )


def test_clean_latex_strips_fences_and_dollars():
    assert clean_latex("```latex\nP(A) = 1\n```") == "P(A) = 1"
    assert clean_latex("$$P(A) = 1$$") == "P(A) = 1"
    assert clean_latex("$x$\n$y$") == "x\ny"
    assert clean_latex("  P(A)=1  ") == "P(A)=1"


def test_corrupt_math_lines_detected_and_prose_skipped():
    _doc, page = _page(
        [
            (100, "This is clean prose with no math at all."),
            (140, _EQ),
            (180, "More clean prose here."),
        ]
    )
    assert len(corrupt_math_line_rects(page)) == 1


def test_adjacent_corrupt_lines_merge_into_one_region():
    _doc, page = _page([(100, _EQ), (112, _EQ), (124, _EQ)])
    assert len(corrupt_math_line_rects(page)) == 1


def test_adjacent_geometry_does_not_merge_noncontiguous_native_lines():
    """An intervening extraction-order line must survive fallback recovery."""
    first = "PðAÞ ¼ 1"
    second = "QðBÞ ¼ 2"
    page = MagicMock()

    def _get_text(mode: str):
        if mode == "text":
            return f"{first}\nintervening prose\n{second}\n"
        assert mode == "dict"
        return {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {"bbox": (100, 100, 300, 112), "spans": [{"text": first}]},
                        {
                            "bbox": (100, 111, 300, 123),
                            "spans": [{"text": "intervening prose"}],
                        },
                        {"bbox": (100, 116, 300, 128), "spans": [{"text": second}]},
                    ],
                }
            ]
        }

    page.get_text.side_effect = _get_text
    with patch(
        "socr.math.detect_equations.detect_display_equations",
        return_value=EquationDetectionResult(page_num=1),
    ):
        groups = recover_module._recovery_groups(page)

    assert [group.source_text for group in groups] == [first, second]


def test_distant_corrupt_lines_stay_separate():
    _doc, page = _page([(100, _EQ), (400, _EQ)])
    assert len(corrupt_math_line_rects(page)) == 2


def test_no_corrupt_math_returns_empty():
    _doc, page = _page([(100, "Ordinary prose."), (140, "f(x) = a + b clean.")])
    assert corrupt_math_line_rects(page) == []


def test_recovery_source_uses_the_same_native_text_cleaning_boundary():
    """Zero-width and exotic spaces cannot make a real corrupt line unalignable."""
    raw = "P\u00adðAÞ\u200b\u2009¼\u00a01   "
    cleaned = "PðAÞ ¼ 1"
    page = MagicMock()

    def _get_text(mode: str):
        if mode == "text":
            return f"{cleaned}\n"
        assert mode == "dict"
        return {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "bbox": (100, 100, 300, 112),
                            "spans": [{"text": raw}],
                        }
                    ],
                }
            ]
        }

    page.get_text.side_effect = _get_text
    with patch(
        "socr.math.detect_equations.detect_display_equations",
        return_value=EquationDetectionResult(page_num=1),
    ):
        groups = recover_module._recovery_groups(page)

    assert [group.source_text for group in groups] == [cleaned]


def test_numbered_and_unnumbered_corrupt_regions_coexist_on_one_page():
    """One numbered row must not suppress a separate unnumbered corrupt display."""
    numbered_text = "PðAÞ ¼ 1"
    unnumbered_text = "QðBÞ ¼ 2"
    page = MagicMock()

    def _get_text(mode: str):
        if mode == "text":
            return f"{numbered_text}\n(A8)\n{unnumbered_text}\n"
        assert mode == "dict"
        return {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "bbox": (100, 100, 300, 112),
                            "spans": [{"text": numbered_text}],
                        },
                        {
                            "bbox": (100, 300, 300, 312),
                            "spans": [{"text": unnumbered_text}],
                        },
                    ],
                }
            ]
        }

    page.get_text.side_effect = _get_text
    detected = EquationDetectionResult(
        page_num=1,
        regions=[
            EquationRegion(
                page_num=1,
                bbox=(96, 96, 552, 116),
                source_bbox=(100, 100, 548, 112),
                has_eq_number=True,
                equation_label="(A8)",
                source_text=f"{numbered_text}\n(A8)",
            )
        ],
    )

    with patch(
        "socr.math.detect_equations.detect_display_equations",
        return_value=detected,
    ):
        groups = recover_module._recovery_groups(page)

    assert [group.source_text for group in groups] == [
        f"{numbered_text}\n(A8)",
        unnumbered_text,
    ]


def test_unaligned_numbered_row_does_not_fall_back_to_partial_fragments():
    """A complete numbered crop fails closed instead of shipping fragment OCR."""
    corrupt_text = "PðAÞ ¼ 1"
    page = MagicMock()

    def _get_text(mode: str):
        if mode == "text":
            return f"{corrupt_text}\nintervening prose\n(A8)\n"
        assert mode == "dict"
        return {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "bbox": (100, 100, 300, 112),
                            "spans": [{"text": corrupt_text}],
                        }
                    ],
                }
            ]
        }

    page.get_text.side_effect = _get_text
    detected = EquationDetectionResult(
        page_num=1,
        regions=[
            EquationRegion(
                page_num=1,
                bbox=(96, 96, 552, 116),
                source_bbox=(100, 100, 548, 112),
                has_eq_number=True,
                equation_label="(A8)",
                source_text=f"{corrupt_text}\n(A8)",
            )
        ],
    )

    with patch(
        "socr.math.detect_equations.detect_display_equations",
        return_value=detected,
    ):
        groups = recover_module._recovery_groups(page)

    assert [group.source_text for group in groups] == [f"{corrupt_text}\n(A8)"]


def test_clean_numbered_row_is_not_sent_through_corrupt_math_recovery():
    """Page-level corruption does not license rereading every numbered equation."""
    corrupt_text = "PðAÞ ¼ 1"
    clean_text = "Q(B) = 2"
    page = MagicMock()
    page.get_text.return_value = f"{corrupt_text}\n(A8)\n{clean_text}\n(A9)\n"
    detected = EquationDetectionResult(
        page_num=1,
        regions=[
            EquationRegion(
                page_num=1,
                bbox=(96, 96, 552, 116),
                source_bbox=(100, 100, 548, 112),
                has_eq_number=True,
                equation_label="(A8)",
                source_text=f"{corrupt_text}\n(A8)",
            ),
            EquationRegion(
                page_num=1,
                bbox=(96, 196, 552, 216),
                source_bbox=(100, 200, 548, 212),
                has_eq_number=True,
                equation_label="(A9)",
                source_text=f"{clean_text}\n(A9)",
            ),
        ],
    )

    with patch(
        "socr.math.detect_equations.detect_display_equations",
        return_value=detected,
    ):
        groups = recover_module._numbered_math_groups(page)

    assert [group.source_text for group in groups] == [f"{corrupt_text}\n(A8)"]


def test_numbered_equation_uses_complete_exact_source_slice(tmp_path: Path):
    class _NumberedPage:
        rect = fitz.Rect(0, 0, 600, 800)
        _lines = [
            ("Prose equation (25) reference.", "Helvetica", (60, 40, 280, 52)),
            ("x", "CMMI10", (180, 100, 190, 112)),
            ("¼", "CMSY10", (230, 100, 240, 112)),
            ("y", "CMMI10", (280, 100, 290, 112)),
            ("(A8)", "Helvetica", (520, 100, 548, 112)),
        ]

        def get_fonts(self):
            return [
                (1, "cff", "Type1", "CMMI10", "CMMI10", ""),
                (2, "cff", "Type1", "CMSY10", "CMSY10", ""),
            ]

        def get_text(self, mode: str):
            if mode == "text":
                return "\n".join(text for text, _font, _bbox in self._lines) + "\n"
            assert mode == "dict"
            return {
                "blocks": [
                    {
                        "type": 0,
                        "bbox": bbox,
                        "lines": [
                            {
                                "bbox": bbox,
                                "spans": [{"text": text, "font": font, "bbox": bbox}],
                            }
                        ],
                    }
                    for text, font, bbox in self._lines
                ]
            }

        def get_pixmap(self, matrix=None, clip=None):
            class _Pixmap:
                @staticmethod
                def tobytes(kind: str):
                    assert kind == "png"
                    return b"png"

            return _Pixmap()

    page = _NumberedPage()
    [region] = recover_math_regions(
        page,
        ocr=lambda png, **kwargs: "x = y",
        crop_dir=tmp_path / "equations",
    )

    assert region.source_text == "x\n¼\ny\n(A8)"
    assert region.source_text in page.get_text("text")
    assert "equation (25)" not in region.source_text


def test_recover_retains_crop_and_validates_candidate(tmp_path: Path):
    _doc, page = _page([(100, "prose"), (140, _EQ)])
    regions = recover_math_regions(
        page,
        ocr=lambda png, **kw: "P(A) = 1",
        crop_dir=tmp_path / "equations",
        page_num=7,
    )

    assert len(regions) == 1
    result = regions[0]
    assert result.raw_latex == "P(A) = 1"
    assert result.validation_ok is True
    assert result.validation_reason == "ok"
    assert result.crop_path == "equations/corrupt_math_p00007_r001.png"
    assert (tmp_path / result.crop_path).is_file()


def test_policy_disabled_model_retains_crop_without_ocr(tmp_path: Path):
    _doc, page = _page([(100, _EQ)])
    ocr = MagicMock(return_value="must not run")

    [result] = recover_math_regions(
        page,
        ocr=ocr,
        crop_dir=tmp_path / "equations",
        model_disabled_reason="model call skipped by test policy",
    )

    ocr.assert_not_called()
    assert result.attempts == 0
    assert result.crop_path is not None
    assert (tmp_path / result.crop_path).is_file()
    assert result.validation_ok is False
    assert result.validation_reason == "model call skipped by test policy"


def test_policy_reason_survives_when_crop_cannot_be_retained():
    _doc, page = _page([(100, _EQ)])
    ocr = MagicMock(return_value="must not run")

    [result] = recover_math_regions(
        page,
        ocr=ocr,
        crop_dir=None,
        model_disabled_reason="model call skipped by test policy",
    )

    ocr.assert_not_called()
    assert result.crop_path is None
    assert result.validation_ok is False
    assert result.validation_reason == (
        "model call skipped by test policy; crop could not be retained as visual ground truth"
    )


def test_recover_retries_empty_and_fails_closed_with_crop(tmp_path: Path):
    _doc, page = _page([(100, _EQ)])
    calls = 0

    def empty_ocr(png, **kwargs):
        nonlocal calls
        calls += 1
        return ""

    regions = recover_math_regions(
        page,
        ocr=empty_ocr,
        crop_dir=tmp_path / "equations",
    )

    assert calls == 2
    assert len(regions) == 1
    result = regions[0]
    assert result.validation_ok is False
    assert "empty" in result.validation_reason
    assert result.crop_path is not None
    assert (tmp_path / result.crop_path).is_file()


def test_recover_rejects_structurally_invalid_latex(tmp_path: Path):
    _doc, page = _page([(100, _EQ)])
    [result] = recover_math_regions(
        page,
        ocr=lambda png, **kwargs: r"\frac{a}{b",
        crop_dir=tmp_path / "equations",
    )

    assert result.validation_ok is False
    assert result.validation_reason.startswith("parse error:")
    assert result.crop_path is not None


def test_recover_rejects_embedded_page_marker_and_splice_keeps_native(tmp_path: Path):
    # The LaTeX syntax gate accepts 'y=2x\n## Page 3'; the output contract would then
    # read that line as a page boundary. The candidate must be rejected, not spliced.
    from ocr_output_contract import PAGE_MARKER_RE

    _doc, page = _page([(100, _EQ)])
    regions = recover_math_regions(
        page,
        ocr=lambda png, **kwargs: "y=2x\n## Page 3",
        crop_dir=tmp_path / "equations",
        page_num=7,
    )

    [result] = regions
    assert result.validation_ok is False
    assert "boundary marker" in result.validation_reason
    assert result.resolved is False
    assert result.crop_path is not None
    assert (tmp_path / result.crop_path).is_file()

    spliced = splice_math(page, _EQ, regions)
    assert spliced.startswith(_EQ)
    assert "y=2x" not in spliced
    assert PAGE_MARKER_RE.search(spliced) is None


def test_recover_render_failure_remains_explicit():
    page = MagicMock()
    text_dict = {
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "bbox": (72, 90, 250, 105),
                        "spans": [{"text": _EQ}],
                    }
                ],
            }
        ]
    }
    page.get_text.side_effect = lambda mode: _EQ if mode == "text" else text_dict
    page.get_pixmap.side_effect = RuntimeError("render unavailable")
    ocr = MagicMock(return_value="must not run")

    [result] = recover_math_regions(page, ocr=ocr)

    ocr.assert_not_called()
    assert result.source_text == _EQ
    assert result.crop_path is None
    assert result.validation_ok is False
    assert result.validation_reason == "crop render failed: render unavailable"
    assert result.raw_latex == ""


def test_splice_replaces_only_exact_corrupt_substring():
    prefix = "  Clean prose line one.  "
    suffix = "Clean prose line two.\t"
    native = prefix + "\n" + _EQ + "\n" + suffix
    out = splice_math(None, native, [_region(_EQ, r"P(A \text{ or } B) = P(A) + P(B)")])

    assert out.startswith(prefix + "\n")
    assert out.endswith("\n" + suffix)
    assert r"P(A \text{ or } B) = P(A) + P(B)" in out
    assert "syntax only, non-authoritative" in out
    assert "![Corrupt equation crop](equations/crop.png)" in out
    # #1305: the native line is never deleted; the candidate sits after it.
    assert out.index(_EQ) < out.index("![Corrupt equation crop]") < out.index("P(A \\text")
    assert "equation candidate, unverified" in out


@pytest.mark.parametrize(
    "candidate",
    [
        "x = y",
        "x = y \\quad (A8)",
        "x = y \\tag{A8}",
        "x = y \\tag{(A8)}",
    ],
)
def test_splice_uses_exact_source_equation_label_once(candidate: str):
    native = "Prose.\n" + _EQ
    region = _region(_EQ, candidate, equation_label="(A8)")

    out = splice_math(None, native, [region])

    assert out.count(r"\tag{A8}") == 1
    assert "(A8)" not in out.replace(r"\tag{A8}", "")


def test_splice_empty_latex_keeps_visible_failure_and_crop():
    """GH-271 design record: 'Failure at any boundary keeps the native source
    text and appends explicit evidence instead of silently deleting content.'
    An aligned, crop-retained but UNRESOLVED region must keep the corrupt
    native glyphs in place (not delete them) and attach the crop + unresolved
    marker immediately after them as additive evidence.
    """
    native = "Prose.\n" + _EQ
    out = splice_math(None, native, [_region(_EQ, "")])

    assert "Prose." in out
    # The (still corrupt) native glyphs are KEPT, not replaced.
    assert _EQ in out
    assert out.startswith(native)
    assert "![Corrupt equation crop](equations/crop.png)" in out
    assert "corrupt equation unresolved" in out
    # The crop + marker follow the native glyphs, evidence adjacent to them.
    assert out.index(_EQ) < out.index("![Corrupt equation crop]")


def test_splice_no_crop_retains_native_source_bytes():
    native = "Prose bytes stay exact.\n" + _EQ
    region = _region(_EQ, r"x = y", crop=None)

    out = splice_math(None, native, [region])

    assert region.source_aligned is True
    assert region.resolved is False
    assert out.startswith(native)
    assert "crop could not be retained; native text retained" in out
    assert "no crop was retained" in out


def test_splice_alignment_failure_is_unresolved_even_with_valid_latex():
    native = "Prose bytes stay exact.\n" + _EQ
    region = _region("different extracted text", r"x = y")

    out = splice_math(None, native, [region])

    assert region.source_aligned is False
    assert region.resolved is False
    assert out.startswith(native)
    assert "source could not be aligned; native text retained" in out
    assert "corrupt equation unresolved" in out
    assert "![Corrupt equation crop](equations/crop.png)" in out


def test_splice_alignment_failure_preserves_trailing_native_bytes():
    native = "Prose bytes stay exact.\n" + _EQ + "\n \t\n"
    out = splice_math(None, native, [_region("different extracted text", r"x = y")])

    assert out[: len(native)] == native
    assert "source could not be aligned; native text retained" in out


def test_identical_source_occurrences_align_and_replace_independently():
    native = f"{_EQ}\nintervening prose\n{_EQ}"
    first = _region(_EQ, r"P(A) = 1", crop="equations/first.png")
    second = _region(_EQ, r"P(A) = 2", crop="equations/second.png")

    out = splice_math(None, native, [first, second])

    assert first.source_aligned is True
    assert second.source_aligned is True
    assert "![Corrupt equation crop](equations/first.png)" in out
    assert "![Corrupt equation crop](equations/second.png)" in out
    assert out.count(_EQ) == 2  # #1305: both native lines are kept
    # each native occurrence precedes its OWN crop
    first_native = out.index(_EQ)
    second_native = out.index(_EQ, out.index("intervening prose"))
    assert first_native < out.index("equations/first.png") < out.index("intervening prose")
    assert second_native < out.index("equations/second.png")
    # Round 3 regression: each duplicate source consumes its OWN occurrence,
    # in page order -- not both matching str.replace's first occurrence.
    assert (
        out.index("equations/first.png")
        < out.index("intervening prose")
        < out.index("equations/second.png")
    )


def test_identical_unresolved_source_occurrences_each_get_own_adjacent_evidence():
    """Round 3 bug: the unresolved-insertion branch re-embeds ``source`` as
    the prefix of its own replacement, so a from-the-start
    ``str.replace(..., 1)`` search re-matched that same freshly-inserted text
    for a SECOND region sharing identical source -- both crops piled up next
    to the FIRST occurrence and the second occurrence got no evidence at all.
    A forward-only cursor through ``text`` fixes this: each region consumes
    its own occurrence, evidence lands immediately after it, in order."""
    native = f"{_EQ}\nintervening prose\n{_EQ}"
    first = _region(_EQ, "", crop="equations/first.png")
    second = _region(_EQ, "", crop="equations/second.png")

    out = splice_math(None, native, [first, second])

    assert first.source_aligned is True
    assert second.source_aligned is True
    assert out.count(_EQ) == 2, "both occurrences of the corrupt glyphs are kept"
    # Each crop follows its OWN occurrence, in reading order.
    assert (
        out.index(_EQ)
        < out.index("equations/first.png")
        < out.index("intervening prose")
        < out.index(_EQ, out.index("intervening prose"))
        < out.index("equations/second.png")
    )


def test_overlapping_later_source_becomes_visible_unresolved_evidence():
    native = "corrupt prefix and suffix"
    first = _region(native, r"x = 1", crop="equations/first.png")
    second = _region("suffix", r"y = 2", crop="equations/second.png")

    out = splice_math(None, native, [first, second])

    assert first.source_aligned is True
    assert second.source_aligned is False
    assert "![Corrupt equation crop](equations/second.png)" in out
    assert "source overlapped an earlier recovery" in out
    assert "original bytes represented by that earlier recovery" in out


# ---------------------------------------------------------------------------
# Shipping boundary: the guard must hold through UnifiedPipeline.process, not only
# inside recover_math_regions. The reader is injected at latex_for_image (the
# orchestrator imports it at call time), so recovery, splice, fragment write and the
# final assembly all run for real.
# ---------------------------------------------------------------------------

_PAGE_ONE_PROSE = "Alpha prose: the first page states the estimate in plain words."
_PAGE_TWO_PROSE = "Beta prose: the second page states the estimate in plain words."


def _two_page_corrupt_math_pdf(path: Path) -> Path:
    doc = fitz.open()
    for prose in (_PAGE_ONE_PROSE, _PAGE_TWO_PROSE):
        page = doc.new_page()
        page.insert_text((72, 72), prose, fontsize=10)
        page.insert_text((72, 140), _EQ, fontsize=10)
    doc.save(path)
    doc.close()
    return path


def _process_two_pages(tmp_path: Path, replies: list[str]):
    from socr.core.config import EngineType, PipelineConfig
    from socr.core.providers import PROFILE_QWEN_LOCAL
    from socr.pipeline.orchestrator import UnifiedPipeline

    pdf = _two_page_corrupt_math_pdf(tmp_path / "two.pdf")
    out_dir = tmp_path / "out"
    config = PipelineConfig(
        agentic=True,
        native_first=True,
        recover_corrupt_math=True,
        judge_backend="heuristic",
        primary_engine=EngineType.DEEPSEEK,
        local_engine=EngineType.DEEPSEEK,
        enabled_engines=[],
        quiet=True,
        save_figures=False,
        tiered=False,
    )
    pipeline = UnifiedPipeline(config)
    pending = iter(replies)
    with (
        patch.object(
            UnifiedPipeline,
            "_available_engines_for_agentic",
            lambda self: [PROFILE_QWEN_LOCAL],
        ),
        patch.object(UnifiedPipeline, "_resolve_judge_model", lambda self: ""),
        patch.object(UnifiedPipeline, "_resolve_crop_vlm_model", lambda self, *a, **k: None),
        patch(
            "socr.math.recover.latex_for_image",
            side_effect=lambda png, **kwargs: next(pending),
        ) as reader,
    ):
        result = pipeline.process(pdf, out_dir)
    return result, out_dir, pdf, reader


def test_shipping_two_pages_guard_holds_and_valid_control_ships(tmp_path: Path):
    from ocr_output_contract import PAGE_MARKER_RE

    result, out_dir, pdf, reader = _process_two_pages(tmp_path, ["y=2x\n## Page 3", "P(A) = 1"])

    # Setup canary: the reader really ran once per page, with page 1 first.
    assert reader.call_count == 2

    doc_dir = out_dir / pdf.stem
    fragments = sorted((doc_dir / "pages").glob("*.md"))
    assert [f.name for f in fragments] == ["00001.md", "00002.md"]
    sidecars = {j.name: json.loads(j.read_text()) for j in (doc_dir / "pages").glob("*.json")}
    assert sorted(sidecars) == ["00001.json", "00002.json"]
    assert all(v["terminal"] is True for v in sidecars.values())
    # The offending page is never restamped SUCCESS over its unresolved region.
    assert sidecars["00001.json"]["status"] != "success"
    page_one = fragments[0].read_text()
    page_two = fragments[1].read_text()

    # Offending page: rejected candidate never ships; native prose and crop survive.
    assert "y=2x" not in page_one
    assert PAGE_MARKER_RE.search(page_one) is None
    assert _PAGE_ONE_PROSE in page_one
    assert "![Corrupt equation crop](equations/corrupt_math_p00001_r001.png)" in page_one
    assert "[corrupt equation unresolved" in page_one
    assert (doc_dir / "equations" / "corrupt_math_p00001_r001.png").is_file()

    # Valid-reader control: the same lane ran and shipped its candidate on page 2.
    assert _PAGE_TWO_PROSE in page_two
    assert "P(A) = 1" in page_two

    # Document-level: exactly the original two page boundaries, ownership intact.
    final_md = (doc_dir / f"{pdf.stem}.md").read_text()
    markers = list(PAGE_MARKER_RE.finditer(final_md))
    assert len(markers) == 2
    assert "y=2x" not in final_md
    assert final_md.index(_PAGE_ONE_PROSE) < markers[1].start() < final_md.index(_PAGE_TWO_PROSE)
    assert "P(A) = 1" in final_md[markers[1].start() :]
    assert result.markdown == final_md


def test_shared_ollama_vlm_client_preserves_prompts_payload_and_error_labels(
    tmp_path: Path, monkeypatch, caplog
):
    """W1-04: both math VLM callers share vlm_client transport while keeping distinct
    prompts, deadline labels, error log labels, and clean_latex normalization."""
    import logging
    import urllib.error
    import urllib.request

    from socr.math import equation_latex, vlm_client

    seen_payloads: list[dict] = []

    class _Resp:
        def __init__(self, text: str) -> None:
            self._text = text

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self) -> bytes:
            return json.dumps({"response": self._text}).encode()

    def _fake_urlopen(req, timeout=None):
        seen_payloads.append(json.loads(req.data.decode()))
        return _Resp("```latex\n$$x = 1$$\n```")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    crop = tmp_path / "eq.png"
    crop.write_bytes(b"png-crop")

    assert recover_module.latex_for_image(b"png-img", host="http://127.0.0.1:11434") == "x = 1"
    assert equation_latex.latex_for_crop(crop, host="http://127.0.0.1:11434") == "x = 1"

    assert len(seen_payloads) == 2
    assert seen_payloads[0]["prompt"] == recover_module.CORRUPT_MATH_PROMPT
    assert seen_payloads[1]["prompt"] == equation_latex.EQUATION_LATEX_PROMPT
    for payload in seen_payloads:
        assert payload["model"] == vlm_client.DEFAULT_MODEL
        assert payload["stream"] is False
        assert payload["keep_alive"] == "30m"
        assert payload["options"] == {"temperature": 0, "num_ctx": 8192}

    def _fail_urlopen(req, timeout=None):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)
    with caplog.at_level(logging.WARNING):
        assert recover_module.latex_for_image(b"png-img", host="http://127.0.0.1:11434") == ""
        assert equation_latex.latex_for_crop(crop, host="http://127.0.0.1:11434") == ""

    assert "math OCR call failed:" in caplog.text
    assert "equation LaTeX engine call failed:" in caplog.text


def test_dead_sidecar_header_deleted_and_unresolved_math_folded():
    from socr.math import accounting, equation_latex

    assert not hasattr(equation_latex, "EQUATION_SIDECAR_FAILED_HEADER")
    assert not hasattr(accounting, "_unresolved_math_detail")

    assert (
        accounting.unresolved_math_detail(
            has_unmapped_math_glyphs=False, evidence=None, text="", bullets_only=True
        )
        is None
    )
    bullet_detail = accounting.unresolved_math_detail(
        has_unmapped_math_glyphs=True, evidence=None, text="•", bullets_only=True
    )
    assert bullet_detail is not None
    assert bullet_detail.bullets_only is True
    assert "bullet or dingbat" in bullet_detail.detail


def test_latex_for_crop_and_latex_for_image_monkeypatch_seams_stay_live(tmp_path: Path):
    from socr.math import equation_latex

    crop = tmp_path / "c.png"
    crop.write_bytes(b"png")

    with patch("socr.math.equation_latex.latex_for_crop", return_value="a = b") as mock_crop:
        res = equation_latex.process_equation_region(0, 1, str(crop), "a = b")
    mock_crop.assert_called_once()
    assert res.validation_ok is True
    assert res.raw_latex == "a = b"

    # Injected ocr callback on latex_for_crop bypasses vlm_client transport
    called_ocr: list[bytes] = []
    assert (
        equation_latex.latex_for_crop(
            crop,
            ocr=lambda png, **kw: called_ocr.append(png) or "c = d",
        )
        == "c = d"
    )
    assert called_ocr == [b"png"]
