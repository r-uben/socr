from __future__ import annotations

import os
from pathlib import Path
import re
from types import SimpleNamespace

import fitz
import pytest

from socr.core.native_decimal_repair import (
    NativePageProjection,
    _repair_line,
    _native_projection,
    _reorder_columns,
    _sentence_dot_gaps,
    native_decimal_candidates,
    native_page_text,
)
from socr.core.native_paragraphs import (
    _Frag,
    _printed_lines,
    _segment,
    native_vocabulary,
    page_paragraphs,
    reflow_native_prose,
)
from socr.core.born_digital import BornDigitalDetector

PDF_DIR = Path(
    os.environ.get("SOCR_FED_PDF_DIR", "/Volumes/Main/Library/Databases/socr/inputs/fed/pdfs")
)


def _chars(text, widths):
    x = 0.0
    out = []
    for char, width in zip(text, widths, strict=True):
        out.append({"c": char, "bbox": (x, 0.0, x + width, 10.0)})
        x += width
    return out


def _line(chars):
    return {
        "dir": (1.0, 0.0),
        "spans": [{"chars": chars, "font": "test", "size": 10.0, "origin": (0.0, 10.0)}],
    }


def _legacy_page_paragraphs(page):
    from socr.core.born_digital import (
        _median_word_space_width,
        block_is_page_furniture,
        clean_native_text,
        dominant_text_direction,
    )

    blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT).get("blocks", [])
    dominant = dominant_text_direction(blocks)
    frags = []
    block_idx = -1
    for block in blocks:
        if block.get("type", 0) != 0 or block_is_page_furniture(block, dominant):
            continue
        block_idx += 1
        for line in block.get("lines", []):
            spans = [span for span in line["spans"] if span["text"].strip()]
            if not spans:
                continue
            main = max(spans, key=lambda span: len(span["text"]))
            text = clean_native_text("".join(span["text"] for span in line["spans"]))[0].strip()
            if text:
                x0, _y0, x1, _y1 = line["bbox"]
                frags.append(
                    _Frag(
                        block=block_idx,
                        x0=float(x0),
                        x1=float(x1),
                        base=float(main["origin"][1]),
                        size=float(main["size"]),
                        font=str(main.get("font", "")),
                        text=text,
                    )
                )
    word_space = _median_word_space_width(page.get_text("words"))
    if not frags or not word_space or word_space <= 0:
        return ()
    return _segment(_printed_lines(frags), word_space)


def test_post_dot_synthetic_space_is_removed():
    chars = _chars("4. 1", [6.0, 0.0, 2.8, 6.0])
    inhibited = _chars("4.1", [6.0, 0.0, 6.0])
    witness_chars = _chars("t. C", [6.0, 0.0, 2.8, 6.0])
    for index in (2, 3):
        box = witness_chars[index]["bbox"]
        witness_chars[index]["bbox"] = (box[0] + 3.2, box[1], box[2] + 3.2, box[3])
    witness = _line(witness_chars)
    sentence_gaps = _sentence_dot_gaps([{"type": 0, "lines": [witness]}])
    assert _repair_line(_line(chars), _line(inhibited), 2.8, sentence_gaps) == "4.1"


def test_pre_dot_space_uses_exact_space_advance():
    chars = _chars("1 .3", [6.0, 2.8, 0.0, 6.0])
    assert _repair_line(_line(chars), _line(chars), 2.8) == "1.3"


def test_sentence_reference_period_is_not_joined_even_if_inhibition_removes_space():
    text = "Refer to Exhibit 3. 2 percent of respondents agreed."
    chars = _chars(text, [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in text])
    inhibited = _chars(
        text.replace("3. 2", "3.2"),
        [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in text.replace("3. 2", "3.2")],
    )
    assert _repair_line(_line(chars), _line(inhibited), 2.8) == text


def test_saved_zero_width_tj_sentence_gaps_are_not_joined():
    source = PDF_DIR / "fed-meetings-2026-2026-07-2026-07-10-monetary-policy-report.pdf"
    if not source.exists():
        pytest.skip("Fed source PDFs are not mounted")
    doc = fitz.open(source)
    page = doc[8]
    font = next(
        item[4] for item in page.get_fonts(full=True) if "FranklinGothicLTPro-Bk" in item[3]
    )
    page.add_redact_annot(page.rect, fill=False)
    page.apply_redactions(images=0, graphics=0)
    phrases = [
        "Turn to page 3.2 percent of respondents agreed.",
        "The count was 3.2 percent of respondents agreed.",
    ]
    for baseline, phrase in zip((50, 80), phrases, strict=True):
        page.insert_text((50, baseline), phrase, fontname=font, fontsize=10)
    # A TJ adjustment of -278 at 10pt creates the exact 2.78pt post-dot gap.
    # The embedded source font has a zero-width period glyph in MuPDF's rawdict.
    for xref, phrase in zip(page.get_contents()[-2:], phrases, strict=True):
        stream = doc.xref_stream(xref).decode()
        encoded = phrase.encode("cp1252").hex()
        decimal = encoded.index("332e32")
        adjusted = encoded[:decimal] + "33> 300 <2e> -278 <32" + encoded[decimal + 6 :]
        doc.update_stream(xref, stream.replace(f"<{encoded}>", f"<{adjusted}>").encode())
    reopened = fitz.open(stream=doc.tobytes(), filetype="pdf")
    page = reopened[8]
    original_get_text = page.get_text

    class ZeroWidthTJPage:
        def get_text(self, kind, *args, **kwargs):
            result = original_get_text(kind, *args, **kwargs)
            if kind == "text":
                return result.replace("3 . 2", "3. 2").replace("agreed .", "agreed.")
            if kind != "rawdict":
                return result
            for block in result.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        chars = span.get("chars", [])
                        if "3" not in "".join(char.get("c", "") for char in chars):
                            continue
                        before_dot = None
                        for index, char in enumerate(chars):
                            if char.get("c") != "3":
                                continue
                            cursor = index + 1
                            while cursor < len(chars) and chars[cursor].get("c") == " ":
                                cursor += 1
                            if cursor < len(chars) and chars[cursor].get("c") == ".":
                                before_dot = chars[index + 1 : cursor]
                                break
                        if before_dot:
                            span["chars"] = [char for char in chars if char not in before_dot]
                        if kwargs.get("flags", 0) & fitz.TEXT_INHIBIT_SPACES:
                            continue
            return result

    proxy = ZeroWidthTJPage()
    raw = proxy.get_text("rawdict")
    for phrase in (
        "Turn to page 3. 2 percent of respondents agreed.",
        "The count was 3. 2 percent of respondents agreed.",
    ):
        line = next(
            line
            for block in raw["blocks"]
            for line in block.get("lines", [])
            if phrase.split(" percent")[0]
            in "".join(char.get("c", "") for span in line["spans"] for char in span["chars"])
        )
        chars = [char for span in line["spans"] for char in span["chars"]]
        dot_index = next(index for index, char in enumerate(chars) if char.get("c") == ".")
        left, dot, space, right = chars[dot_index - 1 : dot_index + 3]
        assert dot["bbox"][0] == dot["bbox"][2]
        assert space.get("synthetic") is True
        assert space["bbox"][2] - space["bbox"][0] == pytest.approx(2.78, abs=0.02)
        assert right["bbox"][0] - left["bbox"][2] == pytest.approx(2.78, abs=0.02)
    projected = native_page_text(proxy)
    assert "Turn to page 3. 2 percent of respondents agreed." in projected
    assert "The count was 3. 2 percent of respondents agreed." in projected
    assert "3.2" not in projected


def test_wide_typeset_sentence_gap_is_not_joined():
    text = "Result 3. 2 percent"
    chars = _chars(text, [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in text])
    dot_index = text.index(".")
    right_digit = dot_index + 2
    old = chars[right_digit]["bbox"]
    chars[right_digit]["bbox"] = (old[0] + 2.7, old[1], old[2] + 2.7, old[3])
    inhibited_text = text.replace("3. 2", "3.2")
    inhibited = _chars(
        inhibited_text,
        [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in inhibited_text],
    )
    assert _repair_line(_line(chars), _line(inhibited), 2.8) == text


@pytest.mark.parametrize(
    "value",
    [
        "in 2024. 1 percent",
        "rose 4 percent. Core",
        "1. First",
        "2. Second",
        "https://example.org/4.1",
        "doi:10.1234/4.1",
    ],
)
def test_non_decimal_text_is_not_repaired(value):
    chars = _chars(value, [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in value])
    assert _repair_line(_line(chars), _line(chars), 2.8) == value


def test_sentence_period_is_not_an_unresolved_decimal_candidate(monkeypatch):
    import socr.core.native_decimal_repair as repair_module

    chars = _chars(
        "rose 4 percent. Core",
        [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in "rose 4 percent. Core"],
    )
    monkeypatch.setattr(
        repair_module,
        "_raw_lines",
        lambda _page, _fitz: [{"type": 0, "lines": [_line(chars)]}],
    )
    assert native_decimal_candidates(object()) == ()


def test_one_repair_does_not_hide_an_unresolved_occurrence(monkeypatch):
    import socr.core.native_decimal_repair as repair_module

    text = "1 .3 then 3. 2"
    chars = _chars(text, [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in text])
    second_digit = text.rindex("2")
    box = chars[second_digit]["bbox"]
    chars[second_digit]["bbox"] = (box[0] + 3.0, box[1], box[2] + 3.0, box[3])
    inhibited_text = text.replace("3. 2", "3.2")
    inhibited_chars = _chars(
        inhibited_text,
        [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in inhibited_text],
    )
    raw_blocks = [{"type": 0, "lines": [_line(chars)]}]
    inhibited_blocks = [{"type": 0, "lines": [_line(inhibited_chars)]}]

    class Page:
        def get_text(self, _kind, flags=None):
            return (
                {"blocks": inhibited_blocks}
                if flags & fitz.TEXT_INHIBIT_SPACES
                else {"blocks": raw_blocks}
            )

    monkeypatch.setattr(repair_module, "_raw_lines", lambda _page, _fitz: raw_blocks)
    assert native_decimal_candidates(Page()) == (text,)


def test_excluded_year_sentence_is_not_reported_as_unresolved(monkeypatch):
    import socr.core.native_decimal_repair as repair_module

    text = "2024. 1 percent"
    chars = _chars(text, [2.8 if c == " " else (0.0 if c == "." else 6.0) for c in text])
    raw_blocks = [{"type": 0, "lines": [_line(chars)]}]

    class Page:
        def get_text(self, _kind, flags=None):
            return {"blocks": raw_blocks}

    monkeypatch.setattr(repair_module, "_raw_lines", lambda _page, _fitz: raw_blocks)
    assert native_decimal_candidates(Page()) == ()


def test_multiple_unresolved_dots_report_the_line_once(monkeypatch):
    import socr.core.native_decimal_repair as repair_module

    text = "3 .2 and 4 .5"
    chars = _chars(text, [2.8 if char == " " else (0.0 if char == "." else 6.0) for char in text])
    for dot_index, char in enumerate(chars):
        if char["c"] == ".":
            right_digit = chars[dot_index + 1]
            box = right_digit["bbox"]
            right_digit["bbox"] = (box[0] + 3.0, box[1], box[2] + 3.0, box[3])
    raw_blocks = [{"type": 0, "lines": [_line(chars)]}]

    class Page:
        def get_text(self, _kind, flags=None):
            return {"blocks": raw_blocks}

    monkeypatch.setattr(repair_module, "_raw_lines", lambda _page, _fitz: raw_blocks)
    assert native_decimal_candidates(Page()) == (text,)


def test_separate_table_cell_gap_is_not_repaired():
    chars = _chars("4. 1", [6.0, 0.0, 2.8, 6.0])
    chars[-1]["bbox"] = (20.0, 0.0, 26.0, 10.0)
    assert _repair_line(_line(chars), _line(chars), 2.8) == "4. 1"


def test_reversed_two_columns_reorder_without_interleaving(monkeypatch):
    import socr.tables.column_gutter as gutter_module

    monkeypatch.setattr(gutter_module, "detect_column_gutter", lambda _words: 300.0)
    page = SimpleNamespace(
        rect=SimpleNamespace(height=800.0, width=600.0),
        get_text=lambda _kind: [],
        find_tables=lambda: SimpleNamespace(tables=[]),
    )
    right = [
        (
            f"right prose line {i}",
            (320.0, 100.0 + i * 10, 500.0, 110.0 + i * 10),
            1,
            10.0,
            "Body",
            110.0 + i * 10,
        )
        for i in range(3)
    ]
    left = [
        (
            f"left prose line {i}",
            (80.0, 105.0 + i * 10, 260.0, 115.0 + i * 10),
            2,
            10.0,
            "Body",
            115.0 + i * 10,
        )
        for i in range(3)
    ]
    ordered = _reorder_columns(right + left, page)
    assert [entry[0] for entry in ordered] == [entry[0] for entry in left + right]


def test_already_ordered_two_columns_are_byte_identical(monkeypatch):
    import socr.tables.column_gutter as gutter_module

    monkeypatch.setattr(gutter_module, "detect_column_gutter", lambda _words: 300.0)
    page = SimpleNamespace(
        rect=SimpleNamespace(height=800.0, width=600.0),
        get_text=lambda _kind: [],
        find_tables=lambda: SimpleNamespace(tables=[]),
    )
    left = [
        (
            f"left prose line {i}",
            (80.0, 100.0 + i * 10, 260.0, 110.0 + i * 10),
            0,
            10.0,
            "Body",
            110.0 + i * 10,
        )
        for i in range(3)
    ]
    right = [
        (
            f"right prose line {i}",
            (320.0, 105.0 + i * 10, 500.0, 115.0 + i * 10),
            1,
            10.0,
            "Body",
            115.0 + i * 10,
        )
        for i in range(3)
    ]
    original = left + right
    assert _reorder_columns(original, page) is original


def test_right_aligned_date_above_ordered_columns_does_not_trigger_reorder(monkeypatch):
    import socr.tables.column_gutter as gutter_module

    monkeypatch.setattr(gutter_module, "detect_column_gutter", lambda _words: 300.0)
    page = SimpleNamespace(
        rect=SimpleNamespace(height=800.0, width=600.0),
        get_text=lambda _kind: [],
        find_tables=lambda: SimpleNamespace(tables=[]),
    )
    date = ("October 29, 2008", (450.0, 30.0, 560.0, 42.0), 0, 10.0, "Body", 42.0)
    left = [
        (
            f"left prose line {i}",
            (80.0, 100.0 + i * 10, 260.0, 110.0 + i * 10),
            1,
            10.0,
            "Body",
            110.0 + i * 10,
        )
        for i in range(3)
    ]
    right = [
        (
            f"right prose line {i}",
            (320.0, 105.0 + i * 10, 500.0, 115.0 + i * 10),
            2,
            10.0,
            "Body",
            115.0 + i * 10,
        )
        for i in range(3)
    ]
    original = [date, *left, *right]
    assert _reorder_columns(original, page) is original


def test_reversed_outer_margin_lines_remain_column_major(monkeypatch):
    import socr.tables.column_gutter as gutter_module

    monkeypatch.setattr(gutter_module, "detect_column_gutter", lambda _words: 300.0)
    page = SimpleNamespace(
        rect=SimpleNamespace(height=800.0, width=600.0),
        get_text=lambda _kind: [],
        find_tables=lambda: SimpleNamespace(tables=[]),
    )
    right = [
        (
            f"R{i} right prose line",
            (320.0, 10.0 + i * 150, 520.0, 20.0 + i * 150),
            0,
            10.0,
            "Body",
            20.0 + i * 150,
        )
        for i in range(6)
    ]
    left = [
        (
            f"L{i} left prose line",
            (80.0, 15.0 + i * 150, 260.0, 25.0 + i * 150),
            1,
            10.0,
            "Body",
            25.0 + i * 150,
        )
        for i in range(6)
    ]
    result = _reorder_columns(right + left, page)
    labels = [entry[0].split()[0] for entry in result]
    assert labels == [*(f"L{i}" for i in range(6)), *(f"R{i}" for i in range(6))]


def test_short_numeric_lines_stay_mid_column_after_reorder(monkeypatch):
    import socr.tables.column_gutter as gutter_module

    monkeypatch.setattr(gutter_module, "detect_column_gutter", lambda _words: 300.0)
    page = SimpleNamespace(
        rect=SimpleNamespace(height=800.0, width=600.0),
        get_text=lambda _kind: [],
        find_tables=lambda: SimpleNamespace(tables=[]),
    )

    def line(label, x0, x1, y, prose=True):
        text = f"{label} prose line text" if prose else label
        return (text, (x0, y, x1, y + 10), 0, 10.0, "Body", y + 10)

    right = [
        line("R0", 320, 520, 100),
        line("R1", 320, 520, 120),
        line("4.7%", 320, 360, 140, prose=False),
        line("R2", 320, 520, 160),
        line("R3", 320, 520, 180),
    ]
    left = [
        line("L0", 80, 260, 105),
        line("L1", 80, 260, 125),
        line("1.3%", 80, 120, 145, prose=False),
        line("L2", 80, 260, 165),
        line("L3", 80, 260, 185),
    ]
    assert [entry[0] for entry in _reorder_columns(right + left, page)] == [
        "L0 prose line text",
        "L1 prose line text",
        "1.3%",
        "L2 prose line text",
        "L3 prose line text",
        "R0 prose line text",
        "R1 prose line text",
        "4.7%",
        "R2 prose line text",
        "R3 prose line text",
    ]


def test_line_crossing_gutter_is_a_barrier(monkeypatch):
    import socr.tables.column_gutter as gutter_module

    monkeypatch.setattr(gutter_module, "detect_column_gutter", lambda _words: 300.0)
    page = SimpleNamespace(
        rect=SimpleNamespace(height=800.0, width=600.0),
        get_text=lambda _kind: [],
        find_tables=lambda: SimpleNamespace(tables=[]),
    )
    right = [
        (
            f"right prose line {i}",
            (320.0, 100.0 + i * 10, 500.0, 110.0 + i * 10),
            0,
            10.0,
            "Body",
            110.0 + i * 10,
        )
        for i in range(3)
    ]
    left = [
        (
            f"left prose line {i}",
            (80.0, 105.0 + i * 10, 260.0, 115.0 + i * 10),
            1,
            10.0,
            "Body",
            115.0 + i * 10,
        )
        for i in range(3)
    ]
    crossing = ("narrow crossing barrier", (295.0, 120.0, 305.0, 130.0), 2, 10.0, "Body", 130.0)
    original = right + left[:1] + [crossing] + left[1:]
    assert _reorder_columns(original, page) is original


def test_repaired_pdf_projection_is_noop_for_unaffected_text():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "single column prose")
    original = page.get_text("text")
    assert native_page_text(page) == original


def test_clean_page_with_whitespace_only_line_is_byte_identical():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "first")
    page.insert_text((50, 80), " ")
    page.insert_text((50, 110), "last")
    original = page.get_text("text")
    assert " \n" in original
    assert native_page_text(page) == original
    assert page_paragraphs(page) == _legacy_page_paragraphs(page)


def test_clean_page_skips_inhibited_read_and_table_detection():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "clean native prose")

    class CountingPage:
        rect = page.rect

        def __init__(self):
            self.text_calls = []
            self.table_calls = 0

        def get_text(self, kind, *, flags=None):
            self.text_calls.append((kind, flags))
            return page.get_text(kind, flags=flags) if flags is not None else page.get_text(kind)

        def get_links(self):
            return []

        def find_tables(self):
            self.table_calls += 1
            return SimpleNamespace(tables=[])

    counted = CountingPage()
    assert native_page_text(counted) == page.get_text("text")
    assert not any(
        kind == "rawdict" and flags is not None and flags & fitz.TEXT_INHIBIT_SPACES
        for kind, flags in counted.text_calls
    )
    assert counted.table_calls == 0


def test_projection_ignores_trailing_whitespace_spans_for_main_font():
    text = "Domestic Nonfinancial Developments"
    x = 0.0
    chars = []
    for char in text:
        chars.append({"c": char, "bbox": (x, 0.0, x + 6.0, 12.0)})
        x += 6.0
    spans = [
        {
            "chars": chars,
            "text": text,
            "font": "Body",
            "size": 12.0,
            "origin": (0.0, 12.0),
        }
    ]
    for index in range(25):
        spans.append(
            {
                "chars": [{"c": " ", "bbox": (x, 0.0, x + 1.0, 4.0)}],
                "text": " ",
                "font": f"Space-{index}",
                "size": 4.0 + index / 10,
                "origin": (x, 20.0),
            }
        )
        x += 1.0
    blocks = [
        {"type": 0, "lines": [{"spans": spans, "bbox": (0.0, 0.0, x, 20.0), "dir": (1.0, 0.0)}]}
    ]

    class Page:
        rect = SimpleNamespace(height=800.0, width=600.0)

        def get_text(self, _kind, flags=None):
            return {"blocks": blocks}

        def get_links(self):
            return []

    projection = _native_projection(Page(), fitz)
    assert projection.lines[0][0] == text + " " * 25
    assert projection.lines[0][3:6] == (12.0, "Body", 12.0)


def test_real_greenbook_page_4_keeps_heading_through_reflow():
    path = Path(
        "/Volumes/Main/Library/Databases/socr/inputs/fed/pdfs/fed-meetings-2008-2008-10-2008-10-29-greenbook-part2.pdf"
    )
    if not path.exists():
        pytest.skip("Greenbook source PDF is not mounted")
    with fitz.open(path) as doc:
        page = doc[3]
        text = native_page_text(page)
        paragraphs = page_paragraphs(page)
        result = reflow_native_prose(text, paragraphs, native_vocabulary([text]))
        assert "Domestic Nonfinancial Developments" in result


@pytest.mark.parametrize(
    ("filename", "page_index", "good", "bad"),
    [
        (
            "fed-meetings-2024-2024-07-2024-07-01-monetary-policy-report-4da09902.pdf",
            52,
            ("$7.3 trillion", "$1.7 trillion"),
            ("7 .3", "1 .7"),
        ),
        (
            "fed-meetings-2026-2026-07-2026-07-10-monetary-policy-report.pdf",
            13,
            ("2.4 percent", "1.8 percent"),
            ("2. 4", "1. 8"),
        ),
    ],
)
def test_assessment_repairs_structured_prose(filename, page_index, good, bad):
    path = PDF_DIR / filename
    if not path.exists():
        pytest.skip("Fed source PDFs are not mounted")
    with fitz.open(path) as doc:
        assessment = BornDigitalDetector()._assess_page(doc[page_index], page_index + 1)
    assert assessment.has_tables
    for value in good:
        assert value in assessment.native_text
    for value in bad:
        assert value not in assessment.native_text


def test_assessment_reads_rawdict_once(monkeypatch):
    original = fitz.Page.get_text
    rawdict_calls = 0

    def counted(page, option=None, *args, **kwargs):
        nonlocal rawdict_calls
        if option == "rawdict":
            rawdict_calls += 1
        return original(page, option, *args, **kwargs)

    monkeypatch.setattr(fitz.Page, "get_text", counted)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "A short clean native text sample.")
    BornDigitalDetector()._assess_page(page, 1)
    assert rawdict_calls <= 1


def test_assessment_year_sentence_calls_raw_lines_at_most_once(monkeypatch):
    import socr.core.native_decimal_repair as repair_module

    original = repair_module._raw_lines
    calls = 0

    def counted(page, module):
        nonlocal calls
        calls += 1
        return original(page, module)

    monkeypatch.setattr(repair_module, "_raw_lines", counted)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "A dated sentence: 2024. 1 percent remains the same.")
    BornDigitalDetector()._assess_page(page, 1)
    assert calls <= 1


def test_projection_cache_refreshes_for_table_hint_and_page_identity(monkeypatch):
    import socr.core.born_digital as born_digital_module

    calls = []

    def build(page, *, has_tables=None):
        projection = NativePageProjection([], False, {}, False)
        calls.append((page, has_tables, projection))
        return projection

    monkeypatch.setattr(born_digital_module, "native_page_projection", build)
    detector = BornDigitalDetector()
    first_page = SimpleNamespace()
    first = detector._native_projection_for(first_page, has_tables=False)
    second = detector._native_projection_for(first_page, has_tables=True)
    next_page = SimpleNamespace()
    third = detector._native_projection_for(next_page, has_tables=True)

    assert first is not second
    assert second is not third
    assert [(page, hint) for page, hint, _projection in calls] == [
        (first_page, False),
        (first_page, True),
        (next_page, True),
    ]
    assert detector._native_projection_page_ref is next_page


def test_assessment_falls_back_to_source_text_when_projection_fails(monkeypatch):
    import socr.core.born_digital as born_digital_module

    def fail_projection(_page, *, has_tables=None):
        raise RuntimeError("projection unavailable")

    monkeypatch.setattr(born_digital_module, "native_page_projection", fail_projection)
    doc = fitz.open()
    page = doc.new_page()
    source_text = "Source text survives projection failure with enough words to clear the native text minimum."
    page.insert_text((50, 50), source_text)
    detector = BornDigitalDetector()

    assessment = detector._assess_page(page, 1)

    assert source_text in assessment.native_text
    assert detector._native_projection_page_ref is None
    assert detector._native_projection_this_page is None


def test_linked_2024_page_keeps_reordered_text_and_uri():
    path = PDF_DIR / "fed-meetings-2024-2024-07-2024-07-01-monetary-policy-report-4da09902.pdf"
    if not path.exists():
        pytest.skip("Fed source PDFs are not mounted")
    uri = "https://example.org/projection"
    with fitz.open(path) as doc:
        page = doc[73]
        rect = page.search_for("The economic projections")[0]
        page.insert_link({"kind": fitz.LINK_URI, "from": rect, "uri": uri})
        linked_doc = fitz.open(stream=doc.tobytes(), filetype="pdf")
        text = BornDigitalDetector().extract_structured(linked_doc[73])
    assert text.index("Forecast Uncertainty") < text.index("The economic projections")
    assert text.index("the numbers") < text.index("reported in table")
    assert f"]({uri})" in text


def test_real_2024_projection_repairs_and_orders_page_74():
    path = PDF_DIR / "fed-meetings-2024-2024-07-2024-07-01-monetary-policy-report-4da09902.pdf"
    if not path.exists():
        pytest.skip("Fed source PDFs are not mounted")
    with fitz.open(path) as doc:
        page = doc[73]
        text = native_page_text(page)
        positions = [
            text.index(term)
            for term in (
                "Forecast Uncertainty",
                "The economic projections",
                "the numbers",
                "reported in table",
                "(continued)",
            )
        ]
        assert positions == sorted(positions)
        normalized = re.sub(r"\s+", " ", text)
        for number in (
            "1.3 to 4.7",
            "1.1 to 4.9",
            "0.8 to 5.2",
            "1.0 to 3.0",
            "0.3 to 3.7",
            "0.6 to 3.4",
        ):
            assert number in normalized
        assert "1 .3" not in text and "4 .7" not in text
        assert "(continued)" in text
        paragraphs = page_paragraphs(page)
        assert paragraphs
        reflowed = reflow_native_prose(text, paragraphs, native_vocabulary([text]))
        assert reflowed
        assert reflowed.index("Forecast Uncertainty") < reflowed.index("The economic projections")
        assert reflowed.index("the numbers") < reflowed.index("reported in table")
        assert "1.3 to 4.7" in re.sub(r"\s+", " ", reflowed)


def _tiny_png():
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 4, 4), False)
    pixmap.clear_with(255)
    return pixmap.tobytes("png")


def test_inserted_image_keeps_2024_p53_decimal_repairs():
    path = PDF_DIR / "fed-meetings-2024-2024-07-2024-07-01-monetary-policy-report-4da09902.pdf"
    if not path.exists():
        pytest.skip("Fed source PDFs are not mounted")
    with fitz.open(path) as doc:
        doc[52].insert_image(fitz.Rect(2, 2, 6, 6), stream=_tiny_png())
        reopened = fitz.open(stream=doc.tobytes(), filetype="pdf")
        assessment = BornDigitalDetector()._assess_page(reopened[52], 53)
    assert "$7.3 trillion" in assessment.native_text
    assert "$1.7 trillion" in assessment.native_text


def test_inserted_image_keeps_2024_p74_body_order_and_decimals():
    path = PDF_DIR / "fed-meetings-2024-2024-07-2024-07-01-monetary-policy-report-4da09902.pdf"
    if not path.exists():
        pytest.skip("Fed source PDFs are not mounted")
    with fitz.open(path) as doc:
        doc[73].insert_image(fitz.Rect(2, 2, 6, 6), stream=_tiny_png())
        reopened = fitz.open(stream=doc.tobytes(), filetype="pdf")
        text = BornDigitalDetector().extract_structured(reopened[73])
    assert text.index("Forecast Uncertainty") < text.index("The economic projections")
    assert text.index("the numbers") < text.index("reported in table")
    assert "1.3 to 4.7" in re.sub(r"\s+", " ", text)
    assert "The economic projections" in text and "(continued)" in text


def test_real_2026_page_69_repairs_every_decimal_occurrence():
    path = PDF_DIR / "fed-meetings-2026-2026-07-2026-07-10-monetary-policy-report.pdf"
    if not path.exists():
        pytest.skip("Fed source PDFs are not mounted")
    with fitz.open(path) as doc:
        page = doc[68]
        text = re.sub(r"\s+", " ", native_page_text(page))
        for number in ("1.3 to 4.7", "1.2 to 4.8", "1.0 to 3.0", "0.4 to 3.6", "0.6 to 3.4"):
            assert number in text
        assert native_decimal_candidates(page) == ()


@pytest.mark.parametrize(
    ("filename", "pages", "numbers"),
    [
        (
            "fed-meetings-2026-2026-07-2026-07-10-monetary-policy-report.pdf",
            (8, 9, 68, 39),
            ("4.1", "3.4", "4.2", "2.1", "1.3", "4.7"),
        ),
        (
            "fed-meetings-2020-2020-05-2020-05-15-financial-stability-report.pdf",
            (12,),
            ("14.7 percent",),
        ),
    ],
)
def test_real_decimal_pages(filename, pages, numbers):
    path = PDF_DIR / filename
    if not path.exists():
        pytest.skip("Fed source PDFs are not mounted")
    with fitz.open(path) as doc:
        text = "\n".join(native_page_text(doc[index]) for index in pages)
    for number in numbers:
        assert number in text
