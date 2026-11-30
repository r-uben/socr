"""Detached numeric signs must be found across PDF text blocks."""

import os
from pathlib import Path

import fitz
import pytest

from socr.core.native_numeric_defects import (
    NativeNumericDefect,
    NativeNumericDefectReport,
    detect_detached_sign_defects,
    detect_native_numeric_defects,
    has_unresolved_native_numeric_defect,
)


class TextPage:
    def __init__(self, spans):
        self.spans = spans

    def get_text(self, mode):
        assert mode == "rawdict"
        return {
            "blocks": [
                {
                    "lines": [
                        {
                            "dir": (1, 0),
                            "spans": [
                                {
                                    "size": 10,
                                    "ascender": 0.8,
                                    "descender": -0.4,
                                    "chars": [
                                        {
                                            "c": char,
                                            "bbox": (
                                                x0 + (x1 - x0) * index / len(text),
                                                92,
                                                x0 + (x1 - x0) * (index + 1) / len(text),
                                                104,
                                            ),
                                            "origin": (
                                                x0 + (x1 - x0) * index / len(text),
                                                100,
                                            ),
                                        }
                                        for index, char in enumerate(text)
                                    ],
                                }
                            ],
                        }
                    ]
                }
                for text, x0, x1 in self.spans
            ]
        }


@pytest.mark.parametrize("sign", ["-", "‐", "–", "−"])
@pytest.mark.parametrize("number", [".5", "1.4"])
def test_unary_sign_cross_block(sign, number):
    defects = detect_detached_sign_defects(TextPage([(number, 105, 115), (sign, 100, 105)]))
    assert [d.code for d in defects] == ["detached_sign_unary"]


def test_range_and_negative_controls():
    assert (
        detect_detached_sign_defects(
            TextPage([("1947", 80, 100), ("-", 100, 105), ("1954", 105, 125)])
        )[0].code
        == "detached_sign_range"
    )
    for spans in [
        [("-0.5", 100, 120)],
        [("-", 100, 105)],
        [("-", 100, 105), ("Item", 106, 125)],
        [("private-sector", 100, 160)],
    ]:
        assert not detect_detached_sign_defects(TextPage(spans))


def test_pymupdf_detached_sign():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((105, 100), ".5", fontsize=10)
    page.insert_text((102.22, 100), "-", fontsize=10)
    assert [d.code for d in detect_detached_sign_defects(page)] == ["detached_sign_unary"]


def test_rotated_detached_sign_and_split_decimal():
    doc = fitz.open()
    page = doc.new_page()
    point = fitz.Point(200, 200)
    transform = (point, fitz.Matrix(45))
    page.insert_text((105, 100), ".", fontsize=10, morph=transform)
    page.insert_text((107.78, 100), "5", fontname="hebo", fontsize=10, morph=transform)
    page.insert_text((102.22, 100), "-", fontsize=10, morph=transform)
    assert [d.detail for d in detect_detached_sign_defects(page)] == ["Detached '-' before '.5'"]


def test_contact_rules_for_labels_cells_bullets_and_prefixes():
    for left in ["Change:", "(", "[", "$", "€", "£", ",", ":", ";"]:
        gap = 3 if left == "Change:" else 0
        spans = [(left, 60, 100 - gap), ("-", 100, 105), (".5", 105, 115)]
        assert detect_detached_sign_defects(TextPage(spans))[0].code == "detached_sign_unary"
    assert (
        detect_detached_sign_defects(TextPage([("x", 95, 100), ("-", 100, 105), ("1", 105, 110)]))[
            0
        ].code
        == "detached_sign_ambiguous"
    )
    for value in ["1", "1."]:
        assert not detect_detached_sign_defects(TextPage([("-", 100, 105), (value, 109, 119)]))


def test_multiple_signs_on_one_spaced_line():
    signs = TextPage([("‐ ‐ ‐ ‐", 100, 135)]).get_text("rawdict")["blocks"][0]
    numbers = TextPage([(str(n), x + 5, x + 10) for n, x in enumerate((100, 110, 120, 130), 1)])

    class Page:
        def get_text(self, mode):
            return {"blocks": numbers.get_text(mode)["blocks"] + [signs]}

    assert len(detect_detached_sign_defects(Page())) == 4


def test_report_and_scan_failure():
    defect = NativeNumericDefect("example", "unresolved", "p1", "detail")
    report = NativeNumericDefectReport((defect,))
    assert NativeNumericDefectReport.from_dicts(report.to_dicts()) == report
    assert report.has_unresolved and report.codes == ("example",)
    assert has_unresolved_native_numeric_defect({"native_numeric_defects": report.to_dicts()})
    assert has_unresolved_native_numeric_defect({"native_numeric_defect_scan_failed": True})
    assert detect_native_numeric_defects(None).scan_failed


REAL_PDF = (
    Path(os.environ.get("SOCR_FED_PDF_DIR", "/Volumes/Main/Library/Databases/socr/inputs/fed/pdfs"))
    / "fed-meetings-2015-2015-06-2015-06-17-tealbook-parta.pdf"
)


@pytest.mark.skipif(not REAL_PDF.exists(), reason="real PDF unavailable")
def test_real_pdf_page_13_and_clean_cover():
    with fitz.open(REAL_PDF) as doc:
        report = detect_native_numeric_defects(doc[12])
        assert not report.scan_failed
        assert [d.detail for d in report.defects] == [
            "Detached '‐' before '.5'",
            "Detached '‐' before '.8'",
            "Detached '‐' before '.2'",
            "Detached '‐' before '.2'",
            "Detached '‐' before '.2'",
            "Detached '‐' before '1.4'",
        ]
        assert not detect_native_numeric_defects(doc[0]).has_unresolved


@pytest.mark.parametrize(
    ("date", "page", "endpoints"),
    [
        ("2015-06-17", 41, ("83", "70")),
        ("2015-06-17", 77, ("19",)),
        ("2015-06-17", 84, ("1954", "41")),
        ("2015-10-28", 84, ("1954", "41")),
        ("2016-06-15", 86, ("1954", "41")),
    ],
)
def test_real_ranges(date, page, endpoints):
    paths = list(REAL_PDF.parent.glob(f"*{date}-tealbook-parta.pdf"))
    if not paths:
        pytest.skip("real PDF unavailable")
    with fitz.open(paths[0]) as doc:
        defects = detect_detached_sign_defects(doc[page - 1])
    ranges = [d for d in defects if d.code == "detached_sign_range"]
    assert all(any(f"before '{endpoint}" in d.detail for d in ranges) for endpoint in endpoints)
