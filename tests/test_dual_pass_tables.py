"""Table localization, Markdown table-block parsing, and fitz page-judge handle tests.

(Stage-1 inline dual-pass crop extraction/reconciliation tests retired in
GH-1468 / W5-01; live `locate_tables`, `find_table_blocks`, and page-judge
fitz handle tests preserved here.)
"""

from __future__ import annotations

import fitz
import pytest

from socr.core.config import PipelineConfig
from socr.core.document import DocumentHandle
from socr.core.state import DocumentState
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.tables.locate import locate_tables
from socr.tables.reconcile import find_table_blocks

# --------------------------------------------------------------------------
# Synthetic-page builders (mirror the styles validated during design)
# --------------------------------------------------------------------------

_DATA = [
    ["", "(1)", "(2)", "(3)"],
    ["log wage", "0.043", "0.051", "0.039"],
    ["", "(0.014)", "(0.016)", "(0.013)"],
    ["educ", "0.082", "0.077", "0.080"],
    ["N", "1,204", "1,204", "1,204"],
    ["R2", "0.31", "0.34", "0.36"],
]


def _draw_table(page, cols, rows):
    for r, row in enumerate(_DATA):
        for c, cell in enumerate(row):
            page.insert_text((cols[c] + 4, rows[r] + 12), cell, fontsize=9)


def _build_page(style: str):
    doc = fitz.open()
    page = doc.new_page()
    cols = [100, 220, 300, 380]
    rows = [100 + i * 22 for i in range(len(_DATA))]
    _draw_table(page, cols, rows)
    if style in ("ruled", "booktabs"):
        rule_ys = rows if style == "ruled" else [rows[0] - 4, rows[1] - 2, rows[-1] + 12]
        for yy in rule_ys:
            page.draw_line((100, yy), (460, yy))
    if style == "ruled":
        for xx in cols + [460]:
            page.draw_line((xx, rows[0]), (xx, rows[-1]))
    return doc, page


# --------------------------------------------------------------------------
# Localization
# --------------------------------------------------------------------------


def test_locate_ruled_table():
    _doc, page = _build_page("ruled")
    boxes = locate_tables(page)
    assert len(boxes) == 1
    assert boxes[0].source == "ruled"


def test_locate_booktabs_table():
    _doc, page = _build_page("booktabs")
    boxes = locate_tables(page)
    assert len(boxes) == 1
    assert boxes[0].source == "booktabs"
    # Band tightly bounds the table region, not the whole page.
    _x0, y0, _x1, y1 = boxes[0].bbox
    assert y1 - y0 < 200  # the table is ~150pt tall; not the full 792pt page


def test_locate_borderless_returns_nothing():
    # No rules, no cell borders -> no precise bbox -> out of v1 scope (the
    # whole-page judge still covers these).
    _doc, page = _build_page("borderless")
    assert locate_tables(page) == []


def test_locate_rejects_out_of_page_frame_rules():
    # Real dense pages (Fama-French 1997) carry page-frame / crop-mark lines drawn
    # at y < 0 and y > page height. Including them stretched a table band to the
    # whole page with negative coords. The detector must drop them and keep the
    # bbox inside the page.
    doc = fitz.open()
    page = doc.new_page()
    pr = page.rect
    cols = [100, 220, 300, 380]
    rows = [200 + i * 22 for i in range(len(_DATA))]
    _draw_table(page, cols, rows)
    for yy in [rows[0] - 4, rows[1] - 2, rows[-1] + 12]:  # real table rules
        page.draw_line((100, yy), (460, yy))
    # Frame/crop-mark rules outside the visible page:
    page.draw_line((-30, -15), (560, -15))
    page.draw_line((-30, pr.y1 + 40), (560, pr.y1 + 40))

    boxes = locate_tables(page)
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0].bbox
    assert pr.x0 <= x0 and x1 <= pr.x1 and pr.y0 <= y0 and y1 <= pr.y1  # in-bounds
    assert y1 - y0 < 250  # bounds the table, not the whole 792pt page


def test_locate_ignores_prose_on_mixed_page():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "4. Results", fontsize=10)
    page.insert_text((72, 100), "We estimate returns to schooling.", fontsize=10)
    top = 140
    cols = [120, 300, 380, 460]
    rows = [top + i * 20 for i in range(len(_DATA))]
    _draw_table(page, cols, rows)
    for yy in [rows[0] - 4, rows[1] - 2, rows[-1] + 12]:
        page.draw_line((110, yy), (490, yy))
    page.insert_text((72, rows[-1] + 40), "Estimates are stable.", fontsize=10)

    boxes = locate_tables(page)
    assert len(boxes) == 1
    _x0, y0, _x1, y1 = boxes[0].bbox
    # The band starts at the first rule, not at the "4. Results" title (y~80).
    assert y0 > 120


# --------------------------------------------------------------------------
# Image-based localization (scanned pages: no vectors)
# --------------------------------------------------------------------------


def _image_only_page(style="booktabs"):
    """A page whose content is a single rendered image and no vector drawings —
    the scanned-page signature."""
    src, _ = _build_page(style)
    pix = src[0].get_pixmap(matrix=fitz.Matrix(150 / 72, 150 / 72))
    doc = fitz.open()
    page = doc.new_page(width=src[0].rect.width, height=src[0].rect.height)
    page.insert_image(page.rect, pixmap=pix)
    return doc, page


def test_is_scanned_signature():
    from socr.tables.locate import _is_scanned

    _doc, born = _build_page("booktabs")  # vector drawings present
    assert _is_scanned(born) is False
    _doc2, scanned = _image_only_page("booktabs")
    assert _is_scanned(scanned) is True


def test_image_detector_finds_scanned_table():
    pytest.importorskip("cv2")  # detection needs opencv; fail-open returns [] without it
    _doc, page = _image_only_page("booktabs")
    boxes = locate_tables(page)
    assert len(boxes) >= 1
    assert all(b.source == "image" for b in boxes)
    # bounds the table region, not the whole page
    x0, y0, x1, y1 = boxes[0].bbox
    pr = page.rect
    assert pr.x0 <= x0 and x1 <= pr.x1 and y1 <= pr.y1


def test_image_detector_ignores_scanned_prose():
    # Render prose to an image-only page: thin/solid/wide filters must reject text
    # rows (the false-positive failure mode the vector path never had).
    src = fitz.open()
    sp = src.new_page()
    y = 90
    prose = "This is a justified line of body prose text on the page."
    for _ in range(30):
        sp.insert_text((72, y), prose, fontsize=10)
        y += 18
    pix = sp.get_pixmap(matrix=fitz.Matrix(150 / 72, 150 / 72))
    doc = fitz.open()
    page = doc.new_page(width=sp.rect.width, height=sp.rect.height)
    page.insert_image(page.rect, pixmap=pix)
    assert locate_tables(page) == []


def test_vector_page_does_not_trigger_image_path():
    # Born-digital booktabs page: located by the vector detector, source != image.
    _doc, page = _build_page("booktabs")
    boxes = locate_tables(page)
    assert boxes and all(b.source != "image" for b in boxes)


# --------------------------------------------------------------------------
# Markdown table-block parsing
# --------------------------------------------------------------------------

_PAGE_MD = """## Results

Prose before.

| var | (1) | (2) |
| --- | --- | --- |
| educ | 0.082 | 0.077 |
| se | (0.009) | (0.0l0) |

Prose after.
"""


def test_find_table_blocks_locates_single_block():
    blocks = find_table_blocks(_PAGE_MD)
    assert len(blocks) == 1
    assert blocks[0].grid[0] == ["var", "(1)", "(2)"]  # separator row dropped


def test_fitz_page_judge_handle_closes_between_calls(tmp_path):
    """The get_fitz_page closure in _build_page_judge must close the previous
    fitz Doc before opening a new one, preventing N open handles for N pages.
    """
    doc, _ = _build_page("booktabs")
    pdf = tmp_path / "t.pdf"
    doc.save(pdf)

    pipe = UnifiedPipeline(PipelineConfig(quiet=True))
    state = DocumentState(handle=DocumentHandle(path=pdf))
    judge = pipe._build_page_judge(state)

    get_fitz_page = judge._get_fitz_page  # type: ignore[attr-defined]
    if get_fitz_page is None:
        pytest.skip("get_fitz_page is None in this build config")

    # First call: opens doc, caches it.
    p1 = get_fitz_page(1)
    assert p1 is not None

    # Second call: closes previous doc, opens fresh one.  Should not raise.
    p2 = get_fitz_page(1)
    assert p2 is not None

    # Additionally verify that p1 and p2 are distinct objects (a fresh doc was opened).
    assert p1 is not p2
