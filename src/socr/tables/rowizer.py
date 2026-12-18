"""Word-geometry table rowizer (TR-1/TR-2) and grid normalization."""

from __future__ import annotations

import logging
import re
import statistics
import types
from collections import defaultdict

from socr.core.table_grid import NUM_TOKEN_RE as _NUM_TOKEN_RE
from socr.core.table_grid import NUMERIC_RE as _NUMERIC_RE
from socr.tables.chart_clusters import _word_in_any_bbox, chart_region_bboxes
from socr.tables.column_gutter import detect_column_gutter as _detect_column_gutter
from socr.tables.lane_gate import (
    _LANE_SNAP_MULT,
    _LANE_X_TOL_PT,
    _MIN_COLS,
    _MIN_DATA_ROW_FRAC,
    _MIN_LANES_PER_ROW,
    _MIN_NUMERIC_FRAC,
    _MIN_ROWS,
    _MIN_TABLE_ROWS,
    _SPLIT_GAP_MIN_PT,
    _has_row_labels,
    _is_numeric_word,
    _lanes_after_merge,
    _merge_unclosed_bracket_words,
    _promote_stub_lanes,
    has_numeric_columns,
)

logger = logging.getLogger(__name__)

# A running-head row swept in from the page margin reads like a journal/volume
# line. Matched with OCR tolerance because older PDFs carry corrupted text layers
# (observed "Joumal" for "Journal", "(/997)" for "(1997)"): journal-name tokens
# ("jou[rm]nal", "econom", "review", "quarterly") or a year/volume in parens.
# Best-effort: a stray runhead row is cosmetic, never a correctness risk.
_RUNHEAD_RE = re.compile(
    r"jou(?:rn|m)al|econom|review|quarterly|econometrica|\([\d/]{3,5}\)",
    re.IGNORECASE,
)

# Stricter publication-title marker required when a candidate running-head row
# spans multiple populated cells, so multi-column table headers like
# ``["Variable", "Economic growth", "Inflation"]`` or ``["Model (2020)", "Model (2021)"]``
# are never deleted as running heads.
_RUNHEAD_MULTICELL_RE = re.compile(
    r"jou(?:rn|m)al|quarterly|econometrica",
    re.IGNORECASE,
)

# Standalone numeric cell (including Unicode minus, leading decimal, parenthesized
# SEs, and footnote/percent markers). A row containing any standalone numeric cell
# is table data or a numbered header, never a page running-head.
_RUNHEAD_NUMERIC_CELL_RE = re.compile(
    r"^\(?[+\-\u2212]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)\)?[%*†‡§]*$"
)


# Gap threshold multiplier: an inter-row gap > (SPLIT_GAP_MULT × median row gap)
# is treated as a region boundary. 1.5 is calibrated to separate table sections
# (13-16 pt row height → threshold ~20 pt) from surrounding regions without
# splitting multi-line headers (5-6 pt y-jitter within a header). This is a
# structural constant derived from the observed row-height distribution, not a
# magic pixel value — any table with consistent row heights will produce a clean
# split at natural region boundaries.
_SPLIT_GAP_MULT = 1.5


#: GH-459 marker: this word was reattached by `_fold_marginal_bands` and must
#: be emitted even though it snaps to no lane. Not a coordinate; see that
#: function for why it rides on the tuple.
_FOLDED_MARGINAL = "__socr_folded_marginal__"


def _is_folded_marginal(word: tuple) -> bool:
    """Whether `_fold_marginal_bands` reattached this word from the margin."""
    return len(word) > 8 and word[8] == _FOLDED_MARGINAL


def _clean_grid(grid) -> list[list[str]]:
    """Normalise cells, drop empty rows, a leading running-head row, empty columns."""
    g = [[("" if c is None else str(c)).replace("\n", " ").strip() for c in row] for row in grid]
    g = [r for r in g if any(r)]  # drop fully-empty rows
    # Drop a leading row that is a page running-head (one populated cell, journal-ish).
    while g and _is_runhead(g[0]):
        g = g[1:]
    if not g:
        return []
    ncol = max(len(r) for r in g)
    g = [r + [""] * (ncol - len(r)) for r in g]
    keep = [c for c in range(ncol) if any(r[c] for r in g)]  # drop all-empty columns
    return [[r[c] for c in keep] for r in g]


def _is_runhead(row: list[str]) -> bool:
    """A page running-head swept into the grid: its joined text reads like a
    journal/volume/page line, not table data.

    Fail-safe against deleting real table rows:
    - Any row containing a standalone numeric cell (e.g. ``["Economic growth", "2.1", "1.8"]``
      or ``["GDP (2020)", "1.4", "2.3"]``) is never a running head.
    - A single-populated-cell row matches ``_RUNHEAD_RE``.
    - A multi-populated-cell row must match ``_RUNHEAD_MULTICELL_RE`` (explicit journal
      publication token such as ``Journal`` / ``Quarterly`` / ``Econometrica``), so
      multi-column table headers containing ``Economic`` or ``(2020)`` survive intact.
    """
    nonempty = [c.strip() for c in row if c and c.strip()]
    if not nonempty:
        return False
    if any(_RUNHEAD_NUMERIC_CELL_RE.match(c) for c in nonempty):
        return False
    joined = " ".join(nonempty)
    if len(nonempty) == 1:
        return bool(_RUNHEAD_RE.search(joined))
    return bool(_RUNHEAD_MULTICELL_RE.search(joined))


def _looks_tabular(grid: list[list[str]]) -> bool:
    if len(grid) < _MIN_ROWS or not grid or len(grid[0]) < _MIN_COLS:
        return False
    cells = [c for row in grid for c in row]
    nonempty = [c for c in cells if c]
    if not nonempty:
        return False
    numeric = sum(1 for c in nonempty if _NUMERIC_RE.search(c))
    if numeric / len(nonempty) < _MIN_NUMERIC_FRAC:
        return False

    # Localization guard against whole-page over-capture: PyMuPDF's text-strategy
    # grids EVERYTHING on a page by whitespace alignment, so a page that is mostly
    # prose/references with one small embedded data table comes back as a single
    # page-spanning "table" whose prose lines are shredded into cells. A genuine
    # data table has most of its rows populate multiple numeric lanes; a prose page
    # with a small table does not. Require a MAJORITY of non-empty rows to be real
    # data rows (>=2 numeric cells). Empirically separates a clean booktabs grid
    # (~0.83) from a prose+references+small-table page (~0.40). Rejected pages fall
    # back to plain get_text() (clean linearized prose), never a shredded grid.
    data_rows = sum(1 for row in grid if sum(1 for c in row if c and _NUMERIC_RE.search(c)) >= 2)
    nonempty_rows = sum(1 for row in grid if any(row))
    if not nonempty_rows:
        return False
    return data_rows / nonempty_rows >= _MIN_DATA_ROW_FRAC


def _is_data_row(row: list[str]) -> bool:
    """True when *row* carries observations and must not become a header.

    A row is data when it names an entity in column 0 **and** at least one data
    cell holds a value-shaped token (``0.67``, ``(0.14)``, ``1,204``, ``45%``).
    That is the shape of a table body line: label + values.

    Value-shapedness is delegated to ``native_verifier.is_numeric_token``, which
    strips presentation before matching (GH-103): significance markers
    (``0.67***``), markdown emphasis (``**23,126**``), unicode minus
    (``−0.253``) and currency prefixes (``£43.2``). The bare anchored
    ``_NUM_TOKEN_RE`` rejects all of those, which would let a starred coefficient
    row — the common case in an econometrics table — become the header again.

    GH-818: cells are normalized through ``_normalize_cell`` first, the same
    decode/dash-strip step already applied on the sibling markdown-table paths
    (``collect_table_tokens`` #679, ``binding._candidate_row_multiset`` #690).
    Without it, a cell carrying a trailing dash-rule run (``41.3--``) or an
    HTML dash entity (``41.3&mdash;``) fails ``is_numeric_token`` on the raw
    text even though it is plainly a decorated ``41.3``, so the row is missed
    as data and ``_grid_to_markdown`` emits a different table shape than for
    the plain value. Only the TRAILING decoration is stripped — a LEADING sign
    (``-1.5``) is preserved by ``_normalize_cell`` and stays numeric.

    Deliberately narrower than the negation of ``_is_header_row``. A header may
    well name its label column (``['Firm', 'Nominal', 'Real']``) — that row is
    not data because its cells are words, not values. The residual ambiguity is
    a single-line header whose cells are themselves numeric, such as
    ``['Firm', '2024', '2025']`` or ``['Variable', '(1)', '(2)']``; those are
    indistinguishable from data by shape alone and are treated as data, trading
    a lost column name for a guaranteed-present observation. Multi-line headers,
    where the year or column-number band sits on its own row with an empty
    column 0, are unaffected — ``_is_header_row`` accepts those and
    ``_collapse_header_prefix`` merges them before this check runs.
    """
    # Imported lazily: native_verifier imports _NUM_TOKEN_RE from this module.
    from socr.tables.native_verifier import _normalize_cell, is_numeric_token

    if _is_header_row(row):
        return False
    return any(is_numeric_token(_normalize_cell(c)) for c in row[1:] if c.strip())


def _grid_to_markdown(grid: list[list[str]], *, assume_header: bool = False) -> str:
    """Render a cleaned grid as a GitHub-markdown table.

    Row 0 becomes the header row *unless* it is demonstrably a data row (see
    ``_is_data_row``), in which case an empty header row is emitted and row 0
    stays in the body. Promoting a data row invents a schema and removes an
    observation from the table without any numeric-multiset check noticing
    (GH-146); an empty header is ugly but lossless.

    ``assume_header`` opts out of that inference for callers that already know
    row 0 is a header. ``header_repair`` is the one such caller: it rebuilds the
    header from native word geometry and gates it on ``_header_is_faithful``, so
    re-guessing there would discard a verified repair and emit an empty header
    for any numeric-shaped header band (``['Firm', '2024', '2025']``). Evidence
    beats inference — but only where the evidence actually exists.
    """
    if not grid:
        return ""
    ncol = len(grid[0])
    if not assume_header and _is_data_row(grid[0]):
        header = [""] * ncol
        body = grid
    else:
        header = grid[0]
        body = grid[1:]
    lines = [
        "| " + " | ".join(_esc(c) for c in header) + " |",
        "| " + " | ".join(["---"] * ncol) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(_esc(c) for c in row) + " |")
    return "\n".join(lines)


def _esc(cell: str) -> str:
    return cell.replace("|", r"\|")


# ---------------------------------------------------------------------------
# Coordinate transformation helpers (orientation-aware rowizer)
# ---------------------------------------------------------------------------


def _rotate_point(px: float, py: float, cx: float, cy: float, degrees: int) -> tuple[float, float]:
    """Rotate point (px, py) around center (cx, cy) by given degrees.

    Degrees must be a multiple of 90.
    """
    import math

    if degrees == 0:
        return px, py
    radians = math.radians(degrees)
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)
    dx, dy = px - cx, py - cy
    nx = cos_a * dx - sin_a * dy + cx
    ny = sin_a * dx + cos_a * dy + cy
    return nx, ny


def _rotate_word_bbox(word: tuple, cx: float, cy: float, degrees: int) -> tuple:
    """Rotate word tuple's bbox corners and return word with rotated coords.

    Preserves all metadata (text, block_no, line_no, word_no).
    """
    if degrees == 0:
        return word
    x0, y0, x1, y1, text = word[0], word[1], word[2], word[3], word[4]
    nx0, ny0 = _rotate_point(x0, y0, cx, cy, degrees)
    nx1, ny1 = _rotate_point(x1, y1, cx, cy, degrees)
    min_x, max_x = min(nx0, nx1), max(nx0, nx1)
    min_y, max_y = min(ny0, ny1), max(ny0, ny1)
    return (min_x, min_y, max_x, max_y, text, *word[5:])


def _rotate_rect(rect: object, cx: float, cy: float, degrees: int) -> object:
    """Rotate fitz.Rect by given degrees around center (cx, cy)."""
    import fitz

    if degrees == 0:
        return rect
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    corners = [
        _rotate_point(x0, y0, cx, cy, degrees),
        _rotate_point(x1, y0, cx, cy, degrees),
        _rotate_point(x0, y1, cx, cy, degrees),
        _rotate_point(x1, y1, cx, cy, degrees),
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return fitz.Rect(min(xs), min(ys), max(xs), max(ys))


def _is_header_row(row: list[str]) -> bool:
    """True when the row is safe to merge into the multi-line header prefix.

    Two kinds of rows safely belong to a multi-line header:

    1. **Empty-col-0 rows** — pure column-metadata rows like
       ``['', 'GDP', 'GDP']`` or ``['', '2024', '2025']``.
       No entity label; only header cell content.

    2. **All-empty-data rows with non-empty col 0** — the label-column name
       row like ``['Forecaster', '', '', '']``.  Provides the name for the
       label column but carries no values in any data cell.

    Everything else — col 0 non-empty AND at least one non-empty data cell —
    is a data row that must NEVER be swallowed into the header.  This covers:

    * All-na forecaster rows (``['EarlyFirm', '', '', '']``) — they look
      identical to the label-column-name row structurally, but the scan stops
      *before* reaching them because a real data row (or the end of the
      empty/label-only prefix) intervenes first.
    * Integer-only rows (``['Car Sales', '16', '17']``) and decimal-value
      rows (``['Ashford Capital', '2.1', '1.9']``).
    """
    col0 = row[0].strip() if row else ""
    if not col0:
        return True  # empty col 0 — pure column-metadata row
    # Non-empty col 0: safe only when ALL data cells are empty
    # (label-column-name row like ['Forecaster', '', '', '']).
    return not any(c.strip() for c in row[1:])


def _collapse_header_prefix(grid: list[list[str]]) -> list[list[str]]:
    """Merge a multi-row header prefix into a single combined header row.

    Some tables (e.g. CE-style indicator-year grids) use two or three header
    lines:

        Row 0:  |             | GDP  | GDP  | CPI  | CPI  |  (indicator names — col 0 empty)
        Row 1:  | Forecaster  |      |      |      |      |  (label name; data cells empty)
        Row 2:  |             | 2024 | 2025 | 2024 | 2025 |  (year names — col 0 empty)
        Row 3+: data rows (col 0 non-empty AND at least one non-empty data cell)

    Header-prefix detection uses ``_is_header_row``: a row belongs to the header
    prefix iff its col 0 is empty OR (col 0 is non-empty AND all data cells are
    empty — the label-column-name row).  The scan stops at the FIRST row where
    col 0 is non-empty AND any data cell is non-empty — that is a data row.

    Column cells are merged with a space separator, giving a single header::

        | Forecaster | GDP 2024 | GDP 2025 | CPI 2024 | CPI 2025 |

    This lets the parity checker (after normalising underscores → spaces) find
    ``GDP_2024`` → ``GDP 2024`` as a unique header cell.

    Returns the original grid unchanged when:
      - Fewer than two header-like rows exist at the top (no collapsing needed).
      - All rows are header-like (degenerate — no data body to keep).

    Safety guarantee: only rows satisfying ``_is_header_row`` are merged; a data
    row (including all-na rows like ``['EarlyFirm', '', '']`` that appear *after*
    a non-header row would have stopped the scan) is NEVER swallowed.
    """
    if len(grid) < 2:
        return grid

    # Find the boundary: first non-header row (a row with at least one
    # decimal value in data columns).
    hdr_end = 0
    while hdr_end < len(grid) and _is_header_row(grid[hdr_end]):
        hdr_end += 1

    # No multi-line header (0 or 1 header rows), or every row is header-like
    # (degenerate — no data body to keep).
    if hdr_end < 2 or hdr_end >= len(grid):
        return grid

    # Normalise widths so column-wise zipping works across all header rows.
    ncol = max(len(r) for r in grid)
    header_rows = [r + [""] * (ncol - len(r)) for r in grid[:hdr_end]]

    # Merge column-by-column: concatenate non-empty cells with a single space.
    merged: list[str] = []
    for ci in range(ncol):
        parts = [r[ci] for r in header_rows if r[ci].strip()]
        merged.append(" ".join(parts))

    return [merged] + list(grid[hdr_end:])


def rowize_from_words(page, *, orphan_drops: list[dict] | None = None) -> list[tuple[object, str]]:
    """Return ``(rect, markdown)`` pairs built from word geometry on ``page``.

    This is the TR-1 fallback for pages where ``find_tables(strategy="text")``
    over-merges multiple regions (chart + table + prose) into one spanning grid
    that fails the ``_looks_tabular`` gate. It segments the page by detecting
    vertical gaps larger than 1.5 × the page's median inter-row gap (derived
    from the page's own word positions — no fixed pixel threshold), then tries
    to rowize each segment independently.

    A missing token in a column lane produces a blank cell — the caller's
    normalisation layer maps ``""`` → ``"na"`` for parity checks.

    Guard: the same ``has_numeric_columns`` structural gate as
    ``reconstruct_table_regions`` is applied first. This prevents the fallback
    from firing on reference/bibliography pages where 2-column aligned rows
    (author + year, or year + page) happen to pass ``_looks_tabular`` but do
    not form a real numeric grid — which would produce spurious markdown tables
    (silent content corruption on the citation corpus). A genuine table page
    has ≥ ``_MIN_LANES_PER_ROW`` numeric lanes co-occupied per row; bibliography
    pages do not.

    Never raises. Returns ``[]`` if no valid table segment is found.
    """
    # Structural gate: only rowize where numeric tokens form a real grid.
    # Mirrors the identical guard in reconstruct_table_regions (reconstruct.py
    # line ~85) and ensures the same class of pages (references, equation dumps)
    # that are already safely skipped by the text-strategy path are also skipped
    # here. The word cap (_MAX_PAGE_WORDS) is NOT applied: unlike find_tables
    # (strategy="text") which scales quadratically, the word-geometry rowizer is
    # O(n) so the only skip needed is the structural gate, not a cost backstop.
    if not has_numeric_columns(page):
        return []

    try:
        words = page.get_text("words")  # (x0,y0,x1,y1,text,block,line,word)
    except Exception:
        return []

    from socr.core.born_digital import upright_rotation_for

    rotation = upright_rotation_for(page)
    return rowize_from_word_list(
        words, rotation=rotation, page_rect=page.rect, orphan_drops=orphan_drops
    )


def rowize_from_words_chart_aware(
    page,
    page_num: int = 1,
    *,
    orphan_drops: list[dict] | None = None,
) -> list[tuple[object, str]]:
    """Return ``(rect, content)`` pairs for table AND chart regions on *page*.

    This is the TR-2 chart-aware variant of ``rowize_from_words``.  It:

    1. Calls ``chart_region_bboxes(page)`` to get expanded chart-drawing bboxes.
    2. Excludes words inside those bboxes from the table rowizer, so chart tick
       labels and year labels do not dilute the historical table's
       ``data_row_frac`` and cause ``_looks_tabular`` to reject it.
    3. Returns a placeholder ``(rect, image_ref)`` entry for each chart cluster
       so ``extract_structured`` can emit it in reading order.

    The returned list contains BOTH table entries (``(rect, markdown_table)``)
    and chart entries (``(rect, "![chart region N](chart_region_pN.png)")``)
    sorted by ``rect.y0``.  The caller is responsible for building the final
    reading-order output.

    If no chart clusters exist on the page (or the page has no drawings), this
    falls back to plain ``rowize_from_words(page)`` and returns no chart entries
    — so the caller behaves identically to the TR-1 path for non-chart pages.

    Never raises.  Returns ``[]`` if no valid table segment is found and no chart
    regions exist.

    GH-418 step 1: ``orphan_drops``, when given, receives the drop records from
    whichever table path actually ran (the same word never appears twice).
    """
    chart_bboxes = chart_region_bboxes(page)
    if not chart_bboxes:
        # No chart regions — fall back to the plain rowizer (TR-1 path).
        return rowize_from_words(page, orphan_drops=orphan_drops)

    # Structural gate on the full word set (chart words included): if the page
    # doesn't form a numeric grid at all, skip expensive clustering below.
    if not has_numeric_columns(page):
        # But still return chart placeholders so the chart region is represented.
        result: list[tuple[object, str]] = []
        for idx, cbbox in enumerate(chart_bboxes):
            label = f"chart region {idx + 1}"
            ref = f"![{label}](chart_region_p{page_num}_{idx + 1}.png)"
            result.append((cbbox, ref))
        return result

    try:
        all_words = page.get_text("words")
    except Exception:
        return rowize_from_words(page, orphan_drops=orphan_drops)

    # Split words into chart words and non-chart (table/prose) words.
    non_chart_words = [w for w in all_words if not _word_in_any_bbox(w, chart_bboxes)]

    # Rowize the non-chart words.
    from socr.core.born_digital import upright_rotation_for

    rotation = upright_rotation_for(page)
    table_regions = rowize_from_word_list(
        non_chart_words, rotation=rotation, page_rect=page.rect, orphan_drops=orphan_drops
    )

    # Build placeholder entries for each chart cluster.
    chart_regions: list[tuple[object, str]] = []
    for idx, cbbox in enumerate(chart_bboxes):
        label = f"chart region {idx + 1}"
        ref = f"![{label}](chart_region_p{page_num}_{idx + 1}.png)"
        chart_regions.append((cbbox, ref))

    # Merge and sort by y0 (reading order, top-to-bottom).
    all_regions = table_regions + chart_regions
    all_regions.sort(key=lambda r: r[0].y0)
    return all_regions


def _fold_marginal_bands(rows_by_y: dict) -> dict:
    """Attach a marginal note's words to the nearest real row, not a row of their own.

    GH-406. A running header or marginal note set sideways in the page margin
    is emitted by ``get_text("words")`` as one word per y-position. Those
    positions interleave with the table's, and the damage is structural rather
    than cosmetic: on the measured fixture a single 19-character rotated note
    took the page from ONE reconstructed region to ZERO. The whole table
    vanished, silently -- the native path just reports no table.

    Measured mechanism, isolated by experiment rather than inferred:

    - the page's dominant direction is NOT flipped (``upright_rotation_for``
      returns 0 with and without the note), so this is not an orientation bug;
    - the note contributes three single-word y-bands that interleave with the
      four table rows, halving the median row gap (25 -> 17);
    - removing the note words restores the table, AND so does keeping them but
      snapping them onto existing rows -- so it is the extra BANDS that break
      it, not the words.

    So the words are kept and folded into the nearest existing band. Dropping
    them would trade a table for a silent word loss, which is the #418 defect
    this repo keeps re-learning.

    A band qualifies as marginal only when it is a single word lying outside
    the x-interval every other band occupies -- i.e. genuinely in the margin,
    beside the body rather than part of it. A single-word row INSIDE the body's
    x-span is left alone: that is an ordinary sparse row.
    """
    if len(rows_by_y) < 2:
        return rows_by_y

    body = [y for y, ws in rows_by_y.items() if len(ws) > 1]
    if not body:
        return rows_by_y

    body_x0 = min(w[0] for y in body for w in rows_by_y[y])
    body_x1 = max(w[2] for y in body for w in rows_by_y[y])

    marginal = [
        y
        for y, ws in rows_by_y.items()
        if len(ws) == 1 and (ws[0][0] > body_x1 or ws[0][2] < body_x0)
    ]
    if not marginal:
        return rows_by_y

    folded: dict = defaultdict(list)
    for y, ws in rows_by_y.items():
        if y in marginal:
            continue
        folded[y].extend(ws)
    if not folded:
        return rows_by_y
    for y in marginal:
        nearest = min(folded, key=lambda k: abs(k - y))
        # GH-459: tag the word as folded-marginal. `_rowize_segment` drops any
        # word that snaps to no lane, so a folded note only survived when
        # something seeded a lane at its x -- in the GH-406 fixture the numeric
        # `2026` did, which green-washed that PR's own keep test. An
        # alphabetic-only note at the same x still vanished.
        #
        # The tag rides as a 9th tuple element. Word tuples are only ever
        # INDEXED in this module (`word[0]`..`word[4]`), never unpacked by
        # arity, so the extra element is inert everywhere else.
        folded[nearest].extend((*w, _FOLDED_MARGINAL) for w in rows_by_y[y])
    return folded


def _rowize_word_group(
    words: list, *, orphan_drops: list[dict] | None = None
) -> list[tuple[object, str]]:
    """Rowize one x-band's worth of words into ``(rect, markdown)`` regions.

    Coordinates are assumed already upright (rotation, if any, has been
    normalised by the caller). This is the y-segmentation + grid-building body
    of ``rowize_from_word_list``, factored out so GH-152's column split can
    call it once per x-band and once for the unsplit fallback without
    duplicating the logic.

    GH-418 step 1: ``orphan_drops``, when given, receives one record per word
    dropped by ``_rowize_segment`` -- but ONLY for a segment that ships (passes
    ``_looks_tabular`` and produces markdown below). A grid the prose guard
    rejects sends its page down the prose path, so its drops are not table
    losses; reporting them would be noise, not signal (panel ruling refinement
    1). Each segment's drops are buffered locally and merged into
    ``orphan_drops`` only on the same branch that appends to ``out``.
    """
    if not words:
        return []

    # ------------------------------------------------------------------
    # 1. Group words into y-rows (round y0 to nearest point to merge
    #    words on the same baseline that differ by sub-point jitter).
    # ------------------------------------------------------------------
    rows_by_y: dict[int, list] = defaultdict(list)
    for w in words:
        rows_by_y[round(w[1])].append(w)

    rows_by_y = _fold_marginal_bands(rows_by_y)

    ys = sorted(rows_by_y.keys())
    if len(ys) < _MIN_TABLE_ROWS:
        return []

    # ------------------------------------------------------------------
    # 2. Derive split threshold from the page's own row-height distribution.
    #    The median gap between consecutive y-groups reflects the typical
    #    row spacing for this document — no fixed pt constant.
    # ------------------------------------------------------------------
    gaps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    median_gap = statistics.median(gaps)
    split_threshold = max(_SPLIT_GAP_MULT * median_gap, _SPLIT_GAP_MIN_PT)

    # ------------------------------------------------------------------
    # 3. Split into y-segments at gaps above the threshold.
    # ------------------------------------------------------------------
    segments: list[list[int]] = [[ys[0]]]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] > split_threshold:
            segments.append([ys[i]])
        else:
            segments[-1].append(ys[i])

    # ------------------------------------------------------------------
    # 4. For each segment, attempt to build a column-consistent grid.
    # ------------------------------------------------------------------
    out: list[tuple[object, str]] = []
    # Segments that already became their own table (index -> True). A
    # segment's words are spoken for once it is consumed; absorbing its
    # trailing rows into the NEXT segment's header band would then corrupt
    # the table it already built, not repair the next one's header
    # (CodeRabbit nit on PR #192).
    consumed: set[int] = set()
    for i, seg_ys in enumerate(segments):
        seg_words: list = []
        for y in seg_ys:
            seg_words.extend(rows_by_y[y])

        _seg_drops: list[dict] = []
        grid_and_rect = _rowize_segment(seg_words, seg_ys, rows_by_y, orphan_drops=_seg_drops)
        if grid_and_rect is None:
            continue
        grid, x0, y0, x1, y1 = grid_and_rect

        # GH-144 A2b (#146 residual): a column-header band stranded in the
        # preceding segment (see _prepend_header_band) belongs to this
        # table -- but only when that segment was NOT already consumed by
        # its own table (see `consumed` above).
        if i > 0 and (i - 1) not in consumed:
            grid, x0, y0, x1, y1 = _prepend_header_band(
                grid, x0, y0, x1, y1, seg_words, segments[i - 1], rows_by_y
            )

        cleaned = _clean_grid(grid)
        # TR-2: collapse multi-line headers (e.g. indicator row + year row)
        # into a single combined header row so the parity checker can match
        # "GDP 2024" against the ground-truth column name "GDP_2024".
        cleaned = _collapse_header_prefix(cleaned)
        if not _looks_tabular(cleaned):
            logger.debug(
                "rowizer: segment y=%d..%d rejected by _looks_tabular", seg_ys[0], seg_ys[-1]
            )
            continue
        md = _grid_to_markdown(cleaned)
        if md:
            import fitz

            rect = fitz.Rect(x0, y0, x1, y1)
            out.append((rect, md))
            consumed.add(i)
            if orphan_drops is not None:
                # This segment shipped: its drops are real table losses, not
                # prose-guard noise (GH-418 scoping requirement).
                orphan_drops.extend(_seg_drops)

    return out


def _words_center(words: list) -> tuple[float, float]:
    """Centre of the bounding box of the words' top-left corners (the rotation pivot)."""
    xs = [w[0] for w in words]
    ys = [w[1] for w in words]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def rowize_from_word_list(
    words: list,
    rotation: int = 0,
    page_rect: object | None = None,
    *,
    orphan_drops: list[dict] | None = None,
) -> list[tuple[object, str]]:
    """Build ``(rect, markdown)`` pairs from a flat list of PyMuPDF word tuples.

    The word list has the PyMuPDF ``get_text("words")`` shape:
    ``(x0, y0, x1, y1, text, block_no, line_no, word_no)``.

    Column split (GH-152): before rowizing, ``_detect_column_gutter`` looks
    for a single wide x-gap crossed by no word anywhere on the page. If found,
    words are partitioned into a left and right band at the gutter and each
    band is rowized independently (``_rowize_word_group``) -- the same
    clip-then-rowize approach already used for a region bbox, applied to
    columns first. The split is used only when BOTH bands independently (a)
    yield at least one valid table region and (b) keep their own row-label
    column (``_has_row_labels``); otherwise the words are rowized as one
    group, unchanged from before this ticket. That guard is what keeps a
    single wide table -- whose own label-to-value gap, or a gap between
    column-groups, can itself look like a gutter -- from being torn in half:
    a label-only band has no numeric lanes and never forms a valid table, and
    a value-only band has no label words and fails ``_has_row_labels``, so
    both routes fall back to the unsplit page, byte-identical to today.

    Segmentation within a band: rows are grouped by rounded ``y0``; consecutive
    y-groups separated by a gap > max(_SPLIT_GAP_MULT × median_gap,
    _SPLIT_GAP_MIN_PT) are treated as distinct regions. Each segment passes
    through the same ``_looks_tabular`` gate as ``reconstruct_table_regions``.

    Column detection within a segment: numeric token x-positions are clustered
    into lanes (same ``_LANE_X_TOL_PT`` as ``has_numeric_columns``); words to
    the left of the leftmost lane minus a snap margin are concatenated into
    the label cell for that row. A lane with no token in a given row becomes a
    blank (``""``) cell — never dropped.

    When ``rotation`` is non-zero, word coordinates are rotated into an upright
    frame before rowization (and before the column-gutter check, so the split
    reasons about the page's own upright geometry); returned region rects are
    rotated back to the original orientation. The rotation centre is the centre of
    the words' bounding box (``_words_center``); ``page_rect`` only switches rotation
    on (without it ``rotation`` is treated as 0, unrotated behaviour).

    Never raises. Returns ``[]`` if no valid table segment is found.

    GH-418 step 1: ``orphan_drops``, when given, receives the drop records
    from whichever attempt actually produced ``out`` (the gutter split if it
    fires, else the unsplit call) -- never both, so a word is never reported
    twice for the same page.
    """
    try:
        import fitz  # noqa: F401
    except ImportError:  # pragma: no cover
        return []

    if not words:
        return []

    if rotation == 0 or not page_rect:
        rotation = 0

    rotation_center = None
    if rotation != 0:
        rotation_center = cx, cy = _words_center(words)
        # GH-902: +rotation, not -rotation. ``rotation`` is the correction that makes
        # text upright, and _rotate_point's positive sense is that correction (measured
        # on synthetic 90/270 pages); -rotation read the table 180 degrees flipped.
        words = [_rotate_word_bbox(w, cx, cy, rotation) for w in words]

    out: list[tuple[object, str]] = []
    gutter_x = _detect_column_gutter(words)
    _split_drops: list[dict] = []
    if gutter_x is not None:
        left_words = [w for w in words if w[2] <= gutter_x]
        right_words = [w for w in words if w[0] >= gutter_x]
        if (
            left_words
            and right_words
            and _has_row_labels(left_words)
            and _has_row_labels(right_words)
        ):
            left_regions = _rowize_word_group(left_words, orphan_drops=_split_drops)
            right_regions = _rowize_word_group(right_words, orphan_drops=_split_drops)
            if left_regions and right_regions:
                out = left_regions + right_regions
                out.sort(key=lambda r: (r[0].y0, r[0].x0))

    if not out:
        _split_drops = []
        out = _rowize_word_group(words, orphan_drops=_split_drops)

    if orphan_drops is not None:
        orphan_drops.extend(_split_drops)

    if rotation_center is not None:
        out = [(_rotate_rect(rect, *rotation_center, -rotation), md) for rect, md in out]

    return out


def _prepend_header_band(
    grid: list[list[str]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    seg_words: list,
    prev_seg_ys: list[int],
    rows_by_y: dict[int, list],
) -> tuple[list[list[str]], float, float, float, float]:
    """Prepend a header band stranded in the PRECEDING y-segment (GH-144 A2b).

    ``rowize_from_word_list``'s y-gap segmenter can isolate a column-header
    band (e.g. "Nominal  Real  Inflation") into its own segment when the gap
    above the data rows exceeds the split threshold; that header-only segment
    then has zero numeric tokens, so ``_rowize_segment`` discards it before it
    is ever a region candidate (A1 log §5-6 — the #146 residual).

    Walks ``prev_seg_ys`` bottom-up (the segment immediately above this one)
    and absorbs the maximal TRAILING run of y-rows whose every word snaps to
    one of THIS segment's data-lane x-centres, within the same
    ``_LANE_X_TOL_PT * _LANE_SNAP_MULT`` tolerance ``_rowize_segment`` uses
    for its own cell placement. Stops at the first row with any non-snapping
    word (an unrelated title/subtitle/running-head line above the header),
    so it never absorbs a prefix past a gap. Returns the grid and rect
    unchanged when there is no previous segment, this segment has no numeric
    lanes, or nothing in the previous segment snaps.
    """
    lane_centers = _lanes_after_merge(
        seg_words, sorted({round(w[1]) for w in seg_words}), rows_by_y
    )
    if lane_centers is None or not prev_seg_ys:
        return grid, x0, y0, x1, y1
    # GH-331: must match `_rowize_segment`'s promotion exactly, or the header band
    # is built one column wider than the data rows it sits above.
    lane_centers = _promote_stub_lanes(
        lane_centers, sorted({round(w[1]) for w in seg_words}), rows_by_y
    )

    snap_radius = _LANE_X_TOL_PT * _LANE_SNAP_MULT

    def _snaps(word: tuple) -> bool:
        # A folded margin word never snaps to a lane by construction -- that is
        # why it was folded. Rejecting its row here would drop the whole header
        # band and reintroduce the loss this fold exists to stop (#460 review),
        # so it is exempt from the eligibility test. It is then routed to the
        # dedicated note column -- NOT the label cell, which is what this
        # comment used to say before GH-461 replaced that placement.
        if _is_folded_marginal(word):
            return True
        return min(abs(c - word[0]) for c in lane_centers) <= snap_radius

    eligible_ys: list[int] = []
    for y in reversed(prev_seg_ys):
        row_ws = rows_by_y.get(y, [])
        # A row that itself carries a numeric token is a data row, not a
        # header — never absorb it, even if its words happen to snap to
        # this segment's lanes (e.g. a second table's trailing data row
        # stacked directly above this one).
        if (
            not row_ws
            or any(_is_numeric_word(w) for w in row_ws)
            or not all(_snaps(w) for w in row_ws)
        ):
            break
        eligible_ys.append(y)

    if not eligible_ys:
        return grid, x0, y0, x1, y1

    eligible_ys.reverse()  # restore top-to-bottom reading order

    header_rows: list[list[str]] = []
    band_words: list = []
    for y in eligible_ys:
        row_ws = _merge_unclosed_bracket_words(sorted(rows_by_y[y], key=lambda w: w[0]))
        band_words.extend(row_ws)
        row_cells = [""] * len(lane_centers)
        band_note: list[str] = []
        for w in row_ws:
            # GH-461 review: the header band has its own cell loop, and without
            # this check a folded margin word landing on a header row snapped
            # into the nearest header cell -- `| Model 2026 |`. Same defect the
            # dedicated note column exists to prevent, one row up.
            if _is_folded_marginal(w):
                band_note.append(w[4])
                continue
            best = min(range(len(lane_centers)), key=lambda i: abs(lane_centers[i] - w[0]))
            existing = row_cells[best]
            row_cells[best] = (existing + " " + w[4]).strip() if existing else w[4]
        # Empty label cell -> _is_header_row(True); trailing cell is the note
        # column, which `_clean_grid` drops when no row uses it.
        header_rows.append(["", *row_cells, " ".join(band_note)])

    new_x0 = min([x0] + [w[0] for w in band_words])
    new_y0 = min([y0] + [w[1] for w in band_words])
    new_x1 = max([x1] + [w[2] for w in band_words])
    new_y1 = max([y1] + [w[3] for w in band_words])

    return header_rows + grid, new_x0, new_y0, new_x1, new_y1


def _rowize_segment(
    seg_words: list,
    seg_ys: list[int],
    rows_by_y: dict[int, list],
    *,
    orphan_drops: list[dict] | None = None,
) -> tuple[list[list[str]], float, float, float, float] | None:
    """Build a raw grid from the words in one y-segment.

    Returns ``(grid, x0, y0, x1, y1)`` on success, ``None`` if the segment
    has too few numeric tokens to form a plausible table.

    Column lanes are identified from numeric-token x-positions.  Words to the
    left of the first lane (minus a snap margin) are collected into a single
    label cell per row.  A lane absent from a row produces ``""`` — the blank
    cell that maps to ``"na"`` in parity checks.

    GH-418 step 1: a word further than the snap radius from every lane (and
    not a folded-marginal note) used to fall through with no ``else`` -- no
    cell, no record. Pass ``orphan_drops`` to receive one record per word
    still dropped (``{"word", "x", "y"}``). This function does NOT know
    whether its caller's grid will ship (that verdict is ``_looks_tabular``,
    applied later in ``_rowize_word_group`` on the cleaned grid) -- so it
    records every remaining drop unconditionally, and the caller is
    responsible for keeping only the records for segments that actually
    become a table.

    GH-418 step 2: such a word is no longer unconditionally dropped. If its
    own row already populates >= 2 numeric lanes -- the same predicate
    ``_looks_tabular`` (``:978``) uses to call a row a "data row" -- it is
    captured into GH-461's trailing ``orphan_marginals`` column instead
    (never into a lane cell, never into the label). Rows with fewer than two
    numeric lanes (a sparse row, a header row) still drop the word and still
    record it when ``orphan_drops`` is given -- that residual is deliberate,
    not a gap: the same row-shape that would falsely tabularise a prose page
    if the gate were relaxed further (see the design note this ticket ships
    against, ``docs/log/2026-09-16_418-design.md`` §3.4).
    """
    # Find numeric tokens to detect column lanes
    # The density floor stays on the RAW words. It asks "is this block dense
    # enough to be a table", and merging halves the token count of every
    # interval column -- gating on merged words drops real tables below the
    # floor (it un-detects the GH-331 fixture outright). Only the CLUSTERING
    # moves to the merged words, which is the question GH-360 is about: where
    # do the tokens that actually ship sit.
    num_words = [w for w in seg_words if _NUM_TOKEN_RE.match(w[4]) and _NUMERIC_RE.search(w[4])]
    if len(num_words) < _MIN_LANES_PER_ROW * _MIN_TABLE_ROWS:
        return None

    lane_centers = _lanes_after_merge(seg_words, seg_ys, rows_by_y)
    if lane_centers is None:
        return None
    lane_centers = _promote_stub_lanes(lane_centers, seg_ys, rows_by_y)
    data_start_x = lane_centers[0]

    # Words further left than (data_start_x − snap_margin) form the label cell
    snap_margin = _LANE_X_TOL_PT * _LANE_SNAP_MULT

    # ------------------------------------------------------------------
    # Build one grid row per y-group in the segment.
    # ------------------------------------------------------------------
    grid: list[list[str]] = []
    # Use the actual word bounding-box coordinates for the region rect so that
    # extract_structured's overlap check correctly suppresses the corresponding
    # prose text blocks (which start at the same y as the words, not at the
    # rounded y-group centre).
    bbox_x0 = min(w[0] for w in seg_words)
    bbox_x1 = max(w[2] for w in seg_words)
    bbox_y0 = min(w[1] for w in seg_words)
    bbox_y1 = max(w[3] for w in seg_words)

    for y in seg_ys:
        row_ws = _merge_unclosed_bracket_words(sorted(rows_by_y[y], key=lambda w: w[0]))

        # Label: concatenate all words to the left of the data boundary
        # GH-461 review: exclude tagged words BEFORE label classification. A note
        # in the LEFT margin is left of the data boundary, so the label branch
        # consumed it first and the stub stayed corrupted -- the dedicated note
        # column only ever helped right-margin notes.
        label_words = [
            w[4] for w in row_ws if w[0] < data_start_x - snap_margin and not _is_folded_marginal(w)
        ]
        label = " ".join(label_words) if label_words else ""

        # GH-418 step 2: does this row already populate >= 2 numeric lanes,
        # via the same snap rule used below? This is `_looks_tabular`'s own
        # definition of a "data row" (`reconstruct.py:978`,
        # `sum(... >= 2 numeric cells)`), applied one step earlier, and it is
        # computed over EVERY word in the row before any orphan is classified
        # -- an orphan word is (by construction) never inside the snap radius
        # of a lane, so it can never itself change this count, but computing
        # it up front keeps the capture decision independent of word order.
        row_numeric_lanes: set[int] = set()
        for w in row_ws:
            if w[0] < data_start_x - snap_margin and not _is_folded_marginal(w):
                continue
            if _is_folded_marginal(w):
                continue
            best = min(range(len(lane_centers)), key=lambda i: abs(lane_centers[i] - w[0]))
            if (
                abs(lane_centers[best] - w[0]) <= _LANE_X_TOL_PT * _LANE_SNAP_MULT
                and _NUM_TOKEN_RE.match(w[4])
                and _NUMERIC_RE.search(w[4])
            ):
                row_numeric_lanes.add(best)
        is_data_row = len(row_numeric_lanes) >= 2

        # Data cells: assign each word to the nearest lane by x-distance.
        # A lane with no word assigned stays "" (blank / na).
        row_cells = [""] * len(lane_centers)
        orphan_marginals: list[str] = []
        for w in row_ws:
            if w[0] < data_start_x - snap_margin and not _is_folded_marginal(w):
                continue  # already in the label
            best = min(range(len(lane_centers)), key=lambda i: abs(lane_centers[i] - w[0]))
            # The tag is checked BEFORE the snap assignment, not after. #460
            # review: with the order reversed a tagged word that happened to
            # land within the snap radius of a real lane went into that data
            # cell -- contradicting this block's own comment, and doing exactly
            # the misattribution it exists to avoid. A margin note near a
            # column's x is still a margin note.
            if _is_folded_marginal(w):
                # GH-461: a DEDICATED cell, not the label and not an existing
                # lane. #459 put these in the label and I published the result
                # as if it were fine -- it reads `| OLS 2026 |`, silently
                # corrupting the row's identity. That is the same class of
                # wrongness as attaching the note to a data value, just on the
                # stub side, and the test I wrote then ENCODED it by comparing
                # `row[1:]` only.
                #
                # The note is neither a stub nor a datum, so it gets a column of
                # its own. `_clean_grid` drops that column when no row has one,
                # so a page without margin notes is unaffected.
                orphan_marginals.append(w[4])
            elif abs(lane_centers[best] - w[0]) <= _LANE_X_TOL_PT * _LANE_SNAP_MULT:
                existing = row_cells[best]
                row_cells[best] = (existing + " " + w[4]).strip() if existing else w[4]
            elif is_data_row and not _RUNHEAD_RE.search(" ".join([*orphan_marginals, w[4]])):
                # GH-418 step 2: further than the snap radius from every lane,
                # but the row already populates >= 2 numeric lanes -- the same
                # predicate that makes this a "data row" -- so capture the
                # qualifier into the trailing column instead of deleting it.
                # Never into a lane cell (would corrupt a value) and never
                # into the label (would corrupt the row's identity) -- the
                # same discipline GH-461's own capture above already follows.
                # No event: this word is no longer dropped, so it must not be
                # reported as one.
                #
                # The `_is_runhead` guard: `_clean_grid` peels a LEADING row
                # off the finished grid when its joined text reads like a
                # page running-head ("journal/volume/(year)"). That check
                # runs over the WHOLE row, trailing column included -- so a
                # captured word (e.g. "Journal", "Finance" off a reference
                # citation) can flip an otherwise-genuine data row into
                # matching the pattern and get the ENTIRE row deleted, not
                # just the word. That is strictly worse than today's
                # word-only drop, so this ticket must not ship it. Reusing
                # `_is_runhead`/`_RUNHEAD_RE` here (not touching
                # `_clean_grid`, which is shared with an unrelated caller)
                # refuses the capture for exactly the word that would cause
                # it, falling through to the drop+event branch below --
                # the row survives, and the refusal is itself visible via
                # `orphan_drops`.
                orphan_marginals.append(w[4])
            elif orphan_drops is not None:
                # GH-418 step 1: still further than the snap radius from every
                # lane, and the row does not populate >= 2 numeric lanes, so
                # the gate above does not apply and the word is still deleted.
                # This is the residual the panel ruling requires stay
                # measurable -- no cell, no capture, only the visibility is
                # new.
                orphan_drops.append({"word": w[4], "x": round(w[0], 1), "y": round(w[1], 1)})

        # Always emit the label as a first cell so all rows share the same
        # column layout.  An empty label yields "" (empty first cell). The
        # trailing cell is GH-461's margin-note column, empty on rows that have
        # none and dropped entirely by `_clean_grid` when no row does.
        grid_row = [label, *row_cells, " ".join(orphan_marginals)]
        if any(c.strip() for c in grid_row):
            grid.append(grid_row)

    if not grid:
        return None

    # No padding or column-drop here. Every row is exactly `[label] +
    # row_cells` with `row_cells` always `len(lane_centers)` wide (it is
    # initialised as such above and never appended to), so `grid` is already
    # uniform width by construction — the drop step this replaced was dead
    # code. Leaving the all-empty-column drop to `_clean_grid` (called
    # AFTER `_prepend_header_band` prepends the header band, in
    # `rowize_from_word_list`) keeps the header rows' column positions
    # aligned with these data rows': both are built against the same
    # `lane_centers`, so dropping columns here — before the header band is
    # even known — would reindex the data grid's columns first and misalign
    # them against the header rows `_prepend_header_band` builds afterwards
    # (GH-144 review finding 3). It also means a lane with no data in this
    # segment but a name in the header band is no longer deleted before the
    # header gets a chance to populate it.
    return grid, bbox_x0, bbox_y0, bbox_x1, bbox_y1


class _FacadeModule(types.ModuleType):
    """Propagate monkeypatches on the reconstruct facade to owning submodules."""

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        targets = self.__dict__.get("_REEXPORT_TARGETS")
        if targets is not None:
            for mod in targets.get(name, ()):
                setattr(mod, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        targets = self.__dict__.get("_REEXPORT_TARGETS")
        if targets is not None:
            for mod in targets.get(name, ()):
                if hasattr(mod, name):
                    delattr(mod, name)
