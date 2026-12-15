"""Reconstruct markdown grids for born-digital tables that have no ruling lines.

The defect this fixes (found on the owner's real corpus): booktabs-style tables
(top/mid/bottom rules only, the econ-paper norm) make ``page.find_tables()`` (the
default "lines" strategy) return zero tables, so ``extract_structured`` falls back
to ``get_text("text")`` — which dumps the table as a flat 1-D token stream
(``Industry / b / b / s / h / FabPr / 0.253 / ...``). The numbers are char-exact
but the row x column grid is gone.

PyMuPDF's ``find_tables(strategy="text")`` infers columns from text alignment and
DOES recover the grid (validated on Fama-French 1997: correct values in the right
cells). Its bbox is too over-inclusive to use for *localization* (it swallows
surrounding prose), but its *cell extraction* is exactly what we want here. So we
run it only on table-dominant pages, clean the grid (drop empty rows/columns,
strip page running-heads), and keep it only if it still looks like a table.

Word-geometry rowizer (TR-1): when the text-strategy find_tables also over-merges
(whitespace-gutter pages with multiple regions — charts, prose — on the same page),
``rowize_from_words`` segments the page by vertical gaps derived from the page's own
row-height distribution (1.5 × median inter-row gap) and builds a column grid
directly from PyMuPDF word coordinates. This is the correct fallback for CE-style
whitespace-gutter tables that have no ruling lines AND live on a multi-region page.
Crucially, a missing token in a lane produces a blank cell — never a skipped column.

Chart-clip (TR-2): ``chart_region_bboxes`` detects vector-chart clusters on the page
using the same drawing-cluster logic as ``has_chart_marks`` (figures/extractor.py),
then expands each cluster's bbox by the page's own median inter-row word gap so that
nearby text labels (axis tick values, year labels below bars) are included in the
chart region and excluded from the table rowizer.  This fixes the CE p.4 failure mode
where chart tick-label rows at x=54 diluted the historical table's data_row_frac
below the ``_looks_tabular`` threshold.  The chart region is returned as a
placeholder image-ref entry (``![chart region ...](...)``) by
``rowize_from_words_chart_aware`` so reading-order reassembly in
``extract_structured`` can emit it in the correct position.

No model, no Ollama — pure PyMuPDF on the page's own text layer, so every value is
the char-exact native glyph.
"""

from __future__ import annotations

import logging
import sys
from collections import defaultdict

import socr.tables.chart_clusters as _chart_clusters_mod
import socr.tables.lane_gate as _lane_gate_mod
import socr.tables.rowizer as _rowizer_mod
from socr.core.table_grid import NUM_TOKEN_RE as _NUM_TOKEN_RE
from socr.core.table_grid import NUMERIC_RE as _NUMERIC_RE
from socr.tables.chart_clusters import (
    _CHART_CLUSTER_GAP_PT as _CHART_CLUSTER_GAP_PT,
)
from socr.tables.chart_clusters import (
    _CHART_MIN_CLUSTER_AREA_PT2 as _CHART_MIN_CLUSTER_AREA_PT2,
)
from socr.tables.chart_clusters import (
    _DEFAULT_GROUND as _DEFAULT_GROUND,
)
from socr.tables.chart_clusters import (
    _RULE_THINNESS_RATIO as _RULE_THINNESS_RATIO,
)
from socr.tables.chart_clusters import (
    _drawing_bboxes as _drawing_bboxes,
)
from socr.tables.chart_clusters import (
    _drawing_item_bbox as _drawing_item_bbox,
)
from socr.tables.chart_clusters import (
    _expanded_clusters as _expanded_clusters,
)
from socr.tables.chart_clusters import (
    _has_filled_rects_or_thick_strokes as _has_filled_rects_or_thick_strokes,
)
from socr.tables.chart_clusters import (
    _page_ground as _page_ground,
)
from socr.tables.chart_clusters import (
    _paints_nothing as _paints_nothing,
)
from socr.tables.chart_clusters import (
    _point_coords as _point_coords,
)
from socr.tables.chart_clusters import (
    _rect_coords as _rect_coords,
)
from socr.tables.chart_clusters import (
    _same_colour as _same_colour,
)
from socr.tables.chart_clusters import (
    _to_rgb as _to_rgb,
)
from socr.tables.chart_clusters import (
    _union_find_clusters as _union_find_clusters,
)
from socr.tables.chart_clusters import (
    _word_in_any_bbox as _word_in_any_bbox,
)
from socr.tables.chart_clusters import (
    chart_region_bboxes as chart_region_bboxes,
)
from socr.tables.chart_clusters import (
    has_filled_rects_or_thick_strokes as has_filled_rects_or_thick_strokes,
)
from socr.tables.chart_clusters import (
    chart_region_clusters as chart_region_clusters,
)
from socr.tables.chart_clusters import (
    sized_drawing_clusters as sized_drawing_clusters,
)
from socr.tables.column_gutter import (
    detect_column_gutter as _detect_column_gutter,
)
from socr.tables.column_gutter import (
    median_word_gap as _median_word_gap,  # noqa: F401
)
from socr.tables.lane_gate import (
    _LANE_SNAP_MULT as _LANE_SNAP_MULT,
)
from socr.tables.lane_gate import (
    _LANE_X_TOL_PT as _LANE_X_TOL_PT,
)
from socr.tables.lane_gate import (
    _MIN_COLS as _MIN_COLS,
)
from socr.tables.lane_gate import (
    _MIN_DATA_ROW_FRAC as _MIN_DATA_ROW_FRAC,
)
from socr.tables.lane_gate import (
    _MIN_LANES_PER_ROW as _MIN_LANES_PER_ROW,
)
from socr.tables.lane_gate import (
    _MIN_NUMERIC_FRAC as _MIN_NUMERIC_FRAC,
)
from socr.tables.lane_gate import (
    _MIN_ROWS as _MIN_ROWS,
)
from socr.tables.lane_gate import (
    _MIN_TABLE_ROWS as _MIN_TABLE_ROWS,
)
from socr.tables.lane_gate import (
    _OPENERS as _OPENERS,
)
from socr.tables.lane_gate import (
    _ROUNDING_BIN_PT as _ROUNDING_BIN_PT,
)
from socr.tables.lane_gate import (
    _SPLIT_GAP_MIN_PT as _SPLIT_GAP_MIN_PT,
)
from socr.tables.lane_gate import (
    MIN_COLS as MIN_COLS,
)
from socr.tables.lane_gate import (
    MIN_TABLE_ROWS as MIN_TABLE_ROWS,
)
from socr.tables.lane_gate import (
    _adjacent_lane_of as _adjacent_lane_of,
)
from socr.tables.lane_gate import (
    _has_row_labels as _has_row_labels,
)
from socr.tables.lane_gate import (
    _is_lane_numeric as _is_lane_numeric,
)
from socr.tables.lane_gate import (
    _is_numeric_word as _is_numeric_word,
)
from socr.tables.lane_gate import (
    _lane_words as _lane_words,
)
from socr.tables.lane_gate import (
    _lanes_after_merge as _lanes_after_merge,
)
from socr.tables.lane_gate import (
    _merge_unclosed_bracket_words as _merge_unclosed_bracket_words,
)
from socr.tables.lane_gate import (
    _numeric_columns_on_anchor as _numeric_columns_on_anchor,
)
from socr.tables.lane_gate import (
    _numeric_lane_centers as _numeric_lane_centers,
)
from socr.tables.lane_gate import (
    _promote_stub_lanes as _promote_stub_lanes,
)
from socr.tables.lane_gate import (
    _seeded_lane_of as _seeded_lane_of,
)
from socr.tables.lane_gate import (
    has_numeric_columns as has_numeric_columns,
)
from socr.tables.lane_gate import (
    has_recurring_numeric_columns as has_recurring_numeric_columns,
)
from socr.tables.rowizer import (
    _FOLDED_MARGINAL as _FOLDED_MARGINAL,
)
from socr.tables.rowizer import (
    _RUNHEAD_RE as _RUNHEAD_RE,
)
from socr.tables.rowizer import (
    _SPLIT_GAP_MULT as _SPLIT_GAP_MULT,
)
from socr.tables.rowizer import (
    _clean_grid as _clean_grid,
)
from socr.tables.rowizer import (
    _collapse_header_prefix as _collapse_header_prefix,
)
from socr.tables.rowizer import (
    _esc as _esc,
)
from socr.tables.rowizer import (
    _FacadeModule,
)
from socr.tables.rowizer import (
    _fold_marginal_bands as _fold_marginal_bands,
)
from socr.tables.rowizer import (
    _grid_to_markdown as _grid_to_markdown,
)
from socr.tables.rowizer import (
    _is_data_row as _is_data_row,
)
from socr.tables.rowizer import (
    _is_folded_marginal as _is_folded_marginal,
)
from socr.tables.rowizer import (
    _is_header_row as _is_header_row,
)
from socr.tables.rowizer import (
    _is_runhead as _is_runhead,
)
from socr.tables.rowizer import (
    _looks_tabular as _looks_tabular,
)
from socr.tables.rowizer import (
    _prepend_header_band as _prepend_header_band,
)
from socr.tables.rowizer import (
    _rotate_point as _rotate_point,
)
from socr.tables.rowizer import (
    _rotate_rect as _rotate_rect,
)
from socr.tables.rowizer import (
    _rotate_word_bbox as _rotate_word_bbox,
)
from socr.tables.rowizer import (
    _rowize_segment as _rowize_segment,
)
from socr.tables.rowizer import (
    _rowize_word_group as _rowize_word_group,
)
from socr.tables.rowizer import (
    _words_center as _words_center,
)
from socr.tables.rowizer import (
    rowize_from_word_list as rowize_from_word_list,
)
from socr.tables.rowizer import (
    rowize_from_words as rowize_from_words,
)
from socr.tables.rowizer import (
    rowize_from_words_chart_aware as rowize_from_words_chart_aware,
)

# Private aliases so same-package callers (native_verifier, header_repair)
# keep importing ``_NUM_TOKEN_RE`` from here. Canonical names live in
# ``socr.core.table_grid`` (#175).

logger = logging.getLogger(__name__)

# GH-144 review finding 4: rejecting a text-strategy grid for destroying a
# numeric token is only logged here, not surfaced at page/document/CLI level
# (`born_digital.py` / `orchestrator.py` are out of scope for this file's
# write set — see GH-147 A2, running concurrently). Tracked as a follow-up
# rather than implemented here; referenced in the warning below so the log
# line points at the open gap instead of looking resolved.
_SILENT_LOSS_FOLLOWUP_ISSUE = 195

# Performance guard, not a data threshold: PyMuPDF's text-strategy find_tables
# cost grows ~quadratically with the token count, and on dense non-table pages
# that slip through the columnar gate (reference lists, full-page equation pages)
# it can run for minutes. A genuine data table is a few hundred words (Fama-French
# p8 = 213). Skip pages far above that — they are both slow and unlikely to be a
# clean table. Raise if a legitimately huge table is ever missed.
_MAX_PAGE_WORDS = 1500


def reconstruct_table_regions(
    page,
    *,
    rejections: list[dict] | None = None,
    orphan_drops: list[dict] | None = None,
) -> list[tuple[object, str]]:
    """Return ``(rect, markdown)`` pairs for text-aligned tables on ``page``.

    Same shape as the lines-strategy path in ``extract_structured`` so the caller
    can interleave them with prose identically. Never raises.

    GH-144: the text-strategy grid from ``page.find_tables(strategy="text")``
    infers lane boundaries from whitespace alignment, and on booktabs-style
    label+value rows (single internal space in the label, a space RUN before
    the first value) a lane boundary can land strictly inside a numeric
    token's own bbox — splitting ``0.67`` into ``0`` + ``.67`` at the grid-
    construction call itself (see
    ``docs/plans/gh144-rowizer-destroys-values/logs/2026-08-12_A1-boundary-diagnosis.md``).
    ``_destroyed_numeric_tokens`` detects this per table by re-locating each
    native numeric token's raw extract() cell and checking the token string
    survives verbatim; on detection the text-strategy grid is rejected and
    the already-proven-lossless word-geometry rowizer (``rowize_from_word_list``)
    is used instead, scoped to a TIGHT bbox built from ``_numeric_row_bbox``
    (the union of this table's rows that actually carry a numeric cell) — not
    the destroyed table's own ``bbox`` and not the page's full word list. Both
    were tried first: the table's own whitespace-inferred ``bbox`` routinely
    overruns into whatever text sits just beneath the last data row (that is
    how the notes paragraph ended up inside the destroyed grid at all), and
    the unclipped full page merges the table with that same trailing text
    because the table-to-notes gap can be smaller than the rowizer's own
    y-gap split threshold. Scoping to the numeric rows' own union avoids both.

    GH-789: pass a list as ``orphan_drops`` to receive the drop records from
    the destroyed-token fallback's own call to ``rowize_from_word_list`` below
    -- the one call site of that function which, before this, reported no
    orphan-drop events at all. Threaded through unconditionally so the
    destroyed-token path is instrumented the same as every other rowizer
    entry point (GH-418 step 1).

    GH-195: pass a list as ``rejections`` to receive one record per rejected
    table (``{"bbox", "destroyed_count", "values"}``). The rejection was
    previously visible only as a ``logger.warning`` inside this function, so a
    corpus run could not distinguish "every table rendered cleanly on the first
    strategy" from "a grid was actively destroying values and had to be rejected
    and rebuilt" — the house rule requires the second to surface at page,
    document, metadata and CLI level, not only in a log. An out-parameter rather
    than a changed return type: every caller of this function unpacks
    ``(rect, markdown)`` pairs, and widening the tuple would touch all of them
    for a signal only one caller wants.

    GH-152: an unclipped ``page.find_tables(strategy="text")`` call sees BOTH
    tables when two are printed side by side in separate x-bands, and merges
    them into one grid — worse than losing structure, the merged grid ships
    each row's LABEL from one table glued to the OTHER table's values,
    because the lane/label boundary that call infers is computed once across
    both tables. Detect a single column gutter with the same detector
    ``rowize_from_word_list`` uses (``_detect_column_gutter``, reusing
    ``ALIGNED_RUN_GAP_MAX_WORD_SPACES`` — no new threshold) and, only when
    BOTH sides independently carry their own label column
    (``_has_row_labels`` — the same guard that stops a single wide table's
    own label→value gap from being mis-split), run ``find_tables`` again
    with an explicit ``clip`` per band instead of the unclipped page-wide
    call. Deliberately NOT gated on ``has_numeric_columns`` /
    ``_MIN_LANES_PER_ROW`` (per the GH-152 plan's wave-3 ruling): that gate
    needs three numeric lanes co-occupied per row, and a genuine two-table
    page can be a 1- or 2-lane schema on one or both sides. Any doubt — no
    gutter, one side has no label column, or either band comes back empty —
    falls through to today's single unclipped call, unchanged.

    Deliberately does not reorder across bands: this file returns
    ``(rect, markdown)`` pairs left-band-first then right-band-first, and the
    sole caller (``born_digital.py``) re-sorts everything it collects by
    ``y0`` alone. Correct left-to-right reading order is therefore a known
    remainder, not delivered here — it would need a change to that file's
    own sort, which is out of scope for this ticket.
    """
    try:
        # Structural gate: only reconstruct where numbers actually form a grid
        # (multiple numeric lanes co-occupied per row). This skips references /
        # prose pages that the cheap columnar heuristic false-fires on — and which
        # make text-strategy run for minutes — without the truncation risk of
        # clipping to a rule band. The word cap stays as a final cost backstop.
        if not has_numeric_columns(page):
            return []
        words = page.get_text("words")
        if len(words) > _MAX_PAGE_WORDS:
            logger.debug("skipping text-strategy reconstruct: page too dense")
            return []
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("text-strategy find_tables failed: %s", exc)
        return []

    try:
        gutter_x = _detect_column_gutter(words)
    except Exception:  # pragma: no cover - defensive
        gutter_x = None

    if gutter_x is not None:
        left_words = [w for w in words if w[2] <= gutter_x]
        right_words = [w for w in words if w[0] >= gutter_x]
        if (
            left_words
            and right_words
            and _has_row_labels(left_words)
            and _has_row_labels(right_words)
        ):
            try:
                left_out = _reconstruct_table_regions_for_words(
                    page,
                    left_words,
                    clip=_clip_rect_for_words(left_words),
                    rejections=rejections,
                    orphan_drops=orphan_drops,
                )
                right_out = _reconstruct_table_regions_for_words(
                    page,
                    right_words,
                    clip=_clip_rect_for_words(right_words),
                    rejections=rejections,
                    orphan_drops=orphan_drops,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("band-scoped text-strategy reconstruct failed: %s", exc)
                left_out, right_out = [], []
            if left_out and right_out:
                return left_out + right_out

    return _reconstruct_table_regions_for_words(
        page, words, rejections=rejections, orphan_drops=orphan_drops
    )


#: #887: glyphs a PDF may set as a SEPARATE word in front of a number's digits.
#: U+2212 MINUS SIGN is the typeset minus; the en dash and ASCII hyphen are what
#: many papers actually use for it.
_SIGN_GLYPHS = frozenset({"\u2212", "\u2013", "-"})


def starts_a_number(text: str) -> bool:
    """A digit, or a leading decimal point followed by a digit (``.23``)."""
    return text[:1].isdigit() or (text[:1] == "." and text[1:2].isdigit())


def _same_line(a, b) -> bool:
    """Whether two PyMuPDF word tuples sit in the same block and line."""
    return a[5:7] == b[5:7]


def _flush_on_the_left(sign, all_words) -> bool:
    """A range or compound hyphen ("1990-2000") abuts BOTH neighbours; a minus
    abuts only the digits after it. Measured on the affected
    pages: of 145 detached minus signs, none was flush against anything on its
    left -- 144 open their own text line, 1 sits 6.03pt after its neighbour.
    So refusing a sign that is flush on BOTH sides costs nothing observed and
    blocks the one shape that is geometrically a range, not a minus."""
    return any(
        w is not sign and _same_line(w, sign) and w[0] < sign[0] and w[2] >= sign[0]
        for w in all_words
    )


def detached_sign_pairs(words: list) -> list[tuple[tuple, tuple]]:
    """Every ``(sign_word, digit_word)`` pair the PDF prints as ONE signed number.

    The single words-only statement of the #887 contact criterion, shared by
    the ``find_tables`` cell merge (``_reattach_detached_signs``) and the
    native-first ship gate (GH-916 P2), so the two cannot disagree about what
    counts as a sign. A pair is a one-glyph sign word and a digit-leading word
    on the same block/line whose left edge lies inside the sign's extent
    (``s.x1 >= d.x0 >= s.x0``, gap 0.00 on every measured case), where the sign
    is not itself flush against a word on its left (a range, not a minus). A
    placeholder dash in a cell of its own is separated by a column gap and is
    never paired.
    """
    signs = [w for w in words if w[4] in _SIGN_GLYPHS]
    if not signs:
        return []
    digits = [w for w in words if starts_a_number(w[4])]
    pairs: list[tuple[tuple, tuple]] = []
    for s in signs:
        if _flush_on_the_left(s, words):
            continue
        for d in digits:
            if _same_line(s, d) and s[2] >= d[0] >= s[0]:
                pairs.append((s, d))
    return pairs


def _reattach_detached_signs(grid: list, table, words: list) -> list:
    """Move a minus sign back onto its number when a column boundary split them (#887).

    Some PDFs set a negative number's sign as its own one-glyph word, touching the
    digits. ``find_tables``' text strategy can then put a column boundary BETWEEN
    the sign and the digits: the sign ships at the end of the left neighbour's
    cell and the value ships unsigned -- ``-0.25`` becomes ``0.25``, a wrong number
    that the numeric-multiset guards cannot see, because both pieces are still on
    the page.

    Repaired only on geometric evidence that the two pieces are ONE printed
    token: ``detached_sign_pairs`` (the shared contact criterion), with the sign
    inside the left cell and the digits inside the right cell.
    """
    rows = getattr(table, "rows", None)
    if not rows or not words:
        return grid

    def _inside(word, bbox) -> bool:
        cx = (word[0] + word[2]) / 2
        cy = (word[1] + word[3]) / 2
        return bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]

    contact = detached_sign_pairs(words)
    if not contact:
        return grid
    repaired = [list(r) for r in grid]
    for r, row in enumerate(rows):
        if r >= len(repaired):
            break
        cells = list(getattr(row, "cells", []) or [])
        texts = repaired[r]
        for c in range(min(len(cells), len(texts)) - 1):
            left_box, right_box = cells[c], cells[c + 1]
            left, right = texts[c], texts[c + 1]
            if left_box is None or right_box is None or not left or not right:
                continue
            left_s, right_s = left.rstrip(), right.lstrip()
            if not left_s or left_s[-1] not in _SIGN_GLYPHS or not starts_a_number(right_s):
                continue
            joined = any(_inside(s, left_box) and _inside(d, right_box) for s, d in contact)
            if not joined:
                continue
            texts[c] = left_s[:-1].rstrip()
            texts[c + 1] = left_s[-1] + right_s
    return repaired


def _clip_rect_for_words(words: list):
    """``fitz.Rect`` covering exactly these words.

    Used as ``find_tables(clip=...)``'s boundary so a GH-152 band's own call
    cannot read text across the gutter into the other table.
    """
    import fitz

    x0 = min(w[0] for w in words)
    y0 = min(w[1] for w in words)
    x1 = max(w[2] for w in words)
    y1 = max(w[3] for w in words)
    return fitz.Rect(x0, y0, x1, y1)


def _reconstruct_table_regions_for_words(
    page,
    words: list,
    *,
    clip: object | None = None,
    rejections: list[dict] | None = None,
    orphan_drops: list[dict] | None = None,
) -> list[tuple[object, str]]:
    """Text-strategy ``find_tables`` + destroyed-token fallback, scoped to ``words``.

    Shared body for ``reconstruct_table_regions``'s whole-page call and its
    GH-152 per-band calls. ``words`` and ``clip`` (when given) must describe
    the SAME region — the destroyed-token check and its rowizer fallback
    below read only from ``words``, so a band call never sees a word from the
    other band.
    """
    import fitz

    try:
        if clip is not None:
            result = page.find_tables(
                clip=clip, vertical_strategy="text", horizontal_strategy="text"
            )
        else:
            result = page.find_tables(vertical_strategy="text", horizontal_strategy="text")
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("text-strategy find_tables failed: %s", exc)
        return []

    out: list[tuple[object, str]] = []
    for table in getattr(result, "tables", []):
        try:
            grid = table.extract()
        except Exception:
            continue
        grid = _reattach_detached_signs(grid, table, words)
        cleaned = _clean_grid(grid)
        if not _looks_tabular(cleaned):
            continue

        # Scope both the destruction check and the fallback to this table's
        # own numeric-bearing rows (GH-144 review finding 2) — not
        # `table.bbox`, which is whitespace-inferred by find_tables and
        # routinely overruns past the last numeric row into whatever text
        # sits just beneath it (that is how the notes paragraph ended up
        # inside this very grid). A numeral caught in that overrun with no
        # containing cell (an axis tick, a page number) would otherwise be
        # counted "destroyed" and reject an otherwise-good grid.
        numeric_scope = _numeric_row_bbox(table, grid, words)
        if numeric_scope is None:
            # GH-197, corrected after review of PR #254.
            #
            # The first version of this fix SKIPPED the destruction check here,
            # reasoning that `None` means the table has no numeric value, so
            # nothing could have been destroyed. That inference is backwards.
            # `_numeric_row_bbox` derives `None` from the ALREADY-CORRUPTED
            # extracted grid — it means no cell's whitespace pieces are all
            # numeric-token-shaped — and corruption is one of the things that
            # makes a cell stop looking numeric. A native `0.67` whose cell came
            # back `0.6x` yields `None` PRECISELY BECAUSE it was destroyed, while
            # `_looks_tabular` still admits the grid on its embedded digits. The
            # skip therefore blinded the check on exactly the pages it exists to
            # catch: measured on that shape, four destroyed tokens
            # (0.67, 0.12, 1.10, 0.14) went undetected.
            #
            # What #197 actually asks for is narrower: do not scope the check to
            # `table.bbox`. So scope it to the union of the table's own ROW
            # rects instead. That excludes the whitespace-inferred OVERRUN below
            # the last row — the note / axis tick / page number that produced
            # #197's false positive — by construction, while still covering every
            # real row, so a corrupted grid is still inspected.
            numeric_scope = _row_union_bbox(table)
            if numeric_scope is None:
                # No rows at all: nothing to scope to, and nothing to check.
                md = _grid_to_markdown(cleaned)
                if md:
                    out.append((fitz.Rect(table.bbox), md))
                continue
            logger.debug(
                "reconstruct_table_regions: no numeric-bearing CELL in region %s "
                "(the grid may itself be the corruption) — checking destruction "
                "against the union of the table's own rows, not table.bbox",
                table.bbox,
            )
        destroyed = _destroyed_numeric_tokens(words, table, grid, numeric_scope)
        if destroyed:
            values = [rec["value"] for rec in destroyed]
            if rejections is not None:
                rejections.append(
                    {
                        "bbox": tuple(fitz.Rect(table.bbox)),
                        "destroyed_count": len(destroyed),
                        "values": values,
                    }
                )
            logger.warning(
                "reconstruct_table_regions: text-strategy grid destroyed %d numeric "
                "token(s) %s in region %s — rejecting the text-strategy grid, falling "
                "back to the word-geometry rowizer scoped to the table's numeric rows "
                "(follow-up: GH-%s tracks surfacing this at page/document/CLI level)",
                len(destroyed),
                values,
                table.bbox,
                _SILENT_LOSS_FOLLOWUP_ISSUE,
            )
            # Fall back on the word-geometry rowizer, but scope it to a TIGHT
            # bbox derived from this table's own numeric rows — not the raw,
            # unclipped page (the trailing-notes gap is smaller than the
            # rowizer's own split threshold, so an unclipped call merges the
            # notes paragraph into the same segment and fragments it) and not
            # the destroyed table's own `bbox` (see above). The tight bbox is
            # the union of only the rows that contain at least one numeric
            # cell: a data-driven boundary, not a tuned constant, and it is
            # exactly the rows a numeric table owns.
            # GH-144 A2b: a header band carries no numeric cell, so the tight
            # numeric-row scope by construction excludes it — extend it to also
            # cover a preceding lane-snapping header band, or
            # `_prepend_header_band` downstream has nothing to prepend (review
            # finding 3).
            #
            # GH-197: `numeric_scope is None` can no longer reach here — that case
            # returns above without ever computing `destroyed` — so the former
            # "broaden to the full page word list" branch is gone rather than left
            # as unreachable code behind a warning that can never fire.
            tight = _extend_scope_for_header(numeric_scope, words)
            scoped_words = [w for w in words if tight.contains(fitz.Point(w[0], w[1]))]
            from socr.core.born_digital import upright_rotation_for

            rotation = upright_rotation_for(page, clip=tight)
            rowized = rowize_from_word_list(
                scoped_words,
                rotation=rotation,
                page_rect=page.rect,
                orphan_drops=orphan_drops,
            )
            if rowized:
                out.extend(rowized)
            # Whether or not the scoped fallback found anything usable, this
            # table's own text-strategy grid is rejected — move on to the
            # next table in `result.tables` rather than abandoning the ones
            # already collected in `out` (GH-144 review finding 1: a
            # multi-table page must not lose its other, undamaged tables).
            continue

        md = _grid_to_markdown(cleaned)
        if md:
            out.append((fitz.Rect(table.bbox), md))
    return out


def _cell_has_numeric_token(cell) -> bool:
    """True if a raw cell is entirely numeric-token-shaped, tolerant of the
    noise ``table.extract()`` leaves in a RAW cell (embedded newlines,
    padding, or more than one space-separated value merged into a single
    cell).

    ``_NUM_TOKEN_RE`` is anchored (``^...$``) and was written to match a
    single already-split token; matching it directly against a raw
    ``extract()`` cell (GH-144 review finding 3) misses ``"0.67\\n"``, a
    padded cell, or a multi-value cell, silently shrinking the numeric-row
    scope this predicate feeds. Splitting on whitespace and requiring EVERY
    piece to match keeps the exact same anchored regex — no new numeric
    grammar — while tolerating the raw cell's own formatting noise.

    Deliberately ``all()``, not ``any()``: a prose cell that merely contains
    a numeral (``"is 106 obser"`` — a notes sentence split mid-word by the
    text-strategy grid) must NOT count as a numeric cell, or a stray digit
    like a sample size or an axis tick pulls the whole prose row into the
    numeric-row scope this predicate feeds (finding 2's own example, "106",
    reproduced verbatim by an ``any()`` version of this check against
    ``tests/test_region_overlap_gh145.py``'s own fixture).
    """
    if cell is None:
        return False
    toks = str(cell).split()
    return bool(toks) and all(_NUM_TOKEN_RE.match(tok) for tok in toks)


def _row_union_bbox(table):
    """Union of a table's own row rects, or ``None`` when it has no rows (GH-197).

    The fallback destruction scope when no cell looks numeric. Deliberately NOT
    ``table.bbox``: that rectangle is whitespace-inferred by ``find_tables`` and
    routinely overruns past the last real row into the notes paragraph beneath
    it, and a numeral caught in that overrun has no containing cell and would be
    miscounted as destroyed. The row union stops at the last row, so the overrun
    is excluded by construction while every real row is still inspected.
    """
    try:
        import fitz
    except ImportError:  # pragma: no cover
        return None
    rects = [
        fitz.Rect(row.bbox)
        for row in (getattr(table, "rows", []) or [])
        if getattr(row, "bbox", None) is not None
    ]
    if not rects:
        return None
    union = rects[0]
    for r in rects[1:]:
        union = union | r
    return union


def _numeric_row_bbox(table, grid: list[list], words: list):
    """Return the ``fitz.Rect`` union of ``table``'s rows that carry a numeric
    cell, or ``None`` if none do.

    Used to re-scope both the destruction check and the word-geometry
    rowizer fallback when the text-strategy grid is rejected for destroying
    a numeric token: `table.bbox` itself is whitespace-inferred and can
    overrun past the table's real content into whatever text sits just
    beneath it (see ``reconstruct_table_regions``). A row that contains no
    numeric cell (``_cell_has_numeric_token``) is not part of the numeric
    table this rejection concerns — data-driven, not a tuned threshold.

    Unions each qualifying row's ``table.rows[n].bbox`` with the native
    bbox of every WORD whose centre falls inside that row rect. PyMuPDF's
    row bbox is a layout cell rect, not a glyph-tight one, and can sit a
    point or two inside a word's own native bbox (e.g. a row bbox
    ``y0=96.96`` while its own label word's native bbox starts at
    ``y0=94.33``); unioning the row bbox alone would then silently exclude
    that word from the scope built here — the same class of silent loss
    this whole rejection path exists to prevent.
    """
    try:
        import fitz
    except ImportError:
        return None

    rect = None
    for n, row in enumerate(getattr(table, "rows", [])):
        grid_row = grid[n] if n < len(grid) else None
        if grid_row is None:
            continue
        if not any(_cell_has_numeric_token(cell) for cell in grid_row):
            continue
        row_bbox = getattr(row, "bbox", None)
        if row_bbox is None:
            continue
        orig = fitz.Rect(row_bbox)
        r = fitz.Rect(row_bbox)
        # Test containment against `orig` (frozen), never the growing `r`:
        # testing against `r` while also expanding it would let one
        # absorbed word's bbox grow the rect enough to catch the NEXT word
        # in iteration order, cascading arbitrarily far down the page
        # instead of staying local to this row.
        for w in words:
            wcx, wcy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
            if orig.x0 <= wcx <= orig.x1 and orig.y0 <= wcy <= orig.y1:
                r = r | fitz.Rect(w[0], w[1], w[2], w[3])
        rect = r if rect is None else rect | r
    return rect


def _cell_contains_centre(cell, cx: float, cy: float) -> bool:
    """True if ``cell`` (an ``(x0, y0, x1, y1)`` tuple) contains point ``(cx, cy)``.

    Half-open membership matching PyMuPDF ``Table.extract()``'s own cell-fill
    convention (``x0 <= cx < x1 and y0 <= cy < y1``) so a point sitting exactly
    on a shared boundary belongs to the cell whose LOW edge it touches, not
    both neighbours. Returns ``False`` when ``cell`` is ``None`` (an unfilled
    / merged-away cell position has no rect to test against).
    """
    if cell is None:
        return False
    x0, y0, x1, y1 = cell
    return x0 <= cx < x1 and y0 <= cy < y1


def _destroyed_numeric_tokens(words: list, table, grid: list[list], scope_bbox) -> list[dict]:
    """Return one record per native numeric token the text-strategy grid destroyed.

    For every numeric native token on the page whose centre point falls
    inside ``scope_bbox`` (the caller-supplied scope for this table — tokens
    elsewhere are not this table's concern), locate the raw
    ``table.rows[n].cells[c]`` rect containing that centre (rows/cells
    index-align with ``table.extract()``'s nested loops), then check the
    token's exact string is a literal substring of the corresponding RAW
    ``grid[n][c]`` cell (never the ``_clean_grid`` output — cleaning
    drops/reindexes columns and would mis-map).

    ``scope_bbox`` is expected to be the union of this table's own
    numeric-bearing rows (``_numeric_row_bbox``), not ``table.bbox``:
    ``table.bbox`` is whitespace-inferred by ``find_tables`` and routinely
    overruns into notes/prose text below the table, and a numeral caught in
    that overrun with no containing cell (an axis tick, a page number) would
    otherwise be counted "destroyed" and reject an otherwise-good grid
    (GH-144 review finding 2). The caller decides the fallback scope when
    ``_numeric_row_bbox`` returns ``None``; this function only ever tests
    against whatever rect it is given.

    Conservative by construction: any ambiguity is counted as destroyed, never
    silently skipped —

    - no cell rect contains the token's centre ("no-cell"),
    - the containing table cell is itself ``None`` ("cell=None", the merged-
      cell case — inferred from the table containing at least one ``None``
      cell elsewhere, since a ``None`` cell can never match
      ``_cell_contains_centre``'s membership test directly),
    - the aligned ``grid[n][c]`` position is out of range or ``None``
      ("grid-missing" / "grid-none"),
    - or the token string is not a literal substring of that raw cell text
      ("boundary-split", carrying the containing cell rect and, as a
      diagnostic only (not part of the reject decision), any cell x-edge that
      sits strictly inside the token's own bbox — the mechanism A1 measured).

    No page-level ``Counter``, no boundary-intersection count, no fuzzy
    normalisation, no new threshold — exact string survival, scoped per table.
    """
    try:
        import fitz
    except ImportError:  # pragma: no cover
        return []

    bbox = fitz.Rect(scope_bbox)
    rows = getattr(table, "rows", [])
    has_none_cell = any(
        cell is None for row in rows for cell in (getattr(row, "cells", None) or [])
    )

    # GH-198: imported lazily, the same way `_is_data_row` does it — native_verifier
    # imports `_NUM_TOKEN_RE` from THIS module, so a top-level import is a cycle.
    from socr.tables.native_verifier import is_numeric_token, strip_presentation

    records: list[dict] = []
    for w in words:
        text = w[4]
        # GH-198: the bare anchored `_NUM_TOKEN_RE` skips the decorated forms this
        # repo already treats as values everywhere else — `0.67***`, unicode minus
        # `−0.253`, `$0.67`, `.034`. A text-strategy grid that splits `0.67***` the
        # same way it splits `0.67` would never be rejected, and the page would ship
        # a silent wrong number: the ORIGINAL GH-144 defect, just wearing a
        # significance star. `is_numeric_token` strips presentation first (GH-103 /
        # GH-206) and is the predicate the rest of the pipeline already uses.
        #
        # Kept as a UNION with the old predicate rather than a swap. A swap would be
        # a behaviour change in both directions; this one only ever ADDS candidates,
        # so no token that was checked before can stop being checked now.
        if not (is_numeric_token(text) or (_NUM_TOKEN_RE.match(text) and _NUMERIC_RE.search(text))):
            continue
        x0, y0, x1, y1 = w[0], w[1], w[2], w[3]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if cx < bbox.x0 or cx >= bbox.x1 or cy < bbox.y0 or cy >= bbox.y1:
            continue  # outside this table's scope — not this table's concern

        containing = None
        row_idx = col_idx = None
        for n, row in enumerate(rows):
            cells = getattr(row, "cells", None) or []
            for c, cell in enumerate(cells):
                if _cell_contains_centre(cell, cx, cy):
                    containing = cell
                    row_idx, col_idx = n, c
                    break
            if containing is not None:
                break

        if containing is None:
            reason = "cell=None" if has_none_cell else "no-cell"
            records.append({"value": text, "bbox": (x0, y0, x1, y1), "boundary": reason})
            continue

        grid_row = grid[row_idx] if row_idx is not None and row_idx < len(grid) else None
        raw_cell = grid_row[col_idx] if grid_row is not None and col_idx < len(grid_row) else None
        if grid_row is None or col_idx >= len(grid_row):
            records.append({"value": text, "bbox": (x0, y0, x1, y1), "boundary": "grid-missing"})
            continue
        if raw_cell is None:
            records.append({"value": text, "bbox": (x0, y0, x1, y1), "boundary": "grid-none"})
            continue

        # GH-198: survival is widened on the SAME axis as the candidate filter, or
        # the widening would manufacture false rejections. A grid may legally drop
        # decoration the native layer carries (the star typeset separately, the
        # currency symbol living in the caption), so a token counts as surviving if
        # either its exact string is present OR its presentation-stripped form
        # survives in the presentation-stripped cell. The VALUE is what must not be
        # destroyed; the star is not the value.
        survives = text in raw_cell or (
            strip_presentation(text) in strip_presentation(raw_cell)
            if strip_presentation(text)
            else False
        )
        if not survives:
            cell_x0, _cell_y0, cell_x1, _cell_y1 = containing
            edge_inside = None
            if cell_x0 > x0 and cell_x0 < x1:
                edge_inside = cell_x0
            elif cell_x1 > x0 and cell_x1 < x1:
                edge_inside = cell_x1
            records.append(
                {
                    "value": text,
                    "bbox": (x0, y0, x1, y1),
                    "boundary": {
                        "reason": "boundary-split",
                        "cell": containing,
                        "raw_cell_text": raw_cell,
                        "edge_inside_token_bbox": edge_inside,
                    },
                }
            )
    return records


def _extend_scope_for_header(tight, words: list):
    """Extend ``tight`` upward to include a preceding lane-snapping header band.

    GH-144 review finding 3: ``tight`` (``_numeric_row_bbox``) is, by
    construction, the union of rows that carry a numeric cell — a header
    band carries none, so scoping the fallback rowizer's word list to
    ``tight`` alone silently excludes the header from ``scoped_words``
    before ``rowize_from_word_list`` ever runs, making
    ``_prepend_header_band`` (A2b) a no-op exactly when A2 fires: it cannot
    prepend a header word that was never in scope to begin with.

    Mirrors ``_prepend_header_band``'s own absorption rule so the two stay
    consistent: walk upward from ``tight``'s top edge, row by row, absorbing
    a row only while every word in it snaps to one of ``tight``'s own
    numeric-lane x-centres and the row itself carries no numeric token (a
    header names columns, it does not contain their values). Stops at the
    first row that fails either test — an unrelated title/subtitle/running
    -head line above the header, or a second data row from a distinct table
    stacked directly above this one. Returns ``tight`` unchanged when there
    is no lane geometry to snap to or nothing above it qualifies.
    """
    try:
        import fitz
    except ImportError:
        return tight

    in_scope = [w for w in words if tight.contains(fitz.Point(w[0], w[1]))]
    num_words = [w for w in in_scope if _is_numeric_word(w)]
    lane_centers = _numeric_lane_centers(num_words)
    if lane_centers is None:
        return tight

    snap_radius = _LANE_X_TOL_PT * _LANE_SNAP_MULT

    def _snaps(word: tuple) -> bool:
        return min(abs(c - word[0]) for c in lane_centers) <= snap_radius

    rows_by_y: dict[int, list] = defaultdict(list)
    for w in words:
        rows_by_y[round(w[1])].append(w)

    # Compare against the rounded boundary, not the raw float `tight.y0`:
    # `rows_by_y`'s keys are `round(w[1])`, so a boundary row's own rounded
    # key can be numerically LESS than `tight.y0` itself (e.g. round(94.325)
    # == 94 < 94.325) and get treated as "above" its own row, breaking the
    # walk immediately on the row that defines the scope instead of ever
    # reaching the real header above it.
    boundary_y = round(tight.y0)
    above_ys = sorted((y for y in rows_by_y if y < boundary_y), reverse=True)
    new_y0 = tight.y0
    for y in above_ys:
        row_ws = rows_by_y[y]
        if (
            not row_ws
            or any(_is_numeric_word(w) for w in row_ws)
            or not all(_snaps(w) for w in row_ws)
        ):
            break
        new_y0 = min(new_y0, min(w[1] for w in row_ws))

    if new_y0 == tight.y0:
        return tight
    return fitz.Rect(tight.x0, new_y0, tight.x1, tight.y1)


_REEXPORT_TARGETS = {
    "_NUM_TOKEN_RE": (_lane_gate_mod, _rowizer_mod),
    "_NUMERIC_RE": (_lane_gate_mod, _rowizer_mod),
    "_detect_column_gutter": (_rowizer_mod,),
    "_CHART_CLUSTER_GAP_PT": (_chart_clusters_mod,),
    "_CHART_MIN_CLUSTER_AREA_PT2": (_chart_clusters_mod,),
    "_DEFAULT_GROUND": (_chart_clusters_mod,),
    "_RULE_THINNESS_RATIO": (_chart_clusters_mod,),
    "_drawing_bboxes": (_chart_clusters_mod,),
    "_drawing_item_bbox": (_chart_clusters_mod,),
    "_expanded_clusters": (_chart_clusters_mod,),
    "_has_filled_rects_or_thick_strokes": (_chart_clusters_mod,),
    "_page_ground": (_chart_clusters_mod,),
    "_paints_nothing": (_chart_clusters_mod,),
    "_point_coords": (_chart_clusters_mod,),
    "_rect_coords": (_chart_clusters_mod,),
    "_same_colour": (_chart_clusters_mod,),
    "_to_rgb": (_chart_clusters_mod,),
    "_union_find_clusters": (_chart_clusters_mod,),
    "_word_in_any_bbox": (_chart_clusters_mod, _rowizer_mod),
    "chart_region_bboxes": (_chart_clusters_mod, _rowizer_mod),
    "chart_region_clusters": (_chart_clusters_mod,),
    "sized_drawing_clusters": (_chart_clusters_mod,),
    "_LANE_SNAP_MULT": (_lane_gate_mod, _rowizer_mod),
    "_LANE_X_TOL_PT": (_lane_gate_mod, _rowizer_mod),
    "_MIN_COLS": (_lane_gate_mod, _rowizer_mod),
    "_MIN_DATA_ROW_FRAC": (_lane_gate_mod, _rowizer_mod),
    "_MIN_LANES_PER_ROW": (_lane_gate_mod, _rowizer_mod),
    "_MIN_NUMERIC_FRAC": (_lane_gate_mod, _rowizer_mod),
    "_MIN_ROWS": (_lane_gate_mod, _rowizer_mod),
    "_MIN_TABLE_ROWS": (_lane_gate_mod, _rowizer_mod),
    "_OPENERS": (_lane_gate_mod,),
    "_ROUNDING_BIN_PT": (_lane_gate_mod,),
    "_SPLIT_GAP_MIN_PT": (_lane_gate_mod, _chart_clusters_mod, _rowizer_mod),
    "MIN_COLS": (_lane_gate_mod,),
    "MIN_TABLE_ROWS": (_lane_gate_mod,),
    "_adjacent_lane_of": (_lane_gate_mod,),
    "_has_row_labels": (_lane_gate_mod, _rowizer_mod),
    "_is_lane_numeric": (_lane_gate_mod,),
    "_is_numeric_word": (_lane_gate_mod, _rowizer_mod),
    "_lane_words": (_lane_gate_mod,),
    "_lanes_after_merge": (_lane_gate_mod, _rowizer_mod),
    "_merge_unclosed_bracket_words": (_lane_gate_mod, _rowizer_mod),
    "_numeric_columns_on_anchor": (_lane_gate_mod,),
    "_numeric_lane_centers": (_lane_gate_mod,),
    "_promote_stub_lanes": (_lane_gate_mod, _rowizer_mod),
    "_seeded_lane_of": (_lane_gate_mod,),
    "has_numeric_columns": (_lane_gate_mod, _rowizer_mod),
    "has_recurring_numeric_columns": (_lane_gate_mod,),
    "_FOLDED_MARGINAL": (_rowizer_mod,),
    "_RUNHEAD_RE": (_rowizer_mod,),
    "_SPLIT_GAP_MULT": (_rowizer_mod,),
    "_clean_grid": (_rowizer_mod,),
    "_collapse_header_prefix": (_rowizer_mod,),
    "_esc": (_rowizer_mod,),
    "_fold_marginal_bands": (_rowizer_mod,),
    "_grid_to_markdown": (_rowizer_mod,),
    "_is_data_row": (_rowizer_mod,),
    "_is_folded_marginal": (_rowizer_mod,),
    "_is_header_row": (_rowizer_mod,),
    "_is_runhead": (_rowizer_mod,),
    "_looks_tabular": (_rowizer_mod,),
    "_prepend_header_band": (_rowizer_mod,),
    "_rotate_point": (_rowizer_mod,),
    "_rotate_rect": (_rowizer_mod,),
    "_rotate_word_bbox": (_rowizer_mod,),
    "_rowize_segment": (_rowizer_mod,),
    "_rowize_word_group": (_rowizer_mod,),
    "_words_center": (_rowizer_mod,),
    "rowize_from_word_list": (_rowizer_mod,),
    "rowize_from_words": (_rowizer_mod,),
    "rowize_from_words_chart_aware": (_rowizer_mod,),
}
sys.modules[__name__].__class__ = _FacadeModule
