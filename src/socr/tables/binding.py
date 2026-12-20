"""Binding oracle — geometric cell-level binding between a born-digital page's
native word layer and a model-authored markdown grid.

Pure module. No I/O, no ``fitz`` import, no model calls. Input is exactly what
``page.get_text("words")`` returns (a list of ``(x0, y0, x1, y1, text, block,
line, word)`` tuples) plus the candidate's authored markdown text.

## Why this exists

Every multiset-based check in this codebase (the old ``_value_guard`` in
``native_verifier.py``) is blind to the failure mode that actually ships
wrong: a **flattened** table has an identical numeric multiset to a correctly
bound one — the values are all present, just attached to the wrong row or
column. This module never compares multisets as a correctness oracle. It
binds each candidate cell to native geometry (a row band AND a lane, both
required — A2) and only convicts a cell when that binding is 1:1 (C3). A cell
whose geometry is ambiguous is never convicted — a false-contradiction is
worse than a missed one.

## Representation

- **Row path**: the row's own stub label, prefixed (tuple, root-first) by any
  panel/section rows above it that carry no numeric tokens. Value-less parent
  rows are kept as first-class rows, not folded into a prefix string.
- **Column header path**: root to leaf, spanning parent first. A spanning
  header is asserted ONLY when native geometry proves it (a header word's
  bbox demonstrably overlaps >= 2 lane intervals) AND the candidate's
  normalised header token at that position matches the native word's text
  (A4). An unproven span is never invented — the column's path stays
  per-lane and its binding is marked unverifiable instead.
- **Empty cells**: first-class slots. ``model_value = None`` matching an
  empty native binding is a MATCH. A native number with no bound candidate
  value is the dropped-digit signal (``native_unbound``, C4). A candidate
  value with no bound native token is the invented-digit signal
  (``model_unbound``, C4's other direction).
- **Row/column binding (A2)**: candidate rows bind to native row bands by an
  anchor/interpolation algorithm, never by row-label text matching (labels
  can collide, e.g. two "Total" rows in different panels) and never by
  multiset equality across the whole table (that is exactly the blind
  oracle this module replaces). Unique per-row numeric-multiset matches are
  anchors; the interval between two anchors (or before the first / after the
  last) binds by order ONLY when the candidate and native counts in that
  interval agree; otherwise every row in that interval is
  ``row_binding_unverifiable`` and nothing in it is convicted. Once numeric
  content and order have established a row binding, the candidate's stub is
  verified against that native row's own label; labels verify an existing
  binding but never choose one. Columns map left-to-right only when the
  candidate's data-column count equals the native lane count; otherwise the
  whole table's column binding is unverifiable, and cell-level convictions
  stop there too — but a lane or column with no counterpart under ANY
  admissible assignment still surfaces as ``native_unbound``/``model_unbound``
  (see I1 below), and a lane/column
  that DOES have a plausible DP-aligned counterpart is never claimed as a
  binding either way — it is counted ``ambiguous_count`` instead, so a real
  disagreement hidden behind a lane/column mismatch is at least surfaced as
  "not verified" rather than vanishing behind the one flag with no signal
  at all.
- **Uniqueness (C3)**: a native token binds to a cell only when exactly one
  row band and one lane claim it, and neither the band nor the lane is
  ambiguous with a neighbour. Otherwise the token is AMBIGUOUS and
  contributes to no conviction in either direction.
- **Bidirectionality (I1)**: every native row and every candidate row must
  be bound or explicitly reported unbound — a one-sided walk can see a
  dropped native row (round 1's fix) but not an invented candidate row, or
  vice versa. Row-level unbound detection therefore runs unconditionally,
  never gated behind whether column geometry is itself verifiable this
  call: a dropped/invented ROW is a fact about ``_bind_rows``'s whole-row
  multiset anchoring, independent of per-column lane geometry.

Deliberately does NOT use ``native_rows.py::LabeledRow.values`` — it drops
empty cells and parent rows and cannot represent a binding.

Clustering helpers (``_cluster_x_positions``, ``_lane_count_from_words``,
``_well_separated_lanes_in_row``, ``_WELL_SEPARATED_GAP_PT``) and the token
normaliser (``_normalize_numeric_token``, ``is_numeric_token``,
``strip_presentation``) are imported from ``native_verifier.py``, not
reimplemented — ``_normalize_numeric_token`` already preserves decimal
precision (``1.10`` normalises to itself, not ``1.1``; A3 comes for free).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from socr.tables.binding_geometry import (
    ColumnHeaderPath,
    _NativeRow,
    _SPAN_FLAGS_BOLD_BIT as _SPAN_FLAGS_BOLD_BIT,
    _ambiguous_bands as _ambiguous_bands,
    _assign_bands as _assign_bands,
    _bbox_overlaps as _bbox_overlaps,
    _boxes_horizontally_overlap as _boxes_horizontally_overlap,
    _boxes_vertically_overlap as _boxes_vertically_overlap,
    _candidate_header_confirms_span as _candidate_header_confirms_span,
    _label_font_signature as _label_font_signature,
    _label_font_size as _label_font_size,
    _lane_boundaries as _lane_boundaries,
    _lane_well_separated as _lane_well_separated,
    _lanes_covered as _lanes_covered,
    _native_header_words,
    _native_lane_geometry,
    _native_rows,
    _norm_header_text as _norm_header_text,
    _overlapping_label_spans as _overlapping_label_spans,
    _presentation_normalized_for_lanes,
    _row_label as _row_label,
    _row_label_and_bbox as _row_label_and_bbox,
    _span_is_bold as _span_is_bold,
    _union_word_bbox as _union_word_bbox,
    build_column_header_paths,
)
from socr.tables.grid_parser import (
    Grid as Grid,
    _SPEC_NUMBER_RE as _SPEC_NUMBER_RE,
    _STRICT_SEP_CELL_RE as _STRICT_SEP_CELL_RE,
    _candidate_data_column_indices,
    _candidate_row_multiset,
    _is_group_header_row as _is_group_header_row,
    _is_label_only_row as _is_label_only_row,
    _is_spacer_row as _is_spacer_row,
    _normalize_candidate_rows as _normalize_candidate_rows,
    _normalize_label_cell as _normalize_label_cell,
    _project_candidate_data_columns,
    _split_row as _split_row,
    parse_grid,
)
from socr.tables.native_verifier import (
    _lane_count_from_words,
    _normalize_binding_numeric_token,
    _normalize_cell,
    is_numeric_token,
    label_key,
    label_key_is_bare_symbolic,
)
from socr.tables.region_scope import (
    _boundary_word_is_unresolved as _boundary_word_is_unresolved,
    _partition_words_by_region,
    _word_axis_overlap_fractions as _word_axis_overlap_fractions,
    _word_majority_overlaps_region as _word_majority_overlaps_region,
    _word_overlap_fraction as _word_overlap_fraction,
    _words_in_region as _words_in_region,
)
from socr.tables.row_column_align import (
    _apply_wrapped_label_merges,
    _best_lane_column_map,
    _bind_rows,
    _native_label_with_trailing_wrap,
    _wrapped_label_merge_plan,
    model_row_is_header_tier,
)


import re

_MD_BOLD_WRAP_RE = re.compile(r"^\*\*(.+)\*\*$")
_MD_ITALIC_WRAP_RE = re.compile(r"^\*([^*].*[^*]|[^*])\*$")
_LATEX_SUP_STARS_RE = re.compile(r"\^\{?\s*((?:\\?[*∗])+)\s*\}?")
_TRAILING_STARS_RE = re.compile(r"([*∗]+)\s*[\)\]]*\s*$")


def _significance_star_count(raw_token: str) -> int:
    """Count trailing significance stars on a raw numeric cell token.

    Distinguishes Markdown bold/italic wrappers (``**5.3**``, ``*5.3*``) from
    statistical significance stars (``5.3***``, ``[3.5**]``, ``5.3\\*\\*``,
    ``5.3^{***}``). Returns 0 when no significance stars are present.
    """
    s = (raw_token or "").strip()
    if not s:
        return 0
    # Strip balanced Markdown bold/italic emphasis wrapping the entire cell.
    m_bold = _MD_BOLD_WRAP_RE.match(s)
    if m_bold:
        s = m_bold.group(1).strip()
    else:
        m_ital = _MD_ITALIC_WRAP_RE.match(s)
        if m_ital:
            s = m_ital.group(1).strip()
    # Unwrap inline $...$ and escaped markdown stars (\*).
    s = s.strip("$").strip()
    s = s.replace(r"\*", "*")
    # Normalize LaTeX superscript stars (e.g. 5.3^{***}) to trailing stars.
    sup = _LATEX_SUP_STARS_RE.search(s)
    if sup:
        return len(sup.group(1).replace("\\", ""))
    m_tail = _TRAILING_STARS_RE.search(s)
    if m_tail:
        return len(m_tail.group(1))
    return 0


# --------------------------------------------------------------------------
# Public result + entry point
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchedCell:
    row_path: tuple[str, ...]
    col_path: tuple[str, ...]
    value: str | None  # None means both sides are the empty slot


@dataclass(frozen=True)
class ContradictedCell:
    row_path: tuple[str, ...]
    col_path: tuple[str, ...]
    native_token: str
    model_token: str | None
    native_bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class RowLabelContradiction:
    row_path: tuple[str, ...]
    candidate_label: str
    native_bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class UnboundCell:
    row_path: tuple[str, ...]
    col_path: tuple[str, ...]
    token: str
    token_bbox: tuple[float, float, float, float] | None = None


@dataclass
class BindingResult:
    """Cell, row, and coverage observations from one binding attempt.

    ``candidate_valueless_unbound`` and ``native_valueless_unbound`` count
    unmatched rows whose numeric multiset is empty on the respective side.
    They are diagnostic counters and do not make complete numeric coverage
    unverifiable. ``row_labels_checked`` counts every row in the binding map,
    including value-less parent rows; all three fields are populated directly
    so reporting callers need no fallback attribute handling.
    """

    matched_cells: list[MatchedCell] = field(default_factory=list)
    contradicted_cells: list[ContradictedCell] = field(default_factory=list)
    row_label_contradictions: list[RowLabelContradiction] = field(default_factory=list)
    native_unbound: list[UnboundCell] = field(default_factory=list)  # dropped-digit signal (C4)
    model_unbound: list[UnboundCell] = field(default_factory=list)  # invented-digit signal (C4)
    ambiguous_count: int = 0
    row_binding_unverifiable: bool = True
    row_label_unverifiable: bool = False
    column_binding_unverifiable: bool = True
    column_header_paths: list[ColumnHeaderPath] = field(default_factory=list)
    # Content-free row coverage diagnostics.  Keep these as explicit counters
    # so callers do not have to infer them from optional result attributes.
    candidate_valueless_unbound: int = 0
    native_valueless_unbound: int = 0
    row_labels_checked: int = 0
    #: #601: candidate body rows ``parse_grid`` dropped before binding
    #: because both the label and the numeric multiset were empty (layout,
    #: not data). 0 when ``parse_grid`` failed or nothing was dropped.
    candidate_spacer_rows_dropped: int = 0
    #: #624b: merged label text for each wrapped label-only row
    #: ``parse_grid`` joined onto the data row below it, in row order.
    candidate_wrapped_label_merges: tuple[str, ...] = ()
    #: Native rows and candidate→native map this call computed. Empty when
    #: parse_grid failed. Replay requires per-disputed-row evidence from these.
    native_rows: list = field(default_factory=list)
    row_binding: dict = field(default_factory=dict)
    candidate_row_labels: tuple[str, ...] = ()
    #: Body rows ``bind()`` actually row-bound against (post-spacer, post-merge).
    candidate_rows: tuple[tuple[str, ...], ...] = ()
    native_header_row_indices: frozenset[int] = frozenset()
    #: Bottom y of native header bands (band-centre + half pitch); tokens above
    #: ``native_data_y_min`` are column-header orphans, not data rows.
    native_header_band_y_max: float | None = None
    native_data_y_min: float | None = None
    row_label_unverifiable_paths: tuple[tuple[str, ...], ...] = ()
    #: Words the region membership predicate rejected but that still touch
    #: *region* (positive overlap, at or under the majority-overlap
    #: threshold) — GH-609. A word with zero overlap carries no signal about
    #: the predicate's edge and is left out. Existing to make an excluded
    #: word visible instead of silently vanishing from the binding.
    boundary_words: list = field(default_factory=list)
    #: Subset of ``boundary_words`` that could still be table content --
    #: numeric-bearing, or clipped on both axes rather than a confidently
    #: external single-axis graze (GH-609 round 2, Astra P1). A non-empty
    #: list here means the binding is NOT ``fully_checked``: a possibly
    #: dropped cell must abstain rather than silently pass.
    unresolved_boundary_words: list = field(default_factory=list)
    #: The region-admitted words this attempt actually fed into row/column
    #: binding -- populated ONLY once ``bind()`` gets past the markdown parse
    #: gate (GH-609 round 5). Empty on a parse failure / no-numeric-lanes
    #: absence-of-evidence result, even though ``boundary_words`` /
    #: ``unresolved_boundary_words`` are computed earlier and so are NOT
    #: empty in that case. A caller that needs "was this specific word
    #: actually bound, on an attempt that really evaluated geometry" must
    #: read this field, not merely the absence of an unresolved entry.
    region_scoped_words: tuple = ()

    @property
    def fully_checked(self) -> bool:
        """True when nothing about this binding was left unresolved: every
        lane bound to exactly one candidate column, every native data row
        bound to exactly one candidate row, every bound row label checked,
        no cell's geometry was ambiguous, and no boundary-rejected word could
        still be table content. False means some region of the table was
        never actually compared — a different fact from whether the parts
        that WERE compared agreed (MAJOR 2)."""
        return (
            not self.row_binding_unverifiable
            and not self.row_label_unverifiable
            and not self.column_binding_unverifiable
            and self.ambiguous_count == 0
            and not self.unresolved_boundary_words
        )

    @property
    def no_known_contradiction(self) -> bool:
        """True when nothing that WAS checked disagreed. Says nothing about
        coverage: a table that was almost entirely unverifiable can still be
        ``no_known_contradiction`` simply because too little of it was
        checkable to find a disagreement in. Read ``structural_agreement``
        (or check this alongside ``fully_checked``) before treating a table
        as verified correct."""
        return not (
            self.contradicted_cells
            or self.row_label_contradictions
            or self.native_unbound
            or self.model_unbound
        )

    @property
    def structural_agreement(self) -> bool:
        """True only when the table was FULLY checkable (every lane, every
        native row, every cell's geometry unambiguous — see
        ``fully_checked``) AND nothing checkable disagreed. An ambiguous or
        unverifiable region is a DIFFERENT fact from disagreement — it means
        "we don't know", not "it matched" — so it makes this False too, on
        purpose: an incompletely-checked table is not a passing table
        (MAJOR 2)."""
        return self.fully_checked and self.no_known_contradiction


class BindingEvidence(str, Enum):
    """What one binding attempt actually establishes, as three closed values.

    P1 (owner rulings Q1/Q2). The gate's older helper was
    contradiction-only: it returned a ``BindingResult`` when something
    disagreed and ``None`` otherwise, which collapsed "structurally proven
    correct" and "nothing was checkable" into the same falsy answer. The
    ruled guard chain has to tell those apart -- a PASS overrules a reader
    outright, an ABSTAIN falls through to the blind-cell adjudicator.

    * ``PASS`` -- rows AND columns fully checked and nothing disagreed
      (``BindingResult.structural_agreement``). Never inferred from a
      matching numeric multiset: matching numbers prove "not invented",
      never "correctly placed", which is exactly the GH-273 shape.
    * ``CONTRADICT`` -- something that WAS checked disagreed: a contradicted
      cell, a row-label contradiction, or an unbound native/model cell (the
      dropped/invented-digit signal).
    * ``ABSTAIN`` -- no box, no native words, ``bind()`` failed, or coverage
      gaps left the question open. "We do not know", not "it matched".
    """

    PASS = "pass"
    CONTRADICT = "contradict"
    ABSTAIN = "abstain"


def classify_binding_evidence(result: BindingResult) -> BindingEvidence:
    """Classify one ``BindingResult`` into the three-way evidence vocabulary.

    Contradiction is asked FIRST: a table that disagreed somewhere is
    contradicted even if other regions were fully checked and agreed.
    """
    if not result.no_known_contradiction:
        return BindingEvidence.CONTRADICT
    if result.structural_agreement:
        return BindingEvidence.PASS
    return BindingEvidence.ABSTAIN


def _record_inventions_on_parent_row(
    result: BindingResult,
    native_row: _NativeRow,
    cand_row: tuple[str, ...],
    n_cand_cols: int,
    header_paths_by_lane: dict[int, ColumnHeaderPath],
    col_to_lane: dict[int, int],
) -> None:
    """Record invented digits on a candidate row bound to a native parent.

    A native parent (panel/section heading) has no numeric cells. Binding
    the candidate row to it used to skip both cell walks, so any numbers
    the model wrote on that row vanished — they were in ``row_binding``
    (so HIGH 2 did not report them) and then ``continue``'d (so the walks
    did not either). Empty candidate cells stay a no-op: a genuine empty
    heading row is not an invention.

    ``col_to_lane`` maps a candidate data-column index to a native lane.
    At the equal-count walk that map is the identity; at the salvage walk
    it is the inverse of ``lane_to_col``. Looking up
    ``header_paths_by_lane`` with a candidate column index is only correct
    when those two index spaces coincide — they do not under salvage.
    A column with no native lane (or a lane with no header path) reports
    an empty path: a bare index is not a header.
    """
    for col_idx in range(n_cand_cols):
        col = col_idx + 1
        cand_text = cand_row[col].strip() if col < len(cand_row) else ""
        # #766: same raw-cell gate as `_best_lane_column_map` above -- an
        # entity-encoded value (`&minus;1.5`) must clear `_normalize_cell`
        # before the numeric test, or a genuine number on a parent row is
        # silently dropped instead of reported as invented. `cand_text`
        # (raw) is what gets recorded below -- the token is the honest
        # record of what the model wrote, only the numeric TEST is decoded.
        cand_normalized = _normalize_cell(cand_text) if cand_text else ""
        if not cand_normalized or not is_numeric_token(cand_normalized):
            continue
        lane = col_to_lane.get(col_idx)
        chp = header_paths_by_lane.get(lane) if lane is not None else None
        col_path = chp.path if chp is not None else ()
        result.model_unbound.append(
            UnboundCell(
                row_path=native_row.row_path,
                col_path=col_path,
                token=cand_text,
                token_bbox=native_row.lane_bboxes.get(lane) if lane is not None else None,
            )
        )


def bind(
    words: list,
    markdown: str,
    *,
    region: tuple | None = None,
    spans: list[dict] | None = None,
) -> BindingResult:
    """Bind *markdown*'s candidate grid to the native geometry in *words*.

    *spans*, when given, is a flat list of PyMuPDF span dicts (the ``spans``
    entries of ``page.get_text("dict")``'s blocks/lines, each carrying
    ``bbox``, ``size``, ``flags`` and ``font``/basefont). It is OPTIONAL and
    additive: with ``spans=None`` (the default), behaviour is byte-for-byte
    what it was before GH-624b, including the ambiguous wrapped-label-vs-
    heading case, which stays unmerged. See ``_wrapped_label_merge_plan``.

    Never raises on malformed input: a markdown block that fails the A1
    strict parse, or a page with no numeric lanes, binds nothing and returns
    an (empty) :class:`BindingResult` — an absence of evidence, not a
    conviction of either side.

    *region*, when given, is the candidate's own ``(x0, y0, x1, y1)`` extent; words
    outside it are dropped before any geometry is computed (GH-330). Omitting it is
    the unscoped whole-page fallback, whose column binding is expected to be
    unverifiable on any page that carries text outside the table. A word the
    region predicate rejected but that still touched *region* is recorded on
    the result's ``boundary_words`` (GH-609) rather than vanishing silently;
    the subset that might still be table content additionally lands in
    ``unresolved_boundary_words`` and forces ``fully_checked`` False
    (round 2).
    """
    words, boundary_words, unresolved_boundary_words = _partition_words_by_region(words, region)
    result = BindingResult()
    result.boundary_words = boundary_words
    result.unresolved_boundary_words = unresolved_boundary_words

    grid = parse_grid(markdown)
    if grid is None:
        return result
    result.candidate_spacer_rows_dropped = grid.spacer_rows_dropped

    # #601: filter spacer rows out of bind()'s OWN working copy only. The
    # ``Grid`` parse_grid returned keeps every physical row (see
    # ``Grid.spacer_row_indices``'s docstring) -- other callers, chiefly
    # ``table_verdict.resolve_cell_refs``, index it by the physical
    # 1-indexed row a judge cell ref names, and must never see a row count
    # bind() has quietly changed.
    if grid.spacer_row_indices:
        grid = replace(
            grid,
            rows=tuple(row for i, row in enumerate(grid.rows) if i not in grid.spacer_row_indices),
        )

    # GH-609 round 5: the region-admitted words this attempt ACTUALLY fed into
    # row/column binding, set only past the parse-failure gate above. This is
    # the "was this word really evaluated" signal a caller needs to tell a
    # positive resolution ("bound, on a candidate that parsed") apart from an
    # absence of evidence ("bind() never got past parse_grid") -- an empty
    # ``unresolved_boundary_words`` on the latter proves nothing about any
    # specific word, admitted or not.
    result.region_scoped_words = tuple(words)

    candidate_grid = grid
    physical_n_cand_cols = candidate_grid.n_cols - 1
    raw_lane_count = _lane_count_from_words(_presentation_normalized_for_lanes(words))[0]
    if raw_lane_count < physical_n_cand_cols:
        candidate_data_columns = _candidate_data_column_indices(candidate_grid)
        grid = _project_candidate_data_columns(candidate_grid)
        if not candidate_data_columns:
            candidate_data_columns = tuple(range(1, physical_n_cand_cols + 1))
            grid = candidate_grid
    else:
        candidate_data_columns = tuple(range(1, physical_n_cand_cols + 1))
        grid = candidate_grid
    n_cand_cols = grid.n_cols - 1  # exclude the stub column

    native_rows, band_centers, header_band_idxs = _native_rows(words, n_cand_cols, spans)
    result.native_header_row_indices = frozenset(header_band_idxs or ())
    if header_band_idxs and band_centers:
        pitches = [
            abs(band_centers[header_band_idxs[i + 1]] - band_centers[header_band_idxs[i]])
            for i in range(len(header_band_idxs) - 1)
            if i + 1 < len(header_band_idxs)
        ]
        half_pitch = (max(pitches) / 2.0) if pitches else 8.0
        result.native_header_band_y_max = (
            max(band_centers[i] for i in header_band_idxs) + half_pitch
        )
    data_ys = [
        nr.label_bbox[1] for nr in native_rows if nr.label_bbox is not None and not nr.is_parent
    ]
    if data_ys:
        result.native_data_y_min = min(data_ys)
    lane_count, _lane_of, lane_centers = _native_lane_geometry(words, n_cand_cols)

    header_words = (
        _native_header_words(words, band_centers, header_band_idxs) if header_band_idxs else []
    )
    result.column_header_paths = build_column_header_paths(words, grid, lane_centers, header_words)

    # #624b: merge a wrapped label-only row onto the data row below it, once
    # native geometry exists to prove the merge (see
    # ``_wrapped_label_merge_plan`` for why this cannot run in parse_grid).
    # The same index plan is applied to both ``candidate_grid`` (full
    # columns, what the plan was computed against) and ``grid`` (possibly
    # column-projected) so every downstream ``cand_idx`` -- row_binding,
    # candidate_row_labels, the cell walks below -- stays aligned across
    # both.
    merge_at, proven_native_label = _wrapped_label_merge_plan(native_rows, candidate_grid.rows)
    # Astra P1 (GH-624b round 4): post-merge candidate index -> the label the
    # merge was proven against, so the label-contradiction check below
    # compares a merged row against the text that PROVED it, not against
    # whichever native row it happens to rebind onto after the merge.
    merged_row_proven_label: dict[int, str] = {}
    if merge_at:
        merged_candidate_rows, merge_events, merged_row_proven_label = _apply_wrapped_label_merges(
            candidate_grid.rows, merge_at, proven_native_label
        )
        candidate_grid = replace(candidate_grid, rows=merged_candidate_rows)
        if grid is not None:
            merged_grid_rows, _, _ = _apply_wrapped_label_merges(grid.rows, merge_at)
            grid = replace(grid, rows=merged_grid_rows)
        result.candidate_wrapped_label_merges = merge_events

    # I1 BIDIRECTIONALITY: row-level binding and its unbound-row signals run
    # regardless of whether column geometry (lane_count vs n_cand_cols) is
    # even usable this call. `_bind_rows` anchors rows from whole-row
    # multisets, independent of lane geometry, so gating this behind the
    # lane/column check (an early `return` used to) silently swallowed
    # every row-level drop/invention signal whenever column geometry was
    # ALSO unverifiable — this is exactly what HIGH 1 and HIGH 2 reported.
    row_binding = _bind_rows(native_rows, candidate_grid.rows)
    result.native_rows = list(native_rows)
    result.row_binding = dict(row_binding)
    result.candidate_row_labels = tuple(
        (row[0].strip() if row else "") for row in candidate_grid.rows
    )
    result.candidate_rows = tuple(candidate_grid.rows)
    bound_candidate_idxs = set(row_binding)
    bound_native_idxs = set(row_binding.values())
    result.candidate_valueless_unbound = sum(
        1
        for idx, row in enumerate(candidate_grid.rows)
        if idx not in bound_candidate_idxs and not _candidate_row_multiset(row)
    )
    result.native_valueless_unbound = sum(
        1
        for idx, native_row in enumerate(native_rows)
        if idx not in bound_native_idxs and not native_row.multiset
    )
    candidate_numeric_idxs = {
        idx for idx, row in enumerate(candidate_grid.rows) if _candidate_row_multiset(row)
    }
    native_numeric_idxs = {idx for idx, native_row in enumerate(native_rows) if native_row.multiset}
    result.row_binding_unverifiable = bool(
        candidate_numeric_idxs - bound_candidate_idxs or native_numeric_idxs - bound_native_idxs
    )

    # GH-273: numeric content and order establish row identity; only then may
    # the candidate stub verify that binding. Labels never choose a row (they
    # collide legitimately across panels), but a shifted, dropped, or invented
    # label is still a structural contradiction once the row is anchored.
    # Keep raw presence load-bearing alongside ``normalize_label``: that
    # normalizer deliberately erases presentation and punctuation, so a
    # punctuation-only non-empty label must not collapse into an empty stub.
    unverifiable_paths: list[tuple[str, ...]] = []
    for cand_idx, native_idx in row_binding.items():
        result.row_labels_checked += 1
        candidate_label = candidate_grid.rows[cand_idx][0].strip()
        native_row = native_rows[native_idx]
        if cand_idx in merged_row_proven_label:
            # Astra P1: this candidate row is a GH-624b wrapped-label merge
            # -- compare against the label that PROVED the merge (narrow:
            # the native leaf; widened: the native row's full joined path),
            # not against ``row_path[-1]`` of whichever native row
            # ``_bind_rows`` rebound the merged row onto (the data band,
            # whose own leaf is deliberately shorter than the merged text).
            native_label = merged_row_proven_label[cand_idx]
        else:
            native_label = native_row.row_path[-1].strip() if native_row.row_path else ""
        same_presence = bool(candidate_label) == bool(native_label)
        candidate_key = label_key(candidate_label)
        native_key = label_key(native_label)
        if candidate_key != native_key and cand_idx not in merged_row_proven_label:
            wrapped = _native_label_with_trailing_wrap(native_rows, native_idx)
            if wrapped and label_key(wrapped) == candidate_key:
                native_label, native_key = wrapped, candidate_key
        candidate_unprovable = not candidate_key or label_key_is_bare_symbolic(candidate_key)
        native_unprovable = not native_key or label_key_is_bare_symbolic(native_key)
        if candidate_label and native_label and (candidate_unprovable or native_unprovable):
            # The shared row-label normalizer intentionally handles prose
            # labels, presentation, and footnotes; it does not canonicalize
            # mathematical notation (for example native ``β`` versus model
            # ``$\\beta$`` -- a bare symbolic label, GH-585's
            # ``label_key_is_bare_symbolic``). A non-empty label that keys
            # to nothing provable is therefore not evidence of a mismatch.
            # Fail closed as unverifiable rather than falsely convicting or
            # silently passing.
            result.row_label_unverifiable = True
            unverifiable_paths.append(tuple(native_row.row_path))
        elif not same_presence or candidate_key != native_key:
            result.row_label_contradictions.append(
                RowLabelContradiction(
                    row_path=native_row.row_path,
                    candidate_label=candidate_label,
                    native_bbox=native_row.label_bbox,
                )
            )
    result.row_label_unverifiable_paths = tuple(unverifiable_paths)

    # BLOCKING 1: a native NUMERIC row that no candidate row ever bound to is not
    # merely "unverifiable" in the abstract — it is C4's dropped-digit signal
    # for the whole row. `_bind_rows` only tracks candidate coverage; a
    # dropped native row can still leave every candidate row bound (e.g. the
    # anchors either side of the gap still line up), so it must be checked
    # separately here rather than inferred from `len(row_binding)`.
    bound_native_idxs = set(row_binding.values())
    unbound_native_rows = [
        (idx, nr)
        for idx, nr in enumerate(native_rows)
        if nr.multiset and idx not in bound_native_idxs
    ]
    if unbound_native_rows:
        result.row_binding_unverifiable = True

    header_paths_by_lane = {chp.lane: chp for chp in result.column_header_paths}

    for idx, nr in unbound_native_rows:
        # MEDIUM 3: the row itself having no candidate counterpart at all is
        # a STRONGER, more specific fact than a token's own in-row lane
        # ambiguity (which exists to guard the per-cell walk below, where a
        # wrong lane assignment could misattribute a value to the wrong
        # column) — do not let `ambiguous` demote this to a vague
        # `ambiguous_count` and hide that the whole row was dropped.
        for lane, (text, _ambiguous) in nr.lane_tokens.items():
            chp = header_paths_by_lane.get(lane)
            col_path = chp.path if chp else (str(lane),)
            result.native_unbound.append(
                UnboundCell(
                    row_path=nr.row_path,
                    col_path=col_path,
                    token=text,
                    token_bbox=nr.lane_bboxes.get(lane),
                )
            )

    # HIGH 2: the candidate-side mirror of BLOCKING 1. An invented candidate
    # row that `_bind_rows` could not anchor to anything never enters the
    # per-cell walk below (it isn't a key in `row_binding`), so its values
    # must be reported here or they vanish — C4's invented-digit signal,
    # dropped instead of surfaced.
    for cand_idx, cand_row in enumerate(candidate_grid.rows):
        if cand_idx in row_binding:
            continue
        row_path = (cand_row[0],) if cand_row and cand_row[0] else ()
        for col in range(1, len(cand_row)):
            model_value = cand_row[col].strip()
            # #770: decode entities before the numeric gate -- an invented
            # `&minus;7.7` fails `is_numeric_token` on its raw form and this
            # unbound-row invention is never surfaced as `model_unbound`.
            # `model_value` (raw) is what gets recorded below: the token is
            # the honest record of what the model wrote, only the numeric
            # TEST is decoded.
            model_normalized = _normalize_cell(model_value) if model_value else ""
            if not model_normalized or not is_numeric_token(model_normalized):
                continue
            lane = col - 1
            chp = header_paths_by_lane.get(lane)
            col_path = chp.path if chp else (str(lane),)
            result.model_unbound.append(
                UnboundCell(row_path=row_path, col_path=col_path, token=model_value)
            )

    # GH-352: the reported flag must describe the walk that actually RAN.
    #
    # It used the PROJECTED column count while the walk below gates on the
    # PHYSICAL one. `_project_candidate_data_columns` can make those disagree,
    # and then the 1:1 walk is skipped while the scoreboard reports columns
    # verified -- the 1/13 in the GH-332 table. `fully_checked` may still be 0
    # via `ambiguous_count` today, so it does not stamp SUCCESS yet; GH-326's
    # gate will read it, and then it would.
    #
    # Tied to the physical condition, which is the conservative direction: a
    # table can now only be called column-verifiable when the walk that would
    # verify it was actually performed.
    walk_column_binding_unverifiable = lane_count == 0 or physical_n_cand_cols != lane_count
    result.column_binding_unverifiable = walk_column_binding_unverifiable
    if walk_column_binding_unverifiable:
        # HIGH 1: column geometry itself is unverifiable, but that is not
        # licence to drop every cell signal for the whole table — only to
        # stop CLAIMING a binding for it. `_best_lane_column_map` salvages
        # what row_binding already proves: for each row we DO know binds,
        # any lane/column the map could not place anywhere (under ANY
        # admissible assignment) is unbound content, not an unknown.
        lane_to_col = _best_lane_column_map(
            native_rows,
            grid.rows,
            row_binding,
            lane_count,
            n_cand_cols,
        )
        lane_to_col = {
            lane: candidate_data_columns[col_idx] - 1
            for lane, col_idx in lane_to_col.items()
            if col_idx < len(candidate_data_columns)
        }
        mapped_lanes = set(lane_to_col.keys())
        mapped_cols = set(lane_to_col.values())
        col_to_lane = {col: lane for lane, col in lane_to_col.items()}

        for cand_idx, native_idx in row_binding.items():
            native_row = native_rows[native_idx]
            cand_row = candidate_grid.rows[cand_idx]
            if native_row.is_parent:
                _record_inventions_on_parent_row(
                    result,
                    native_row,
                    cand_row,
                    physical_n_cand_cols,
                    header_paths_by_lane,
                    col_to_lane,
                )
                continue

            # I1 follow-up: a lane/column the DP maps has a plausible
            # counterpart, so it is not the dropped/invented-digit signal
            # native_unbound/model_unbound exist for -- but leaving it
            # completely unreported was itself an unreported third state,
            # no better than the silence this branch exists to fix. Count
            # it as ambiguous -- the same "known geometry, not confidently
            # convictable either way" bucket C3 already uses for exactly
            # this shape of uncertainty -- once per row per mapped pair (one
            # physical cell shared by both sides of I1), so a disagreement
            # hidden behind a lane/column mismatch surfaces as an honest
            # "not verified" rather than vanishing with no signal at all.
            for lane, col_idx in lane_to_col.items():
                col = col_idx + 1
                cand_text = cand_row[col].strip() if col < len(cand_row) else ""
                # #770: decode entities before the numeric gate -- an
                # entity-encoded mapped-lane value otherwise fails the raw
                # test and the "known geometry, not convictable either way"
                # signal is under-reported instead of counted.
                cand_normalized = _normalize_cell(cand_text) if cand_text else ""
                if lane in native_row.lane_tokens or (
                    cand_normalized and is_numeric_token(cand_normalized)
                ):
                    result.ambiguous_count += 1

            for lane, (text, ambiguous) in native_row.lane_tokens.items():
                if lane in mapped_lanes:
                    continue
                if ambiguous:
                    result.ambiguous_count += 1
                    continue
                chp = header_paths_by_lane.get(lane)
                col_path = chp.path if chp else (str(lane),)
                result.native_unbound.append(
                    UnboundCell(
                        row_path=native_row.row_path,
                        col_path=col_path,
                        token=text,
                        token_bbox=native_row.lane_bboxes.get(lane),
                    )
                )

            for col_idx in range(physical_n_cand_cols):
                if col_idx in mapped_cols:
                    continue
                col = col_idx + 1
                cand_text = cand_row[col].strip() if col < len(cand_row) else ""
                # #770: decode entities before the numeric gate -- an
                # entity-encoded invented value in an unmapped column
                # otherwise fails the raw test and never becomes an
                # `UnboundCell`. `cand_text` (raw) is what gets recorded
                # below -- the token is the honest record of what the model
                # wrote, only the numeric TEST is decoded.
                cand_normalized = _normalize_cell(cand_text) if cand_text else ""
                if not cand_normalized or not is_numeric_token(cand_normalized):
                    continue
                chp = header_paths_by_lane.get(col_idx)
                col_path = chp.path if chp else (str(col_idx),)
                result.model_unbound.append(
                    UnboundCell(row_path=native_row.row_path, col_path=col_path, token=cand_text)
                )

        return result

    identity_col_to_lane = {i: i for i in range(n_cand_cols)}
    for cand_idx, cand_row in enumerate(grid.rows):
        if cand_idx not in row_binding:
            continue
        native_idx = row_binding[cand_idx]
        native_row = native_rows[native_idx]
        if native_row.is_parent:
            _record_inventions_on_parent_row(
                result,
                native_row,
                cand_row,
                n_cand_cols,
                header_paths_by_lane,
                identity_col_to_lane,
            )
            continue

        if model_row_is_header_tier(native_row, cand_row):
            # A heading tier is unverified, never matched or contradicted.
            result.ambiguous_count += len(native_row.lane_tokens)
            continue

        for lane in range(lane_count):
            col = lane + 1
            model_raw = cand_row[col] if col < len(cand_row) else ""
            model_value = model_raw.strip() or None
            chp = header_paths_by_lane.get(lane)
            col_path = chp.path if chp else (str(lane),)

            token_entry = native_row.lane_tokens.get(lane)
            if token_entry is None:
                native_value = None
                native_ambiguous = False
            else:
                native_value, native_ambiguous = token_entry

            if native_ambiguous:
                result.ambiguous_count += 1
                continue

            if native_value is None and model_value is None:
                result.matched_cells.append(
                    MatchedCell(row_path=native_row.row_path, col_path=col_path, value=None)
                )
            elif native_value is None and model_value is not None:
                result.model_unbound.append(
                    UnboundCell(
                        row_path=native_row.row_path,
                        col_path=col_path,
                        token=model_value,
                        token_bbox=native_row.lane_bboxes.get(lane),
                    )
                )
            elif native_value is not None and model_value is None:
                result.native_unbound.append(
                    UnboundCell(
                        row_path=native_row.row_path,
                        col_path=col_path,
                        token=native_value,
                        token_bbox=native_row.lane_bboxes.get(lane),
                    )
                )
            else:
                # #766: decode entities/strip presentation BEFORE the numeric
                # gate and the value comparison -- `is_numeric_token` and
                # `_normalize_numeric_token` both anchor on ASCII, so a raw
                # `&minus;1.5` fails the numeric test outright and a real
                # match gets reported as a contradiction. `ContradictedCell`
                # keeps the RAW `model_value` (below): the token is the
                # honest record of what the model actually emitted, the
                # normalized form is only this check's internal detail --
                # the same choice `UnboundCell` already makes for its token.
                model_value_normalized = _normalize_cell(model_value)
                if not is_numeric_token(model_value_normalized):
                    # candidate cell isn't a numeric token at all: treat as a
                    # value mismatch against a native number.
                    result.contradicted_cells.append(
                        ContradictedCell(
                            row_path=native_row.row_path,
                            col_path=col_path,
                            native_token=native_value,
                            model_token=model_value,
                            native_bbox=native_row.lane_bboxes.get(lane),
                        )
                    )
                    continue
                native_stars = _significance_star_count(native_value)
                model_stars = _significance_star_count(model_value)
                star_mismatch = model_stars > 0 and model_stars != native_stars
                if (
                    _normalize_binding_numeric_token(native_value)
                    == _normalize_binding_numeric_token(model_value_normalized)
                    and not star_mismatch
                ):
                    result.matched_cells.append(
                        MatchedCell(
                            row_path=native_row.row_path, col_path=col_path, value=native_value
                        )
                    )
                else:
                    result.contradicted_cells.append(
                        ContradictedCell(
                            row_path=native_row.row_path,
                            col_path=col_path,
                            native_token=native_value,
                            model_token=model_value,
                            native_bbox=native_row.lane_bboxes.get(lane),
                        )
                    )

    return result
