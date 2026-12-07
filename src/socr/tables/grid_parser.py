"""Parse and normalize candidate Markdown table grids."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from socr.tables.label_canonical import decode_label_cell
from socr.tables.native_verifier import (
    _normalize_binding_numeric_token,
    _normalize_cell,
    is_numeric_token,
    strip_presentation,
)


# --------------------------------------------------------------------------
# A1 — strict markdown grid parser
# --------------------------------------------------------------------------

# A real separator cell: optional leading/trailing ':' (alignment marker)
# around >= 3 '-'. Anchored so "---" and ":---:" pass, "prose text" does not.
_STRICT_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")

# A spec-number header token, e.g. "(1)", "(12)" — these are numeric by
# ``_NUM_TOKEN_RE`` but are header decoration, not a data value.
_SPEC_NUMBER_RE = re.compile(r"^\(\d+\)$")


@dataclass(frozen=True)
class Grid:
    """A strictly-parsed markdown table.

    ``header_rows`` and ``rows`` are tuples of raw (stripped) cell text,
    column 0 first. An empty cell is ``""`` in the raw form; callers that
    need the "empty slot" semantics use ``rows`` position, never compact it.
    """

    header_rows: tuple[tuple[str, ...], ...]
    rows: tuple[tuple[str, ...], ...]
    #: #601: 0-indexed positions in ``rows`` whose label AND numeric
    #: multiset were both empty -- layout the model emitted between printed
    #: blocks (a blank gap), never a data row (a label-only row and a
    #: values-only row are both kept; see ``_is_spacer_row``).
    #:
    #: These rows are NOT removed from ``rows``: ``rows`` is indexed by the
    #: PHYSICAL 1-indexed row number the judge names in a cell ref
    #: (``table_verdict.resolve_cell_refs`` does exactly
    #: ``grid.rows[ref.row - 1]``), so dropping a row here would silently
    #: shift every later ref onto the wrong physical row. ``bind()`` is the
    #: one caller that filters spacer rows out, on its own internal working
    #: copy, never on the ``Grid`` it returns to other callers.
    spacer_row_indices: frozenset[int] = field(default_factory=frozenset)

    @property
    def spacer_rows_dropped(self) -> int:
        return len(self.spacer_row_indices)

    @property
    def n_cols(self) -> int:
        return (
            len(self.header_rows[0])
            if self.header_rows
            else (len(self.rows[0]) if self.rows else 0)
        )


def _split_row(line: str) -> tuple[str, ...]:
    return tuple(c.strip() for c in line.strip().strip("|").split("|"))


# --------------------------------------------------------------------------
# #601 / #624 -- candidate-row normalisation before bind()
#
# Owner rulings, 2026-09-08 (issues #601, #624, dispatched together):
#   #601: a candidate row with an empty label AND an empty numeric multiset
#     is layout (a printed blank gap), not data -- IDENTIFY it here, in the
#     candidate parser, but do not remove it from the returned ``Grid``:
#     ``table_verdict.resolve_cell_refs`` indexes that same ``Grid`` by the
#     PHYSICAL 1-indexed row a judge cell ref names, so dropping a row here
#     would silently shift every later ref onto the wrong row. ``bind()``
#     filters spacer rows out of its own internal working copy instead (see
#     ``Grid.spacer_row_indices``), and counts the drop for the audit trail
#     rather than silently changing anyone else's row count.
#   #624a: decode HTML entities and strip leading whitespace runs (including
#     U+00A0) from label cells at parse time -- the model sometimes encodes
#     sub-row indentation as literal ``&nbsp;`` entities in the label cell.
#     This IS baked into the returned ``Grid`` (same row count/order, so no
#     physical coordinate moves) -- every reader of this shared ``Grid``
#     (the binder AND ``table_verdict.resolve_cell_refs``) compares the real
#     label, not its markup.
#   #624b: a label-only row (non-empty label, every other cell empty)
#     immediately followed by a data row is a wrapped label -- merge its
#     text onto the next row's label with a single space, UNLESS the row is
#     a group header. A group header is identified POSITIVELY: its label
#     ends with ``--`` or ``:``, or it has >= 2 immediately-following child
#     rows that each carry a value in every numeric column while the header
#     row itself carries none, and a later sibling header exists. Never
#     inferred from "not obviously a data row" -- an unproven header must
#     merge like any other wrapped label (#601's empty spacer row still
#     drops, never merges).
# --------------------------------------------------------------------------


def _normalize_label_cell(text: str) -> str:
    """Decode HTML entities and strip leading whitespace (incl. U+00A0).

    #688: delegated to ``tables.label_canonical``, which is also the shared
    boundary that rewrites the SHIPPED page bytes. One function, so the
    binder's view of a label and the corpus text can never disagree again.
    """
    return decode_label_cell(text)


def _is_spacer_row(row: tuple[str, ...]) -> bool:
    """#601: empty label AND empty numeric multiset -- layout, not data."""
    if not row:
        return True
    return not row[0].strip() and not _candidate_row_multiset(row)


def _is_label_only_row(row: tuple[str, ...]) -> bool:
    """Non-empty label, every other cell empty."""
    if not row or not row[0].strip():
        return False
    return all(not cell.strip() for cell in row[1:])


def _is_group_header_row(rows: tuple[tuple[str, ...], ...], i: int) -> bool:
    """Positive-only test: is row *i* (already known label-only) a header?

    Punctuation is the primary signal (``'Bank for International
    Settlements--'`` in the ruling's control). The structural fallback
    requires >= 2 immediately-following child rows that ALL carry a value in
    every numeric column, plus a later sibling label-only row -- a single
    following data row is exactly the wrapped-label shape (#624b's
    'Other authorized' / 'European currencies' control) and must merge, not
    stay a header.
    """
    label = rows[i][0].strip()
    if label.endswith("--") or label.endswith(":"):
        return True
    j = i + 1
    children: list[tuple[str, ...]] = []
    while j < len(rows) and not _is_spacer_row(rows[j]) and not _is_label_only_row(rows[j]):
        children.append(rows[j])
        j += 1
    if len(children) >= 2 and all(all(cell.strip() for cell in r[1:]) for r in children):
        if any(_is_label_only_row(rows[k]) for k in range(j, len(rows))):
            return True
    return False


def _normalize_candidate_rows(
    raw_rows: tuple[tuple[str, ...], ...],
) -> tuple[tuple[tuple[str, ...], ...], frozenset[int]]:
    """#624a label normalisation (applied to the returned rows) plus #601
    spacer identification (recorded, NOT applied).

    #624a is a pure cell-TEXT rewrite -- same row count, same row order --
    so it is safe to bake into the ``Grid`` every caller reads, physical-row
    consumers included: the shipped label is the plain one everywhere,
    without touching any physical coordinate.

    #601's spacer rows are only IDENTIFIED here (label cells are normalised
    first so entity/whitespace noise cannot hide a spacer row); removing
    them is left to ``bind()``'s own internal copy -- see
    ``Grid.spacer_row_indices``. #624b's wrapped-label merge is likewise
    deliberately NOT done here -- see ``_wrapped_label_merge_plan`` in
    ``bind()`` for why a text-only merge is unsafe and what native evidence
    it requires instead.
    """
    labeled = tuple(
        ((_normalize_label_cell(row[0]),) + row[1:] if row else row) for row in raw_rows
    )
    spacer_indices = frozenset(i for i, row in enumerate(labeled) if _is_spacer_row(row))
    return labeled, spacer_indices


def parse_grid(markdown: str) -> Grid | None:
    """Parse *markdown* into a single :class:`Grid`, or ``None``.

    A1: stricter than ``find_table_blocks``. Requires, contiguously:
      - >= 1 header line ('|'-bearing),
      - a genuine separator line immediately after, every cell matching
        ``_STRICT_SEP_CELL_RE``,
      - every row (header and body) has the SAME cell count as the
        separator, and that count is >= 2,
      - >= 1 body row after the separator.

    Pipe-bearing prose with no real separator line parses to ``None`` — it
    is not a phantom grid.

    Only the FIRST such block is returned (this module binds one table per
    call, matching how the winner-selection candidate is scoped to one
    grid page).
    """
    lines = [ln for ln in markdown.splitlines() if ln.strip()]
    pipe_lines = [(i, ln) for i, ln in enumerate(lines) if "|" in ln]
    if not pipe_lines:
        return None

    for sep_pos, (idx, line) in enumerate(pipe_lines):
        cells = _split_row(line)
        if not cells or not all(_STRICT_SEP_CELL_RE.match(c) for c in cells):
            continue
        n_cols = len(cells)
        if n_cols < 2:
            continue
        if sep_pos == 0:
            continue  # no header line before it
        header_idx, header_line = pipe_lines[sep_pos - 1]
        if header_idx != idx - 1:
            continue  # header must be immediately above the separator
        header_cells = _split_row(header_line)
        if len(header_cells) != n_cols:
            continue

        # Walk upward collecting every CONTIGUOUS, equal-width row above the
        # immediate header line too — a multi-level (spanning) header is
        # several such rows stacked root-first before the leaf header row.
        header_block: list[tuple[str, ...]] = [header_cells]
        k = sep_pos - 2
        expected_idx = header_idx - 1
        while k >= 0:
            prev_idx, prev_line = pipe_lines[k]
            if prev_idx != expected_idx:
                break
            prev_cells = _split_row(prev_line)
            if len(prev_cells) != n_cols:
                break
            header_block.append(prev_cells)
            expected_idx -= 1
            k -= 1
        header_block.reverse()

        # Collect contiguous body rows immediately following the separator.
        body_rows: list[tuple[str, ...]] = []
        j = sep_pos + 1
        while j < len(pipe_lines):
            body_idx, body_line = pipe_lines[j]
            if body_idx != idx + 1 + len(body_rows):
                break  # not contiguous with the table block
            body_cells = _split_row(body_line)
            if len(body_cells) != n_cols:
                break
            body_rows.append(body_cells)
            j += 1

        if not body_rows:
            continue

        norm_rows, spacer_indices = _normalize_candidate_rows(tuple(body_rows))
        if len(spacer_indices) == len(norm_rows):
            continue  # every body row was a spacer -- no real table here

        return Grid(
            header_rows=tuple(header_block),
            rows=norm_rows,
            spacer_row_indices=spacer_indices,
        )

    return None


def _candidate_data_column_indices(grid: Grid) -> tuple[int, ...]:
    """Return original indexes for candidate columns with genuine numeric data.

    The rowizer emits a fixed lane grid before ``_clean_grid`` sees it.  A
    lane can consequently remain in the markdown when its header is populated
    but every body cell is empty; spec-number decorations such as ``(1)`` have
    the same header-only shape.  Such a column has no numeric binding claim.
    Projecting it out keeps the binder's column space aligned with the
    candidate's numeric data space without selecting a native lane by value.

    ``_project_candidate_data_columns`` and ``bind()``'s column remap both
    consume this tuple so the projected grid and index mapping cannot drift.
    """
    numeric_columns_by_row: list[set[int]] = []
    for column in range(1, grid.n_cols):
        for row_number, row in enumerate(grid.rows):
            if len(numeric_columns_by_row) <= row_number:
                numeric_columns_by_row.append(set())
            if column >= len(row):
                continue
            # #768: decode entities before the numeric gate -- an
            # all-entity-encoded column (`&minus;2.5`) fails `is_numeric_token`
            # on its raw form, so `_candidate_data_column_indices` never
            # recognises it as a data column and `_project_candidate_data_columns`
            # strips it from the grid before `bind()` compares anything.
            if any(
                (normalized := _normalize_cell(token))
                and is_numeric_token(normalized)
                and not _SPEC_NUMBER_RE.match(strip_presentation(normalized))
                for token in re.split(r"\s+", row[column].strip())
                if token
            ):
                numeric_columns_by_row[row_number].add(column)

    if not numeric_columns_by_row:
        return tuple()
    widest_rows = max(len(columns) for columns in numeric_columns_by_row)
    data_columns = sorted(
        set().union(*(columns for columns in numeric_columns_by_row if len(columns) == widest_rows))
    )
    return tuple(data_columns)


def _project_candidate_data_columns(grid: Grid) -> Grid:
    """Project *grid* down to stub plus the numeric data columns from the helper."""
    data_columns = _candidate_data_column_indices(grid)
    if not data_columns:
        return grid
    keep = (0, *data_columns)
    return Grid(
        header_rows=tuple(tuple(row[column] for column in keep) for row in grid.header_rows),
        rows=tuple(tuple(row[column] for column in keep) for row in grid.rows),
    )


def _candidate_row_multiset(row: tuple[str, ...]) -> Counter:
    """#690: value cells are decoded/dash-stripped (``_normalize_cell``)
    before the numeric check, not just labels -- an unlabeled row whose
    only value was ``&minus;1.5`` or ``&nbsp;62.5`` fails ``is_numeric_token``
    on the RAW cell, so its multiset came back empty and ``_is_spacer_row``
    (which calls this function) misclassified the row as a #601 layout
    spacer, and ``bind()`` silently dropped it. This is the same real
    filter used for the row-binding multiset compare (``_bind_rows``), so
    fixing it here closes both the spacer-classification and the
    value-comparison side of the hole in one place.
    """
    c: Counter = Counter()
    for cell in row[1:]:
        for tok in re.split(r"\s+", _normalize_cell(cell).strip()):
            if tok and is_numeric_token(tok):
                c[_normalize_binding_numeric_token(tok)] += 1
    return c
