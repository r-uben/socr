"""Header-attribution check for emitted table output (GH-200).

TR-3 (``native_verifier.py``) is a numeric-token multiset check: it proves the
numbers on a page and the numbers in the emitted table are the same bag of
values, and it is blind by construction to whether each number is still bound
to the right column — a destroyed, detached, or re-lettered header changes
zero numerals. The 2026-08-15 hand judgement
(``docs/log/2026-08-15_tr3-hand-judgement.md``) found this exact defect on
4 of 4 damaged tables it inspected. This module is the third, disjunctive
term the ratified spec adds alongside TR-3 and the B1 grid-shape gate
(``structure_check.structural_gate_fires``); it never replaces either.

The check reuses the SAME anchor -> lane -> header-band geometry chain
``header_repair.py`` already uses to repair collapsed headers
(``header_repair.native_header_row``), run on the words the source PDF page
actually carries. A native header cell is "owed" a match in the emitted
header row iff the native page carries non-blank header words over that data
lane; an empty native cell (an implied/spacer column) owes nothing — that is
Gemini's named falsifier, and it is the reason this check needs BOTH the
emitted grid and the native words, never the grid alone.

Verdicts, in order of how much they can do to the page:

- ``HARD``  — some data lane has non-blank native header words, and NONE of
  that cell's whitespace-split tokens appear anywhere in the emitted header
  row (``grid[0]``). Header content was LOST, not merely moved. Shift- and
  skew-tolerant by construction: token membership is tested against the
  whole emitted header row, never a fixed column index. Callers reject on
  this verdict.
- ``SOFT``  — every native header cell's tokens appear SOMEWHERE in the
  emitted header row, but not all under the matching column index. Evaluated
  only when the emitted header row is the same width as the derived native
  header row (label + one cell per lane) — a documented, deliberately
  unpromoted advisory signal (see the hand-judgement falsifier note: whether
  this should ever reject needs a measurement that does not exist yet).
  Callers record it, never reject on it alone.
- ``UNVERIFIABLE`` — the geometry chain abstained (no anchor row with an
  exact numeric-multiset match, fewer than 2 derived data lanes, or no
  lane-aligned header band above the anchor). This is the deliberate answer
  for headerless two-column indexes (book back-matter) and any table whose
  values are typeset in a notation ``_NUM_TOKEN_RE`` does not recognise
  (leading-decimal coefficients, star-only significance marks) — abstain
  instead of buying a model call or a false reject.
- ``OK``    — every native header cell's tokens are attributable to the
  matching emitted column, or there was nothing to check (fewer than 2
  emitted header cells, or no data lanes with native header words at all).

Pure; no I/O, no model calls, no mutation of its inputs.

The module also holds a second, independent check: :func:`compare_header_structure`
compares the RAW (un-normalized) table structure of two independent readings of
the same page -- spanning super-headers, header tiers, column counts, and
row/column alignment -- without consulting native word geometry. It complements
``tables/second_reader.compare_readings``, which compares numbers only and so
cannot see a value moved to another column or a year boundary shifted under the
same numbers. The cross-reader verdict licenses nothing by itself; the caller
in table_readers decides whether a CONTRADICT dissents. Data values are out of
scope there (the blank-versus-filled pattern is compared, never the values).
"""

from __future__ import annotations

import html
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from socr.tables.header_repair import native_header_row
from socr.tables.second_reader import HTML_TAG_RE


class HeaderVerdict(Enum):
    HARD = "hard"
    SOFT = "soft"
    UNVERIFIABLE = "unverifiable"
    OK = "ok"


def header_attribution(grid: list[list[str]], words: list) -> HeaderVerdict:
    """Classify one emitted table block's header against native word geometry.

    ``grid`` is the emitted, separator-free table grid (``grid[0]`` is the
    emitted header row). ``words`` is ``page.get_text("words")`` from the
    SOURCE pdf page (or an empty/None value on a page with no fitz access,
    which abstains).
    """
    if not grid or not grid[0]:
        return HeaderVerdict.UNVERIFIABLE

    native_header = native_header_row(grid, words)
    if native_header is None:
        return HeaderVerdict.UNVERIFIABLE

    lanes = native_header[1:]  # native_header[0] is the label cell, never checked
    if not any(cell.strip() for cell in lanes):
        # No lane carries native header words at all -- nothing owed, nothing to check.
        return HeaderVerdict.OK

    emitted_header = grid[0]
    emitted_tokens = {tok for cell in emitted_header for tok in cell.split() if tok.strip()}

    for cell in lanes:
        text = cell.strip()
        if not text:
            continue  # spacer/implied column: no native header owed for this lane
        tokens = [t for t in text.split() if t]
        if not any(t in emitted_tokens for t in tokens):
            return HeaderVerdict.HARD

    if len(emitted_header) == len(native_header):
        for i, cell in enumerate(lanes, start=1):
            text = cell.strip()
            if not text:
                continue
            emitted_cell_tokens = {t for t in emitted_header[i].split() if t.strip()}
            tokens = {t for t in text.split() if t}
            if not (tokens & emitted_cell_tokens):
                return HeaderVerdict.SOFT

    return HeaderVerdict.OK


# --- cross-reader structural comparison ----------------------------------------

#: Normalisation applied before the structural comparison. Spanning years are
#: deliberately NOT deduplicated (that normalisation belongs to
#: ``crop_ocr.normalize_html_table_for_comparison``, which this check must see
#: through), and data values are never compared -- only which cells are blank.
NORMALISATION = (
    "cell_text_collapsed_whitespace_with_inline_tags_removed",
    "header_text_compared_case_insensitively_after_cosmetic_folding",
    "markdown_emphasis_stripped",
    "latex_dollars_carets_and_greek_commands_folded",
    "banner_dashes_and_wrap_spaces_removed",
    "spanning_super_headers_propagated_across_spanned_columns",
    "data_values_ignored_only_blank_cells_compared",
    "label_column_excluded_from_header_attribution",
)

#: Leading rows eligible as header tiers (same bound as ``crop_ocr``).
_MAX_HEADER_TIERS = 4
_MAX_SPAN = 50

_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*$")
_FURNITURE_BLOCK_RE = re.compile(
    r"<(page_header|page_footer|page_number|watermark)>(.*?)</\1>", re.S | re.I
)
_FURNITURE_OPEN_RE = re.compile(r"<(?:page_header|page_footer|page_number|watermark)>", re.I)
_FURNITURE_CLOSE_RE = re.compile(r"</(?:page_header|page_footer|page_number|watermark)>", re.I)
_TABLE_HTML_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.S | re.I)
_TABLE_OPEN_RE = re.compile(r"<table[\s>]", re.I)
_TABLE_CLOSE_RE = re.compile(r"</table>", re.I)
_THEAD_RE = re.compile(r"<thead\b[^>]*>.*?</thead>", re.S | re.I)
_ROW_HTML_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.S | re.I)
_ROW_OPEN_RE = re.compile(r"<tr[\s>]", re.I)
_ROW_CLOSE_RE = re.compile(r"</tr>", re.I)
_CELL_HTML_RE = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</t[dh]>", re.S | re.I)
_COLSPAN_RE = re.compile(r"colspan\s*=\s*[\"']?(\d+)", re.I)
_ROWSPAN_RE = re.compile(r"rowspan\s*=\s*[\"']?(\d+)", re.I)
_BR_RE = re.compile(r"<br\s*/?>", re.I)
_INLINE_TAG_NAMES = frozenset(
    {
        "b",
        "strong",
        "i",
        "em",
        "u",
        "s",
        "strike",
        "span",
        "font",
        "small",
        "big",
        "mark",
        "del",
        "ins",
        "tt",
        "code",
        "a",
        "sup",
        "sub",
    }
)
_TAG_NAME_RE = re.compile(r"/?([A-Za-z]+)")

#: Header cells that print “nothing, dash, or not-available” rather than a label.
_PLACEHOLDER_KEYS = frozenset({"—", "–", "-", "n.a.", "n/a", "na", "n.d."})
_MD_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_PERIOD_TOKEN_RE = re.compile(r"(?<![A-Za-z])(?:Q[1-4]|H[12])(?!\d)", re.I)
_DECIMAL_RE = re.compile(r"\d+\.\d+|\.\d+|\d+\s*/\s*\d+")
_SIGN_BEFORE_DIGIT_RE = re.compile(r"[-~\u2010\u2011\u2012\u2013\u2014\u2212]\s*\.?\d")
_STANDALONE_YEAR_RE = re.compile(r"^(?:1[89]\d{2}|20\d{2})$")
_LETTERS_RE = re.compile(r"[A-Za-z]{2,}")
#: Single-underscore ``_italic_`` emphasis. Delimiters must sit off word
#: characters so intra-word underscores in identifiers (``snake_case``)
#: are never mistaken for emphasis. The inner group is lazy-optional so the
#: engine tries the shortest emphasis first instead of spanning two spans.
_MD_ITALIC_RE = re.compile(r"(?<!\w)_(\S(?:[\s\S]*?\S)??)_(?!\w)")

_LATEX_GREEK = {
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\mu": "μ",
    r"\pi": "π",
    r"\sigma": "σ",
    r"\omega": "ω",
    r"\infty": "∞",
    r"\times": "×",
    r"\pm": "±",
    r"\cdot": "·",
    r"\circ": "°",
    r"\%": "%",
    r"\&": "&",
    r"\#": "#",
    r"\,": " ",
    r"\;": " ",
    r"\:": " ",
    r"\!": "",
    r"\~": " ",
}
_LATEX_DELIMS = (r"\(", r"\)", r"\[", r"\]")
_WRAP_SEP_RE = re.compile(r"\s*([/\-^])\s*")
_BANNER_LEAD_RE = re.compile(r"^\s*-{2,}\s*-*\s*")
_BANNER_TRAIL_RE = re.compile(r"\s*-*\s*-{2,}\s*$")
_DASH_VARIANTS = "–—‐‑‒−"


class AttributionOutcome(str, Enum):
    """Outcome of a cross-reader structural comparison."""

    AGREE = "agree"
    CONTRADICT = "contradict"
    UNVERIFIABLE = "unverifiable"


@dataclass(frozen=True)
class CrossReaderHeaderVerdict:
    """Typed outcome of :func:`compare_header_structure`."""

    outcome: AttributionOutcome
    #: Concise reason naming the first structural difference.
    reason: str = ""
    #: Table pairs compared (0 when unverifiable before pairing).
    tables_compared: int = 0
    normalisation: tuple[str, ...] = field(default=NORMALISATION)

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome.value,
            "reason": self.reason,
            "tables_compared": self.tables_compared,
            "normalisation": list(self.normalisation),
        }


def _safe_unescape(text: str) -> str:
    """Decode entities; malformed or oversized refs never raise."""
    if "&" not in text:
        return text
    try:
        return html.unescape(text)
    except (ValueError, OverflowError):
        return text


def _is_inline_tag(tag: str) -> bool:
    match = _TAG_NAME_RE.match(tag.lstrip("<").lstrip("/"))
    name = match.group(1).lower() if match else ""
    return name in _INLINE_TAG_NAMES


def _clean_cell_text(raw: str) -> str:
    """Flatten one cell to a single line, stripping tags without eating data.

    Only allowlisted tags are stripped BEFORE entity decoding, so inequalities
    like ``p < alpha and z > 0`` and decoded ``&lt;`` text survive as text.
    """
    raw = _BR_RE.sub(" ", raw)
    raw = HTML_TAG_RE.sub(lambda match: "" if _is_inline_tag(match.group(0)) else " ", raw)
    raw = _safe_unescape(raw).replace("\\|", "|")
    return " ".join(raw.split())


def _header_key(text: str) -> str:
    """Cosmetic-insensitive key for one header cell.

    Folds only formatting: markdown emphasis, LaTeX dollars and Greek
    commands, superscript carets, banner dashes, and spaces wrapped around
    "/" or "-" by line breaks. Words, years, and blanks still distinguish.
    """
    s = (text or "").casefold()
    for command, char in _LATEX_GREEK.items():
        s = s.replace(command, char)
    for delim in _LATEX_DELIMS:
        s = s.replace(delim, "")
    s = s.replace("$", "").replace("~", " ")
    for dash in _DASH_VARIANTS:
        s = s.replace(dash, "-")
    s = _WRAP_SEP_RE.sub(r"\1", s)
    s = s.replace("^", "")
    s = s.replace("*", "").replace("`", "").replace("__", "")
    s = _MD_ITALIC_RE.sub(r"\1", s)
    s = _BANNER_LEAD_RE.sub("", s)
    s = _BANNER_TRAIL_RE.sub("", s)
    return " ".join(s.split())


def _span(attrs: str | None, pattern: re.Pattern) -> int:
    m = pattern.search(attrs or "")
    if not m:
        return 1
    try:
        return min(max(int(m.group(1)), 1), _MAX_SPAN)
    except ValueError:
        return 1


def _expand_rows(
    parsed: list[list[tuple[str, int, int]]],
    *,
    propagate_rows: set[int] | None = None,
) -> list[list[str]]:
    grid: list[list[str]] = []
    pending: dict[int, int] = {}
    for row_idx, cells in enumerate(parsed):
        propagate = propagate_rows is not None and row_idx in propagate_rows
        out: list[str] = []
        col = 0
        i = 0
        max_pending = max(pending) if pending else -1
        while i < len(cells) or col <= max_pending:
            if pending.get(col, 0) > 0:
                out.append("")
                pending[col] -= 1
                if pending[col] == 0:
                    del pending[col]
                    max_pending = max(pending) if pending else -1
                col += 1
                continue
            if i < len(cells):
                text, cspan, rspan = cells[i]
                i += 1
                for k in range(cspan):
                    out.append(text if (k == 0 or propagate) else "")
                    if rspan > 1:
                        pending[col] = pending.get(col, 0) + (rspan - 1)
                        max_pending = max(max_pending, col)
                    col += 1
            else:
                out.append("")
                col += 1
        grid.append(out)
    return grid


def _propagate_md_header_spans(
    grid: list[list[str]],
    header_rows: tuple[int, ...],
) -> list[list[str]]:
    """Propagate Markdown blank-padded spanning headers across spanned columns.

    Starts at column 2 so the stub/label column (column 0) never leaks into
    column 1, and only fills a blank in tier ``pos`` when no earlier header
    tier changed value between ``col - 1`` and ``col`` (checked against the
    unpropagated grid, so one tier's fill cannot license the next tier's).
    Columns blank in every header tier and every data row are spacer columns
    and are left blank: filling them would invent a spanning header.
    """
    if not header_rows:
        return grid
    orig = grid
    data_rows = [idx for idx in range(len(grid)) if idx not in set(header_rows)]
    width = max((len(row) for row in grid), default=0)
    spacer_cols = {
        col
        for col in range(width)
        if data_rows
        and all(
            col >= len(grid[row_idx]) or not (grid[row_idx][col] or "").strip()
            for row_idx in (*header_rows, *data_rows)
        )
    }
    out = [list(row) for row in grid]
    for pos, row_idx in enumerate(header_rows):
        row = out[row_idx]
        for col in range(2, len(row)):
            if col in spacer_cols or (row[col] or "").strip():
                continue
            prev_text = row[col - 1]
            if not (prev_text or "").strip():
                continue
            if all(
                col < len(orig[prev_idx])
                and _header_key(orig[prev_idx][col]) == _header_key(orig[prev_idx][col - 1])
                for prev_idx in header_rows[:pos]
            ):
                row[col] = prev_text
    return out


@dataclass(frozen=True)
class _ParsedTable:
    fmt: str  # "html" | "md"
    grid: tuple[tuple[str, ...], ...]
    header_rows: tuple[int, ...]
    raw: str = ""

    @property
    def width(self) -> int:
        return max((len(row) for row in self.grid), default=0)

    @property
    def row_widths(self) -> tuple[int, ...]:
        return tuple(len(row) for row in self.grid)

    @property
    def data_rows(self) -> tuple[int, ...]:
        headers = set(self.header_rows)
        return tuple(i for i in range(len(self.grid)) if i not in headers)


def _cell_is_header_cell(cell: str) -> bool:
    text = (cell or "").strip()
    if not text:
        return True
    if text.strip(" ()") in ("$", "%"):
        return True
    if len(_PERIOD_TOKEN_RE.findall(text)) >= 2:
        return True
    if _DECIMAL_RE.search(text) or _SIGN_BEFORE_DIGIT_RE.search(text):
        return False
    if ("$" in text or "%" in text) and not re.search(r"[A-Za-z]", text):
        return False
    if re.search(r"\(\s*\d", text):
        return False
    without_periods = _PERIOD_TOKEN_RE.sub(" ", text)
    nums = [tok for tok in re.findall(r"\d+", without_periods) if tok]
    if not nums:
        return True
    if all(_STANDALONE_YEAR_RE.match(tok) for tok in nums):
        return True
    return bool(_LETTERS_RE.search(without_periods))


def _is_pure_header_row(cells: list[str] | tuple[str, ...]) -> bool:
    if len(cells) < 2:
        return False
    return all(_cell_is_header_cell(cell) for cell in cells[1:])


def _cell_has_standalone_year(cell: str) -> bool:
    text = (cell or "").strip()
    if not text:
        return False
    without_periods = _PERIOD_TOKEN_RE.sub(" ", text)
    return any(_STANDALONE_YEAR_RE.match(tok) for tok in re.findall(r"\d+", without_periods) if tok)


def _is_td_subheader_row(cells: list[str] | tuple[str, ...]) -> bool:
    # A ``<td>`` row may continue a ``<th>`` header stack only when it is a
    # pure non-numeric/period-label subheader. Any numeric data value —
    # a decimal/signed cell (already non-header) or a year value (header-like
    # by content alone) — makes the row data, not a subheader tier.
    if len(cells) < 2:
        return False
    if not any((cell or "").strip() for cell in cells[1:]):
        return False
    if not _is_pure_header_row(cells):
        return False
    return not any(_cell_has_standalone_year(cell) for cell in cells[1:])


def _header_indices(
    grid: list[list[str]],
    *,
    semantic: list[bool] | None = None,
) -> tuple[int, ...]:
    out: list[int] = []
    # HTML semantics cap the content heuristic, but readers often emit the
    # period subheader tier (Q1, Q2, May, June) as ``<td>`` under a ``<th>``
    # super-header. Allow a pure non-numeric/period-label ``<td>`` row to
    # continue the stack; stop on the first ``<td>`` row with a numeric data
    # value (decimal/signed or year-valued). Markup-free ``<td>``-only tables
    # keep the content heuristic.
    has_semantic_header = semantic is not None and any(semantic)
    for idx in range(min(len(grid), _MAX_HEADER_TIERS)):
        if (
            has_semantic_header
            and semantic is not None
            and idx < len(semantic)
            and not semantic[idx]
        ):
            row = grid[idx]
            if out:
                if not _is_td_subheader_row(row):
                    break
                out.append(idx)
                continue
            # No header row accepted yet: a leading ``<td>`` row falls
            # through to the content heuristic below, so it is not rejected
            # merely because a later section-label row is all-``<th>``.
        row = grid[idx]
        if not _is_pure_header_row(row):
            break
        # A blank-valued row after headers have started is a section row.
        if out and not any((cell or "").strip() for cell in row[1:]):
            break
        out.append(idx)
    if out:
        return tuple(out)
    if semantic is not None and any(semantic):
        run: list[int] = []
        for idx, is_semantic in enumerate(semantic):
            if is_semantic:
                run.append(idx)
            else:
                break
        if run:
            return tuple(run[:_MAX_HEADER_TIERS])
    return ()


def _parse_html_table(raw: str) -> _ParsedTable:
    thead_spans = [(m.start(), m.end()) for m in _THEAD_RE.finditer(raw)]
    parsed: list[list[tuple[str, int, int]]] = []
    semantic: list[bool] = []
    for row_match in _ROW_HTML_RE.finditer(raw):
        cells: list[tuple[str, int, int]] = []
        tags: list[str] = []
        for cell_match in _CELL_HTML_RE.finditer(row_match.group(1)):
            tags.append(cell_match.group(1).lower())
            cells.append(
                (
                    _clean_cell_text(cell_match.group(3)),
                    _span(cell_match.group(2), _COLSPAN_RE),
                    _span(cell_match.group(2), _ROWSPAN_RE),
                )
            )
        if not cells:
            continue
        in_thead = any(start <= row_match.start() < end for start, end in thead_spans)
        parsed.append(cells)
        semantic.append(in_thead or all(tag == "th" for tag in tags))
    raw_grid = _expand_rows(parsed)
    header_rows = _header_indices(raw_grid, semantic=semantic)
    grid = _expand_rows(parsed, propagate_rows=set(header_rows)) if header_rows else raw_grid
    return _ParsedTable("html", tuple(tuple(row) for row in grid), header_rows, raw)


def _split_md_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped.startswith("|") or stripped.count("|") < 2:
        return None
    inner = stripped[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    return [_clean_cell_text(cell) for cell in re.split(r"(?<!\\)\|", inner)]


def _is_md_separator_row(cells: list[str]) -> bool:
    return (
        bool(cells)
        and all(_MD_SEP_CELL_RE.match(cell.strip()) for cell in cells if cell.strip())
        and any(cell.strip() for cell in cells)
    )


def _parse_md_run(lines: list[str]) -> _ParsedTable | None:
    grid: list[list[str]] = []
    for line in lines:
        cells = _split_md_row(line)
        if cells is None or _is_md_separator_row(cells):
            continue
        grid.append(cells)
    if not grid:
        return None
    header_rows = _header_indices(grid)
    propagated = _propagate_md_header_spans(grid, header_rows)
    return _ParsedTable(
        "md", tuple(tuple(row) for row in propagated), header_rows, "\n".join(lines)
    )


def _unfenced(text: str) -> tuple[str, bool]:
    lines = text.strip().split("\n")
    fences = [i for i, line in enumerate(lines) if _FENCE_RE.match(line)]
    if not fences:
        return text, False
    if len(fences) % 2:
        return "\n".join(line for i, line in enumerate(lines) if i not in fences), True
    return "\n".join(line for i, line in enumerate(lines) if i not in fences), False


def _is_unclosed(text: str) -> bool:
    return (
        len(_TABLE_OPEN_RE.findall(text)) != len(_TABLE_CLOSE_RE.findall(text))
        or len(_ROW_OPEN_RE.findall(text)) != len(_ROW_CLOSE_RE.findall(text))
        or len(_FURNITURE_OPEN_RE.findall(text)) != len(_FURNITURE_CLOSE_RE.findall(text))
    )


def _extract_tables(text: str) -> list[_ParsedTable]:
    stripped = _FURNITURE_BLOCK_RE.sub("\n", text)
    spans = [(m.start(), m.end()) for m in _TABLE_HTML_RE.finditer(stripped)]
    events: list[tuple[int, _ParsedTable]] = []
    for match in _TABLE_HTML_RE.finditer(stripped):
        events.append((match.start(), _parse_html_table(match.group(0))))
    run: list[str] = []
    run_start: int | None = None

    def flush() -> None:
        nonlocal run_start
        if run and run_start is not None:
            parsed = _parse_md_run(run)
            if parsed is not None and parsed.grid:
                events.append((run_start, parsed))
        run.clear()
        run_start = None

    offset = 0
    for line in stripped.splitlines():
        inside_html = any(start <= offset < end for start, end in spans)
        if inside_html:
            flush()
        elif _split_md_row(line) is not None:
            if run_start is None:
                run_start = offset
            run.append(line)
        else:
            flush()
        offset += len(line) + 1
    flush()
    events.sort(key=lambda event: event[0])
    return [table for _, table in events]


def _is_placeholder(text: str) -> bool:
    return _header_key(text) in _PLACEHOLDER_KEYS


def _column_all_blank(table: _ParsedTable, col: int) -> bool:
    return all(
        col >= len(table.grid[row_idx]) or not (table.grid[row_idx][col] or "").strip()
        for row_idx in table.header_rows
    )


def _md_original_trailing_blanks(table: _ParsedTable) -> int | None:
    if table.fmt != "md":
        return None
    rows: list[list[str]] = []
    for line in table.raw.splitlines():
        cells = _split_md_row(line)
        if cells is None or _is_md_separator_row(cells):
            continue
        rows.append(cells)
    if not table.header_rows or table.header_rows[0] >= len(rows):
        return None
    row = rows[table.header_rows[0]]
    return _trailing_blank_count(row)


def _trailing_blank_count(row: list[str]) -> int:
    count = 0
    for cell in reversed(row):
        if (cell or "").strip():
            break
        count += 1
    return count


def _has_trailing_blank_spacer(wide: _ParsedTable, narrow: _ParsedTable) -> bool:
    # A single wholly blank trailing column is padding only when the shared
    # header structure already matches. Wider all-blank tails, or shifts
    # inside the shared columns, signal colspan overshoot (real shift).
    if wide.width - narrow.width != 1 or narrow.width < 2:
        return False
    original_blanks = _md_original_trailing_blanks(wide)
    if original_blanks is not None and original_blanks > 1:
        return False
    if not all(
        all(
            col >= len(row) or not (row[col] or "").strip()
            for col in range(narrow.width, wide.width)
        )
        for row in wide.grid
    ):
        return False
    pairs = zip(
        (wide.grid[idx] for idx in wide.header_rows),
        (narrow.grid[idx] for idx in narrow.header_rows),
        strict=True,
    )
    return all(
        _header_key(row_wide[col] if col < len(row_wide) else "")
        == _header_key(row_narrow[col] if col < len(row_narrow) else "")
        for row_wide, row_narrow in pairs
        for col in range(1, narrow.width)
    )


def _header_bag(table: _ParsedTable) -> Counter:
    bag: Counter = Counter()
    for row_idx in table.header_rows:
        for cell in table.grid[row_idx][1:]:
            for token in _header_key(cell).split():
                bag[token] += 1
    return bag


def _compare_table(
    a: _ParsedTable, b: _ParsedTable, table_no: int
) -> tuple[AttributionOutcome, str] | None:
    prefix = f"table {table_no}: "
    if not a.header_rows or not b.header_rows:
        return (
            AttributionOutcome.UNVERIFIABLE,
            prefix + "a reading has no header tiers to attribute",
        )
    if a.width < 2 or b.width < 2:
        return (
            AttributionOutcome.UNVERIFIABLE,
            prefix + "a table has fewer than two columns to attribute",
        )
    if len(a.header_rows) != len(b.header_rows):
        bag_a = _header_bag(a)
        bag_b = _header_bag(b)
        one_flat = min(len(a.header_rows), len(b.header_rows)) == 1
        if bag_a == bag_b or (one_flat and set(bag_a) == set(bag_b)):
            return (
                AttributionOutcome.UNVERIFIABLE,
                prefix + "header tiers differ but header tokens match (flattened)",
            )
        return (
            AttributionOutcome.CONTRADICT,
            prefix
            + f"header tier count differs (A: {len(a.header_rows)}, "
            + f"B: {len(b.header_rows)})",
        )
    if len(a.grid) != len(b.grid):
        return (
            AttributionOutcome.CONTRADICT,
            prefix + f"row count differs (A: {len(a.grid)}, B: {len(b.grid)})",
        )
    if a.row_widths != b.row_widths:
        if _has_trailing_blank_spacer(a, b) or _has_trailing_blank_spacer(b, a):
            return (
                AttributionOutcome.UNVERIFIABLE,
                prefix + "trailing empty spacer column",
            )
        return (
            AttributionOutcome.CONTRADICT,
            prefix + f"column count differs (A: {a.width}, B: {b.width})",
        )
    for tier, (row_a, row_b) in enumerate(
        zip(
            (a.grid[idx] for idx in a.header_rows),
            (b.grid[idx] for idx in b.header_rows),
            strict=True,
        )
    ):
        for col in range(1, a.width):
            text_a = row_a[col] if col < len(row_a) else ""
            text_b = row_b[col] if col < len(row_b) else ""
            key_a = _header_key(text_a)
            key_b = _header_key(text_b)
            if key_a == key_b:
                continue
            if (key_a == "" and _is_placeholder(text_b)) or (
                key_b == "" and _is_placeholder(text_a)
            ):
                return (
                    AttributionOutcome.UNVERIFIABLE,
                    prefix + "placeholder-versus-blank header cell",
                )
            if (key_a == "") != (key_b == ""):
                blank_table, blank_col = (a, col) if key_a == "" else (b, col)
                if (col == 1 and blank_table.fmt == "md") or (
                    blank_table.fmt == "md" and _column_all_blank(blank_table, blank_col)
                ):
                    return (
                        AttributionOutcome.UNVERIFIABLE,
                        f"{prefix}implicit markdown header span at column {col + 1}",
                    )
            return (
                AttributionOutcome.CONTRADICT,
                prefix
                + f"header tier {tier + 1} column {col + 1} differs "
                + f"(A: {text_a!r}, B: {text_b!r})",
            )
    for data_pos, (row_a, row_b) in enumerate(
        zip(
            (a.grid[idx] for idx in a.data_rows),
            (b.grid[idx] for idx in b.data_rows),
            strict=True,
        )
    ):
        for col, (cell_a, cell_b) in enumerate(zip(row_a, row_b, strict=True)):
            if bool((cell_a or "").strip()) != bool((cell_b or "").strip()):
                if (not (cell_a or "").strip() and _is_placeholder(cell_b)) or (
                    not (cell_b or "").strip() and _is_placeholder(cell_a)
                ):
                    return (
                        AttributionOutcome.UNVERIFIABLE,
                        prefix + "placeholder-versus-blank data cell",
                    )
                return (
                    AttributionOutcome.CONTRADICT,
                    prefix
                    + f"data row {data_pos + 1} column {col + 1} alignment differs "
                    + f"(A: {cell_a!r}, B: {cell_b!r})",
                )
    return None


def _prepare_tables(
    reading_a: str, reading_b: str
) -> tuple[list[_ParsedTable], list[_ParsedTable], CrossReaderHeaderVerdict | None]:
    """Extract tables on both sides, or return the early verdict."""
    if not (reading_a or "").strip() or not (reading_b or "").strip():
        return (
            [],
            [],
            CrossReaderHeaderVerdict(AttributionOutcome.UNVERIFIABLE, "a reading is empty"),
        )
    text_a, open_a = _unfenced(reading_a)
    text_b, open_b = _unfenced(reading_b)
    if open_a or open_b:
        return (
            [],
            [],
            CrossReaderHeaderVerdict(
                AttributionOutcome.UNVERIFIABLE, "a reading has an unclosed code fence"
            ),
        )
    if _is_unclosed(text_a) or _is_unclosed(text_b):
        return (
            [],
            [],
            CrossReaderHeaderVerdict(
                AttributionOutcome.UNVERIFIABLE, "a reading has unclosed table markup"
            ),
        )
    tables_a = _extract_tables(text_a)
    tables_b = _extract_tables(text_b)
    if not tables_a or not tables_b:
        return (
            [],
            [],
            CrossReaderHeaderVerdict(
                AttributionOutcome.UNVERIFIABLE, "a reading has no parseable tables"
            ),
        )
    return tables_a, tables_b, None


def compare_header_structure(reading_a: str, reading_b: str) -> CrossReaderHeaderVerdict:
    """Compare the raw table structure of two independent readings of one page.

    Each reading may be HTML (``<table>`` blocks), Markdown pipe tables, or a
    mix; prose outside tables is ignored. Spanning super-headers propagate
    their label across their spanned columns (HTML ``colspan`` and Markdown
    blank-padded headers) so equivalent serializations such as
    ``<th colspan="2">2000</th>`` and ``<th>2000</th><th>2000</th>`` agree,
    while shifted spans still contradict. The comparison is structural: header
    tiers, header text per column (with cosmetic formatting folded, e.g.
    markdown emphasis and LaTeX dollars), column counts, and the
    blank-versus-filled pattern of data cells. Data values themselves are
    ignored (that is ``second_reader``'s job). Returns AGREE when every paired
    table matches, CONTRADICT naming the first structural difference, and
    UNVERIFIABLE when structure cannot be attributed (empty or truncated
    readings, no parseable tables, no header tiers, or flattened header tiers
    whose tokens still match).
    """
    tables_a, tables_b, early = _prepare_tables(reading_a, reading_b)
    if early is not None:
        return early
    if len(tables_a) != len(tables_b):
        return CrossReaderHeaderVerdict(
            AttributionOutcome.UNVERIFIABLE,
            f"table count differs (A: {len(tables_a)}, B: {len(tables_b)})",
            tables_compared=len(tables_a),
        )
    unverifiable_reason: str | None = None
    for table_no, (table_a, table_b) in enumerate(zip(tables_a, tables_b, strict=True), start=1):
        found = _compare_table(table_a, table_b, table_no)
        if found is None:
            continue
        outcome, reason = found
        if outcome is AttributionOutcome.CONTRADICT:
            return CrossReaderHeaderVerdict(outcome, reason, tables_compared=len(tables_a))
        if unverifiable_reason is None:
            unverifiable_reason = reason
    if unverifiable_reason is not None:
        return CrossReaderHeaderVerdict(
            AttributionOutcome.UNVERIFIABLE,
            unverifiable_reason,
            tables_compared=len(tables_a),
        )
    return CrossReaderHeaderVerdict(
        AttributionOutcome.AGREE,
        f"header tiers, spans and column alignment agree across {len(tables_a)} table(s)",
        tables_compared=len(tables_a),
    )


def compare_single_table_header_structure(table_a: str, table_b: str) -> CrossReaderHeaderVerdict:
    """Compare one matched pair of tables instead of two whole page readings.

    For chart-stripped tiers the caller has already matched which table in
    each reading is real, so only that pair should be compared; passing the
    raw page readings to :func:`compare_header_structure` would fail on table
    count. Each input holds one table (surrounding prose is ignored). Returns
    UNVERIFIABLE unless each side parses to exactly one table.
    """
    tables_a, tables_b, early = _prepare_tables(table_a, table_b)
    if early is not None:
        return early
    if len(tables_a) != 1 or len(tables_b) != 1:
        return CrossReaderHeaderVerdict(
            AttributionOutcome.UNVERIFIABLE,
            f"expected one parseable table per input (A: {len(tables_a)}, B: {len(tables_b)})",
        )
    found = _compare_table(tables_a[0], tables_b[0], 1)
    if found is None:
        return CrossReaderHeaderVerdict(
            AttributionOutcome.AGREE,
            "header tiers, spans and column alignment agree across 1 table(s)",
            tables_compared=1,
        )
    outcome, reason = found
    return CrossReaderHeaderVerdict(outcome, reason, tables_compared=1)
