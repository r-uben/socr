"""Table-crop chart filtering, canonical HTML->Markdown normalization, and two-reader verification.

Designed for tight table crops (e.g. sliced by ``ocria-nano-1`` or a layout
detector) read by two independent free vision models (such as OCRia-1 +
GLM-OCR or LightOnOCR-2).

Fail-closed invariants:
  * Chart-overlapping candidate table boxes are dropped before OCR so chart
    regions are never mis-cropped as tables.
  * Spanned-header normalization ONLY deduplicates repeated colspan/rowspan
    4-digit year tokens inside pure leading header rows. Data rows, minus
    signs, decimals, fractions, and cell counts are NEVER weakened.
  * Two-reader verification runs :func:`socr.tables.second_reader.compare_readings`
    in BOTH directions (``a -> b`` and ``b -> a``) with ``chart_picture=False``
    and fails closed on any data-row discrepancy, truncation, unclosed tag, or
    reader error.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import httpx

from socr.core.html_tables import convert_html_tables
from socr.tables.second_reader import (
    MINUS_CHARS,
    TILDE,
    Agreement,
    Difference,
    compare_readings,
    row_numbers,
)

BoxT = TypeVar("BoxT")

#: Default IoU cutoff above which a candidate table box is treated as overlapping
#: a detected chart/figure region and dropped.
#: Derived from the 55-page Fed table-crop audit (``ocria-test/nano``): the 6
#: ``ocria-nano-1`` chart mis-crops had coverage >= 0.60 against detected chart
#: regions while genuine table borders touching an adjacent chart stayed <= 0.05.
#: Callers dropping a box must fall back to the page reading and log a diagnostic.
DEFAULT_CHART_OVERLAP_MAX_IOU = 0.15
#: Default coverage cutoff (``intersection_area / table_box_area``) above which a
#: candidate table box lying substantially inside a chart/figure region is dropped.
DEFAULT_CHART_OVERLAP_MAX_COVER = 0.25
#: Maximum leading rows of a Markdown table eligible for pure-header inspection.
_MAX_HEADER_TIERS = 4

_FURNITURE_TAGS = ("page_header", "page_footer", "page_number", "watermark")
_FENCE_LINE_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*$")
_FURNITURE_BLOCK_RE = re.compile(
    r"<(page_header|page_footer|page_number|watermark)>(.*?)</\1>",
    re.S | re.I,
)
_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.S | re.I)
_TABLE_OPEN_RE = re.compile(r"<table[\s>]", re.I)
_TABLE_CLOSE_RE = re.compile(r"</table>", re.I)
_THEAD_BLOCK_RE = re.compile(r"<thead\b[^>]*>.*?</thead>", re.S | re.I)
_TR_BLOCK_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TR_SPLIT_RE = re.compile(r"<tr[^>]*>", re.I)
_CELL_TAG_RE = re.compile(r"<(t[dh])(?:\s[^>]*)?>", re.I)
_TR_OPEN_RE = re.compile(r"<tr[\s>]", re.I)
_TR_CLOSE_RE = re.compile(r"</tr>", re.I)

_MD_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_YEAR_TOKEN_RE = re.compile(r"(?<!\d)(1[89]\d{2}|20\d{2})(?!\d)")
_PERIOD_TOKEN_RE = re.compile(r"\b(?:Q[1-4]|H[12])\b", re.I)
_SIGN_BEFORE_DIGIT_RE = re.compile(rf"[{re.escape(MINUS_CHARS)}{re.escape(TILDE)}]\s*\.?\d")
_DECIMAL_OR_FRAC_RE = re.compile(r"\d+\.\d+|\.\d+|\d+\s*/\s*\d+")
_STANDALONE_YEAR_RE = re.compile(r"^(1[89]\d{2}|20\d{2})$")


class TableCropReader(Protocol):
    """Protocol satisfied by :class:`socr.engines.ocria.OCRiaEngine` and reader callables."""

    def read_image(self, image: Path | str | bytes) -> tuple[str, str | None]: ...


@dataclass(frozen=True)
class CropAgreementResult:
    """Verdict of running two independent free readers on the same tight table crop."""

    agreed: bool
    #: Verified canonical Markdown when ``agreed`` is True; empty string when failed closed.
    markdown: str
    differences: tuple[Difference, ...]
    reader_a_model: str
    reader_b_model: str
    reader_a_markdown: str = ""
    reader_b_markdown: str = ""
    unknown_reason: str = ""


# ---------------------------------------------------------------------------
# 1. Chart-box overlap filtering
# ---------------------------------------------------------------------------


def _as_bbox(box: Any) -> tuple[float, float, float, float]:
    """Extract ``(x0, y0, x1, y1)`` from a 4-sequence, rect-like object, or ``.bbox`` carrier."""
    if hasattr(box, "bbox"):
        box = box.bbox
    if all(hasattr(box, attr) for attr in ("x0", "y0", "x1", "y1")):
        x0, y0, x1, y1 = float(box.x0), float(box.y0), float(box.x1), float(box.y1)
    elif isinstance(box, Sequence) and len(box) == 4:
        x0, y0, x1, y1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    else:
        raise TypeError(f"Unsupported bounding box representation: {box!r}")
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _box_area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def filter_chart_overlapping_boxes(
    table_boxes: Sequence[BoxT],
    chart_boxes: Sequence[Any],
    *,
    max_iou: float = DEFAULT_CHART_OVERLAP_MAX_IOU,
    max_cover: float = DEFAULT_CHART_OVERLAP_MAX_COVER,
) -> list[BoxT]:
    """Drop candidate table crop boxes that overlap any detected chart/figure box.

    A table box is dropped when its area is zero, or when for any chart box either:
      * ``intersection / union >= max_iou``, or
      * ``intersection / table_area >= max_cover`` (fraction of the candidate
        table crop covered by the chart region).

    Items are returned in their original order and representation.
    """
    if not table_boxes:
        return []
    parsed_charts = [
        (cb, area) for cb in (_as_bbox(c) for c in chart_boxes) if (area := _box_area(cb)) > 0.0
    ]
    kept: list[BoxT] = []
    for item in table_boxes:
        tb = _as_bbox(item)
        t_area = _box_area(tb)
        if t_area <= 0.0:
            continue
        overlaps_chart = False
        for cb, c_area in parsed_charts:
            inter = _intersection_area(tb, cb)
            if inter <= 0.0:
                continue
            union = t_area + c_area - inter
            iou = inter / union if union > 0.0 else 0.0
            cover = inter / t_area
            if iou >= max_iou or cover >= max_cover:
                overlaps_chart = True
                break
        if not overlaps_chart:
            kept.append(item)
    return kept


# ---------------------------------------------------------------------------
# 2. Clean HTML->Markdown extraction & spanned-header normalization
# ---------------------------------------------------------------------------


def _unfenced_if_closed(text: str) -> tuple[str, bool]:
    """Strip balanced markdown code fences. Leave an unclosed fence untouched."""
    lines = text.strip().split("\n")
    fences = [i for i, line in enumerate(lines) if _FENCE_LINE_RE.match(line)]
    if not fences:
        return text, False
    if len(fences) % 2 == 1:
        return text, True
    return "\n".join(line for i, line in enumerate(lines) if i not in fences), False


def _has_unclosed_html_table(text: str) -> bool:
    return len(_TABLE_OPEN_RE.findall(text)) != len(_TABLE_CLOSE_RE.findall(text)) or len(
        _TR_OPEN_RE.findall(text)
    ) != len(_TR_CLOSE_RE.findall(text))


def _has_unclosed_furniture_tag(text: str) -> bool:
    return any(
        len(re.findall(rf"<{tag}(?:\s[^>]*)?>", text, re.I))
        != len(re.findall(rf"</{tag}>", text, re.I))
        for tag in _FURNITURE_TAGS
    )


def _has_unclosed_markup(text: str) -> bool:
    """True when *text* has an unclosed code fence, furniture tag, or HTML table/row tag."""
    if not (text or "").strip():
        return False
    unfenced, open_fence = _unfenced_if_closed(text)
    if open_fence:
        return True
    if _has_unclosed_furniture_tag(unfenced):
        return True
    cleaned = _FURNITURE_BLOCK_RE.sub("\n", unfenced)
    return _has_unclosed_html_table(cleaned)


def _split_md_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped.startswith("|") or stripped.count("|") < 2:
        return None
    inner = stripped[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    # Split on unescaped pipes only so literal ``\|`` inside a cell stays intact.
    cells = re.split(r"(?<!\\)\|", inner)
    return [c.strip() for c in cells]


def _is_md_separator_row(cells: Sequence[str]) -> bool:
    return (
        bool(cells)
        and all(_MD_SEP_CELL_RE.match(c.strip()) for c in cells if c.strip())
        and any(c.strip() for c in cells)
    )


def _format_md_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _cell_is_pure_header_cell(cell: str) -> bool:
    """True when *cell* carries no data values (only empty, prose header labels, years, or Q/H).

    Any decimal number, signed/negative number, parenthesized number, fraction,
    currency/percent value, or bare non-year number immediately disqualifies the
    row from header normalization so a data row can NEVER be touched.
    """
    text = cell.strip()
    if not text:
        return True
    if _SIGN_BEFORE_DIGIT_RE.search(text) or _DECIMAL_OR_FRAC_RE.search(text):
        return False
    if "$" in text or "%" in text or re.search(r"\(\s*\d", text):
        return False
    without_periods = _PERIOD_TOKEN_RE.sub(" ", text)
    nums = row_numbers(without_periods)
    if not nums:
        return True
    if all(_STANDALONE_YEAR_RE.match(tok) is not None for tok in nums):
        return True
    # Allow descriptive header prose such as "From 12 months earlier" or
    # "12 months ending in Dec." ONLY when the cell has alphabetic words (never
    # a bare numeric data cell like "160" or "12").
    return bool(re.search(r"[A-Za-z]{2,}", without_periods))


def _row_is_pure_header_row(cells: Sequence[str]) -> bool:
    """True iff every value-column cell (index >= 1) is pure header content and
    no cell carries bare non-year numeric data."""
    if len(cells) < 2:
        return False
    return all(_cell_is_pure_header_cell(c) for c in cells[1:])


def _extract_single_year(cell: str) -> str | None:
    years = _YEAR_TOKEN_RE.findall(cell)
    if len(years) == 1:
        return years[0]
    return None


def _strip_year_from_header_cell(cell: str, year: str) -> str:
    """Remove one duplicated colspan *year* token from a pure header cell."""
    updated = re.sub(rf"(?<!\d){re.escape(year)}(?!\d)", " ", cell, count=1)
    return " ".join(updated.split())


def _html_table_header_row_indices(raw_table: str) -> frozenset[int]:
    """Return 0-based logical row indices of semantic header rows in *raw_table*.

    Matches :func:`socr.core.html_tables._parse_rows` row numbering. A row counts
    as a semantic header row ONLY when it lies inside ``<thead>...</thead>`` or
    every cell in the row uses ``<th>`` (never ``<td>`` data or continuation rows).
    """
    thead_spans = [(m.start(), m.end()) for m in _THEAD_BLOCK_RE.finditer(raw_table)]
    header_rows: set[int] = set()
    row_idx = 0
    for m in _TR_BLOCK_RE.finditer(raw_table):
        in_thead = any(start <= m.start() < end for start, end in thead_spans)
        for part in _TR_SPLIT_RE.split(m.group(1)):
            tags = [t.lower() for t in _CELL_TAG_RE.findall(part)]
            if not tags:
                continue
            if in_thead or all(t == "th" for t in tags):
                header_rows.add(row_idx)
            row_idx += 1
    return frozenset(header_rows)


def _normalize_spanned_headers_in_table(
    table_md: str,
    *,
    semantic_header_rows: frozenset[int] | None = None,
) -> str:
    """Deduplicate repeated colspan/rowspan 4-digit year tokens in leading semantic header rows.

    When *semantic_header_rows* is provided (HTML tables), ONLY logical row
    indices present in that set (``<thead>`` or all-``<th>`` rows) are eligible;
    ``<td>`` rows — including first-row data in continuation tables and empty-stub
    continuation rows — are NEVER modified. For plain Markdown tables without
    HTML metadata, only row 0 of a multi-row table with an explicit separator is
    eligible. Cell counts, data rows, minus signs, decimals, and non-year tokens
    are NEVER altered.
    """
    raw_lines = [line for line in table_md.strip().splitlines() if line.strip()]
    parsed: list[tuple[bool, list[str]]] = []
    for line in raw_lines:
        cells = _split_md_row(line)
        if cells is None:
            return table_md
        parsed.append((_is_md_separator_row(cells), cells))

    header_indices: list[int] = []
    if semantic_header_rows is not None:
        logical_row = 0
        for idx, (is_sep, cells) in enumerate(parsed):
            if is_sep:
                continue
            if logical_row >= _MAX_HEADER_TIERS:
                break
            if logical_row not in semantic_header_rows:
                break
            if not _row_is_pure_header_row(cells):
                break
            header_indices.append(idx)
            logical_row += 1
    else:
        # Plain Markdown without HTML <th>/<thead> semantics: only normalize row 0
        # when an explicit separator row follows and at least one data row exists.
        if (
            len(parsed) >= 3
            and not parsed[0][0]
            and parsed[1][0]
            and _row_is_pure_header_row(parsed[0][1])
        ):
            header_indices.append(0)

    # 1. Horizontal consecutive colspan year deduplication within each header row.
    #    E.g. ``| | 1999 July | 1999 Aug. | 2000 Jan. | 2000 Feb. |`` ->
    #         ``| | 1999 July | Aug. | 2000 Jan. | Feb. |``
    #    and  ``| | 2000 | 2000 | 2000 |`` -> ``| | 2000 |  |  |``.
    #    Non-consecutive groups like ``| 1999 | 2000 | Percent change | 1999 | 2000 |``
    #    are preserved intact.
    for idx in header_indices:
        is_sep, cells = parsed[idx]
        new_cells = list(cells)
        prev_year: str | None = None
        for col in range(1, len(new_cells)):
            cell = new_cells[col]
            if not cell.strip():
                # Empty cells inside a header row are colspan padding from
                # ``convert_html_tables``; they do not end a repeated year span.
                continue
            year = _extract_single_year(cell)
            if year is None:
                prev_year = None
                continue
            if year == prev_year:
                new_cells[col] = _strip_year_from_header_cell(cell, year)
            else:
                prev_year = year
        parsed[idx] = (is_sep, new_cells)

    # 2. Vertical rowspan year deduplication in the exact same column of adjacent header tiers.
    #    Only clears a cell whose ENTIRE text is the exact repeated 4-digit year.
    for pos in range(1, len(header_indices)):
        prev_idx = header_indices[pos - 1]
        curr_idx = header_indices[pos]
        prev_cells = parsed[prev_idx][1]
        curr_cells = list(parsed[curr_idx][1])
        changed = False
        for col in range(1, min(len(prev_cells), len(curr_cells))):
            curr_val = curr_cells[col].strip()
            if not _STANDALONE_YEAR_RE.match(curr_val):
                continue
            if _extract_single_year(prev_cells[col]) == curr_val:
                curr_cells[col] = ""
                changed = True
        if changed:
            parsed[curr_idx] = (parsed[curr_idx][0], curr_cells)

    out_lines: list[str] = []
    for raw_line, (is_sep, cells) in zip(raw_lines, parsed, strict=True):
        if is_sep:
            out_lines.append(raw_line.strip())
        else:
            out_lines.append(_format_md_row(cells))
    return "\n".join(out_lines)


def _extract_markdown_table_blocks(text: str) -> list[str]:
    """Extract contiguous Markdown pipe-table blocks from *text*."""
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if _split_md_row(line) is not None:
            current.append(line.strip())
        else:
            if len(current) >= 2:
                blocks.append("\n".join(current))
            current = []
    if len(current) >= 2:
        blocks.append("\n".join(current))
    return blocks


def _converted_reading_markdown(html_or_md: str) -> str:
    """Convert HTML ``<table>`` blocks to Markdown WITHOUT stripping context or deduplicating headers.

    Used to produce the verified ``CropAgreementResult.markdown`` once two readers
    agree, so surrounding table titles, units, footnotes, and the full multiset of
    numeric tokens from reader A's reading are preserved verbatim.
    """
    if not (html_or_md or "").strip():
        return ""
    unfenced, open_fence = _unfenced_if_closed(html_or_md)
    if open_fence:
        return html_or_md
    return convert_html_tables(unfenced).strip()


def normalize_html_table_for_comparison(html_or_md: str) -> str:
    """Extract table blocks, convert HTML to Markdown, and normalize spanned year headers.

    Intended strictly for two-reader comparison (never as shipped output).
    Surrounding page headers, footers, page numbers, and chart captions are
    stripped when ``<table>...</table>`` or Markdown pipe-table blocks are
    present. Truncated/unclosed code fences, furniture tags, or HTML tables are
    returned unconverted so downstream comparison fails closed as ``UNKNOWN``.
    """
    if not (html_or_md or "").strip():
        return ""
    unfenced, open_fence = _unfenced_if_closed(html_or_md)
    if open_fence or _has_unclosed_furniture_tag(unfenced):
        return html_or_md
    cleaned = _FURNITURE_BLOCK_RE.sub("\n", unfenced)
    if _has_unclosed_html_table(cleaned):
        return cleaned

    # Extract ALL table blocks (HTML <table> and standalone Markdown pipe tables)
    # in document order so a stray pipe table alongside an HTML <table> is never
    # omitted from two-reader comparison while shipping in the converted reading.
    table_blocks: list[str] = []
    pos = 0
    for match in _TABLE_BLOCK_RE.finditer(cleaned):
        prefix = cleaned[pos : match.start()]
        for block in _extract_markdown_table_blocks(prefix):
            table_blocks.append(
                _normalize_spanned_headers_in_table(block, semantic_header_rows=None)
            )
        raw_table = match.group(0)
        converted = convert_html_tables(raw_table).strip()
        if converted:
            header_rows = _html_table_header_row_indices(raw_table)
            table_blocks.append(
                _normalize_spanned_headers_in_table(converted, semantic_header_rows=header_rows)
            )
        pos = match.end()
    tail = cleaned[pos:]
    for block in _extract_markdown_table_blocks(tail):
        table_blocks.append(_normalize_spanned_headers_in_table(block, semantic_header_rows=None))

    if table_blocks:
        return "\n\n".join(table_blocks)

    return cleaned.strip()


# Public helpers shared across packages (e.g. ``socr.refinalize.tables``).
extract_markdown_table_blocks = _extract_markdown_table_blocks
has_unclosed_markup = _has_unclosed_markup
unfenced_if_closed = _unfenced_if_closed


# ---------------------------------------------------------------------------
# 3. Two-reader table crop verification
# ---------------------------------------------------------------------------


def _reader_model_name(reader: Any) -> str:
    for attr in ("model",):
        val = getattr(reader, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    cfg = getattr(reader, "config", None)
    if cfg is not None:
        val = getattr(cfg, "model", None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for attr in ("name", "__name__"):
        val = getattr(reader, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return type(reader).__name__


def _invoke_reader(
    reader: TableCropReader | Callable[[Path], str | tuple[str, str | None]],
    crop_path: Path,
) -> tuple[str, str | None]:
    if hasattr(reader, "read_image") and callable(reader.read_image):
        result = reader.read_image(crop_path)
    elif callable(reader):
        result = reader(crop_path)
    else:
        raise TypeError(f"Table crop reader must provide .read_image() or be callable: {reader!r}")
    if isinstance(result, tuple) and len(result) == 2:
        raw_text, finish_reason = result
        return (str(raw_text or ""), str(finish_reason) if finish_reason is not None else None)
    return (str(result or ""), None)


def verify_table_crop_two_readers(
    crop_path: Path | str,
    *,
    reader_a: TableCropReader | Callable[[Path], str | tuple[str, str | None]],
    reader_b: TableCropReader | Callable[[Path], str | tuple[str, str | None]],
) -> CropAgreementResult:
    """Run two independent free readers on *crop_path* and compare both directions.

    Fails closed (``agreed=False``, ``markdown=""``) on:
      * any reader exception, empty output, truncation (``finish_reason == "length"``),
        or unclosed code fence / HTML table;
      * ``Agreement.UNKNOWN`` (e.g. no numeric tokens on either side);
      * any data-row discrepancy (digit swap, sign flip, missing/extra value) in
        either ``a -> b`` or ``b -> a``.
    """
    path = Path(crop_path)
    model_a = _reader_model_name(reader_a)
    model_b = _reader_model_name(reader_b)

    try:
        raw_a, finish_a = _invoke_reader(reader_a, path)
    except (TimeoutError, httpx.TimeoutException):
        # Propagate reader timeouts so TableCropExtractor emits
        # ``dualpass_crop_timeout`` and trips the cascade guard instead of
        # calling reader_b against a wedged backend.
        raise
    except Exception as exc:
        return CropAgreementResult(
            agreed=False,
            markdown="",
            differences=(),
            reader_a_model=model_a,
            reader_b_model=model_b,
            unknown_reason=f"reader_a_error: {type(exc).__name__}: {exc}",
        )

    try:
        raw_b, finish_b = _invoke_reader(reader_b, path)
    except (TimeoutError, httpx.TimeoutException):
        raise
    except Exception as exc:
        return CropAgreementResult(
            agreed=False,
            markdown="",
            differences=(),
            reader_a_model=model_a,
            reader_b_model=model_b,
            unknown_reason=f"reader_b_error: {type(exc).__name__}: {exc}",
        )

    trunc_a = finish_a == "length"
    trunc_b = finish_b == "length"
    norm_a = normalize_html_table_for_comparison(raw_a)
    norm_b = normalize_html_table_for_comparison(raw_b)

    if trunc_a or trunc_b:
        which = "both" if (trunc_a and trunc_b) else ("reader_a" if trunc_a else "reader_b")
        return CropAgreementResult(
            agreed=False,
            markdown="",
            differences=(),
            reader_a_model=model_a,
            reader_b_model=model_b,
            reader_a_markdown=norm_a,
            reader_b_markdown=norm_b,
            unknown_reason=f"{which}_truncated",
        )

    unclosed_a = _has_unclosed_markup(raw_a)
    unclosed_b = _has_unclosed_markup(raw_b)
    if unclosed_a or unclosed_b:
        which = (
            "both" if (unclosed_a and unclosed_b) else ("reader_a" if unclosed_a else "reader_b")
        )
        return CropAgreementResult(
            agreed=False,
            markdown="",
            differences=(),
            reader_a_model=model_a,
            reader_b_model=model_b,
            reader_a_markdown=norm_a,
            reader_b_markdown=norm_b,
            unknown_reason=f"{which}_unclosed_markup",
        )

    if not norm_a.strip() or not norm_b.strip():
        which = "reader_a" if not norm_a.strip() else "reader_b"
        return CropAgreementResult(
            agreed=False,
            markdown="",
            differences=(),
            reader_a_model=model_a,
            reader_b_model=model_b,
            reader_a_markdown=norm_a,
            reader_b_markdown=norm_b,
            unknown_reason=f"{which}_empty",
        )

    verdict_ab = compare_readings(norm_a, norm_b, chart_picture=False, reader_truncated=trunc_b)
    verdict_ba = compare_readings(norm_b, norm_a, chart_picture=False, reader_truncated=trunc_a)

    agreed = verdict_ab.outcome is Agreement.AGREE and verdict_ba.outcome is Agreement.AGREE
    combined_diffs: list[Difference] = []
    seen_diffs: set[Difference] = set()
    for diff in (*verdict_ab.differences, *verdict_ba.differences):
        if diff not in seen_diffs:
            seen_diffs.add(diff)
            combined_diffs.append(diff)

    unknown_reason = ""
    if not agreed:
        reasons = [r for r in (verdict_ab.unknown_reason, verdict_ba.unknown_reason) if r]
        unknown_reason = "; ".join(dict.fromkeys(reasons))

    shipped_markdown = ""
    if agreed:
        candidate = _converted_reading_markdown(raw_a)
        # Fail closed if the shipped reading contains more Markdown table blocks
        # than ``norm_a`` actually compared (e.g. a table hidden inside a
        # furniture tag that was stripped from comparison).
        if len(_extract_markdown_table_blocks(candidate)) > len(
            _extract_markdown_table_blocks(norm_a)
        ):
            agreed = False
            unknown_reason = "uncompared_table_content"
        else:
            shipped_markdown = candidate

    return CropAgreementResult(
        agreed=agreed,
        markdown=shipped_markdown,
        differences=tuple(combined_diffs),
        reader_a_model=model_a,
        reader_b_model=model_b,
        reader_a_markdown=norm_a,
        reader_b_markdown=norm_b,
        unknown_reason=unknown_reason,
    )


class TwoReaderCropTableReader:
    """``TableReader`` adapter wrapping two independent crop readers (e.g. OCRia-1 + GLM-OCR).

    Drops directly into :class:`socr.tables.extract.TableCropExtractor`. On
    bidirectional agreement, returns the un-deduped converted Markdown from
    *reader_a*. On any disagreement, truncation, unclosed markup, empty output,
    or reader error, records the exact cause in :attr:`last_failure_reason` and
    returns ``""`` so ``TableCropExtractor`` emits a ``dualpass_crop_failed``
    distrust sentinel and blocks auto-patching (fail closed). Reader timeouts
    propagate out of :meth:`read` so ``TableCropExtractor`` records
    ``dualpass_crop_timeout`` and engages the backend cascade guard.
    """

    def __init__(
        self,
        reader_a: TableCropReader | Callable[[Path], str | tuple[str, str | None]],
        reader_b: TableCropReader | Callable[[Path], str | tuple[str, str | None]],
        *,
        timeout: float = 120.0,
        host: str = "",
    ) -> None:
        self.reader_a = reader_a
        self.reader_b = reader_b
        self.timeout = timeout
        self.host = host
        # Expose reader_a's real model tag and transport backend so
        # TableCropExtractor's idle canary probes the matching endpoint.
        self.model = _reader_model_name(reader_a)
        self.backend = getattr(reader_a, "backend", "ollama")
        self.pair_name = f"{self.model}+{_reader_model_name(reader_b)}"
        self.last_result: CropAgreementResult | None = None
        self.last_failure_reason: str = ""

    def read(self, image_path: Path) -> str:
        res = verify_table_crop_two_readers(
            image_path,
            reader_a=self.reader_a,
            reader_b=self.reader_b,
        )
        self.last_result = res
        if res.agreed and res.markdown.strip():
            self.last_failure_reason = ""
            return res.markdown
        if res.unknown_reason:
            self.last_failure_reason = f"two_reader_unverified:{res.unknown_reason}"
        elif res.differences:
            self.last_failure_reason = f"two_reader_disagree({len(res.differences)} diffs)"
        else:
            self.last_failure_reason = "two_reader_unverified"
        return ""
