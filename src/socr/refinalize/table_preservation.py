"""Preserve page prose, furniture and tables during table recovery."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from socr.core.html_tables import convert_html_tables
from socr.core.marks import (
    DISPUTED_TABLE_MARK_RE,
    MARK_FAMILIES,
    SOCR_MARKER_RE,
    UNVERIFIED_TABLE_MARK_RE,
    Check,
    parse_canonical_mark,
)
from socr.refinalize.assets import _IMAGE_REF_RE
from socr.tables.crop_ocr import extract_markdown_table_blocks, unfenced_if_closed
from socr.tables.second_reader import row_numbers

#: Strictly table-specific verdict checks that bidirectional two-reader table
#: verification settles. Page-wide checks (``page_judge``, ``prior_ocr_layer``,
#: ``text_layer_numbers``, ``text_layer_drops``, ``reading_dispute``, ``unknown``,
#: ``figure_text``, ``chart_region``, ``text_layer_words``, ``native_glyphs``, etc.)
#: AND label checks (``table_label``, since value-only comparison never compares
#: labels) are NEVER cleared by table verification.
_TABLE_VERIFIED_CHECKS: frozenset[Check] = frozenset(
    {
        Check.SOURCE_EVIDENCE,
        Check.TABLE_STRUCTURE,
        Check.NATIVE_TABLE_VERIFIER,
    }
)

_FURNITURE_BLOCK_RE = re.compile(
    r"<(page_header|page_footer|page_number|watermark)(?:\s[^>]*)?>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_FURNITURE_TAG_RE = re.compile(
    r"</?(?:page_header|page_footer|page_number|watermark)(?:\s[^>]*)?>",
    re.IGNORECASE,
)
_SIDEBAR_MARKUP_RUN_RE = re.compile(
    r"(?:[ \t]*(?:<!--\s*Sidebar\s*-->|</?div(?=[\s>/])(?:\"[^\"<]*\"|'[^'<]*'|[^'\"<>])*>)[ \t]*)+",
    re.IGNORECASE,
)


def _unwrap_sidebar_markup(text: str) -> str:
    """Unwrap ``<!-- Sidebar -->`` and ``<div>``/``</div>`` wrappers without fusing
    adjacent tokens or digits."""

    def _replace(match: re.Match[str]) -> str:
        start, end = match.span()
        at_line_start = start == 0 or text[start - 1] == "\n"
        at_line_end = end == len(text) or text[end] == "\n"
        if at_line_start or at_line_end:
            return ""
        return " "

    return _SIDEBAR_MARKUP_RUN_RE.sub(_replace, text)


_AUTO_FIGURE_HEADER_RE = re.compile(r"^\*\*Figure \d+\*\* \(page (\d+)\)$")
_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_MATH_BLOCK_RE = re.compile(
    r"\$\$.+?\$\$|\\\[.+?\\\]|\\begin\{[a-zA-Z*]+\}.*?\\end\{[a-zA-Z*]+\}",
    re.DOTALL,
)
_WORD_RE = re.compile(r"[A-Za-z]{4,}")
#: Guards against a VLM wrapping real body prose, captions, sources, or footnotes inside
#: ``<page_header>``/``<page_footer>``/``<watermark>`` tags and having
#: ``_clean_reading_for_ship`` drop them.
#: Non-slot alphabetic text is accepted ONLY when it recurs on >= 2 other pages of the
#: same document as an edge line and carries no caption/source/note markers or non-slot digits.
_FURNITURE_CONTENT_DISQUALIFIER_RE = re.compile(
    r"\b(?:foot)?notes?\s*[:.]"
    r"|^\s*(?:foot)?notes?\b"
    r"|\bsources?\s*:"
    r"|^\s*[*†‡§]\s+"
    r"|\b(?:"
    r"percent(?:age(?:\s+points?)?)?"
    r"|per\s+cent"
    r"|billions?"
    r"|millions?"
    r"|thousands?"
    r"|trillions?"
    r"|dollars?"
    r"|index(?:es)?"
    r"|indices"
    r"|annual\s+rates?"
    r"|saar"
    r"|nsa"
    r"|seasonally\s+adjusted"
    r"|basis\s+points?"
    r"|ratios?"
    r"|shares?"
    r")\b",
    re.IGNORECASE,
)
_FURNITURE_DATE_SLOT_PATTERN = (
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sept?\.?|Oct\.?|Nov\.?|Dec\.?)"
    r"\s+\d{1,2}(?:\s*[-–—]\s*\d{1,2})?(?:,\s*(?:19|20)\d{2})?\b"
)
_FURNITURE_NON_DATE_SLOT_PATTERN = (
    r"\bPage\s+\d+(?:\s+of\s+\d+)?\b"
    r"|\b(?:[IVX]{1,5}|[A-Z])-\d+\b"
    r"|^\s*-?\s*\d+\s*-?\s*$"
    r"|\bClass\s+[IVX0-9]+\s+FOMC\b"
    r"|\b(?:Part|Section|Class|Volume|Vol\.|Chapter|Appendix)\s+(?:\d+|[IVX]{1,5})\b"
    r"|\bAuthorized\s+for\s+Public\s+Release\b"
    r"|\bRestricted\s*\(FR\)"
    r"|\b(?:Strictly\s+)?Confidential(?:\s*\(FR\))?\b"
)
_FURNITURE_DATE_SLOT_RE = re.compile(_FURNITURE_DATE_SLOT_PATTERN, re.IGNORECASE)
_FURNITURE_NON_DATE_SLOT_RE = re.compile(_FURNITURE_NON_DATE_SLOT_PATTERN, re.IGNORECASE)
_FURNITURE_SLOT_RE = re.compile(
    f"(?P<nondate>{_FURNITURE_NON_DATE_SLOT_PATTERN})|(?P<date>{_FURNITURE_DATE_SLOT_PATTERN})",
    re.IGNORECASE,
)
_PAGE_NUMBER_BLOCK_RE = re.compile(r"<page_number(?:\s[^>]*)?>.*?</page_number>", re.I | re.S)
_SIMPLE_PAGE_NUM_RE = re.compile(r"-?\s*(?:[IVX]{1,5}-|[A-Z]-)?\d+\s*-?", re.I)
_FURNITURE_EDGE_LINE_COUNT = 2
_MIN_OTHER_PAGES_FOR_RUNNING_FURNITURE = 2


def _strip_synthetic_vlm_images(text: str) -> str:
    """Remove dead placeholder image links emitted by VLM readers (e.g. ``![image](image_1.png)``,
    ``![chart: ...](image)``, ``https://i.imgur.com/placeholder.png``).

    Real on-disk ``figures/...`` references are left untouched; synthetic VLM image tags
    are stripped completely rather than injecting unprinted alt text as page content.
    """

    def _replace(match: re.Match[str]) -> str:
        target = match.group(2).strip()
        if target.startswith("figures/"):
            return match.group(0)
        return ""

    return _IMAGE_REF_RE.sub(_replace, text)


def _clean_reading_for_ship(raw_text: str) -> str:
    """Unfence, drop page-furniture blocks (running heads/page numbers/watermarks),
    strip synthetic VLM image placeholders, convert HTML tables, and unwrap
    inline-CSS sidebar ``<div>`` wrappers while preserving inner text verbatim."""
    unfenced, open_fence = unfenced_if_closed(raw_text)
    body = raw_text if open_fence else unfenced
    body = _FURNITURE_BLOCK_RE.sub("", body)
    body = _FURNITURE_TAG_RE.sub("", body)
    body = _strip_synthetic_vlm_images(body)
    converted = convert_html_tables(body)
    converted = _unwrap_sidebar_markup(converted)
    converted = re.sub(r"\n{3,}", "\n\n", converted).strip()
    return converted


def _strip_table_marks_from_existing(text: str, page_num: int) -> str:
    """Strip ONLY table-specific marks from an existing shipped page body, leaving prose,
    tables, figures, and every non-table mark (``page_judge``, ``figure_text``,
    ``prior_ocr_layer``, ``[page unaccepted: ...]``, etc.) intact."""
    lines = text.splitlines()
    out: list[str] = []
    in_leading = True
    for line in lines:
        stripped = line.strip()
        if in_leading and not stripped:
            continue
        if in_leading:
            parsed = parse_canonical_mark(stripped, page_num)
            if parsed is not None:
                check, _scope = parsed
                if check in _TABLE_VERIFIED_CHECKS:
                    continue
                out.append(line)
                continue
            if UNVERIFIED_TABLE_MARK_RE.match(stripped) or DISPUTED_TABLE_MARK_RE.match(stripped):
                continue
            in_leading = False
        if UNVERIFIED_TABLE_MARK_RE.match(stripped) or DISPUTED_TABLE_MARK_RE.match(stripped):
            continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _is_socr_scaffolding_line(line: str, page_num: int) -> bool:
    """True only for exact synthetic banners/callouts authored by socr, never document prose."""
    from socr.core.manifest import LINE_ORDER_NOTICE
    from socr.figures.chart_regions import unresolved_placement_prefix

    if any(fn(page_num, line) for fn in MARK_FAMILIES.values()):
        return True
    if line == LINE_ORDER_NOTICE.format(page_num=page_num):
        return True
    if line.startswith(unresolved_placement_prefix(page_num)):
        return True
    m_fig = _AUTO_FIGURE_HEADER_RE.match(line)
    if m_fig is not None and int(m_fig.group(1)) == page_num:
        return True
    return False


def _extract_non_table_text(text: str, page_num: int) -> str:
    """Return prose, headings, footnotes, and equations outside tables, marks, and images."""
    cleaned = _strip_table_marks_from_existing(text, page_num)
    cleaned = _HTML_TABLE_RE.sub("", cleaned)
    cleaned = _IMAGE_REF_RE.sub("", cleaned)
    cleaned = re.sub(
        rf"\[page image\]\(figures/failed_table_p{page_num}\.png\)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = SOCR_MARKER_RE.sub("", cleaned)
    kept_lines: list[str] = []
    for line in cleaned.splitlines():
        s = line.strip()
        if not s:
            continue
        if _is_socr_scaffolding_line(s, page_num):
            continue
        if s.startswith("|") and s.count("|") >= 2:
            continue
        kept_lines.append(s)
    return "\n".join(kept_lines)


def _edge_lines(prose: str) -> list[str]:
    """Return leading and trailing non-empty edge lines of *prose*."""
    lines = [ln.strip() for ln in prose.splitlines() if ln.strip()]
    if len(lines) <= 2 * _FURNITURE_EDGE_LINE_COUNT:
        return lines
    return lines[:_FURNITURE_EDGE_LINE_COUNT] + lines[-_FURNITURE_EDGE_LINE_COUNT:]


def _furniture_residue_skeleton(text: str, *, raw_block: str = "") -> tuple[bool, bool, str]:
    """Strip recognized page-furniture slots from *text*.

    Returns ``(digits_ok, matched_slot, skeleton)`` where ``digits_ok`` is False if any
    digit survives outside recognized slots (page numbers, section-page codes, full
    calendar dates, structural Part/Section/Class labels, or FOMC release stamps).
    Pure-date-only lines (matching a calendar date slot with no non-date furniture slot
    and no alphabetic residue) are assigned a ``__date__:...`` skeleton so they must
    still satisfy edge-line + multi-page recurrence rather than clearing on a 1-page doc.
    """
    inner = _FURNITURE_TAG_RE.sub("", text).strip()
    non_date_hits = 0
    date_hits = 0

    def _consume_slot(match: re.Match[str]) -> str:
        nonlocal non_date_hits, date_hits
        if match.group("nondate") is not None:
            non_date_hits += 1
        elif match.group("date") is not None:
            date_hits += 1
        return " "

    residual = _FURNITURE_SLOT_RE.sub(_consume_slot, inner)
    matched_non_date_slot = non_date_hits > 0
    matched_slot = matched_non_date_slot or date_hits > 0
    if raw_block and re.search(r"\d", residual):
        for pn_m in _PAGE_NUMBER_BLOCK_RE.finditer(raw_block):
            pn_val = _FURNITURE_TAG_RE.sub("", pn_m.group(0)).strip()
            if _SIMPLE_PAGE_NUM_RE.fullmatch(pn_val):
                residual = residual.replace(pn_val, "", 1)
                matched_slot = True
                matched_non_date_slot = True
    if re.search(r"\d", residual):
        return False, matched_slot, ""
    skeleton = " ".join(re.findall(r"[a-z]+", residual.lower()))
    if not skeleton and date_hits > 0 and not matched_non_date_slot:
        skeleton = f"__date__:{' '.join(re.findall(r'[a-z0-9]+', inner.lower()))}"
    return True, matched_slot, skeleton


def _doc_running_furniture_pages(
    loaded_sidecars: list[tuple[Path, dict]],
) -> dict[str, frozenset[int]]:
    """Index normalized edge-line skeletons across every page of a document so genuine
    running headers/footers can be distinguished from one-off captions or table notes."""
    pages_by_skel: dict[str, set[int]] = {}
    for sc_path, sc in loaded_sidecars:
        pn = int(sc.get("page_num") or int(sc_path.stem))
        old_text = str((sc.get("winning_output") or {}).get("text") or "")
        prose = _extract_non_table_text(old_text, pn)
        for line in _edge_lines(prose):
            digits_ok, _matched, skel = _furniture_residue_skeleton(line)
            if digits_ok and skel:
                pages_by_skel.setdefault(skel, set()).add(pn)
    return {k: frozenset(v) for k, v in pages_by_skel.items()}


def _safe_stripped_furniture_text(
    raw_text: str,
    *,
    old_prose: str,
    page_num: int,
    running_furniture_pages: dict[str, frozenset[int]] | None = None,
) -> str:
    """Return text from verified running headers/footers stripped by
    :func:`_clean_reading_for_ship`.

    Fail-closed requirements on every candidate furniture block:
      * single line with no caption/source/note/units/bullet markers and no non-slot digits;
      * either pure non-date slot furniture (page-number/release-stamp with empty non-slot
        alphabetic residue and at least one non-date slot), OR its exact skeleton (including
        pure-date-only ``__date__:...``) matches an edge line of *old_prose* AND recurs as
        an edge line on >= 2 other pages of the same document.
    """
    if not raw_text:
        return ""
    old_edge_skeletons: set[str] = set()
    for line in _edge_lines(old_prose):
        d_ok, _m, skel = _furniture_residue_skeleton(line)
        if d_ok and skel:
            old_edge_skeletons.add(skel)
    running = running_furniture_pages or {}
    kept: list[str] = []
    for match in _FURNITURE_BLOCK_RE.finditer(raw_text):
        raw_block = match.group(0)
        inner = _FURNITURE_TAG_RE.sub("", raw_block).strip()
        if not inner or "\n" in inner:
            continue
        if _FURNITURE_CONTENT_DISQUALIFIER_RE.search(inner):
            continue
        digits_ok, matched_slot, skel = _furniture_residue_skeleton(inner, raw_block=raw_block)
        if not digits_ok:
            continue
        if not skel:
            if not matched_slot:
                continue
        else:
            if skel not in old_edge_skeletons:
                continue
            other_pages = running.get(skel, frozenset()) - {page_num}
            if len(other_pages) < _MIN_OTHER_PAGES_FOR_RUNNING_FURNITURE:
                continue
        kept.append(inner)
    return "\n".join(kept)


def _find_table_spans(text: str) -> list[tuple[int, int]]:
    """Return non-overlapping ``(start, end)`` spans of HTML ``<table>`` and Markdown
    pipe-table blocks in *text*, sorted in document order."""
    html_spans = [(m.start(), m.end()) for m in _HTML_TABLE_RE.finditer(text)]
    spans: list[tuple[int, int]] = list(html_spans)

    def _overlaps_html(s: int, e: int) -> bool:
        return any(not (e <= hs or s >= he) for hs, he in html_spans)

    cur_start: int | None = None
    cur_end = 0
    cur_lines = 0
    pos = 0
    for line in text.splitlines(keepends=True):
        line_end = pos + len(line)
        s = line.strip()
        is_pipe = s.startswith("|") and s.count("|") >= 2 and not _overlaps_html(pos, line_end)
        if is_pipe:
            if cur_start is None:
                cur_start = pos
            cur_end = line_end
            cur_lines += 1
        else:
            if cur_start is not None and cur_lines >= 2:
                spans.append((cur_start, cur_end))
            cur_start = None
            cur_lines = 0
        pos = line_end
    if cur_start is not None and cur_lines >= 2:
        spans.append((cur_start, cur_end))
    return sorted(spans)


def _splice_tables_into_existing(old_text: str, new_body: str, page_num: int) -> str | None:
    """Replace ONLY the table span(s) in *old_text* with the verified table block(s) from
    *new_body*, leaving all existing prose, footnotes, equations, and figure links
    byte-for-byte untouched. Returns ``None`` if table block counts do not match 1-to-1."""
    stripped = _strip_table_marks_from_existing(old_text, page_num)
    old_spans = _find_table_spans(stripped)
    new_tables = extract_markdown_table_blocks(new_body)
    if not old_spans or len(old_spans) != len(new_tables):
        return None
    parts: list[str] = []
    cursor = 0
    for (start, end), replacement in zip(old_spans, new_tables):
        parts.append(stripped[cursor:start])
        trailing_nl = "\n" if stripped[start:end].endswith("\n") else ""
        parts.append(replacement.strip() + trailing_nl)
        cursor = end
    parts.append(stripped[cursor:])
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def _corroborates_non_table_content(
    old_text: str,
    new_body: str,
    partner_raw: str,
    page_num: int,
    *,
    ship_raw: str = "",
    running_furniture_pages: dict[str, frozenset[int]] | None = None,
) -> bool:
    """Two-way non-table content check for whole-page replacement (zero silent word/number
    loss from *old_text*, zero uncorroborated numbers or prose words beyond *partner_raw*
    and *old_text*)."""
    old_prose = _extract_non_table_text(old_text, page_num)
    new_prose = _extract_non_table_text(new_body, page_num)
    partner_unfenced, _ = unfenced_if_closed(partner_raw)
    partner_full = convert_html_tables(partner_unfenced)

    # 1. Old -> New: 100% of existing math, numbers, and 4+-letter words must survive.
    #    Interior lines of ``old_prose`` MUST survive verbatim in shipped ``new_body``.
    #    Only leading/trailing edge lines may additionally be accounted for by verified
    #    running headers/footers that ``_clean_reading_for_ship`` stripped.
    if old_prose.strip():
        new_compact = re.sub(r"\s+", "", new_body)
        for m in _MATH_BLOCK_RE.finditer(old_prose):
            if re.sub(r"\s+", "", m.group(0)) not in new_compact:
                return False
        old_lines = [ln for ln in old_prose.splitlines() if ln.strip()]
        if len(old_lines) > 2 * _FURNITURE_EDGE_LINE_COUNT:
            interior_prose = "\n".join(
                old_lines[_FURNITURE_EDGE_LINE_COUNT:-_FURNITURE_EDGE_LINE_COUNT]
            )
            body_nums = Counter(row_numbers(new_body))
            for num, cnt in Counter(row_numbers(interior_prose)).items():
                if body_nums.get(num, 0) < cnt:
                    return False
            body_words = Counter(w.lower() for w in _WORD_RE.findall(new_body))
            for w, cnt in Counter(w.lower() for w in _WORD_RE.findall(interior_prose)).items():
                if body_words.get(w, 0) < cnt:
                    return False
        safe_furn = _safe_stripped_furniture_text(
            ship_raw,
            old_prose=old_prose,
            page_num=page_num,
            running_furniture_pages=running_furniture_pages,
        )
        survival_corpus = f"{new_body}\n{safe_furn}" if safe_furn else new_body
        old_nums = Counter(row_numbers(old_prose))
        new_all_nums = Counter(row_numbers(survival_corpus))
        for num, cnt in old_nums.items():
            if new_all_nums.get(num, 0) < cnt:
                return False
        old_words = Counter(w.lower() for w in _WORD_RE.findall(old_prose))
        new_all_words = Counter(w.lower() for w in _WORD_RE.findall(survival_corpus))
        for w, cnt in old_words.items():
            if new_all_words.get(w, 0) < cnt:
                return False

    # 2. New -> (Old U Partner): 100% of shipped non-table numbers and 4+-letter words must
    #    be corroborated by the partner reading or the old page (blocks hallucinated prose).
    if new_prose.strip():
        corrob_nums = Counter(row_numbers(partner_full)) + Counter(row_numbers(old_prose))
        for num, cnt in Counter(row_numbers(new_prose)).items():
            if corrob_nums.get(num, 0) < cnt:
                return False
        corrob_words = Counter(w.lower() for w in _WORD_RE.findall(partner_full)) + Counter(
            w.lower() for w in _WORD_RE.findall(old_prose)
        )
        for w, cnt in Counter(w.lower() for w in _WORD_RE.findall(new_prose)).items():
            if corrob_words.get(w, 0) < cnt:
                return False

    return True
