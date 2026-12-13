"""Validate reader identities and verify table consensus across independent readings."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from socr.core.html_tables import convert_html_tables
from socr.core.table_counts import carries_withheld_marker
from socr.core.tables_trust import NON_RESOLVABLE_DISTRUST_KINDS
from socr.refinalize import read_json as _read_json
from socr.refinalize.table_preservation import (
    _FURNITURE_BLOCK_RE,
    _clean_reading_for_ship,
    _corroborates_non_table_content,
    _find_table_spans,
    _splice_tables_into_existing,
    _strip_table_marks_from_existing,
)
from socr.tables.crop_ocr import (
    extract_markdown_table_blocks,
    has_unclosed_markup,
    normalize_html_table_for_comparison,
    unfenced_if_closed,
)
from socr.tables.header_attribution import (
    AttributionOutcome,
    compare_header_structure,
    compare_single_table_header_structure,
)
from socr.tables.second_reader import Agreement, compare_readings, row_numbers

#: Subdirectory names searched under ``--readings-dir`` for independent readers.
READER_SUBDIRS: dict[str, str] = {
    "ocria": "out_ocria",
    "lighton": "out_lighton",
    "paddleocr": "out_paddleocr",
    "qwen3vl": "out_qwen3vl",
    "gemini": "out_gemini",
}

#: Expected canonical base-model family for each reader directory under ``--readings-dir``.
#: Readings whose ``model`` resolves to an unknown or mismatched family fail closed so
#: custom serving aliases cannot bypass family-independence checks.
_READER_FAMILIES: dict[str, str] = {
    "ocria": "qwen",
    "lighton": "lighton",
    "paddleocr": "ernie",
    "qwen3vl": "qwen",
    "gemini": "gemini",
}

#: Allowlist of pure vision-OCR engine names eligible to act as one side of an
#: ``existing+*`` two-reader pair. Generic host ``vllm`` is accepted ONLY when
#: ``provider_model`` or ``provider_id`` identifies a concrete vision model.
_PURE_VISION_ENGINES: frozenset[str] = frozenset(
    {
        "qwen",
        "gemini",
        "mistral",
        "gemma",
        "glm",
        "deepseek",
        "deepseek-vllm",
        "ocria",
        "lighton",
        "paddleocr",
    }
)

#: Canonical base-model family map used to enforce genuine reader independence.
#: Base architectures verified from HuggingFace ``config.json``:
#:   * ``llamaindex/OCRia-1`` uses ``Qwen3_5ForConditionalGeneration`` (Qwen 3.5 VLM),
#:     so ``ocria`` and ``qwen`` share base family ``"qwen"`` and are NOT independent.
#:   * ``lightonai/LightOnOCR-2-1B`` uses ``LightOnOCRForConditionalGeneration``
#:     (``model_type="mistral3"`` Pixtral-style vision encoder, trained by LightOn).
#:   * ``PaddlePaddle/PaddleOCR-VL-1.8`` uses ``PaddleOCRVLForConditionalGeneration``
#:     (NaViT dynamic vision encoder + ``ERNIE-4.5-0.3B`` decoder), so ``paddleocr``
#:     and ``ernie`` share base family ``"ernie"`` and are independent of ``qwen``,
#:     ``lighton``, and ``gemini``.
_MODEL_FAMILY_MAP: tuple[tuple[str, str], ...] = (
    ("ocria", "qwen"),
    ("qwen", "qwen"),
    ("lighton", "lighton"),
    ("paddleocr", "ernie"),
    ("paddle-ocr", "ernie"),
    ("pp-ocr", "ernie"),
    ("ppocr", "ernie"),
    ("pp-structure", "ernie"),
    ("ernie", "ernie"),
    ("gemini", "gemini"),
    ("deepseek", "deepseek"),
    ("mistral", "mistral"),
    ("gemma", "gemma"),
    ("glm", "glm"),
    ("claude", "claude"),
    ("gpt", "openai"),
    ("openai", "openai"),
)

_MD_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_YEAR_LABEL_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-–—/]\s*\d{2,4}\b")
_PERIOD_SUFFIX_PAT = (
    r"(?:\s*(?:[.,:;]|\^\{?[^}\s]+\}?|<su[bp]>[^<]*</su[bp]>|"
    r"[*†‡§\u00b2\u00b3\u00b9\u2070-\u207f\u1d43-\u1dbf]+|\([^)]*\)|\[[^\]]*\]))*"
)
_QUARTER_PERIOD_RE = re.compile(rf"^\s*Q([1-4]){_PERIOD_SUFFIX_PAT}\s*$", re.IGNORECASE)
_HALF_PERIOD_RE = re.compile(rf"^\s*H([12]){_PERIOD_SUFFIX_PAT}\s*$", re.IGNORECASE)
_MONTH_ORDINALS: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_MONTH_NAMES_PAT = "|".join(sorted(_MONTH_ORDINALS, key=len, reverse=True))
_MONTH_PERIOD_RE = re.compile(rf"^\s*({_MONTH_NAMES_PAT}){_PERIOD_SUFFIX_PAT}\s*$", re.IGNORECASE)


def _split_md_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped.startswith("|") or stripped.count("|") < 2:
        return None
    inner = stripped[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", inner)]


def _is_md_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(_MD_SEP_CELL_RE.match(c) for c in cells if c) and any(cells)


def _extract_spanning_year(cell: str) -> str | None:
    text = cell.strip()
    if not text or _YEAR_RANGE_RE.search(text):
        return None
    years = _YEAR_LABEL_RE.findall(text)
    if len(years) != 1:
        return None
    return years[0]


def _parse_period_ordinal(cell: str) -> tuple[str, int] | None:
    text = cell.strip()
    if not text:
        return None
    m_q = _QUARTER_PERIOD_RE.match(text)
    if m_q:
        return "quarter", int(m_q.group(1))
    m_h = _HALF_PERIOD_RE.match(text)
    if m_h:
        return "half", int(m_h.group(1))
    m_m = _MONTH_PERIOD_RE.match(text)
    if m_m:
        return "month", _MONTH_ORDINALS[m_m.group(1).lower()]
    return None


def _table_header_alignment_reason(ship_norm: str) -> str | None:
    """Return a non-empty reason when any table grid in *ship_norm* has a spanning
    4-digit year super-header whose sub-headers roll backward within the same period
    granularity or span trailing blank columns."""
    if not (ship_norm or "").strip():
        return None
    converted = convert_html_tables(ship_norm)
    for block in extract_markdown_table_blocks(converted):
        rows: list[list[str]] = []
        for line in block.splitlines():
            cells = _split_md_cells(line)
            if cells is None or _is_md_separator_row(cells):
                continue
            rows.append(cells)
        if len(rows) < 2:
            continue
        width = max(len(r) for r in rows)
        padded = [r + [""] * (width - len(r)) for r in rows]
        for header_idx in range(min(len(padded) - 1, 4)):
            row0 = padded[header_idx]
            row1 = padded[header_idx + 1]
            data_rows = padded[header_idx + 2 :]

            col = 0
            while col < width:
                year = _extract_spanning_year(row0[col])
                if year is None:
                    col += 1
                    continue
                c_end = col
                while c_end + 1 < width and not row0[c_end + 1].strip():
                    c_end += 1
                if c_end > col:
                    prev_gran: str | None = None
                    prev_ord: int | None = None
                    prev_label = ""
                    has_period_sub = False
                    for c in range(col, c_end + 1):
                        label = row1[c].strip()
                        parsed = _parse_period_ordinal(label)
                        if parsed is None:
                            continue
                        has_period_sub = True
                        gran, ordinal = parsed
                        if gran == prev_gran and prev_ord is not None and ordinal <= prev_ord:
                            return (
                                f"spanning year '{year}' rolls backward across sub-headers "
                                f"'{prev_label}' -> '{label}'"
                            )
                        prev_gran = gran
                        prev_ord = ordinal
                        prev_label = label

                    if has_period_sub:
                        trailing_blank = 0
                        for c in range(c_end, col - 1, -1):
                            if row1[c].strip() or any(r[c].strip() for r in data_rows):
                                break
                            trailing_blank += 1
                        if trailing_blank > 0:
                            return f"spanning year '{year}' spans trailing blank column(s)"
                col = c_end + 1
    return None


@dataclass(frozen=True)
class VerifiedTableMatch:
    """Result of live bidirectional verification between two independent vision readings."""

    tier: str
    winner_source: str
    winner_pair: str
    reader_a_model: str
    reader_b_model: str
    body_markdown: str
    keep_existing_body: bool = False
    dissenting_readers: tuple[dict[str, Any], ...] = ()


def _model_family(identity: str) -> str:
    """Return canonical base-model family for *identity*, or ``""`` when unrecognized."""
    low = identity.strip().lower()
    if not low:
        return ""
    for tok, family in _MODEL_FAMILY_MAP:
        if tok in low:
            return family
    return ""


def _models_independent(model_a: str, model_b: str) -> bool:
    """True only when *model_a* and *model_b* both resolve to recognized, distinct families."""
    fam_a = _model_family(model_a)
    fam_b = _model_family(model_b)
    if not fam_a or not fam_b:
        return False
    return fam_a != fam_b


def _existing_vision_identity(sidecar: dict) -> str:
    """Return a concrete vision-model identity for an existing shipped page, or ``""`` when
    the page was not produced by an allowlisted vision engine with a recognized family (fail
    closed on ``native``, ``native+math``, ``marker``, ``nougat``, bare ``vllm`` without
    ``provider_model``, and unrecognized serving aliases)."""
    win = sidecar.get("winning_output") or {}
    engine = str(win.get("engine") or sidecar.get("engine") or "").strip().lower()
    provider_model = str(win.get("provider_model") or "").strip()
    provider_id = str(win.get("provider_id") or "").strip()
    if engine in _PURE_VISION_ENGINES:
        ident = provider_model or provider_id or engine
        return ident if _model_family(ident) else ""
    if engine == "vllm":
        ident = provider_model or provider_id
        low = ident.lower()
        if (
            ident
            and not any(bad in low for bad in ("native", "marker", "nougat", "pymupdf"))
            and _model_family(ident)
        ):
            return ident
    return ""


def _parse_reading_status(
    rec: dict | None,
    *,
    expected_checksum: str,
    expected_doc: str,
    expected_page: int,
    min_tables: int,
    expected_family: str = "",
) -> tuple[str, str, str, str, int]:
    """Validate one reading JSON record and classify table-count shortfalls separately.

    Returns ``(status, raw_text, norm_tables, model, table_count)`` where ``status`` is:
      * ``"ok"`` — passed every identity, family, ``finish_reason``, markup, and
        ``min_tables`` check; eligible for consensus pairing.
      * ``"missing_tables"`` — passed every integrity check (valid identity, family,
        clean ``finish_reason``, non-empty text, closed markup) but emitted fewer than
        ``max(1, min_tables)`` tables; ineligible to pair, counted as an ``UNKNOWN``
        dissenting reader because dropping a table is itself a disagreement.
      * ``"invalid"`` — failed an identity, family, ``finish_reason``, emptiness, or
        closed-markup check; ignored completely.
    """
    if not isinstance(rec, dict):
        return "invalid", "", "", "", 0
    rec_chk = str(rec.get("input_checksum") or "").strip()
    if not expected_checksum or rec_chk != expected_checksum:
        return "invalid", "", "", "", 0
    rec_doc = str(rec.get("doc") or "").strip()
    if rec_doc != expected_doc:
        return "invalid", "", "", "", 0
    raw_page = rec.get("page") if rec.get("page") is not None else rec.get("page_num")
    if isinstance(raw_page, bool) or raw_page is None:
        return "invalid", "", "", "", 0
    try:
        if int(raw_page) != expected_page:
            return "invalid", "", "", "", 0
    except (TypeError, ValueError):
        return "invalid", "", "", "", 0
    model = str(rec.get("model") or "").strip()
    fam = _model_family(model)
    if not model or not fam:
        return "invalid", "", "", "", 0
    if expected_family and fam != expected_family:
        return "invalid", "", "", "", 0
    raw_fr = rec.get("finish_reason")
    if raw_fr is not None:
        fr_str = str(raw_fr).strip().lower()
        if fr_str and fr_str != "stop":
            return "invalid", "", "", "", 0
    raw = rec.get("text")
    if not isinstance(raw, str) or not raw.strip():
        return "invalid", "", "", "", 0
    if has_unclosed_markup(raw):
        return "invalid", "", "", "", 0
    norm = normalize_html_table_for_comparison(raw)
    tables = extract_markdown_table_blocks(norm) if norm.strip() else []
    if len(tables) < max(1, min_tables):
        return "missing_tables", raw, norm, model, len(tables)
    return "ok", raw, norm, model, len(tables)


def _has_competing_independent_pair(dissent_norms: list[tuple[str, str]]) -> bool:
    """True when dissenting readers themselves contain two distinct, independent vision
    readers that bidirectionally agree on a different table reading (a 2-vs-2 split)."""
    for idx, (norm_i, model_i) in enumerate(dissent_norms):
        for norm_j, model_j in dissent_norms[idx + 1 :]:
            if _models_independent(model_i, model_j) and _bi_agree(norm_i, norm_j):
                return True
    return False


def _extract_raw_table_blocks(raw_text: str) -> list[str] | None:
    """Extract raw HTML ``<table>`` and Markdown pipe-table blocks outside page furniture.

    Returns ``None`` on empty or truncated/unclosed markup so header attribution fails
    closed to ``compare_header_structure``'s ``UNVERIFIABLE`` handling.
    """
    if not (raw_text or "").strip() or has_unclosed_markup(raw_text):
        return None
    unfenced, open_fence = unfenced_if_closed(raw_text)
    if open_fence:
        return None
    cleaned = _FURNITURE_BLOCK_RE.sub("\n", unfenced)
    spans = _find_table_spans(cleaned)
    return [cleaned[s:e].strip() for s, e in spans if cleaned[s:e].strip()]


def _has_numeric_tokens(norm: str) -> bool:
    """True when *norm* carries numeric tokens under the row rule ``_bi_agree`` relies on.

    ``second_reader`` rows without numbers take no part in agreement, so a
    numberless table (e.g. a chart legend) is already invisible at the reading
    level. Reusing this predicate lets such a ship-side table go unmatched
    while numbered real tables still reject on split-vs-merged extras.
    """
    return bool(row_numbers(norm))


def _derive_matched_table_pairs(
    ship_raw: str,
    partner_raw: str,
) -> tuple[tuple[str, str], ...] | None:
    """Pair every numbered non-empty table in *ship_raw* monotonically 1-to-1 with *partner_raw*.

    Allows unmatched extra tables on the partner side and unmatched numberless
    ship tables (chart legends: invisible to ``_bi_agree``'s row rule), and
    enforces strictly increasing partner indices (no crossing pairs). A ship
    table is rejected when it matches zero partner tables, and also when it
    matches more than one (a chart with duplicate values can otherwise consume
    the real table's match). Returns ``None`` when both sides have a single
    table (handled directly by ``compare_header_structure``) or when any
    numbered ship-side table lacks an unambiguous monotonic partner match
    (e.g. split-vs-merged tables ``[A, B1, B2]`` vs ``[A, B]``).
    """
    ship_tables = _extract_raw_table_blocks(ship_raw)
    partner_tables = _extract_raw_table_blocks(partner_raw)
    if not ship_tables or not partner_tables:
        return None
    if len(ship_tables) == 1 and len(partner_tables) == 1:
        return None

    ship_norms = [normalize_html_table_for_comparison(tbl) for tbl in ship_tables]
    partner_norms = [normalize_html_table_for_comparison(tbl) for tbl in partner_tables]
    next_partner = 0
    pairs: list[tuple[str, str]] = []
    for s_raw, s_norm in zip(ship_tables, ship_norms, strict=True):
        if not s_norm.strip():
            continue
        if not _has_numeric_tokens(s_norm):
            continue
        matches = [
            j
            for j in range(next_partner, len(partner_tables))
            if partner_norms[j].strip() and _bi_agree(s_norm, partner_norms[j])
        ]
        if len(matches) != 1:
            return None
        matched_idx = matches[0]
        pairs.append((s_raw, partner_tables[matched_idx]))
        next_partner = matched_idx + 1
    return tuple(pairs) if pairs else None


def _header_attribution_reason(
    ship_raw: str,
    partner_raw: str,
    *,
    matched_table_pairs: Sequence[tuple[str, str]] | None = None,
) -> str | None:
    """Return a non-empty reason when header/column attribution returns ``CONTRADICT``.

    ``AGREE`` and ``UNVERIFIABLE`` return ``None`` (UNVERIFIABLE stays unmarked).
    """
    if matched_table_pairs:
        for table_a, table_b in matched_table_pairs:
            verdict = compare_single_table_header_structure(table_a, table_b)
            if verdict.outcome is AttributionOutcome.CONTRADICT:
                return verdict.reason
        return None
    if not ship_raw.strip() or not partner_raw.strip():
        return None
    verdict = compare_header_structure(ship_raw, partner_raw)
    if verdict.outcome is AttributionOutcome.CONTRADICT:
        return verdict.reason
    return None


#: Raw numeric literals (sign kept) as printed in a cell or prose run.
_DECIMAL_TOKEN_RE = re.compile(r"[-+~]?(?:\d+(?:[.,]\d+)*|\.\d+)")
#: A clean US thousands-and-decimal value, e.g. ``1,234.56``.
_US_FORMAT_RE = re.compile(r"^\d{1,3}(?:,\d{3})+\.\d+$")
#: Exactly one separator plus exactly three trailing digits (``d,ddd``): readable
#: as thousands (``9,399`` = 9399) or as a decimal (``9,399`` = 9.399).
_SINGLE_COMMA_RE = re.compile(r"^\d+,\d{3}$")
#: Valid thousands grouping with two or more comma groups (``1,234,567``).
_MULTI_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3}){2,}$")


def _classify_separator_tokens(values: list[str]) -> tuple[set[str], set[str], set[str]]:
    """Bucket raw number tokens into ``(dot_decimals, comma_ambiguous, malformed_comma)``.

    Thousands-grouped integers (``1,234,567``) and clean US values
    (``1,234.56``) are unambiguous and ignored by every bucket.
    """
    dot: set[str] = set()
    comma: set[str] = set()
    malformed: set[str] = set()
    for raw in values:
        core = raw.strip("()$% ") if raw else ""
        if core.startswith(("+", "-", "~")):
            core = core[1:]
        if not core or not any(c.isdigit() for c in core):
            continue
        if _US_FORMAT_RE.match(core):
            dot.add(core)
            continue
        if "." in core and "," in core:
            continue
        if "." in core:
            if re.fullmatch(r"\d+\.\d+", core):
                dot.add(core)
            continue
        if "," in core:
            if _SINGLE_COMMA_RE.match(core):
                comma.add(core)
            elif _MULTI_COMMA_RE.match(core):
                continue
            else:
                malformed.add(core)
    return dot, comma, malformed


def _decimal_separator_reason(ship_norm: str, *, existing_norm: str = "") -> str | None:
    """Return a reason when *ship_norm* carries separator-ambiguous numbers that a
    two-reader agreement alone cannot settle (GH-1445).

    Fires when a table column mixes ``.`` decimals (``8.712``) with ``d,ddd``
    tokens (``9,399``) in mirror shape at comparable scale (same integer and
    fractional digit counts), when any token has a malformed thousands group
    (``12,34``), or when *existing_norm* carries the same digits with the
    opposite separator (``9.399`` vs ``9,399``). Clean thousands-only columns
    (``1,234`` with no ``.ddd`` peers) never fire.
    """
    ship_raw_tokens = _DECIMAL_TOKEN_RE.findall(ship_norm or "")
    existing_raw_tokens = _DECIMAL_TOKEN_RE.findall(existing_norm or "")

    def _core(raw: str) -> str:
        core = raw.strip("()$% ")
        if core.startswith(("+", "-", "~")):
            core = core[1:]
        return core

    for block in extract_markdown_table_blocks(ship_norm or ""):
        grids: list[list[str]] = []
        for line in block.splitlines():
            cells = _split_md_cells(line)
            if cells is None or _is_md_separator_row(cells):
                continue
            grids.append(cells)
        width = max((len(row) for row in grids), default=0)
        for col in range(1, width):
            column_values = [row[col] if col < len(row) else "" for row in grids]
            tokens = [tok for cell in column_values for tok in _DECIMAL_TOKEN_RE.findall(cell)]
            dot, comma, malformed = _classify_separator_tokens(tokens)
            if malformed:
                return (
                    f"malformed thousands group in separator-ambiguous number(s) "
                    f"{sorted(malformed)[0]!r} (column {col + 1}): two readers agreeing "
                    f"on the separator cannot be trusted without a third reader"
                )
            if dot and comma:
                dot_scales = {
                    (len(value.split(".", 1)[0]), len(value.split(".", 1)[1])) for value in dot
                }
                comma_scales = {
                    (len(value.split(",", 1)[0]), len(value.split(",", 1)[1])) for value in comma
                }
                if dot_scales & comma_scales:
                    return (
                        f"column {col + 1} mixes '.' decimals ({sorted(dot)[0]!r}) with "
                        f"'d,ddd' tokens ({sorted(comma)[0]!r}) at comparable scale: "
                        f"two readers agreeing on the separator cannot be trusted "
                        f"without a third reader"
                    )

    _ship_dot, ship_comma, _ship_bad = _classify_separator_tokens(ship_raw_tokens)
    _ex_dot, _ex_comma, _ex_bad = _classify_separator_tokens(existing_raw_tokens)
    existing_cores = {_core(tok) for tok in existing_raw_tokens}
    for token in sorted(ship_comma):
        dotted = token.replace(",", ".")
        if dotted in existing_cores and token not in existing_cores:
            return (
                f"existing/native reading carries {dotted!r} but the agreeing pair "
                f"writes {token!r}: the only difference is '.' vs ',' and two readers "
                f"cannot settle it without a third reader"
            )
    return None


def _find_dissenting_readers(
    ship_norm: str,
    loaded: dict[str, tuple[str, str, str]],
    *,
    used_keys: frozenset[str],
    existing_norm: str = "",
    existing_identity: str = "",
    shortfall_readers: dict[str, tuple[str, int]] | None = None,
    min_tables: int = 1,
    ship_raw: str = "",
    partner_raw: str = "",
    matched_table_pairs: Sequence[tuple[str, str]] | None = None,
) -> tuple[bool, tuple[dict[str, Any], ...]]:
    """Compare *ship_norm* against every other valid loaded vision reading (and an
    existing vision reading when replacing it) plus clean table-shortfall readers.

    Returns ``(contested, dissents)``. When ``contested`` is ``True``, the dissenting
    readers contain an independent bidirectionally agreeing pair of their own (a 2-vs-2
    split) and the caller must fail closed rather than shipping either side by tier order.
    """
    candidates: list[tuple[str, str, str]] = [
        (key, norm, model) for key, (_raw, norm, model) in loaded.items() if key not in used_keys
    ]
    if existing_norm and existing_identity and "existing" not in used_keys:
        candidates.append(("existing", existing_norm, existing_identity))

    dissents: list[dict[str, Any]] = []
    dissent_norms: list[tuple[str, str]] = []
    third_agrees = False
    for key, cand_norm, cand_model in sorted(candidates, key=lambda item: item[0]):
        fwd = compare_readings(ship_norm, cand_norm, chart_picture=False)
        bwd = compare_readings(cand_norm, ship_norm, chart_picture=False)
        if fwd.outcome is Agreement.AGREE and bwd.outcome is Agreement.AGREE:
            if key != "existing":
                third_agrees = True
            continue
        if Agreement.DISAGREE in (fwd.outcome, bwd.outcome):
            outcome = Agreement.DISAGREE.value
        else:
            outcome = fwd.outcome.value if fwd.outcome is not Agreement.AGREE else bwd.outcome.value
        dissent_norms.append((cand_norm, cand_model))
        dissents.append(
            {
                "reader": key,
                "model": cand_model,
                "outcome": outcome,
                "diff_count": len(fwd.differences) + len(bwd.differences),
            }
        )

    if _has_competing_independent_pair(dissent_norms):
        return True, ()

    for key, (cand_model, n_tables) in sorted((shortfall_readers or {}).items()):
        if key in used_keys:
            continue
        dissents.append(
            {
                "reader": key,
                "model": cand_model,
                "outcome": Agreement.UNKNOWN.value,
                "diff_count": 0,
                "reason": f"dropped table(s): found {n_tables} < {max(1, min_tables)}",
            }
        )
    header_alignment_reason = _table_header_alignment_reason(ship_norm)
    if header_alignment_reason:
        dissents.append(
            {
                "reader": "header_alignment_guard",
                "model": "deterministic",
                "outcome": Agreement.UNKNOWN.value,
                "diff_count": 0,
                "reason": header_alignment_reason,
            }
        )
    header_attribution_reason = _header_attribution_reason(
        ship_raw,
        partner_raw,
        matched_table_pairs=matched_table_pairs,
    )
    if header_attribution_reason:
        dissents.append(
            {
                "reader": "header_attribution_guard",
                "model": "deterministic",
                "outcome": Agreement.UNKNOWN.value,
                "diff_count": 0,
                "reason": header_attribution_reason,
            }
        )
    if not third_agrees:
        separator_reason = _decimal_separator_reason(ship_norm, existing_norm=existing_norm)
        if separator_reason:
            dissents.append(
                {
                    "reader": "decimal_separator_guard",
                    "model": "deterministic",
                    "outcome": Agreement.UNKNOWN.value,
                    "diff_count": 0,
                    "reason": separator_reason,
                }
            )
    dissents.sort(key=lambda item: str(item["reader"]))
    return False, tuple(dissents)


def _bi_agree(norm_a: str, norm_b: str) -> bool:
    if not norm_a.strip() or not norm_b.strip():
        return False
    return (
        compare_readings(norm_a, norm_b, chart_picture=False).outcome is Agreement.AGREE
        and compare_readings(norm_b, norm_a, chart_picture=False).outcome is Agreement.AGREE
    )


def _load_reader_json(
    readings_dir: Path,
    reader_key: str,
    doc_name: str,
    page_num: int,
    *,
    rel_doc: str = "",
) -> dict | None:
    subdir = readings_dir / READER_SUBDIRS[reader_key]
    candidates: list[Path] = []
    if rel_doc and rel_doc != doc_name:
        candidates.append(subdir / rel_doc / f"{page_num:05d}.json")
    candidates.extend(
        [
            subdir / f"{doc_name}__p{page_num:05d}.json",
            subdir / doc_name / f"{page_num:05d}.json",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            try:
                return _read_json(candidate)
            except (OSError, ValueError):
                return None
    return None


def verify_page_from_readings(
    doc_name: str,
    page_num: int,
    sidecar: dict,
    *,
    bucket: str,
    checksum: str,
    readings_dir: Path,
    min_tables: int = 1,
    rel_doc: str = "",
    running_furniture_pages: dict[str, frozenset[int]] | None = None,
) -> VerifiedTableMatch | None:
    """Run live strict bidirectional verification across independent vision readers.

    Only accepts pairs whose models are verified independent, whose parsed table counts
    meet *min_tables*, and (for whole-page replacements) whose body preserves existing
    non-table prose, numbers, and math equations.
    """
    loaded: dict[str, tuple[str, str, str]] = {}
    shortfall: dict[str, tuple[str, int]] = {}
    for key in READER_SUBDIRS:
        rec = _load_reader_json(readings_dir, key, doc_name, page_num, rel_doc=rel_doc)
        status, raw, norm, model, n_tables = _parse_reading_status(
            rec,
            expected_checksum=checksum,
            expected_doc=doc_name,
            expected_page=page_num,
            min_tables=min_tables,
            expected_family=_READER_FAMILIES.get(key, ""),
        )
        if status == "ok":
            loaded[key] = (raw, norm, model)
        elif status == "missing_tables":
            shortfall[key] = (model, n_tables)

    old_text = str((sidecar.get("winning_output") or {}).get("text") or "")
    has_non_resolvable_distrust = any(
        e.get("kind") in NON_RESOLVABLE_DISTRUST_KINDS for e in (sidecar.get("audit_events") or [])
    )
    existing_identity = _existing_vision_identity(sidecar)
    existing_norm = ""
    if (
        bucket == "unverified"
        and existing_identity
        and not has_non_resolvable_distrust
        and old_text.strip()
        and not carries_withheld_marker(old_text)
    ):
        cand_norm = normalize_html_table_for_comparison(old_text)
        if len(extract_markdown_table_blocks(cand_norm)) >= max(1, min_tables):
            existing_norm = cand_norm

    def _try_pair(
        tier: str,
        key_a: str,
        key_b: str,
        *,
        ship_key: str,
    ) -> VerifiedTableMatch | None:
        if key_a not in loaded or key_b not in loaded:
            return None
        raw_a, na, ma = loaded[key_a]
        raw_b, nb, mb = loaded[key_b]
        if not _models_independent(ma, mb):
            return None
        if not _bi_agree(na, nb):
            return None
        raw_ship = raw_a if ship_key == key_a else raw_b
        raw_partner = raw_b if ship_key == key_a else raw_a
        ship_norm = na if ship_key == key_a else nb
        ship_model = ma if ship_key == key_a else mb
        partner_model = mb if ship_key == key_a else ma
        cleaned = _clean_reading_for_ship(raw_ship)
        matched_table_pairs = _derive_matched_table_pairs(raw_ship, raw_partner)
        contested, dissents = _find_dissenting_readers(
            ship_norm,
            loaded,
            used_keys=frozenset({key_a, key_b}),
            existing_norm=existing_norm,
            existing_identity=existing_identity,
            shortfall_readers=shortfall,
            min_tables=min_tables,
            ship_raw=raw_ship,
            partner_raw=raw_partner,
            matched_table_pairs=matched_table_pairs,
        )
        if contested:
            return None
        if bucket == "unverified":
            # Splice ONLY the verified table block(s) into the existing page so 100% of
            # existing prose, footnotes, equations, and figure links stay byte-for-byte intact.
            spliced = _splice_tables_into_existing(old_text, cleaned, page_num)
            if spliced is None:
                return None
            return VerifiedTableMatch(
                tier=tier,
                winner_source=ship_key,
                winner_pair=f"{key_a}+{key_b}",
                reader_a_model=ship_model,
                reader_b_model=partner_model,
                body_markdown=spliced,
                keep_existing_body=True,
                dissenting_readers=dissents,
            )
        if not _corroborates_non_table_content(
            old_text,
            cleaned,
            raw_partner,
            page_num,
            ship_raw=raw_ship,
            running_furniture_pages=running_furniture_pages,
        ):
            return None
        return VerifiedTableMatch(
            tier=tier,
            winner_source=ship_key,
            winner_pair=f"{key_a}+{key_b}",
            reader_a_model=ship_model,
            reader_b_model=partner_model,
            body_markdown=cleaned,
            dissenting_readers=dissents,
        )

    def _try_existing(tier: str, reader_key: str, winner_pair: str) -> VerifiedTableMatch | None:
        if not existing_norm or reader_key not in loaded:
            return None
        raw_rk, nk, mk = loaded[reader_key]
        if not _models_independent(existing_identity, mk):
            return None
        if not _bi_agree(nk, existing_norm):
            return None
        stripped_existing = _strip_table_marks_from_existing(old_text, page_num)
        matched_table_pairs = _derive_matched_table_pairs(stripped_existing, raw_rk)
        contested, dissents = _find_dissenting_readers(
            existing_norm,
            loaded,
            used_keys=frozenset({"existing", reader_key}),
            shortfall_readers=shortfall,
            min_tables=min_tables,
            ship_raw=stripped_existing,
            partner_raw=raw_rk,
            matched_table_pairs=matched_table_pairs,
        )
        if contested:
            return None
        return VerifiedTableMatch(
            tier=tier,
            winner_source="existing",
            winner_pair=winner_pair,
            reader_a_model=existing_identity,
            reader_b_model=mk,
            body_markdown=stripped_existing,
            keep_existing_body=True,
            dissenting_readers=dissents,
        )

    # 1. Free OCRia-1 + LightOnOCR-2 strict bidirectional agreement ($0)
    match = _try_pair("1_strict_ab", "ocria", "lighton", ship_key="ocria")
    if match is not None:
        return match

    # 2. Free independent ERNIE reader PaddleOCR-VL-1.8 ($0; ERNIE-4.5-0.3B + NaViT,
    #    independent of Qwen [OCRia-1/Qwen3-VL] and LightOnOCR-2). Always ships the
    #    single-pass full-page partner's body so 2-stage layout-crop overlaps cannot
    #    duplicate non-table footnotes or page furniture.
    for cand in (
        _try_pair("2a_ocria_paddleocr_agree", "ocria", "paddleocr", ship_key="ocria"),
        _try_pair("2b_lighton_paddleocr_agree", "lighton", "paddleocr", ship_key="lighton"),
        _try_pair("2c_qwen3vl_paddleocr_agree", "qwen3vl", "paddleocr", ship_key="qwen3vl"),
        _try_existing("2d_existing_paddleocr_agree", "paddleocr", "existing+paddleocr"),
    ):
        if cand is not None:
            return cand

    # 3. Free 3rd reader Qwen3-VL-30B strict consensus ($0; never paired with OCRia-1
    #    because both share the Qwen base-model family)
    for cand in (
        _try_pair("3b_lighton_qwen3vl_agree", "lighton", "qwen3vl", ship_key="qwen3vl"),
        _try_existing("3d_existing_qwen3vl_agree", "qwen3vl", "existing+qwen3vl"),
    ):
        if cand is not None:
            return cand

    # 4. Existing unverified vision page agrees with OCRia-1 or LightOnOCR-2 ($0)
    for key in ("ocria", "lighton"):
        cand = _try_existing("4_existing_agrees", key, f"existing+{key}")
        if cand is not None:
            return cand

    # 5. Paid tail reader Gemini paired strictly with an independent vision reader
    for cand in (
        _try_pair("5a_gemini_ocria_agree", "gemini", "ocria", ship_key="gemini"),
        _try_pair("5b_gemini_lighton_agree", "gemini", "lighton", ship_key="gemini"),
        _try_pair("5c_gemini_qwen3vl_agree", "gemini", "qwen3vl", ship_key="gemini"),
        _try_pair("5d_gemini_paddleocr_agree", "gemini", "paddleocr", ship_key="gemini"),
        _try_existing("5e_gemini_existing_agree", "gemini", "gemini+existing"),
    ):
        if cand is not None:
            return cand

    return None
