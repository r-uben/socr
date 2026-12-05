"""Offline two-reader table recovery & verification refinalizer for finished socr runs.

    socr-refinalize-tables <out_dir> --readings-dir <dir> [--apply]

Applies strict bidirectional two-reader consensus across independent vision readers
(OCRia-1, LightOnOCR-2, PaddleOCR-VL-1.8, Qwen3-VL, Gemini, and/or an independent vision
reading already shipped on the page) ONLY to pages that shipped with withheld or
unverified tables, without re-OCRing clean pages.

Safety invariants (fail closed):
  * DRY-RUN BY DEFAULT: without ``--apply``, verifies and reports counts without
    writing any file.
  * Strict identity & independence: every reading must carry a non-empty
    ``input_checksum`` matching the document, match ``doc`` and ``page``, finish
    cleanly (``finish_reason`` missing/empty or ``"stop"``), carry a recognized model
    belonging to its reader directory's base family, and have closed markup. Every pair
    must come from two distinct, recognized, independent vision-model families (non-vision
    engines such as ``native``, ``native+math``, ``marker``, and unidentified ``vllm``
    are ineligible).
  * Dissenting-reader & contested-split surfacing: when two independent readers agree
    bidirectionally while another valid loaded reader (or an independent existing vision
    reading being replaced) disagrees, or cleanly finishes with fewer than ``min_tables``
    tables, the consensus table ships as ``warning`` (never ``success``) with a canonical
    ``second_reader_numbers`` mark, ``dissenting_readers`` metadata on the verified event
    and provenance log, and prior table distrust left unresolved in ``tables_trust.json``.
    If the dissenting readers themselves contain an independent bidirectionally agreeing
    pair (a 2-vs-2 contested split), verification fails closed (``unresolved``) rather than
    shipping either side by tier order.
  * Strict bidirectional table agreement + table-count floor: both readers must agree
    bidirectionally on ALL tables (no subset-table dropping) and carry at least as many
    tables as the page originally had (never shipping a tableless page as verified).
  * Non-table preservation: whole-page replacement fails closed unless old prose,
    footnote numbers, and LaTeX math outside tables are preserved in the replacement;
    non-table verdict clauses (``page_judge``, ``figure_text``, ``chart_region``,
    ``prior_ocr_layer``, ``text_layer_*``, ``reading_dispute``, ``native_glyphs``, etc.)
    and non-table failure modes are preserved verbatim.
  * ``--native-only`` runs are skipped untouched.
  * ``NON_RESOLVABLE_DISTRUST_KINDS`` (such as row-label binding doubts) are never
    cleared by value-only two-reader agreement; ``label_unverified_pages`` and
    ``ditto_unresolved_pages`` are passed to ``build_tables_trust`` from final sidecars.
  * Crash-safe atomic write order: validates fragments, document ``.md``, and
    ``manifest.json`` before writing a single byte; writes fragments, document ``.md``,
    cache + manifest, ``audit_log.json`` + ``tables_trust.json`` (without reordering
    existing events), provenance log, sidecars (commit point), then ``metadata.json``.
  * Idempotent: pages already carrying ``table_two_reader_verified`` are skipped.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from socr.core.html_tables import convert_html_tables
from socr.core.marks import (
    DISPUTED_TABLE_MARK_RE,
    MARK_FAMILIES,
    SCOPE_PAGE,
    SOCR_MARKER_RE,
    UNVERIFIED_TABLE_MARK_RE,
    Check,
    CheckResult,
    parse_canonical_mark,
)
from socr.core.page_files import (
    page_blob_key as _page_blob_key,
)
from socr.core.page_files import (
    page_sidecar_paths,
)
from socr.core.page_files import (
    socr_source_digest as _socr_source_digest,
)
from socr.core.page_files import (
    socr_version as _socr_version,
)
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.core.table_counts import (
    carries_withheld_marker,
    count_page_tables,
    withheld_table_events,
)
from socr.core.tables_trust import (
    NON_RESOLVABLE_DISTRUST_KINDS,
    TABLE_TWO_READER_VERIFIED_KIND,
    TRUST_NOTE_PREFIX,
    build_tables_trust,
    trust_note,
)
from socr.refinalize import (
    read_json as _read_json,
)
from socr.refinalize import (
    recount_tables as _recount_tables,
)
from socr.refinalize import (
    write_json as _write_json,
)
from socr.refinalize import (
    write_text as _write_text,
)
from socr.tables.crop_ocr import (
    extract_markdown_table_blocks,
    has_unclosed_markup,
    normalize_html_table_for_comparison,
    unfenced_if_closed,
)
from socr.tables.second_reader import Agreement, compare_readings, row_numbers

LOG_NAME = "refinalized_tables.json"
TOOL = "socr-refinalize-tables"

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

#: Failure modes that strictly represent table withholding / table verification failure.
#: Any other failure mode on a page (e.g. ``hallucination``, ``low_word_count``,
#: ``native_garbled_math``, ``figure_words_unread``, etc.) is carried forward untouched.
_TABLE_FAILURE_MODES: frozenset[FailureMode] = frozenset(
    {
        FailureMode.NONE,
        FailureMode.WITNESS_DISAGREES,
        FailureMode.TABLE_UNVERIFIED_WITNESS,
        FailureMode.NATIVE_TABLE_STRUCTURE_FAILED,
        FailureMode.TABLE_EMISSION_INVALID,
        FailureMode.MODEL_OUTPUT_FLAGGED,
        FailureMode.TABLE_NOT_RECONSTRUCTED,
        FailureMode.STRUCTURE_CLASS_NO_MODEL_ATTEMPT,
        FailureMode.STRUCTURE_CLASS_LADDER_EXHAUSTED,
        FailureMode.MODEL_TABLE_OVER_FAILED_FLOOR,
        FailureMode.TABLE_REJECTED,
        FailureMode.TABLE_UNVERIFIED,
        FailureMode.TABLE_WITHHELD,
        FailureMode.HEADER_BINDING_UNVERIFIED,
    }
)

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

_IMAGE_REF_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_FURNITURE_BLOCK_RE = re.compile(
    r"<(page_header|page_footer|page_number|watermark)(?:\s[^>]*)?>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_FURNITURE_TAG_RE = re.compile(
    r"</?(?:page_header|page_footer|page_number|watermark)(?:\s[^>]*)?>",
    re.IGNORECASE,
)
_FAILED_TABLE_IMG_RE = re.compile(r"figures/failed_table_p\d+\.png$", re.IGNORECASE)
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
    r"|\bsources?\s*:"
    r"|^\s*[*†‡§]\s+",
    re.IGNORECASE,
)
_FURNITURE_SLOT_RE = re.compile(
    r"\bPage\s+\d+(?:\s+of\s+\d+)?\b"
    r"|\b(?:[IVX]{1,5}|[A-Z])-\d+\b"
    r"|^\s*-?\s*\d+\s*-?\s*$"
    r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sept?\.?|Oct\.?|Nov\.?|Dec\.?)"
    r"\s+\d{1,2}(?:\s*[-–—]\s*\d{1,2})?(?:,\s*(?:19|20)\d{2})?\b"
    r"|\bClass\s+[IVX0-9]+\s+FOMC\b"
    r"|\b(?:Part|Section|Class|Volume|Vol\.|Chapter|Appendix)\s+(?:\d+|[IVX]{1,5})\b"
    r"|\bAuthorized\s+for\s+Public\s+Release\b"
    r"|\bRestricted\s*\(FR\)"
    r"|\b(?:Strictly\s+)?Confidential(?:\s*\(FR\))?\b",
    re.IGNORECASE,
)
_PAGE_NUMBER_BLOCK_RE = re.compile(r"<page_number(?:\s[^>]*)?>.*?</page_number>", re.I | re.S)
_SIMPLE_PAGE_NUM_RE = re.compile(r"-?\s*(?:[IVX]{1,5}-|[A-Z]-)?\d+\s*-?", re.I)
_FURNITURE_EDGE_LINE_COUNT = 2
_MIN_OTHER_PAGES_FOR_RUNNING_FURNITURE = 2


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


@dataclass(frozen=True)
class PageRecoveryResult:
    doc: str
    page_num: int
    bucket: str  # "withheld" | "unverified"
    outcome: str  # "verified" | "unresolved"
    tier: str
    before_status: str
    after_status: str
    winner_pair: str = ""
    dissenting_count: int = 0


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


def _valid_reading(
    rec: dict | None,
    *,
    expected_checksum: str,
    expected_doc: str,
    expected_page: int,
    min_tables: int,
    expected_family: str = "",
) -> tuple[bool, str, str, str]:
    """Validate one reading JSON record. Returns ``(ok, raw_text, norm_tables, model)``.

    Fails closed unless the reading carries a non-empty ``input_checksum`` matching
    *expected_checksum*, names *expected_doc* and *expected_page*, names a recognized
    ``model`` matching *expected_family* (when given), finished cleanly
    (``finish_reason`` absent/empty or ``"stop"``), has closed markup, and contains at
    least *min_tables* parsed markdown/HTML tables.
    """
    status, raw, norm, model, _n_tables = _parse_reading_status(
        rec,
        expected_checksum=expected_checksum,
        expected_doc=expected_doc,
        expected_page=expected_page,
        min_tables=min_tables,
        expected_family=expected_family,
    )
    if status != "ok":
        return False, "", "", ""
    return True, raw, norm, model


def _has_competing_independent_pair(dissent_norms: list[tuple[str, str]]) -> bool:
    """True when dissenting readers themselves contain two distinct, independent vision
    readers that bidirectionally agree on a different table reading (a 2-vs-2 split)."""
    for idx, (norm_i, model_i) in enumerate(dissent_norms):
        for norm_j, model_j in dissent_norms[idx + 1 :]:
            if _models_independent(model_i, model_j) and _bi_agree(norm_i, norm_j):
                return True
    return False


def _find_dissenting_readers(
    ship_norm: str,
    loaded: dict[str, tuple[str, str, str]],
    *,
    used_keys: frozenset[str],
    existing_norm: str = "",
    existing_identity: str = "",
    shortfall_readers: dict[str, tuple[str, int]] | None = None,
    min_tables: int = 1,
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
    for key, cand_norm, cand_model in sorted(candidates, key=lambda item: item[0]):
        fwd = compare_readings(ship_norm, cand_norm, chart_picture=False)
        bwd = compare_readings(cand_norm, ship_norm, chart_picture=False)
        if fwd.outcome is Agreement.AGREE and bwd.outcome is Agreement.AGREE:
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
    dissents.sort(key=lambda item: str(item["reader"]))
    return False, tuple(dissents)


def _bi_agree(norm_a: str, norm_b: str) -> bool:
    if not norm_a.strip() or not norm_b.strip():
        return False
    return (
        compare_readings(norm_a, norm_b, chart_picture=False).outcome is Agreement.AGREE
        and compare_readings(norm_b, norm_a, chart_picture=False).outcome is Agreement.AGREE
    )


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
    strip synthetic VLM image placeholders, and convert HTML tables."""
    unfenced, open_fence = unfenced_if_closed(raw_text)
    body = raw_text if open_fence else unfenced
    body = _FURNITURE_BLOCK_RE.sub("", body)
    body = _FURNITURE_TAG_RE.sub("", body)
    body = _strip_synthetic_vlm_images(body)
    converted = convert_html_tables(body)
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
    """
    inner = _FURNITURE_TAG_RE.sub("", text).strip()
    residual, slot_hits = _FURNITURE_SLOT_RE.subn("", inner)
    matched_slot = slot_hits > 0
    if raw_block and re.search(r"\d", residual):
        for pn_m in _PAGE_NUMBER_BLOCK_RE.finditer(raw_block):
            pn_val = _FURNITURE_TAG_RE.sub("", pn_m.group(0)).strip()
            if _SIMPLE_PAGE_NUM_RE.fullmatch(pn_val):
                residual = residual.replace(pn_val, "", 1)
                matched_slot = True
    if re.search(r"\d", residual):
        return False, matched_slot, ""
    skeleton = " ".join(re.findall(r"[a-z]+", residual.lower()))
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
      * single line with no caption/source/note/bullet markers and no non-slot digits;
      * either pure page-number/date/release-stamp furniture (empty non-slot alphabetic
        residue with at least one matched slot), OR its exact non-slot skeleton matches
        an edge line of *old_prose* AND recurs as an edge line on >= 2 other pages of
        the same document.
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


_ASSET_SUBDIRS = ("figures", "equations")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _normalize_figure_target(raw_path: str, doc_dir: Path | None = None) -> str:
    """Normalize a figure/asset target to a doc-relative POSIX path.

    ``sidecar["figure_refs"][i]["image_path"]`` records the absolute filesystem path
    from the host that ran Stage 1 (e.g. ``/scratch/.../<doc>/figures/figure_1_p1.png``).
    Writing that raw path into markdown leaks cluster paths and breaks deduplication
    against relative ``figures/<name>`` links already in ``old_text``.

    Fail closed against fabricating dead or cross-document links:
      * Non-``file:`` URI schemes (``https:``, ``data:``, etc.) and protocol-relative
        URLs (``//...``) are returned verbatim; ``file:///...`` is unwrapped first.
      * Relative paths are returned verbatim without collapsing ``//`` or ``./``.
      * When *doc_dir* is given, cross-host paths under ``figures/`` or ``equations/``
        are rewritten only when the parent directory matches ``doc_dir.name`` AND the
        target file actually exists under *doc_dir*.
    """
    raw = raw_path.strip()
    if not raw:
        return ""
    if raw.startswith("//"):
        return raw
    if raw.lower().startswith("file://"):
        from urllib.parse import unquote, urlparse

        parsed = urlparse(raw)
        if parsed.netloc not in ("", "localhost") or not parsed.path:
            return raw
        candidate_raw = unquote(parsed.path)
    elif _URI_SCHEME_RE.match(raw):
        return raw
    else:
        candidate_raw = raw

    p = Path(candidate_raw)
    if not p.is_absolute():
        return raw

    if doc_dir is not None:
        for candidate, base in ((p, doc_dir), (p.resolve(), doc_dir.resolve())):
            try:
                return candidate.relative_to(base).as_posix()
            except ValueError:
                continue

    parts = p.parts
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx] in _ASSET_SUBDIRS:
            rel = Path(*parts[idx:]).as_posix()
            if doc_dir is not None:
                parent_name = parts[idx - 1] if idx > 0 else ""
                if parent_name != doc_dir.name or not (doc_dir / rel).is_file():
                    return raw
            return rel

    if doc_dir is not None and (doc_dir / "figures" / p.name).is_file():
        return f"figures/{p.name}"
    return raw


def _normalize_body_image_links(body: str, doc_dir: Path | None = None) -> str:
    """Rewrite absolute filesystem image targets in *body* to doc-relative paths."""

    def _rewrite(match: re.Match[str]) -> str:
        raw_target = match.group(2).strip()
        target = _normalize_figure_target(raw_target, doc_dir=doc_dir)
        if not target or target == raw_target:
            return match.group(0)
        return f"![{match.group(1)}]({target})"

    return _IMAGE_REF_RE.sub(_rewrite, body)


def _preserve_figure_links(
    new_body: str,
    old_text: str,
    sidecar: dict,
    *,
    keep_failed_table_image: bool,
    doc_dir: Path | None = None,
) -> str:
    """Preserve existing non-table figure image links so recovering tables never drops charts."""
    from socr.figures.chart_regions import unresolved_placement_prefix

    page_num = sidecar.get("page_num", "")
    new_body = _normalize_body_image_links(new_body, doc_dir=doc_dir)
    existing_targets = {
        _normalize_figure_target(m.group(2), doc_dir=doc_dir)
        for m in _IMAGE_REF_RE.finditer(new_body)
    }
    to_append: list[str] = []

    try:
        pn_int: int | None = int(page_num)
    except (TypeError, ValueError):
        pn_int = None
    if pn_int is not None:
        placement_pfx = unresolved_placement_prefix(pn_int)
        for line in old_text.splitlines():
            s = line.strip()
            if s.startswith(placement_pfx) and placement_pfx not in new_body:
                to_append.append(s)
                break

    for match in _IMAGE_REF_RE.finditer(old_text):
        full_md = match.group(0)
        raw_target = match.group(2).strip()
        target = _normalize_figure_target(raw_target, doc_dir=doc_dir)
        if not target or target in existing_targets:
            continue
        if _FAILED_TABLE_IMG_RE.search(target):
            if not keep_failed_table_image:
                continue
            full_md = f"![Page {page_num} image]({target})"
        elif target != raw_target:
            full_md = f"![{match.group(1)}]({target})"
        existing_targets.add(target)
        to_append.append(full_md)

    for ref in sidecar.get("figure_refs") or []:
        if not isinstance(ref, dict):
            continue
        raw_rel = str(ref.get("path") or ref.get("rel_path") or ref.get("image_path") or "").strip()
        rel = _normalize_figure_target(raw_rel, doc_dir=doc_dir)
        if not rel or rel in existing_targets:
            continue
        if _FAILED_TABLE_IMG_RE.search(rel):
            if not keep_failed_table_image:
                continue
            caption = f"Page {page_num} image"
        else:
            raw_caption = str(
                ref.get("caption") or ref.get("description") or f"Figure on page {page_num}"
            ).strip()
            caption = " ".join(raw_caption.split()).replace("[", "\\[").replace("]", "\\]")
        existing_targets.add(rel)
        to_append.append(f"![{caption}]({rel})")

    if not to_append:
        return new_body
    return new_body.rstrip() + "\n\n" + "\n\n".join(to_append)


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
        contested, dissents = _find_dissenting_readers(
            ship_norm,
            loaded,
            used_keys=frozenset({key_a, key_b}),
            existing_norm=existing_norm,
            existing_identity=existing_identity,
            shortfall_readers=shortfall,
            min_tables=min_tables,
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
        _rk, nk, mk = loaded[reader_key]
        if not _models_independent(existing_identity, mk):
            return None
        if not _bi_agree(nk, existing_norm):
            return None
        contested, dissents = _find_dissenting_readers(
            existing_norm,
            loaded,
            used_keys=frozenset({"existing", reader_key}),
            shortfall_readers=shortfall,
            min_tables=min_tables,
        )
        if contested:
            return None
        return VerifiedTableMatch(
            tier=tier,
            winner_source="existing",
            winner_pair=winner_pair,
            reader_a_model=existing_identity,
            reader_b_model=mk,
            body_markdown=_strip_table_marks_from_existing(old_text, page_num),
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


def selects(sidecar: dict, trust_reasons: list[str]) -> tuple[str, int] | None:
    """Return ``(bucket, min_tables)`` (``bucket`` is ``"withheld"`` or ``"unverified"``)
    when *sidecar* is eligible for two-reader table recovery, or ``None`` when clean,
    already refinalized, or carrying only non-resolvable binding distrust on an unverified page."""
    if sidecar.get("terminal") is not True:
        return None
    raw_events = sidecar.get("audit_events") or []
    if any(e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND for e in raw_events):
        return None
    win = sidecar.get("winning_output") or {}
    pn = int(sidecar.get("page_num") or win.get("page_num") or 0)
    wh_ev = withheld_table_events({**e, "page_num": pn} for e in raw_events).get(pn, 0)
    tc = count_page_tables(
        str(win.get("text") or ""),
        str(sidecar.get("status") or win.get("status") or ""),
        str(sidecar.get("failure_mode") or win.get("failure_mode") or ""),
        trust_reasons=trust_reasons,
        withheld_events=wh_ev,
    )
    expected_tables = max(1, (tc.withheld or 0) + (tc.shipped_text or 0))
    if (tc.withheld or 0) > 0:
        return "withheld", expected_tables
    if (tc.unverified_text or 0) > 0:
        # If every trust reason on an unverified page is non-resolvable, value-only
        # verification cannot clear it; skip rather than emitting a no-op verify event.
        if trust_reasons and all(r in NON_RESOLVABLE_DISTRUST_KINDS for r in trust_reasons):
            return None
        return "unverified", expected_tables
    return None


def _is_native_only_document(
    meta: dict, audit_events_doc: list[dict], sidecars: list[dict]
) -> bool:
    """True when the finished run was explicitly configured with ``--native-only``."""
    if meta.get("native_only") is True:
        return True
    cfg = meta.get("config")
    if isinstance(cfg, dict) and cfg.get("native_only") is True:
        return True
    if "--native-only" in str(meta.get("error") or ""):
        return True
    for ev in audit_events_doc:
        if ev.get("kind") == "native_only_table_distrusted":
            return True
        if isinstance(ev.get("data"), dict) and ev["data"].get("native_only") is True:
            return True
    for sc in sidecars:
        for ev in sc.get("audit_events") or []:
            if ev.get("kind") == "native_only_table_distrusted":
                return True
            if isinstance(ev.get("data"), dict) and ev["data"].get("native_only") is True:
                return True
    return False


def _surviving_non_table_clauses(sidecar: dict) -> tuple:
    """Return non-table FAIL/UNKNOWN ``VerdictClause`` objects to preserve verbatim."""
    from socr.core.verdict import PageVerdict

    verdict = PageVerdict.from_dict(sidecar.get("verdict") or {})
    kept = []
    for clause in verdict.clauses:
        if clause.result not in (CheckResult.FAIL, CheckResult.UNKNOWN):
            continue
        if clause.check in _TABLE_VERIFIED_CHECKS:
            continue
        kept.append(clause)
    return tuple(kept)


def _parse_failure_mode(raw: object) -> FailureMode | None:
    """Parse *raw* into a known :class:`FailureMode`, or ``None`` if unrecognized (fail closed)."""
    text = str(raw or "none").strip()
    if not text:
        return FailureMode.NONE
    try:
        return FailureMode(text)
    except ValueError:
        return None


def _parse_page_status(raw: object) -> PageStatus:
    try:
        return PageStatus(str(raw or "warning"))
    except ValueError:
        return PageStatus.WARNING


def _shipped_engine_name(match: VerifiedTableMatch, base_output: PageOutput) -> tuple[str, str]:
    """Return ``(engine_name, provider_model)`` using valid ``EngineType`` strings."""
    if match.keep_existing_body:
        return base_output.engine, base_output.provider_model
    if match.winner_source == "gemini":
        return "gemini", match.reader_a_model
    return "vllm", match.reader_a_model


def _rebuild_page(
    sidecar: dict,
    match: VerifiedTableMatch,
    *,
    bucket: str,
    doc_dir: Path | None = None,
) -> tuple[dict, str, dict]:
    """Produce ``(new_sidecar, new_text, audit_event_dict)`` through ``apply_verdict_marks``."""
    from socr.core.manifest import apply_verdict_marks
    from socr.core.state import PageState
    from socr.core.verdict import PageVerdict, VerdictClause, published_audit_passed

    page_num = int(sidecar["page_num"])
    old_win = sidecar.get("winning_output") or {}
    old_text = str(old_win.get("text") or "")

    surviving = list(_surviving_non_table_clauses(sidecar))
    has_non_resolvable_distrust = any(
        e.get("kind") in NON_RESOLVABLE_DISTRUST_KINDS for e in (sidecar.get("audit_events") or [])
    )
    if has_non_resolvable_distrust and not any(
        c.check == Check.NATIVE_TABLE_VERIFIER for c in surviving
    ):
        surviving.append(
            VerdictClause(
                check=Check.NATIVE_TABLE_VERIFIER,
                result=CheckResult.UNKNOWN,
                scope="table",
                reason=(
                    "row-binding or cell-binding distrust not cleared by "
                    "value-only two-reader check"
                ),
            )
        )
    if match.dissenting_readers:
        has_disagree = any(
            d.get("outcome") == Agreement.DISAGREE.value for d in match.dissenting_readers
        )
        new_result = CheckResult.FAIL if has_disagree else CheckResult.UNKNOWN
        existing_sr = [c for c in surviving if c.check == Check.SECOND_READER_NUMBERS]
        has_stronger_or_equal = any(
            c.result is CheckResult.FAIL or new_result is CheckResult.UNKNOWN for c in existing_sr
        )
        if not has_stronger_or_equal:
            # Replace any weaker UNKNOWN second_reader_numbers clause when a reader
            # actively disagrees (FAIL), rather than letting UNKNOWN shadow FAIL.
            surviving = [c for c in surviving if c.check != Check.SECOND_READER_NUMBERS]
            dissent_summary = ", ".join(
                (
                    f"{d['reader']} ({d['model']}, {d['outcome']}, {d['reason']})"
                    if d.get("reason")
                    else f"{d['reader']} ({d['model']}, {d['outcome']}, {d['diff_count']} diff(s))"
                )
                for d in match.dissenting_readers
            )
            surviving.append(
                VerdictClause(
                    check=Check.SECOND_READER_NUMBERS,
                    result=new_result,
                    scope=SCOPE_PAGE,
                    reason=(
                        f"independent reader(s) disagreed with the {match.winner_pair} "
                        f"consensus table: {dissent_summary}"
                    ),
                )
            )
    keep_failed_img = any(
        c.check in (Check.FIGURE_TEXT, Check.CHART_REGION) for c in surviving
    ) or bool(match.dissenting_readers)
    body = match.body_markdown
    if not match.keep_existing_body:
        body = _preserve_figure_links(
            body, old_text, sidecar, keep_failed_table_image=keep_failed_img, doc_dir=doc_dir
        )
    else:
        body = _normalize_body_image_links(body, doc_dir=doc_dir)

    # Carry non-table (or unrecognized!) failure modes / statuses untouched so table
    # verification never restamps SUCCESS over a non-table failure.
    raw_old_fm = sidecar.get("failure_mode") or old_win.get("failure_mode") or "none"
    old_fm = _parse_failure_mode(raw_old_fm)
    old_status = _parse_page_status(sidecar.get("status") or old_win.get("status"))
    has_non_table_fm = old_fm is None or old_fm not in _TABLE_FAILURE_MODES
    cand_status: PageStatus
    if has_non_table_fm:
        cand_status = old_status if old_status is not PageStatus.SUCCESS else PageStatus.WARNING
        cand_fm = old_fm if old_fm is not None else FailureMode.AUDIT_FAILED
        cand_passed = False
    else:
        cand_status = PageStatus.SUCCESS
        cand_fm = FailureMode.NONE
        cand_passed = True

    safe_old_win = (
        {**old_win, "failure_mode": cand_fm.value}
        if isinstance(old_win, dict) and old_win
        else None
    )
    base_output = (
        PageOutput.from_dict(safe_old_win)
        if safe_old_win is not None
        else PageOutput(page_num=page_num, text=body)
    )
    engine_name, provider_model = _shipped_engine_name(match, base_output)

    candidate = replace(
        base_output,
        page_num=page_num,
        text=body,
        status=cand_status,
        engine=engine_name,
        provider_model=provider_model,
        failure_mode=cand_fm,
        audit_passed=cand_passed,
        table_disputed="",
        table_unverifiable="",
        table_disputed_values=(),
        # Value-only two-reader comparison never compares table labels; preserve any
        # existing label doubt untouched.
        table_label_unverified=base_output.table_label_unverified,
    )
    dummy_state = PageState(page_num=page_num)
    if sidecar.get("unshipped_figure_kind"):
        dummy_state.unshipped_figure_kind = str(sidecar["unshipped_figure_kind"])

    published_verdict = PageVerdict(page_num=page_num, clauses=tuple(surviving))
    final_output, final_verdict = apply_verdict_marks(
        candidate,
        dummy_state,
        page_num,
        published=published_verdict,
    )
    verdict_dict = final_verdict.to_dict()
    pub_passed = (
        False
        if has_non_table_fm
        else published_audit_passed(
            final_output.status.value,
            final_output.audit_passed,
            verdict_dict,
        )
    )
    final_output.audit_passed = pub_passed

    event_data: dict[str, Any] = {
        "tier": match.tier,
        "winner_pair": match.winner_pair,
        "winner_source": match.winner_source,
        "reader_a_model": match.reader_a_model,
        "reader_b_model": match.reader_b_model,
        "prior_bucket": bucket,
    }
    dissent_note = ""
    if match.dissenting_readers:
        event_data["dissenting_readers"] = [dict(d) for d in match.dissenting_readers]
        readers_str = ", ".join(
            f"{d['reader']}:{d['model']}({d['outcome']})" for d in match.dissenting_readers
        )
        dissent_note = f"; dissenting_readers=[{readers_str}]"

    event_dict = {
        "page_num": page_num,
        "kind": TABLE_TWO_READER_VERIFIED_KIND,
        "engine": engine_name,
        "detail": (
            f"table(s) verified via bidirectional two-reader consensus "
            f"({match.winner_pair}: {match.reader_a_model} + {match.reader_b_model}, "
            f"tier={match.tier}, prior={bucket}{dissent_note})"
        ),
        "data": event_data,
    }

    winning_dict = final_output.to_dict()
    new_sidecar = dict(sidecar)
    new_sidecar["status"] = final_output.status.value
    new_sidecar["failure_mode"] = final_output.failure_mode.value
    new_sidecar["audit_passed"] = pub_passed
    new_sidecar["engine"] = final_output.engine
    new_sidecar["verdict"] = verdict_dict
    new_sidecar["winning_output"] = winning_dict
    new_sidecar["page_fingerprint"] = _page_blob_key(winning_dict)
    new_sidecar["socr_version"] = _socr_version()
    new_sidecar["socr_source_digest"] = _socr_source_digest()
    new_sidecar["table_ladder_disposition"] = (
        FailureMode.TABLE_UNVERIFIED.value if match.dissenting_readers else "accepted"
    )
    new_sidecar["table_ladder_incomplete"] = False
    new_sidecar["native_table_unverifiable"] = False
    new_sidecar["native_table_structure_failed"] = False
    new_sidecar["scanned_table_evidence_failed"] = False
    new_sidecar["disposition"] = {
        "ending": "model_output",
        "primary_reason": (
            "two_reader_table_verified_with_dissent"
            if match.dissenting_readers
            else "two_reader_table_verified"
        ),
    }
    prior_events = [
        e
        for e in (sidecar.get("audit_events") or [])
        if e.get("kind") != TABLE_TWO_READER_VERIFIED_KIND
    ]
    new_sidecar["audit_events"] = [*prior_events, event_dict]
    return new_sidecar, final_output.text, event_dict


def _swap_page_in_doc_md(
    doc_md: str, page_num: int, old_text: str, new_text: str, md_path: Path
) -> str:
    heading = f"## Page {page_num}\n\n"
    target = heading + old_text
    replacement = heading + new_text
    if target == replacement:
        return doc_md
    count = doc_md.count(target)
    if count == 1:
        return doc_md.replace(target, replacement, 1)
    if doc_md.count(replacement) == 1:
        return doc_md
    raise RuntimeError(f"{md_path}: expected 1 occurrence of page {page_num} text, found {count}")


def _live_sidecar_sets(
    sidecar_paths: list[Path],
    planned_overrides: dict[int, dict] | None = None,
) -> tuple[frozenset[int], frozenset[int]]:
    """Derive current ``(label_unverified_pages, ditto_unresolved_pages)`` from final sidecars."""
    overrides = planned_overrides or {}
    label_pages: set[int] = set()
    ditto_pages: set[int] = set()
    for p in sidecar_paths:
        raw_sc = _read_json(p)
        pn = int(raw_sc.get("page_num") or int(p.stem))
        sc = overrides.get(pn, raw_sc)
        win = sc.get("winning_output") or {}
        if win.get("table_label_unverified"):
            label_pages.add(pn)
        if win.get("table_ditto_columns"):
            ditto_pages.add(pn)
    return frozenset(label_pages), frozenset(ditto_pages)


def _write_audit_and_trust(
    doc_dir: Path,
    meta: dict,
    verified_events: list[dict],
    *,
    label_unverified_pages: frozenset[int],
    ditto_unresolved_pages: frozenset[int],
):
    """Update ``audit_log.json`` and ``tables_trust.json`` idempotently without reordering
    existing events (so distrust events logged after an earlier apply stay after it)."""
    audit_path = doc_dir / "audit_log.json"
    pdf_filename = Path(str(meta.get("key") or doc_dir.name)).name
    had_audit = audit_path.is_file()
    old_audit: dict[str, Any] = (
        _read_json(audit_path)
        if had_audit
        else {"pdf_filename": pdf_filename, "event_count": 0, "counts": {}, "events": []}
    )
    events: list[dict[str, Any]] = list(old_audit.get("events") or [])
    already_present_pages = {
        int(e.get("page_num") or 0)
        for e in events
        if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    }
    to_append = [e for e in verified_events if int(e["page_num"]) not in already_present_pages]
    if to_append:
        events.extend(to_append)
    counts: dict[str, int] = {}
    for e in events:
        k = str(e.get("kind") or "")
        counts[k] = counts.get(k, 0) + 1
    audit = {**old_audit, "event_count": len(events), "counts": counts, "events": events}
    if not had_audit or audit != old_audit:
        _write_json(audit_path, audit)

    event_objs = [
        SimpleNamespace(
            page_num=int(e.get("page_num") or 0),
            kind=str(e.get("kind") or ""),
            detail=str(e.get("detail") or ""),
            data=e.get("data") or {},
        )
        for e in events
    ]
    trust = build_tables_trust(
        pdf_filename,
        event_objs,
        label_unverified_pages=label_unverified_pages,
        ditto_unresolved_pages=ditto_unresolved_pages,
    )
    trust_dict = trust.to_dict()
    trust_path = doc_dir / "tables_trust.json"
    if trust_path.is_file():
        if _read_json(trust_path) != trust_dict:
            _write_json(trust_path, trust_dict)
    elif trust.untrusted_pages or trust.advisory_native_cell_pages or trust.resolved_pages:
        _write_json(trust_path, trust_dict)
    return trust


def _sync_document_metadata(
    doc_dir: Path,
    meta_path: Path,
    meta: dict,
    sidecar_paths: list[Path],
    trust,
) -> None:
    """Recount tables and re-evaluate status/error in ``metadata.json`` (+ root index)
    from the committed sidecars and rebuilt ``tables_trust.json``."""
    from ocr_output_contract import Status

    _recount_tables(doc_dir, meta_path, meta)

    all_sidecars = [_read_json(p) for p in sidecar_paths]
    expected_pages = int(meta.get("pages") or 0)
    all_pages_present = expected_pages > 0 and len(all_sidecars) == expected_pages
    all_clean = (
        all_pages_present
        and bool(all_sidecars)
        and all(
            sc.get("terminal") is True
            and sc.get("status") == "success"
            and sc.get("audit_passed") is True
            for sc in all_sidecars
        )
    )
    new_trust_note = trust_note(trust)

    def _update_meta_record(record: dict) -> bool:
        changed = False
        non_trust_parts = [
            part.strip()
            for part in str(record.get("error") or "").split("; ")
            if part.strip() and not part.strip().startswith(TRUST_NOTE_PREFIX)
        ]
        err_parts = list(non_trust_parts)
        if new_trust_note:
            err_parts.append(new_trust_note)
        if all_clean and not trust.untrusted_pages and not non_trust_parts:
            if record.get("status") != Status.COMPLETED.value:
                record["status"] = Status.COMPLETED.value
                changed = True
            if record.get("error"):
                record["error"] = None
                changed = True
        else:
            new_err = "; ".join(err_parts) or None
            if record.get("error") != new_err:
                record["error"] = new_err
                changed = True
        return changed

    if _update_meta_record(meta):
        _write_json(meta_path, meta)
    root_path = doc_dir.parent / "metadata.json"
    if root_path.is_file():
        root = _read_json(root_path)
        entry = (root.get("files") or {}).get(meta.get("key"))
        if isinstance(entry, dict) and _update_meta_record(entry):
            _write_json(root_path, root)


def _sidecar_verified_events(sidecar_paths: list[Path]) -> list[dict]:
    """Collect any ``table_two_reader_verified`` events already committed in sidecars."""
    found: list[dict] = []
    for sc_path in sidecar_paths:
        sc = _read_json(sc_path)
        for ev in sc.get("audit_events") or []:
            if ev.get("kind") == TABLE_TWO_READER_VERIFIED_KIND:
                found.append(ev)
    return found


def refinalize_document(
    doc_dir: Path,
    readings_dir: Path,
    *,
    apply: bool = False,
    skipped: Counter | None = None,
    rel_doc: str = "",
) -> list[PageRecoveryResult]:
    """Verify and (with ``apply=True``) write recovered tables for one finished document."""
    skipped = Counter() if skipped is None else skipped
    pages_dir = doc_dir / "pages"
    meta_path = doc_dir / "metadata.json"
    if not pages_dir.is_dir():
        return []
    if not meta_path.is_file():
        skipped["document has no metadata.json"] += 1
        return []
    md_paths = sorted(doc_dir.glob("*.md"))
    if len(md_paths) != 1:
        skipped["document has no single .md"] += 1
        return []

    meta = _read_json(meta_path)
    tables_meta = meta.get("tables")
    if (
        isinstance(tables_meta, dict)
        and tables_meta.get("unverified_text") == 0
        and tables_meta.get("withheld") == 0
    ):
        return []

    sidecar_paths = page_sidecar_paths(pages_dir, "[0-9]*.json")
    audit_path = doc_dir / "audit_log.json"
    audit_events_doc = (
        list((_read_json(audit_path) or {}).get("events") or []) if audit_path.is_file() else []
    )
    loaded_sidecars = [(p, _read_json(p)) for p in sidecar_paths]
    if _is_native_only_document(meta, audit_events_doc, [sc for _p, sc in loaded_sidecars]):
        skipped["document was run with --native-only"] += 1
        return []

    checksum = str(meta.get("checksum") or "")
    trust_path = doc_dir / "tables_trust.json"
    trust_pages: dict[int, list[str]] = {}
    if trust_path.is_file():
        for k, v in (_read_json(trust_path).get("pages") or {}).items():
            trust_pages[int(k)] = list((v or {}).get("reasons") or [])

    doc_md = md_paths[0].read_text(encoding="utf-8")
    results: list[PageRecoveryResult] = []
    planned: list[
        tuple[Path, str, dict, dict, dict]
    ] = []  # (sc_path, new_text, new_sc, ev, log_rec)
    running_furniture_pages: dict[str, frozenset[int]] | None = None

    for sc_path, sidecar in loaded_sidecars:
        page_num = int(sidecar.get("page_num") or int(sc_path.stem))
        sel = selects(sidecar, trust_pages.get(page_num, []))
        if sel is None:
            continue
        bucket, min_tables = sel
        if bucket == "withheld" and running_furniture_pages is None:
            running_furniture_pages = _doc_running_furniture_pages(loaded_sidecars)

        page_checksum = str(sidecar.get("input_checksum") or checksum)
        match = verify_page_from_readings(
            doc_dir.name,
            page_num,
            sidecar,
            bucket=bucket,
            checksum=page_checksum,
            readings_dir=readings_dir,
            min_tables=min_tables,
            rel_doc=rel_doc,
            running_furniture_pages=running_furniture_pages,
        )
        before_status = str(sidecar.get("status") or "")
        if match is None:
            results.append(
                PageRecoveryResult(
                    doc=doc_dir.name,
                    page_num=page_num,
                    bucket=bucket,
                    outcome="unresolved",
                    tier="unresolved",
                    before_status=before_status,
                    after_status=before_status,
                )
            )
            continue

        new_sidecar, new_text, event_dict = _rebuild_page(
            sidecar, match, bucket=bucket, doc_dir=doc_dir
        )
        old_text = str((sidecar.get("winning_output") or {}).get("text") or "")
        frag_path = sc_path.with_suffix(".md")
        old_frag = frag_path.read_text(encoding="utf-8")
        if old_frag not in (old_text, new_text):
            raise RuntimeError(f"{frag_path}: fragment does not match sidecar text")
        doc_md = _swap_page_in_doc_md(doc_md, page_num, old_text, new_text, md_paths[0])

        log_rec: dict[str, Any] = {
            "bucket": bucket,
            "tier": match.tier,
            "winner_pair": match.winner_pair,
            "winner_source": match.winner_source,
            "reader_a_model": match.reader_a_model,
            "reader_b_model": match.reader_b_model,
            "before": {
                "status": before_status,
                "failure_mode": str(sidecar.get("failure_mode") or ""),
            },
            "after": {
                "status": new_sidecar["status"],
                "failure_mode": new_sidecar["failure_mode"],
            },
            "socr_source_digest": new_sidecar["socr_source_digest"],
        }
        if match.dissenting_readers:
            log_rec["dissenting_readers"] = [dict(d) for d in match.dissenting_readers]
        planned.append((sc_path, new_text, new_sidecar, event_dict, log_rec))
        results.append(
            PageRecoveryResult(
                doc=doc_dir.name,
                page_num=page_num,
                bucket=bucket,
                outcome="verified",
                tier=match.tier,
                before_status=before_status,
                after_status=new_sidecar["status"],
                winner_pair=match.winner_pair,
                dissenting_count=len(match.dissenting_readers),
            )
        )

    if not apply:
        return results

    if not planned:
        # Crash recovery: if a prior run committed sidecars and crashed before updating
        # audit_log / tables_trust / metadata, reconcile them idempotently without
        # reordering existing events.
        committed_events = _sidecar_verified_events(sidecar_paths)
        if committed_events:
            lbl_pages, ditto_pages = _live_sidecar_sets(sidecar_paths)
            trust = _write_audit_and_trust(
                doc_dir,
                meta,
                committed_events,
                label_unverified_pages=lbl_pages,
                ditto_unresolved_pages=ditto_pages,
            )
            _sync_document_metadata(doc_dir, meta_path, meta, sidecar_paths, trust)
        return results

    manifest_path = doc_dir / "manifest.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else None
    if manifest is not None:
        missing = [
            str(new_sc["page_num"])
            for _p, _t, new_sc, _ev, _lr in planned
            if str(new_sc["page_num"]) not in (manifest.get("entries") or {})
        ]
        if missing:
            raise RuntimeError(f"{manifest_path}: no entry for page(s) {', '.join(missing)}")

    # Atomic crash-safe write order:
    # fragments -> doc.md -> cache+manifest -> audit+trust -> log -> sidecars (commit) -> metadata.
    for sc_path, new_text, _new_sc, _ev, _lr in planned:
        _write_text(sc_path.with_suffix(".md"), new_text)
    _write_text(md_paths[0], doc_md)
    if manifest is not None:
        from socr.core.cache import BlobStore

        store = BlobStore(doc_dir / "cache")
        for _sc_path, _new_text, new_sc, _ev, _lr in planned:
            entry = manifest["entries"][str(new_sc["page_num"])]
            entry["blob_ref"] = store.put_page(PageOutput.from_dict(new_sc["winning_output"]))
        _write_json(manifest_path, manifest)

    planned_overrides = {int(new_sc["page_num"]): new_sc for _p, _t, new_sc, _ev, _lr in planned}
    lbl_pages, ditto_pages = _live_sidecar_sets(sidecar_paths, planned_overrides)
    trust = _write_audit_and_trust(
        doc_dir,
        meta,
        [ev for _p, _t, _sc, ev, _lr in planned],
        label_unverified_pages=lbl_pages,
        ditto_unresolved_pages=ditto_pages,
    )

    log_path = doc_dir / LOG_NAME
    log: dict[str, Any] = _read_json(log_path) if log_path.is_file() else {"tool": TOOL}
    pages_log: dict[str, Any] = log.setdefault("pages", {})
    for _sc_path, _new_text, new_sc, _ev, log_rec in planned:
        pages_log[str(new_sc["page_num"])] = log_rec
    log["pages"] = {n: pages_log[n] for n in sorted(pages_log, key=int)}
    _write_json(log_path, log)

    for sc_path, _new_text, new_sc, _ev, _lr in planned:
        _write_json(sc_path, new_sc)

    _sync_document_metadata(doc_dir, meta_path, meta, sidecar_paths, trust)
    return results


_SKIP_WALK_DIRS = frozenset({"cache", "figures", "pages", "second_reader", ".git"})


def _iter_doc_dirs(out_dir: Path) -> list[Path]:
    """Find finished document directories (containing ``pages/``) without descending into
    ``cache/``, ``figures/``, or ``pages/`` (which hold tens of thousands of blobs)."""
    found: list[Path] = []
    stack = [out_dir]
    while stack:
        cur = stack.pop()
        if not cur.is_dir():
            continue
        if (cur / "pages").is_dir():
            found.append(cur)
            continue
        try:
            children = sorted(cur.iterdir(), reverse=True)
        except OSError:
            continue
        for child in children:
            if child.is_dir() and child.name not in _SKIP_WALK_DIRS:
                stack.append(child)
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=TOOL, description=__doc__)
    parser.add_argument("out_dir", type=Path, help="Finished socr output directory")
    parser.add_argument(
        "--readings-dir",
        type=Path,
        required=True,
        help=(
            "Directory holding out_ocria/, out_lighton/, optional out_paddleocr/, "
            "out_qwen3vl/, out_gemini/"
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write verified tables back into out_dir (default: dry-run)",
    )
    args = parser.parse_args(argv)

    counts: Counter = Counter()
    transitions: Counter = Counter()
    dissenting_pages = 0
    skipped: Counter = Counter()
    failed: list[tuple[Path, str]] = []

    for doc_dir in _iter_doc_dirs(args.out_dir):
        try:
            rel_doc = str(doc_dir.relative_to(args.out_dir))
        except ValueError:
            rel_doc = doc_dir.name
        try:
            res = refinalize_document(
                doc_dir, args.readings_dir, apply=args.apply, skipped=skipped, rel_doc=rel_doc
            )
        except Exception as exc:  # noqa: BLE001
            failed.append((doc_dir, f"{type(exc).__name__}: {exc}"))
            continue
        for r in res:
            counts[(r.bucket, r.outcome, r.tier)] += 1
            if r.outcome == "verified":
                transitions[(r.before_status, r.after_status)] += 1
                if r.dissenting_count:
                    dissenting_pages += 1

    mode = "APPLIED" if args.apply else "DRY-RUN"
    print(f"=== {TOOL} ({mode}) ===")
    for (bucket, outcome, tier), n in sorted(counts.items()):
        print(f"  {n:6d}  [{bucket:10s}] {outcome:10s}  {tier}")
    verified_n = sum(n for (_b, o, _t), n in counts.items() if o == "verified")
    unresolved_n = sum(n for (_b, o, _t), n in counts.items() if o == "unresolved")
    print(f"Total verified: {verified_n}, unresolved: {unresolved_n}")
    if dissenting_pages:
        print(f"  with dissenting reader(s) (marked warning): {dissenting_pages}")
    for (before, after), n in sorted(transitions.items()):
        print(f"  status {before} -> {after}: {n}")
    for reason, n in sorted(skipped.items()):
        print(f"  skipped ({reason}): {n}")
    for doc_dir, why in failed:
        print(f"FAILED {doc_dir}: {why}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
