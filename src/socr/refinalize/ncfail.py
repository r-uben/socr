"""Offline two-reader recovery refinalizer for ``native_coverage=FAIL`` / ``text_ink_unread`` pages.

    socr-refinalize-ncfail <out_dir> --readings-dir <dir> [--apply]

Replaces pages whose native text layer failed coverage (e.g. rasterized tables pasted as bitmaps
with broken/severed native prose) using strict consensus between two independent vision readers
(``OCRia-1`` + ``LightOnOCR-2``), without re-OCRing clean pages.

Safety invariants (fail closed):
  * DRY-RUN BY DEFAULT: without ``--apply``, verifies and reports counts without writing a byte.
  * Strict identity & independence: every reading must carry a non-empty ``input_checksum``
    matching the page/document, match ``doc`` and ``page``, come from two distinct model families,
    finish cleanly (``finish_reason`` absent, null, blank, or case-insensitive "stop"), and have closed markup.
  * Strict two-reader consensus + native partial-witness anchoring:
    - Equal parsed table count (blocks multi-panel charts where one reader hallucinates tables).
    - Strict bidirectional table agreement when tables are present.
    - Native partial-witness preservation (``old_native ⊆ replacement``): every display math block,
      number, and non-empty native line's ordered word/signed-number token sequence must survive
      contiguously with matching multiplicity in the replacement (only verified running
      headers/footers on edge lines may be accounted for by stripped furniture), blocking shared
      omissions by both vision readers.
    - Zero uncorroborated or dropped prose numbers between the two readers (header/footer number
      exemption is strictly bounded to validated running furniture AND edge lines of LightOn).
    - High prose word overlap (``MIN_PROSE_JACCARD_WITH_TABLE`` / ``MIN_PROSE_JACCARD_PROSE_ONLY``).
  * Preserves real figure/chart links & unrelated verdict clauses/failure modes: strips only
    ``figures/uncovered_text_p<N>_r<M>.png`` crops and ``native_coverage`` clauses; preserves all
    real figure links (normalized to doc-relative paths) and never restamps ``success`` over any
    surviving ``FAIL``/``UNKNOWN`` clause or non-allowlisted/unrecognized ``failure_mode``.
  * ``--native-only`` runs are skipped untouched.
  * Crash-safe atomic write order & idempotent re-entry: accepts ``old_frag in (old_text, new_text)``
    and raises (failing the doc with CLI exit 1) on genuine divergence; writes fragments -> doc.md
    -> cache + manifest -> ``audit_log.json`` (deduplicated) -> provenance log -> sidecars (commit
    point) -> ``metadata.json`` + root index.
  * Idempotent: pages already carrying ``native_coverage_two_reader_verified`` are skipped.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from socr.core.cache import BlobStore
from socr.core.html_tables import strip_html_tags
from socr.core.manifest import apply_verdict_marks
from socr.core.marks import SOCR_MARKER_RE, Check, CheckResult, parse_canonical_mark
from socr.core.page_files import (
    page_blob_key,
    page_sidecar_paths,
    socr_source_digest,
    socr_version,
)
from socr.core.refinalize_parity import pages_not_success_note
from socr.core.result import LOST_CONTENT_NOTE, FailureMode, PageOutput, PageStatus
from socr.core.state import PageState
from socr.core.tables_trust import (
    DITTO_UNRESOLVED_KIND,
    NON_RESOLVABLE_DISTRUST_KINDS,
    TABLE_DISTRUST_KINDS,
    TRUST_NOTE_PREFIX,
)
from socr.core.verdict import PageVerdict, VerdictClause, published_audit_passed
from socr.refinalize import read_json, recount_tables, write_json, write_text
from socr.refinalize.assets import _FAILED_TABLE_IMG_RE, _IMAGE_REF_RE, _normalize_body_image_links
from socr.refinalize.assets import _normalize_figure_target as _normalize_asset_target
from socr.refinalize.table_readers import _table_header_alignment_reason
from socr.refinalize.tables import (
    _FURNITURE_EDGE_LINE_COUNT,
    _MATH_BLOCK_RE,
    _WORD_RE,
    _bi_agree,
    _clean_reading_for_ship,
    _doc_running_furniture_pages,
    _edge_lines,
    _extract_non_table_text,
    _is_native_only_document,
    _is_socr_scaffolding_line,
    _iter_doc_dirs,
    _load_reader_json,
    _models_independent,
    _parse_failure_mode,
    _parse_page_status,
    _safe_stripped_furniture_text,
    _strip_synthetic_vlm_images,
    _swap_page_in_doc_md,
)
from socr.tables.crop_ocr import (
    extract_markdown_table_blocks,
    has_unclosed_markup,
    normalize_html_table_for_comparison,
    unfenced_if_closed,
)
from socr.tables.second_reader import row_numbers

NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND: str = "native_coverage_two_reader_verified"
TOOL: str = "socr-refinalize-ncfail"
LOG_NAME: str = "refinalized_ncfail.json"

#: Minimum prose word Jaccard overlap between the two independent vision readers.
#: Measured on Fed ``p2k-01`` (494 ``native_coverage=FAIL`` pages): pages with a verified table
#: already have strict bidirectional cell consensus, while prose-only pages require tighter word
#: agreement so dropped paragraphs fail closed.
MIN_PROSE_JACCARD_WITH_TABLE: float = 0.85
MIN_PROSE_JACCARD_PROSE_ONLY: float = 0.90

#: Failure modes that strictly represent native text-coverage failure that full-page two-reader
#: consensus resolves. Any other failure mode (``truncated``, ``witness_disagrees``,
#: ``hallucination``, unrecognized strings, etc.) fails closed and is NEVER restamped ``success``.
_NCFAIL_FAILURE_MODES: frozenset[FailureMode] = frozenset(
    {
        FailureMode.NONE,
        FailureMode.TEXT_INK_UNREAD,
        FailureMode.NATIVE_TEXT_SHREDDED,
        FailureMode.INVISIBLE_SCAN_UNREAD,
    }
)

_ORDERED_TOKEN_RE = re.compile(r"[A-Za-z]+|(?:(?<![A-Za-z0-9])[-−])?\d+(?:,\d{3})*(?:\.\d+)?")


def _ordered_tokens(text: str) -> tuple[str, ...]:
    """Extract ordered lowercase word and signed-number tokens (including short words such as
    ``not``, ``GDP``, ``CPI``, ``PCE``, ``Fed``), stripping allowlisted HTML tags and numeric
    commas without stripping inequality prose such as ``< 2 percent, not > 3``."""
    plain = strip_html_tags(text)
    out: list[str] = []
    for raw in _ORDERED_TOKEN_RE.findall(plain):
        if raw[0].isalpha():
            out.append(raw.lower())
        else:
            out.append(raw.replace("−", "-").replace(",", ""))
    return tuple(out)


def _count_contiguous_subseq(haystack: tuple[str, ...], needle: tuple[str, ...]) -> int:
    """Count non-overlapping contiguous occurrences of *needle* inside *haystack*."""
    n = len(needle)
    if n == 0:
        return 0
    count = 0
    i = 0
    limit = len(haystack) - n
    first = needle[0]
    while i <= limit:
        if haystack[i] == first and haystack[i : i + n] == needle:
            count += 1
            i += n
        else:
            i += 1
    return count


def _uncovered_text_img_re(page_num: int) -> re.Pattern[str]:
    return re.compile(rf"figures/uncovered_text_p{page_num}_r\d+\.png$", re.IGNORECASE)


@dataclass(frozen=True)
class NcfailPageResult:
    """Outcome for one eligible ``native_coverage=FAIL`` page."""

    page_num: int
    bucket: str  # "with_table" | "prose_only" | "unresolved"
    outcome: str  # "verified" | "unresolved"
    before_status: str
    after_status: str


def selects_ncfail(sidecar: dict) -> bool:
    """Return ``True`` iff *sidecar* is a terminal ``native_coverage=FAIL`` / ``text_ink_unread``
    page that has not yet been refinalized by this tool."""
    if sidecar.get("terminal") is not True:
        return False
    for ev in sidecar.get("audit_events") or ():
        if isinstance(ev, dict) and ev.get("kind") == NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND:
            return False
    if sidecar.get("failure_mode") == FailureMode.TEXT_INK_UNREAD.value:
        return True
    for cl in (sidecar.get("verdict") or {}).get("clauses") or ():
        if (
            isinstance(cl, dict)
            and cl.get("check") == Check.NATIVE_COVERAGE.value
            and cl.get("result") == CheckResult.FAIL.value
        ):
            return True
    return False


def _valid_page_reading(
    rec: dict | None, *, expected_checksum: str, expected_doc: str, expected_page: int
) -> tuple[bool, str, str, str]:
    if not isinstance(rec, dict):
        return False, "", "", ""
    if not expected_checksum or str(rec.get("input_checksum") or "").strip() != expected_checksum:
        return False, "", "", ""
    if str(rec.get("doc") or "").strip() != expected_doc:
        return False, "", "", ""
    raw_page = rec.get("page") if rec.get("page") is not None else rec.get("page_num")
    if isinstance(raw_page, bool) or raw_page is None:
        return False, "", "", ""
    try:
        if int(raw_page) != expected_page:
            return False, "", "", ""
    except (TypeError, ValueError):
        return False, "", "", ""
    model = str(rec.get("model") or "").strip()
    finish_reason = rec.get("finish_reason")
    if not model or (
        finish_reason is not None and str(finish_reason).strip().lower() not in ("", "stop")
    ):
        return False, "", "", ""
    raw = rec.get("text")
    if not isinstance(raw, str) or not raw.strip() or has_unclosed_markup(raw):
        return False, "", "", ""
    norm = normalize_html_table_for_comparison(raw)
    return True, raw, norm, model


def _extract_old_page_content(old_text: str, page_num: int) -> str:
    """Return all document content (prose, footnotes, equations, native tables) from *old_text*
    outside socr banners, markers, and markdown image references."""
    cleaned = _IMAGE_REF_RE.sub("", old_text)
    cleaned = re.sub(
        rf"\[page image\]\(figures/failed_table_p{page_num}\.png\)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = SOCR_MARKER_RE.sub("", cleaned)
    kept: list[str] = []
    for line in cleaned.splitlines():
        s = line.strip()
        if not s:
            continue
        if parse_canonical_mark(s, page_num) is not None:
            continue
        if _is_socr_scaffolding_line(s, page_num):
            continue
        kept.append(s)
    return "\n".join(kept)


def _native_content_survives(
    old_text: str,
    new_body: str,
    ship_raw_unfenced: str,
    page_num: int,
    *,
    running_furniture_pages: dict[str, frozenset[int]] | None = None,
) -> bool:
    """Line-based partial-witness anchor (``old_native ⊆ replacement``): blocks shared omissions
    where both vision readers drop a native line, footnote, short word (``not``, ``GDP``,
    ``CPI``, ``Fed``), equation, or number already present in the old native text layer.

    Every non-empty line of *old_text* (outside socr scaffolding/banners/image refs) must have
    its complete ordered token sequence appear contiguously in *new_body* with at least equal
    multiplicity. Only leading/trailing edge lines may alternatively be accounted for by a
    validated stripped running header/footer line from *ship_raw_unfenced*.
    """
    old_content = _extract_old_page_content(old_text, page_num)
    if not old_content.strip():
        return True

    new_compact = re.sub(r"\s+", "", new_body)
    for m in _MATH_BLOCK_RE.finditer(old_content):
        if re.sub(r"\s+", "", m.group(0)) not in new_compact:
            return False

    old_lines = [ln for ln in old_content.splitlines() if ln.strip()]
    n_lines = len(old_lines)
    new_tokens = _ordered_tokens(new_body)

    safe_furn = _safe_stripped_furniture_text(
        ship_raw_unfenced,
        old_prose=old_content,
        page_num=page_num,
        running_furniture_pages=running_furniture_pages,
    )
    furn_token_lines = [_ordered_tokens(ln) for ln in safe_furn.splitlines() if ln.strip()]

    required_seqs: Counter[tuple[str, ...]] = Counter()
    for idx, line in enumerate(old_lines):
        seq = _ordered_tokens(line)
        if not seq:
            continue
        is_interior = (
            n_lines > 2 * _FURNITURE_EDGE_LINE_COUNT
            and _FURNITURE_EDGE_LINE_COUNT <= idx < n_lines - _FURNITURE_EDGE_LINE_COUNT
        )
        if not is_interior and any(
            _count_contiguous_subseq(ft, seq) > 0 for ft in furn_token_lines
        ):
            continue
        required_seqs[seq] += 1

    for seq, needed in required_seqs.items():
        if _count_contiguous_subseq(new_tokens, seq) < needed:
            return False

    # Aggregate token multiplicity across all required native lines: blocks dropping a short
    # native line (e.g. header "Annual rate" or overlapping fragment) whose tokens happen to
    # appear as a sub-span of another surviving line (e.g. footnote "Note: 1. Annual rate.").
    req_tok_counts: Counter[str] = Counter()
    for seq, needed in required_seqs.items():
        for tok in seq:
            req_tok_counts[tok] += needed
    new_tok_counts = Counter(new_tokens)
    for tok, cnt in req_tok_counts.items():
        if new_tok_counts.get(tok, 0) < cnt:
            return False

    survival_corpus = f"{new_body}\n{safe_furn}" if safe_furn else new_body
    new_all_nums = Counter(row_numbers(survival_corpus))
    for num, cnt in Counter(row_numbers(old_content)).items():
        if new_all_nums.get(num, 0) < cnt:
            return False
    return True


def _preserve_non_uncovered_figure_links(
    new_body: str,
    old_text: str,
    sidecar: dict,
    *,
    keep_failed_table_image: bool,
    doc_dir: Path | None = None,
) -> str:
    """Preserve real figure/chart/equation links from *old_text* and ``sidecar["figure_refs"]``,
    removing only this page's retired ``uncovered_text_p<N>_r<M>.png`` crops."""
    from socr.figures.chart_regions import unresolved_placement_prefix

    page_num = sidecar.get("page_num", "")
    try:
        pn_int: int | None = int(page_num)
    except (TypeError, ValueError):
        pn_int = None
    uncovered_re = _uncovered_text_img_re(pn_int) if pn_int is not None else None

    new_body = _normalize_body_image_links(new_body, doc_dir=doc_dir)
    existing_targets = {
        _normalize_asset_target(m.group(2), doc_dir=doc_dir)
        for m in _IMAGE_REF_RE.finditer(new_body)
    }
    to_append: list[str] = []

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
        target = _normalize_asset_target(raw_target, doc_dir=doc_dir)
        if not target or target in existing_targets:
            continue
        if uncovered_re is not None and uncovered_re.search(target):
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
        rel = _normalize_asset_target(raw_rel, doc_dir=doc_dir)
        if not rel or rel in existing_targets:
            continue
        if uncovered_re is not None and uncovered_re.search(rel):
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


def verify_ncfail_page(
    doc_name: str,
    page_num: int,
    checksum: str,
    readings_dir: Path,
    *,
    old_text: str = "",
    rel_doc: str = "",
    running_furniture_pages: dict[str, frozenset[int]] | None = None,
) -> dict[str, Any] | None:
    """Verify two independent vision readings (``ocria`` + ``lighton``) for a full page.

    Returns the verified replacement payload dict, or ``None`` (fail closed) on any missing
    reading, model-family collision, table-count mismatch, table cell disagreement,
    misaligned spanning year header, shared omission relative to *old_text*, prose number
    mismatch, or low prose overlap.
    """
    rec_o = _load_reader_json(readings_dir, "ocria", doc_name, page_num, rel_doc=rel_doc)
    rec_l = _load_reader_json(readings_dir, "lighton", doc_name, page_num, rel_doc=rel_doc)
    ok_o, raw_o, norm_o, mod_o = _valid_page_reading(
        rec_o, expected_checksum=checksum, expected_doc=doc_name, expected_page=page_num
    )
    ok_l, raw_l, norm_l, mod_l = _valid_page_reading(
        rec_l, expected_checksum=checksum, expected_doc=doc_name, expected_page=page_num
    )
    if not (ok_o and ok_l) or not _models_independent(mod_o, mod_l):
        return None

    nt_o = len(extract_markdown_table_blocks(norm_o))
    nt_l = len(extract_markdown_table_blocks(norm_l))
    if nt_o != nt_l:
        return None
    has_tables = nt_o > 0
    if has_tables and not _bi_agree(norm_o, norm_l):
        return None
    if has_tables and (
        _table_header_alignment_reason(norm_o) or _table_header_alignment_reason(norm_l)
    ):
        return None

    body_o = _strip_synthetic_vlm_images(_clean_reading_for_ship(raw_o)).strip()
    body_l = _strip_synthetic_vlm_images(_clean_reading_for_ship(raw_l)).strip()
    if not body_o or not body_l:
        return None

    unfenced_o, _ = unfenced_if_closed(raw_o)

    # 0. Partial-witness anchor: every math block, number, and 4+-letter word in the old
    #    non-banner native text must survive in the replacement (blocks shared omissions).
    if old_text and not _native_content_survives(
        old_text,
        body_o,
        unfenced_o,
        page_num,
        running_furniture_pages=running_furniture_pages,
    ):
        return None

    prose_o = _extract_non_table_text(body_o, page_num)
    prose_l = _extract_non_table_text(body_l, page_num)
    nums_o = Counter(row_numbers(prose_o))
    nums_l = Counter(row_numbers(prose_l))

    # Bounded running header/footer exemption: only validated single-line furniture stripped
    # from OCRia AND matching an edge line of LightOn's prose may excuse a LightOn number.
    safe_hdr = _safe_stripped_furniture_text(
        unfenced_o,
        old_prose=prose_l,
        page_num=page_num,
        running_furniture_pages=running_furniture_pages,
    )
    nums_hdr = Counter(row_numbers(safe_hdr))
    nums_l_edge = Counter(row_numbers("\n".join(_edge_lines(prose_l))))

    # 1. Zero uncorroborated prose numbers in shipped OCRia body.
    for num, cnt in nums_o.items():
        if nums_l.get(num, 0) < cnt:
            return None
    # 2. Zero dropped prose numbers from LightOn (allowing only bounded edge-line furniture).
    for num, cnt in nums_l.items():
        shortfall = cnt - nums_o.get(num, 0)
        if shortfall > 0:
            allowed = min(nums_hdr.get(num, 0), nums_l_edge.get(num, 0))
            if shortfall > allowed:
                return None

    # 3. Prose word overlap gate.
    w_o = {w.lower() for w in _WORD_RE.findall(prose_o)}
    w_l = {w.lower() for w in _WORD_RE.findall(prose_l)}
    jacc = len(w_o & w_l) / len(w_o | w_l) if (w_o | w_l) else 1.0
    min_jacc = MIN_PROSE_JACCARD_WITH_TABLE if has_tables else MIN_PROSE_JACCARD_PROSE_ONLY
    if jacc < min_jacc:
        return None

    return {
        "bucket": "with_table" if has_tables else "prose_only",
        "n_tables": nt_o,
        "jacc": round(jacc, 4),
        "body": body_o,
        "reader_a_model": mod_o,
        "reader_b_model": mod_l,
    }


def _surviving_non_coverage_clauses(sidecar: dict) -> list[VerdictClause]:
    """Return every non-``native_coverage`` FAIL/UNKNOWN clause from *sidecar*'s verdict."""
    verdict = PageVerdict.from_dict(sidecar.get("verdict") or {})
    return [
        c
        for c in verdict.clauses
        if c.check is not Check.NATIVE_COVERAGE
        and c.result in (CheckResult.FAIL, CheckResult.UNKNOWN)
    ]


def _rebuild_sidecar(
    sc: dict, match: dict[str, Any], *, doc_dir: Path | None = None
) -> tuple[dict, str, dict]:
    pn = int(sc["page_num"])
    old_win = sc.get("winning_output") or {}
    old_text = str(old_win.get("text") or "")
    surviving = _surviving_non_coverage_clauses(sc)
    has_table_doubt = any(
        c.check in (Check.TABLE_STRUCTURE, Check.SOURCE_EVIDENCE, Check.NATIVE_TABLE_VERIFIER)
        or c.scope.startswith("table")
        for c in surviving
    )
    keep_failed_img = has_table_doubt or any(
        c.check in (Check.FIGURE_TEXT, Check.CHART_REGION) for c in surviving
    )

    body = _preserve_non_uncovered_figure_links(
        match["body"],
        old_text,
        sc,
        keep_failed_table_image=keep_failed_img,
        doc_dir=doc_dir,
    )

    # Gate restamping on the allowlist of coverage failure modes; carry any other (or
    # unrecognized) failure mode and status untouched so we never restamp SUCCESS over it.
    raw_old_fm = sc.get("failure_mode") or old_win.get("failure_mode") or "none"
    old_fm = _parse_failure_mode(raw_old_fm)
    old_status = _parse_page_status(sc.get("status") or old_win.get("status"))
    has_non_ncfail_fm = old_fm is None or old_fm not in _NCFAIL_FAILURE_MODES
    cand_status: PageStatus
    if has_non_ncfail_fm:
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
        else PageOutput(page_num=pn, text=body)
    )
    # Preserve non-uncovered-text figure_refs on winning_output as well.
    uncovered_re = _uncovered_text_img_re(pn)
    kept_fig_objs = [
        f
        for f in (base_output.figures or ())
        if not uncovered_re.search(str(getattr(f, "image_path", "") or ""))
    ]

    candidate = replace(
        base_output,
        page_num=pn,
        text=body,
        status=cand_status,
        engine="ocria+lighton",
        provider_model=match["reader_a_model"],
        failure_mode=cand_fm,
        audit_passed=cand_passed,
        figures=kept_fig_objs,
        table_disputed="" if not has_table_doubt else base_output.table_disputed,
        table_unverifiable="" if not has_table_doubt else base_output.table_unverifiable,
        table_disputed_values=() if not has_table_doubt else base_output.table_disputed_values,
        table_label_unverified=base_output.table_label_unverified,
    )
    dummy_state = PageState(page_num=pn)
    if sc.get("unshipped_figure_kind"):
        dummy_state.unshipped_figure_kind = str(sc["unshipped_figure_kind"])

    published_verdict = PageVerdict(page_num=pn, clauses=tuple(surviving))
    final_output, final_verdict = apply_verdict_marks(
        candidate,
        dummy_state,
        pn,
        published=published_verdict,
    )
    if old_status is PageStatus.ERROR and any(c.result is CheckResult.FAIL for c in surviving):
        final_output.status = PageStatus.ERROR

    # Preserve any surviving non-canonical, non-native_coverage ``> [page ...]`` banner line
    # from old_text that apply_verdict_marks did not already emit.
    extra_banners: list[str] = []
    for ln in old_text.splitlines():
        s = ln.strip()
        if not s.startswith("> [page "):
            continue
        if "native_coverage=" in s or parse_canonical_mark(s, pn) is not None:
            continue
        if s not in (final_output.text or ""):
            extra_banners.append(s)
    if extra_banners:
        final_output.text = "\n\n".join(extra_banners) + "\n\n" + (final_output.text or "")

    verdict_dict = final_verdict.to_dict()
    pub_passed = (
        False
        if has_non_ncfail_fm
        else published_audit_passed(
            final_output.status.value,
            final_output.audit_passed,
            verdict_dict,
        )
    )
    final_output.audit_passed = pub_passed

    new_sc = dict(sc)
    new_sc["status"] = final_output.status.value
    new_sc["failure_mode"] = final_output.failure_mode.value
    new_sc["audit_passed"] = pub_passed
    new_sc["engine"] = final_output.engine
    new_sc["text_coverage"] = "verified_two_reader"
    new_sc["verdict"] = verdict_dict
    if not has_table_doubt:
        new_sc["native_table_unverifiable"] = False
        new_sc["native_table_structure_failed"] = False
        new_sc["scanned_table_evidence_failed"] = False
    if isinstance(sc.get("figure_refs"), list):
        new_sc["figure_refs"] = [
            ref
            for ref in sc["figure_refs"]
            if not (
                isinstance(ref, dict)
                and uncovered_re.search(
                    str(ref.get("path") or ref.get("rel_path") or ref.get("image_path") or "")
                )
            )
        ]

    new_checks = []
    for ch in sc.get("checks") or []:
        ch_d = dict(ch)
        if ch_d.get("check") == Check.NATIVE_COVERAGE.value:
            ch_d["result"] = CheckResult.PASS.value
            ch_d["reason"] = "two independent vision readers verified full page"
        new_checks.append(ch_d)
    new_sc["checks"] = new_checks

    winning_dict = final_output.to_dict()
    new_sc["winning_output"] = winning_dict
    new_sc["page_fingerprint"] = page_blob_key(winning_dict)
    new_sc["socr_version"] = socr_version()
    new_sc["socr_source_digest"] = socr_source_digest()

    ev = {
        "page_num": pn,
        "kind": NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND,
        "engine": TOOL,
        "detail": (
            f"replaced native_coverage=FAIL page with strict two-reader consensus "
            f"({match['reader_a_model']} + {match['reader_b_model']}, "
            f"tables={match['n_tables']}, prose_jacc={match['jacc']})"
        ),
        "data": {
            "bucket": match["bucket"],
            "n_tables": match["n_tables"],
            "prose_jacc": match["jacc"],
            "reader_a_model": match["reader_a_model"],
            "reader_b_model": match["reader_b_model"],
        },
    }
    evs = [
        e
        for e in (sc.get("audit_events") or [])
        if not (isinstance(e, dict) and e.get("kind") == NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND)
    ]
    evs.append(ev)
    new_sc["audit_events"] = evs
    return new_sc, final_output.text, ev


_NOT_SUCCESS_NOTE_RE = re.compile(
    r"^page\(s\)\s+\d+(?:,\s*\d+)*\s+did not finish with status success and a passing audit$"
)
_LOST_CONTENT_NOTE_RE = re.compile(
    rf"^page\(s\)\s+(\d+(?:,\s*\d+)*)\s+{re.escape(LOST_CONTENT_NOTE)}$"
)


def _root_record(root_path: Path, meta: dict) -> tuple[dict, dict | None]:
    root = read_json(root_path) if root_path.is_file() else {}
    entry = (root.get("files") or {}).get(meta.get("key"))
    return root, entry if isinstance(entry, dict) else None


def _read_audit_events(doc_dir: Path) -> list[dict] | None:
    """Return parsed event dicts from ``audit_log.json``, or ``None`` if missing/unreadable."""
    audit_path = doc_dir / "audit_log.json"
    try:
        data = read_json(audit_path)
    except (FileNotFoundError, OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    raw_events = data.get("events")
    if not isinstance(raw_events, list) or any(not isinstance(e, dict) for e in raw_events):
        return None
    return raw_events


def _sidecar_is_finished(sc: dict) -> bool:
    """Match production's ``published_audit_passed`` completeness predicate for a sidecar."""
    if sc.get("terminal") is not True or sc.get("status") != PageStatus.SUCCESS.value:
        return False
    if sc.get("audit_passed") is not True:
        return False
    win = sc.get("winning_output")
    accepted = (
        win["audit_passed"]
        if isinstance(win, dict) and "audit_passed" in win
        else sc.get("audit_passed")
    )
    verdict = sc.get("verdict")
    if verdict is not None and not isinstance(verdict, (dict, PageVerdict)):
        return False
    return published_audit_passed(sc.get("status"), accepted, verdict)


def _verified_ncfail_pages(
    sidecars: list[dict], audit_events: list[dict] | None
) -> dict[int, set[str]]:
    """Return ``{page_num: pre_verification_distrust_kinds}`` for pages cleanly verified
    by ``ncfail`` in both the page sidecar and ``audit_log.json``, with no newer table
    distrust event in either place."""
    if audit_events is None:
        return {}
    last_verified_idx: dict[int, int] = {}
    for idx, ev in enumerate(audit_events):
        if isinstance(ev, dict) and ev.get("kind") == NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND:
            pn = ev.get("page_num")
            if isinstance(pn, int) and not isinstance(pn, bool):
                last_verified_idx[pn] = idx
    distrusted_in_log: set[int] = set()
    pre_distrust_in_log: dict[int, set[str]] = {}
    for idx, ev in enumerate(audit_events):
        if not isinstance(ev, dict) or ev.get("kind") not in TABLE_DISTRUST_KINDS:
            continue
        pn = _scalar_page_num(ev.get("page_num"))
        if pn is None or pn <= 0:
            return {}
        if pn not in last_verified_idx:
            continue
        if idx > last_verified_idx[pn]:
            distrusted_in_log.add(pn)
        elif idx < last_verified_idx[pn]:
            pre_distrust_in_log.setdefault(pn, set()).add(str(ev["kind"]))

    verified: dict[int, set[str]] = {}
    for sc in sidecars:
        pn = sc.get("page_num")
        if not isinstance(pn, int) or isinstance(pn, bool):
            continue
        if pn not in last_verified_idx or pn in distrusted_in_log:
            continue
        sc_events = sc.get("audit_events")
        if not isinstance(sc_events, list):
            continue
        last_sc_verified = -1
        for idx, e in enumerate(sc_events):
            if (
                isinstance(e, dict)
                and e.get("kind") == NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND
                and e.get("page_num") == pn
            ):
                last_sc_verified = idx
        if last_sc_verified < 0:
            continue
        if any(
            isinstance(e, dict) and e.get("kind") in TABLE_DISTRUST_KINDS and idx > last_sc_verified
            for idx, e in enumerate(sc_events)
        ):
            continue
        if not _sidecar_is_finished(sc):
            continue
        win = sc.get("winning_output")
        if isinstance(win, dict) and (
            win.get("table_label_unverified")
            or win.get("table_ditto_columns")
            or win.get("table_disputed")
            or win.get("table_unverifiable")
            or win.get("table_disputed_values")
        ):
            continue
        surviving = _surviving_non_coverage_clauses(sc)
        if any(
            c.check in (Check.TABLE_STRUCTURE, Check.SOURCE_EVIDENCE, Check.NATIVE_TABLE_VERIFIER)
            or c.scope.startswith("table")
            for c in surviving
        ):
            continue
        verified[pn] = (
            set(pre_distrust_in_log.get(pn, ()))
            - NON_RESOLVABLE_DISTRUST_KINDS
            - {DITTO_UNRESOLVED_KIND}
        )
    return verified


def _scalar_page_num(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        try:
            return int(val)
        except ValueError:
            return None
    return None


def _trust_entry_page(item: Any) -> int | None:
    scalar = _scalar_page_num(item)
    if scalar is not None:
        return scalar
    if isinstance(item, dict):
        raw = item.get("page_num") if item.get("page_num") is not None else item.get("page")
        return _scalar_page_num(raw)
    return None


def _is_valid_tables_trust(trust: Any) -> bool:
    """Return ``True`` iff *trust* is a structurally well-formed ``tables_trust.json`` dict."""
    if not isinstance(trust, dict):
        return False
    has_pages = "pages" in trust
    has_untrusted = "untrusted_pages" in trust
    if not has_pages and not has_untrusted:
        return False

    page_keys: set[int] | None = None
    pages_by_num: dict[int, dict] = {}
    page_reasons: dict[int, list[str]] = {}
    all_have_reasons = True
    if has_pages:
        raw_pages = trust["pages"]
        if not isinstance(raw_pages, dict):
            return False
        page_keys = set()
        for k, rec in raw_pages.items():
            pn = _trust_entry_page(k)
            if pn is None or pn <= 0 or pn in page_keys or not isinstance(rec, dict):
                return False
            if "reasons" in rec:
                reasons = rec.get("reasons")
                if not isinstance(reasons, list) or any(
                    not isinstance(r, str) or not r for r in reasons
                ):
                    return False
                page_reasons[pn] = reasons
            else:
                all_have_reasons = False
            if "details" in rec:
                details = rec.get("details")
                if not isinstance(details, list) or any(not isinstance(d, str) for d in details):
                    return False
            if "patch_eligible" in rec and type(rec["patch_eligible"]) is not bool:
                return False
            if (
                "row_corroboration_failed" in rec
                and type(rec["row_corroboration_failed"]) is not bool
            ):
                return False
            page_keys.add(pn)
            pages_by_num[pn] = rec

    untrusted_set: set[int] | None = None
    if has_untrusted:
        raw_untrusted = trust["untrusted_pages"]
        if not isinstance(raw_untrusted, list):
            return False
        untrusted_set = set()
        for item in raw_untrusted:
            pn = _trust_entry_page(item)
            if pn is None or pn <= 0 or pn in untrusted_set:
                return False
            untrusted_set.add(pn)

    if page_keys is not None and untrusted_set is not None and page_keys != untrusted_set:
        return False

    expected_pages = page_keys if page_keys is not None else (untrusted_set or set())
    expected_count = len(expected_pages)
    if "untrusted_page_count" in trust:
        cnt = trust["untrusted_page_count"]
        if type(cnt) is not int or cnt != expected_count:
            return False
    if "table_flags_n" in trust:
        flags_n = trust["table_flags_n"]
        if type(flags_n) is not int or flags_n < 0:
            return False
        if expected_count == 0 and flags_n != 0:
            return False
        if expected_count > 0 and flags_n == 0:
            return False
    if "counts_by_kind" in trust:
        cbk = trust["counts_by_kind"]
        if not isinstance(cbk, dict):
            return False
        for kind, val in cbk.items():
            if not isinstance(kind, str) or not kind or type(val) is not int or val < 0:
                return False
        cbk_total = sum(cbk.values())
        if expected_count == 0 and cbk_total != 0:
            return False
        if expected_count > 0 and cbk_total == 0:
            return False
        if "table_flags_n" in trust and cbk_total != trust["table_flags_n"]:
            return False
        if has_pages and all_have_reasons:
            nonzero_cbk_kinds = {k for k, v in cbk.items() if v > 0}
            all_page_reasons = {r for rs in page_reasons.values() for r in rs}
            if nonzero_cbk_kinds != all_page_reasons:
                return False
    for list_field, bool_field in (
        ("patch_eligible_pages", "patch_eligible"),
        ("row_corroboration_failed_pages", "row_corroboration_failed"),
    ):
        if list_field in trust:
            raw_list = trust[list_field]
            if not isinstance(raw_list, list):
                return False
            if any(type(p) is not int or p <= 0 for p in raw_list):
                return False
            if len(set(raw_list)) != len(raw_list):
                return False
            if not set(raw_list).issubset(expected_pages):
                return False
            if has_pages:
                listed_set = set(raw_list)
                for p in listed_set:
                    rec = pages_by_num.get(p, {})
                    if bool_field in rec and rec[bool_field] is not True:
                        return False
                for pn, rec in pages_by_num.items():
                    if rec.get(bool_field) is True and pn not in listed_set:
                        return False
    return True


def _read_trust_raw(doc_dir: Path) -> tuple[dict | None, bool]:
    """Return ``(trust_dict, unreadable)`` for ``doc_dir / 'tables_trust.json'``."""
    trust_path = doc_dir / "tables_trust.json"
    try:
        trust = read_json(trust_path)
    except FileNotFoundError:
        return None, False
    except (OSError, ValueError):
        return None, True
    if not _is_valid_tables_trust(trust):
        return None, True
    return trust, False


def _prune_page_trust_record(
    rec: dict, pre_kinds: set[str], *, advisory: bool = False
) -> tuple[dict | None, bool]:
    """Prune only *pre_kinds*-backed reasons from *rec*. Returns ``(updated_or_None, changed)``."""
    reasons = rec.get("reasons")
    if not isinstance(reasons, list) or not reasons:
        return rec, False
    pruned = {str(r) for r in reasons if str(r) in pre_kinds}
    if not pruned:
        return rec, False
    kept = [r for r in reasons if str(r) not in pre_kinds]
    if not kept:
        return None, True
    rec_copy = dict(rec)
    rec_copy["reasons"] = kept
    if isinstance(rec.get("details"), list):
        exact_matches = set(pruned)
        if advisory:
            exact_matches.update(f"advisory: {r}" for r in pruned)
        prefixes = tuple(
            p
            for r in pruned
            for p in (
                (f"{r}:", f"{r} ", f"advisory: {r}:", f"advisory: {r} ")
                if advisory
                else (f"{r}:", f"{r} ")
            )
        )
        rec_copy["details"] = [
            d
            for d in rec["details"]
            if not (isinstance(d, str) and (d in exact_matches or d.startswith(prefixes)))
        ]
    if "structure_class_row_corroborated" not in kept:
        rec_copy.pop("row_corroboration_failed", None)
    return rec_copy, True


def _can_recompute_trust_counts(
    block: dict,
    page_map: dict[Any, Any],
    *,
    all_cleared: bool,
    cleared_kinds: set[str],
) -> bool:
    """Return ``True`` iff rewriting ``counts_by_kind`` / ``table_flags_n`` after pruning cannot
    silently drop higher per-reason multiplicities from untouched pages."""
    has_cbk = "counts_by_kind" in block
    has_flags_n = "table_flags_n" in block
    if not has_cbk and not has_flags_n:
        return True

    input_counts: Counter[str] = Counter()
    for rec in page_map.values():
        if not isinstance(rec, dict):
            return False
        reasons = rec.get("reasons")
        if not isinstance(reasons, list):
            return False
        for r in reasons:
            input_counts[str(r)] += 1

    cbk = block.get("counts_by_kind")
    if has_cbk:
        if not isinstance(cbk, dict) or any(
            not isinstance(k, str) or type(v) is not int or v < 0 for k, v in cbk.items()
        ):
            return False
    flags_n = block.get("table_flags_n")
    if has_flags_n and (type(flags_n) is not int or flags_n < 0):
        return False
    if has_cbk and has_flags_n and sum(cbk.values()) != flags_n:
        return False

    if all_cleared:
        if has_cbk:
            return all(k in cleared_kinds for k, v in cbk.items() if v > 0)
        return flags_n == sum(input_counts.values())

    if has_cbk:
        nonzero_cbk = Counter({k: v for k, v in cbk.items() if v > 0})
        if nonzero_cbk != input_counts:
            return False
    if has_flags_n and flags_n != sum(input_counts.values()):
        return False
    return True


def _recompute_advisory_block(
    adv: dict, verified_reasons: dict[int, set[str]]
) -> tuple[dict | None, bool]:
    detail_map = adv.get("pages_detail")
    if not isinstance(detail_map, dict):
        return adv, False

    detail_pages: dict[int, tuple[Any, dict]] = {}
    for k, v in detail_map.items():
        pn = _trust_entry_page(k)
        if pn is None or pn <= 0 or pn in detail_pages or not isinstance(v, dict):
            return adv, False
        detail_pages[pn] = (k, v)

    if "pages" in adv:
        pages_list = adv.get("pages")
        if not isinstance(pages_list, list):
            return adv, False
        list_page_ints = [_trust_entry_page(item) for item in pages_list]
        if (
            any(pn is None or pn <= 0 for pn in list_page_ints)
            or len(set(list_page_ints)) != len(list_page_ints)
            or set(list_page_ints) != set(detail_pages)
        ):
            return adv, False

    if "page_count" in adv and (
        type(adv["page_count"]) is not int or adv["page_count"] != len(detail_pages)
    ):
        return adv, False

    new_detail: dict[Any, Any] = {}
    dropped: set[int] = set()
    cleared_kinds: set[str] = set()
    adv_changed = False
    for pn, (k, v) in detail_pages.items():
        pre_kinds = verified_reasons.get(pn)
        if pre_kinds:
            reasons = v.get("reasons")
            if isinstance(reasons, list):
                cleared_kinds.update(str(r) for r in reasons if str(r) in pre_kinds)
            updated_rec, rec_changed = _prune_page_trust_record(v, pre_kinds, advisory=True)
            if rec_changed:
                adv_changed = True
            if updated_rec is None:
                dropped.add(pn)
            else:
                new_detail[k] = updated_rec
        else:
            new_detail[k] = v

    if not adv_changed:
        return adv, False
    if not _can_recompute_trust_counts(
        adv, detail_map, all_cleared=not new_detail, cleared_kinds=cleared_kinds
    ):
        return adv, False
    if not new_detail:
        return None, True

    new_adv = dict(adv)
    new_adv["pages_detail"] = new_detail
    new_adv["page_count"] = len(new_detail)
    if isinstance(adv.get("pages"), list):
        new_adv["pages"] = [item for item in adv["pages"] if _trust_entry_page(item) not in dropped]
    flags_n = 0
    counts: dict[str, int] = {}
    for rec in new_detail.values():
        reasons = rec.get("reasons")
        if isinstance(reasons, list):
            flags_n += len(reasons)
            for r in reasons:
                counts[str(r)] = counts.get(str(r), 0) + 1
        else:
            flags_n += 1
    new_adv["table_flags_n"] = flags_n
    if "counts_by_kind" in new_adv:
        new_adv["counts_by_kind"] = counts
    return new_adv, True


def _refreshed_tables_trust(
    trust: dict, verified_reasons: dict[int, set[str]]
) -> tuple[dict, bool]:
    """Prune only verified pre-verification distrust reasons from a valid ``tables_trust.json``
    dict, preserving unexplained reasons, untouched entries, list-only shapes, and higher
    per-page flag multiplicities."""
    if not verified_reasons or not any(verified_reasons.values()):
        return trust, False
    raw_pages = trust.get("pages")
    if not isinstance(raw_pages, dict):
        return trust, False
    raw_untrusted = trust.get("untrusted_pages")
    if raw_untrusted is not None:
        if not isinstance(raw_untrusted, list) or any(
            _trust_entry_page(item) is None for item in raw_untrusted
        ):
            return trust, False

    body_changed = False
    new_pages: dict[Any, Any] = {}
    dropped_pages: set[int] = set()
    cleared_kinds: set[str] = set()

    for k, rec in raw_pages.items():
        pn = _trust_entry_page(k)
        pre_kinds = verified_reasons.get(pn) if pn is not None else None
        if pre_kinds and isinstance(rec, dict):
            reasons = rec.get("reasons")
            if isinstance(reasons, list):
                cleared_kinds.update(str(r) for r in reasons if str(r) in pre_kinds)
            updated_rec, rec_changed = _prune_page_trust_record(rec, pre_kinds)
            if rec_changed:
                body_changed = True
            if updated_rec is None:
                if pn is not None:
                    dropped_pages.add(pn)
            else:
                new_pages[k] = updated_rec
        else:
            new_pages[k] = rec

    if body_changed and not _can_recompute_trust_counts(
        trust, raw_pages, all_cleared=not new_pages, cleared_kinds=cleared_kinds
    ):
        return trust, False

    adv = trust.get("native_cell_advisory")
    updated_adv: dict | None = adv
    adv_changed = False
    if isinstance(adv, dict):
        updated_adv, adv_changed = _recompute_advisory_block(adv, verified_reasons)

    if not body_changed and not adv_changed:
        return trust, False

    new_trust = dict(trust)
    if body_changed:
        orig_patch_eligible = set(trust.get("patch_eligible_pages") or ())
        orig_corrob_failed = set(trust.get("row_corroboration_failed_pages") or ())
        new_trust["pages"] = new_pages
        if isinstance(raw_untrusted, list):
            new_trust["untrusted_pages"] = [
                item for item in raw_untrusted if _trust_entry_page(item) not in dropped_pages
            ]
        if "untrusted_page_count" in new_trust or "untrusted_pages" in new_trust:
            new_trust["untrusted_page_count"] = len(new_pages)
        flags_n = 0
        counts_by_kind: dict[str, int] = {}
        patch_eligible: list[int] = []
        corrob_failed: list[int] = []
        for k, rec in new_pages.items():
            pn_k = _trust_entry_page(k)
            if isinstance(rec, dict):
                reasons = rec.get("reasons")
                if isinstance(reasons, list):
                    flags_n += len(reasons)
                    for reason in reasons:
                        counts_by_kind[str(reason)] = counts_by_kind.get(str(reason), 0) + 1
                else:
                    flags_n += 1
                if pn_k is not None and (
                    rec.get("patch_eligible") is True
                    or ("patch_eligible" not in rec and pn_k in orig_patch_eligible)
                ):
                    patch_eligible.append(pn_k)
                if pn_k is not None and (
                    rec.get("row_corroboration_failed") is True
                    or ("row_corroboration_failed" not in rec and pn_k in orig_corrob_failed)
                ):
                    corrob_failed.append(pn_k)
            else:
                flags_n += 1
        if "table_flags_n" in new_trust:
            new_trust["table_flags_n"] = flags_n
        if "counts_by_kind" in new_trust:
            new_trust["counts_by_kind"] = counts_by_kind
        if "patch_eligible_pages" in new_trust:
            new_trust["patch_eligible_pages"] = sorted(patch_eligible)
        if "row_corroboration_failed_pages" in new_trust:
            if corrob_failed:
                new_trust["row_corroboration_failed_pages"] = sorted(corrob_failed)
            else:
                new_trust.pop("row_corroboration_failed_pages", None)

    if adv_changed:
        if updated_adv is None:
            new_trust.pop("native_cell_advisory", None)
        else:
            new_trust["native_cell_advisory"] = updated_adv

    return new_trust, new_trust != trust


def _effective_tables_trust(
    doc_dir: Path, sidecars: list[dict], audit_events: list[dict] | None
) -> tuple[dict | None, bool, bool]:
    """Return ``(effective_trust, unreadable, needs_write)`` without mutating disk."""
    trust, unreadable = _read_trust_raw(doc_dir)
    if unreadable or trust is None:
        return trust, unreadable, False
    verified_pages = _verified_ncfail_pages(sidecars, audit_events)
    refreshed, changed = _refreshed_tables_trust(trust, verified_pages)
    return refreshed, False, changed


def _refresh_tables_trust_on_disk(
    doc_dir: Path, sidecars: list[dict], audit_events: list[dict] | None
) -> tuple[dict | None, bool]:
    """Refresh ``tables_trust.json`` in place if any ``ncfail``-verified page is still listed."""
    trust, unreadable, changed = _effective_tables_trust(doc_dir, sidecars, audit_events)
    if changed and trust is not None:
        write_json(doc_dir / "tables_trust.json", trust)
    return trust, unreadable


def _trust_note_from_dict(trust: dict | None, unreadable: bool) -> str | None:
    if unreadable or not isinstance(trust, dict):
        return None
    pages_map = trust.get("pages")
    untrusted_list = trust.get("untrusted_pages")
    counts_by_kind = trust.get("counts_by_kind")
    counts_sum = (
        sum(counts_by_kind.values())
        if isinstance(counts_by_kind, dict)
        and counts_by_kind
        and all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0
            for v in counts_by_kind.values()
        )
        else 0
    )
    if isinstance(pages_map, dict) and pages_map:
        n_pages = len(pages_map)
        raw_flags = trust.get("table_flags_n")
        if isinstance(raw_flags, int) and not isinstance(raw_flags, bool) and raw_flags > 0:
            flag_count = raw_flags
        elif counts_sum > 0:
            flag_count = counts_sum
        else:
            flag_count = sum(
                len(rec.get("reasons") or []) if isinstance(rec, dict) else 1
                for rec in pages_map.values()
            )
        return (
            f"{TRUST_NOTE_PREFIX} on {n_pages} page(s), {flag_count} flag(s) "
            "(see tables_trust.json)"
        )
    if isinstance(untrusted_list, list) and untrusted_list:
        n_pages = len(untrusted_list)
        raw_flags = trust.get("table_flags_n")
        if isinstance(raw_flags, int) and not isinstance(raw_flags, bool) and raw_flags > 0:
            flag_count = raw_flags
        elif counts_sum > 0:
            flag_count = counts_sum
        else:
            flag_count = n_pages
        return (
            f"{TRUST_NOTE_PREFIX} on {n_pages} page(s), {flag_count} flag(s) "
            "(see tables_trust.json)"
        )
    return None


def _unfinished_pages(meta: dict, sidecars: list[dict]) -> list[int]:
    expected = int(meta.get("pages") or 0)
    finished = {sc.get("page_num") for sc in sidecars if _sidecar_is_finished(sc)}
    if expected > 0:
        return [n for n in range(1, expected + 1) if n not in finished]
    return sorted(
        int(sc["page_num"])
        for sc in sidecars
        if isinstance(sc.get("page_num"), int)
        and not isinstance(sc.get("page_num"), bool)
        and sc["page_num"] not in finished
    )


def _recomputed_error(
    raw_error: Any,
    meta: dict,
    sidecars: list[dict],
    *,
    trust: dict | None,
    trust_unreadable: bool,
    verified_pages: set[int] | dict[int, set[str]],
) -> str | None:
    """Recompute document ``error`` from current sidecars and refreshed ``tables_trust``."""
    if not raw_error:
        return None
    unfinished = _unfinished_pages(meta, sidecars)
    recomputed: list[str] = []
    seen_not_success = False
    seen_trust_note = False
    for raw_part in str(raw_error).split("; "):
        part = raw_part.strip()
        if not part:
            continue
        if _NOT_SUCCESS_NOTE_RE.match(part):
            if int(meta.get("pages") or 0) <= 0:
                recomputed.append(part)
                seen_not_success = True
            elif unfinished and not seen_not_success:
                recomputed.append(pages_not_success_note(unfinished))
                seen_not_success = True
            continue
        lost_match = _LOST_CONTENT_NOTE_RE.match(part)
        if lost_match:
            remaining = [
                n
                for n in (int(x.strip()) for x in lost_match.group(1).split(","))
                if n not in verified_pages
            ]
            if remaining:
                recomputed.append(
                    f"page(s) {', '.join(str(n) for n in remaining)} {LOST_CONTENT_NOTE}"
                )
            continue
        if part.startswith(f"{TRUST_NOTE_PREFIX} on "):
            if trust_unreadable or not isinstance(trust, dict):
                recomputed.append(part)
            elif not seen_trust_note:
                note = _trust_note_from_dict(trust, trust_unreadable)
                if note:
                    recomputed.append(note)
                seen_trust_note = True
            continue
        recomputed.append(part)
    return "; ".join(recomputed) or None


def _apply_error_to_record(record: dict, new_error: str | None) -> bool:
    if new_error is None:
        if not record.get("error"):
            return False
        record.pop("error", None)
        return True
    if record.get("error") == new_error:
        return False
    record["error"] = new_error
    return True


def _page_summary(
    doc_dir: Path,
    meta: dict,
    sidecars: list[dict],
    entry: dict | None,
    *,
    trust_override: dict | None = None,
    trust_unreadable_override: bool | None = None,
) -> dict:
    statuses = Counter(sc.get("status") for sc in sidecars)
    expected = int(meta.get("pages") or 0)
    if trust_unreadable_override is True:
        trust: dict | None = None
    elif trust_override is not None or trust_unreadable_override is False:
        trust = trust_override if trust_override is not None else {}
    else:
        trust, unreadable = _read_trust_raw(doc_dir)
        if unreadable:
            trust = None
        elif trust is None:
            trust = {}
    if not isinstance(trust, dict):
        trust = {"untrusted_pages": ["unreadable"]}
    retry_pending = any(
        meta.get(key) or (entry and entry.get(key))
        for key in (
            "halt_retry_pending",
            "equation_lane_retry_pending",
            "table_escalation_retry_pending",
            "table_judge_retry_pending",
        )
    )
    complete = (
        expected > 0
        and len(sidecars) == expected
        and {sc.get("page_num") for sc in sidecars} == set(range(1, expected + 1))
        and all(_sidecar_is_finished(sc) for sc in sidecars)
        and not meta.get("error")
        and not str(meta.get("fingerprint") or "").endswith(":pre-figures")
        and not retry_pending
        and not trust.get("untrusted_pages")
        and not trust.get("untrusted_page_count")
        and not trust.get("pages")
    )
    return {
        "pages_succeeded": statuses["success"],
        "pages_warned": statuses["warning"],
        "pages_failed": statuses["error"],
        "status": "completed" if complete else "partial",
    }


def _metadata_needs_sync(doc_dir: Path, meta: dict, loaded: list[tuple[Path, dict]]) -> bool:
    """True when at least one sidecar carries ``native_coverage_two_reader_verified`` AND
    ``tables_trust.json``, ``metadata.json``, or the root index still holds stale pre-commit
    entries, error notes, counts, or status (e.g. after a crash between sidecar commit and
    ``_sync_metadata``)."""
    all_scs = [sc for _p, sc in loaded]
    if not any(
        isinstance(e, dict) and e.get("kind") == NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND
        for sc in all_scs
        for e in (sc.get("audit_events") or ())
    ):
        return False
    audit_events = _read_audit_events(doc_dir)
    effective_trust, trust_unreadable, trust_changed = _effective_tables_trust(
        doc_dir, all_scs, audit_events
    )
    if trust_changed:
        return True
    verified_pages = _verified_ncfail_pages(all_scs, audit_events)
    expected_meta_error = _recomputed_error(
        meta.get("error"),
        meta,
        all_scs,
        trust=effective_trust,
        trust_unreadable=trust_unreadable,
        verified_pages=verified_pages,
    )
    if (meta.get("error") or None) != expected_meta_error:
        return True
    effective_meta = dict(meta)
    _apply_error_to_record(effective_meta, expected_meta_error)
    _, entry = _root_record(doc_dir.parent / "metadata.json", meta)
    summary = _page_summary(
        doc_dir,
        effective_meta,
        all_scs,
        entry,
        trust_override=effective_trust,
        trust_unreadable_override=trust_unreadable,
    )
    if any(meta.get(k) != v for k, v in summary.items()):
        return True
    if isinstance(entry, dict):
        expected_entry_error = _recomputed_error(
            entry.get("error"),
            meta,
            all_scs,
            trust=effective_trust,
            trust_unreadable=trust_unreadable,
            verified_pages=verified_pages,
        )
        if (entry.get("error") or None) != expected_entry_error:
            return True
        expected_entry_summary = (
            {**summary, "status": "partial"} if expected_entry_error else summary
        )
        if any(entry.get(k) != v for k, v in expected_entry_summary.items()):
            return True
    if "tables" in meta or (isinstance(entry, dict) and "tables" in entry):
        from socr.core.table_counts import count_from_sidecars

        counts = count_from_sidecars(doc_dir)
        if counts is None:
            return True
        expected_tables = counts.to_dict()
        if "tables" in meta and meta.get("tables") != expected_tables:
            return True
        if isinstance(entry, dict) and "tables" in entry and entry["tables"] != expected_tables:
            return True
    return False


def _sync_metadata(
    doc_dir: Path,
    meta_path: Path,
    meta: dict,
    loaded: list[tuple[Path, dict]],
    overrides: dict[int, dict],
) -> None:
    all_scs = [overrides.get(int(sc.get("page_num") or int(p.stem)), sc) for p, sc in loaded]
    audit_events = _read_audit_events(doc_dir)
    trust, trust_unreadable = _refresh_tables_trust_on_disk(doc_dir, all_scs, audit_events)
    verified_pages = _verified_ncfail_pages(all_scs, audit_events)
    new_meta_error = _recomputed_error(
        meta.get("error"),
        meta,
        all_scs,
        trust=trust,
        trust_unreadable=trust_unreadable,
        verified_pages=verified_pages,
    )
    _apply_error_to_record(meta, new_meta_error)

    root_path = doc_dir.parent / "metadata.json"
    root, entry = _root_record(root_path, meta)
    summary = _page_summary(
        doc_dir,
        meta,
        all_scs,
        entry,
        trust_override=trust,
        trust_unreadable_override=trust_unreadable,
    )
    meta.update(summary)
    write_json(meta_path, meta)
    if entry is not None:
        new_entry_error = _recomputed_error(
            entry.get("error"),
            meta,
            all_scs,
            trust=trust,
            trust_unreadable=trust_unreadable,
            verified_pages=verified_pages,
        )
        _apply_error_to_record(entry, new_entry_error)
        entry.update({**summary, "status": "partial"} if new_entry_error else summary)
        write_json(root_path, root)
    recount_tables(doc_dir, meta_path, meta, sidecar_overrides=overrides)


def refinalize_document(
    doc_dir: Path,
    readings_dir: Path,
    *,
    apply: bool = False,
    skipped: Counter | None = None,
    rel_doc: str = "",
) -> list[NcfailPageResult]:
    """Verify and (with ``apply=True``) replace verified ``native_coverage=FAIL`` pages."""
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

    meta = read_json(meta_path)
    sidecar_paths = page_sidecar_paths(pages_dir, "[0-9]*.json")
    audit_path = doc_dir / "audit_log.json"
    audit_events_doc = (
        list((read_json(audit_path) or {}).get("events") or []) if audit_path.is_file() else []
    )
    loaded = [(p, read_json(p)) for p in sidecar_paths]
    if _is_native_only_document(meta, audit_events_doc, [sc for _p, sc in loaded]):
        skipped["document was run with --native-only"] += 1
        return []

    targets = [(p, sc) for p, sc in loaded if selects_ncfail(sc)]
    if not targets:
        if apply and _metadata_needs_sync(doc_dir, meta, loaded):
            _sync_metadata(doc_dir, meta_path, meta, loaded, {})
        return []

    running_furniture_pages = _doc_running_furniture_pages(loaded)
    checksum = str(meta.get("checksum") or "")
    doc_md = md_paths[0].read_text(encoding="utf-8")
    results: list[NcfailPageResult] = []
    planned: list[tuple[Path, str, dict, dict]] = []

    for sp, sc in targets:
        pn = int(sc.get("page_num") or int(sp.stem))
        before_st = str(sc.get("status") or "")
        p_chk = str(sc.get("input_checksum") or checksum)
        old_text = str((sc.get("winning_output") or {}).get("text") or "")
        match = verify_ncfail_page(
            doc_dir.name,
            pn,
            p_chk,
            readings_dir,
            old_text=old_text,
            rel_doc=rel_doc,
            running_furniture_pages=running_furniture_pages,
        )
        if match is None:
            results.append(
                NcfailPageResult(
                    page_num=pn,
                    bucket="unresolved",
                    outcome="unresolved",
                    before_status=before_st,
                    after_status=before_st,
                )
            )
            continue

        new_sc, new_text, ev = _rebuild_sidecar(sc, match, doc_dir=doc_dir)
        frag_path = sp.with_suffix(".md")
        if not frag_path.is_file():
            raise RuntimeError(f"{frag_path}: missing page fragment")
        old_frag = frag_path.read_text(encoding="utf-8")
        # Crash-safe re-entry: accept either the original pre-apply text OR the exact rebuilt
        # new_text from an interrupted prior run before the sidecar commit point; fail loud
        # (non-zero CLI exit) on any genuine divergence.
        if old_frag not in (old_text, new_text):
            raise RuntimeError(f"{frag_path}: fragment does not match sidecar text")
        doc_md = _swap_page_in_doc_md(doc_md, pn, old_text, new_text, md_paths[0])
        planned.append((sp, new_text, new_sc, ev))
        results.append(
            NcfailPageResult(
                page_num=pn,
                bucket=match["bucket"],
                outcome="verified",
                before_status=before_st,
                after_status=new_sc["status"],
            )
        )

    if not apply:
        return results
    if not planned:
        if _metadata_needs_sync(doc_dir, meta, loaded):
            _sync_metadata(doc_dir, meta_path, meta, loaded, {})
        return results

    manifest_path = doc_dir / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else None
    if manifest is not None:
        missing = [
            str(nsc["page_num"])
            for _sp, _nt, nsc, _ev in planned
            if str(nsc["page_num"]) not in (manifest.get("entries") or {})
        ]
        if missing:
            raise RuntimeError(f"{manifest_path}: no entry for page(s) {', '.join(missing)}")

    # Atomic crash-safe write order:
    # fragments -> doc.md -> cache+manifest -> audit_log -> provenance -> sidecars -> trust+meta.
    for sp, new_text, _nsc, _ev in planned:
        write_text(sp.with_suffix(".md"), new_text)
    write_text(md_paths[0], doc_md)
    if manifest is not None:
        store = BlobStore(doc_dir / "cache")
        for _sp, _nt, nsc, _ev in planned:
            entry = manifest["entries"][str(nsc["page_num"])]
            entry["blob_ref"] = store.put_page(PageOutput.from_dict(nsc["winning_output"]))
        write_json(manifest_path, manifest)

    if audit_path.is_file():
        alog = read_json(audit_path)
        evs = list(alog.get("events") or [])
        last_ver_idx: dict[int, int] = {}
        last_dist_idx: dict[int, int] = {}
        for idx, e in enumerate(evs):
            if not isinstance(e, dict):
                continue
            kind = e.get("kind")
            if kind == NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND:
                pn_e = e.get("page_num")
                if isinstance(pn_e, int) and not isinstance(pn_e, bool) and pn_e > 0:
                    last_ver_idx[pn_e] = idx
            elif kind in TABLE_DISTRUST_KINDS:
                pn_e = _scalar_page_num(e.get("page_num"))
                if pn_e is not None and pn_e > 0:
                    last_dist_idx[pn_e] = idx
        for _sp, _nt, _nsc, ev in planned:
            pn_ev = ev["page_num"]
            if last_ver_idx.get(pn_ev, -1) <= last_dist_idx.get(pn_ev, -1):
                evs.append(ev)
                last_ver_idx[pn_ev] = len(evs) - 1
        alog["events"] = evs
        write_json(audit_path, alog)

    log_path = doc_dir / LOG_NAME
    log: dict[str, Any] = read_json(log_path) if log_path.is_file() else {"tool": TOOL}
    pages_log = log.setdefault("pages", {})
    for _sp, _nt, nsc, ev in planned:
        pages_log[str(nsc["page_num"])] = ev["data"]
    log["pages"] = {n: pages_log[n] for n in sorted(pages_log, key=int)}
    write_json(log_path, log)

    overrides: dict[int, dict] = {}
    for sp, _nt, nsc, _ev in planned:
        write_json(sp, nsc)
        overrides[int(nsc["page_num"])] = nsc

    _sync_metadata(doc_dir, meta_path, meta, loaded, overrides)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=TOOL, description=__doc__)
    parser.add_argument("out_dir", type=Path, help="Finished socr output directory")
    parser.add_argument(
        "--readings-dir",
        type=Path,
        required=True,
        help="Directory holding out_ocria/ and out_lighton/ reading JSONs",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write verified pages back into out_dir (default: dry-run)",
    )
    args = parser.parse_args(argv)

    counts: Counter = Counter()
    transitions: Counter = Counter()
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
            counts[(r.bucket, r.outcome)] += 1
            if r.outcome == "verified":
                transitions[(r.before_status, r.after_status)] += 1

    mode = "APPLIED" if args.apply else "DRY-RUN"
    print(f"=== {TOOL} ({mode}) ===")
    for (bucket, outcome), n in sorted(counts.items()):
        print(f"  {n:6d}  [{bucket:10s}] {outcome}")
    verified_n = sum(n for (_b, o), n in counts.items() if o == "verified")
    unresolved_n = sum(n for (_b, o), n in counts.items() if o == "unresolved")
    print(f"Total verified: {verified_n}, unresolved: {unresolved_n}")
    for (before, after), n in sorted(transitions.items()):
        print(f"  status {before} -> {after}: {n}")
    for reason, n in sorted(skipped.items()):
        print(f"  skipped ({reason}): {n}")
    for doc_dir, why in failed:
        print(f"FAILED {doc_dir}: {why}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
