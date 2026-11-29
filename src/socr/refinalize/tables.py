"""Offline two-reader table recovery & verification refinalizer for finished socr runs.

    socr-refinalize-tables <out_dir> --readings-dir <dir> [--apply]

Applies strict bidirectional two-reader consensus (OCRia-1, LightOnOCR-2, Qwen3-VL,
Gemini, and/or the existing shipped page reading) ONLY to pages that shipped with
withheld or unverified tables, without re-OCRing clean pages.

Safety invariants (fail closed):
  * DRY-RUN BY DEFAULT: without ``--apply``, verifies and reports counts without
    writing any file.
  * Live bidirectional verification: every candidate reading is re-checked in code
    for truncation (``finish_reason == "length"``), unclosed markup, checksum match,
    and 100% bidirectional numeric agreement (``compare_readings`` in both directions)
    before anything is accepted. Single-model readings are never accepted.
  * Chart-table hallucination guard: when OCRia-1 emits extra synthetic chart tables
    on a chart/figure page while an independent partner emits only the real tables,
    the non-hallucinating partner's text ships (never OCRia-1's extra chart tables).
  * Zero silent loss of non-table defects: non-table verdict clauses (``figure_text``,
    ``chart_region``, ``text_layer_words``, ``native_glyphs``, etc.) and chart/figure
    image links are preserved verbatim through ``core.manifest.apply_verdict_marks``.
  * Crash-safe atomic write order: validates fragments, document ``.md``, and
    ``manifest.json`` before writing a single byte; writes fragments, document ``.md``,
    cache + manifest, ``audit_log.json``, ``tables_trust.json``, provenance log,
    sidecars (commit point), then ``metadata.json`` table counts and status.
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
    PAGE_UNCHECKED_MARK_RE,
    UNACCEPTED_OUTPUT_MARK_RE,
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
    _extract_markdown_table_blocks,
    _has_unclosed_markup,
    _unfenced_if_closed,
    normalize_html_table_for_comparison,
)
from socr.tables.second_reader import Agreement, compare_readings

LOG_NAME = "refinalized_tables.json"
TOOL = "socr-refinalize-tables"

#: Subdirectory names searched under ``--readings-dir`` for independent readers.
READER_SUBDIRS: dict[str, str] = {
    "ocria": "out_ocria",
    "lighton": "out_lighton",
    "qwen3vl": "out_qwen3vl",
    "gemini": "out_gemini",
}

#: Verdict checks settled by two independent vision readers agreeing bidirectionally
#: on the page's tables. Every OTHER check (``figure_text``, ``chart_region``,
#: ``text_layer_words``, ``native_glyphs``, etc.) is preserved untouched.
_TABLE_VERIFIED_CHECKS: frozenset[Check] = frozenset(
    {
        Check.SOURCE_EVIDENCE,
        Check.TABLE_STRUCTURE,
        Check.NATIVE_TABLE_VERIFIER,
        Check.TABLE_LABEL,
        Check.READING_DISPUTE,
        Check.TEXT_LAYER_NUMBERS,
        Check.TEXT_LAYER_DROPS,
        Check.PRIOR_OCR_LAYER,
        Check.PAGE_JUDGE,
        Check.UNKNOWN_CHECK,
    }
)

_IMAGE_REF_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_FURNITURE_WRAPPER_RE = re.compile(
    r"</?(?:page_header|page_footer|page_number|watermark)(?:\s[^>]*)?>",
    re.IGNORECASE,
)
_FAILED_TABLE_IMG_RE = re.compile(r"figures/failed_table_p\d+\.png$", re.IGNORECASE)
_GENERIC_VLM_IMAGE_ALTS: frozenset[str] = frozenset(
    {"", "image", "img", "figure", "chart", "picture", "photo"}
)


@dataclass(frozen=True)
class VerifiedTableMatch:
    """Result of live bidirectional verification between two independent readings."""

    tier: str
    winner_source: str
    winner_pair: str
    reader_a_model: str
    reader_b_model: str
    body_markdown: str
    keep_existing_body: bool = False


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


def _valid_reading(
    rec: dict | None,
    *,
    expected_checksum: str,
    expected_doc: str,
    expected_page: int,
) -> tuple[bool, str, str, str]:
    """Validate one reading JSON record. Returns ``(ok, raw_text, norm_tables, model)``.

    Fails closed unless the reading carries a non-empty ``input_checksum`` matching
    *expected_checksum*, names *expected_doc* and *expected_page*, was not cut off
    (``finish_reason == "length"``), and has closed markup with non-empty normalized text.
    """
    if not isinstance(rec, dict):
        return False, "", "", ""
    rec_chk = str(rec.get("input_checksum") or "").strip()
    if not expected_checksum or rec_chk != expected_checksum:
        return False, "", "", ""
    rec_doc = str(rec.get("doc") or "").strip()
    if rec_doc != expected_doc:
        return False, "", "", ""
    raw_page = rec.get("page") if rec.get("page") is not None else rec.get("page_num")
    if isinstance(raw_page, bool) or raw_page is None:
        return False, "", "", ""
    try:
        if int(raw_page) != expected_page:
            return False, "", "", ""
    except (TypeError, ValueError):
        return False, "", "", ""
    if rec.get("finish_reason") == "length":
        return False, "", "", ""
    raw = rec.get("text")
    if not isinstance(raw, str) or not raw.strip():
        return False, "", "", ""
    if _has_unclosed_markup(raw):
        return False, "", "", ""
    norm = normalize_html_table_for_comparison(raw)
    if not norm.strip():
        return False, "", "", ""
    model = str(rec.get("model") or "").strip()
    return True, raw, norm, model


def _bi_agree(norm_a: str, norm_b: str) -> bool:
    if not norm_a.strip() or not norm_b.strip():
        return False
    return (
        compare_readings(norm_a, norm_b, chart_picture=False).outcome is Agreement.AGREE
        and compare_readings(norm_b, norm_a, chart_picture=False).outcome is Agreement.AGREE
    )


def _subset_tables_match(superset_norm: str, subset_norm: str) -> bool:
    """True when *superset_norm* has strictly more table blocks than *subset_norm* and
    EVERY block in *subset_norm* matches a distinct block in *superset_norm* bidirectionally."""
    sup = _extract_markdown_table_blocks(superset_norm)
    sub = _extract_markdown_table_blocks(subset_norm)
    if not sub or len(sup) <= len(sub):
        return False
    used: set[int] = set()
    for sb in sub:
        found = False
        for i, sp in enumerate(sup):
            if i in used:
                continue
            if _bi_agree(sp, sb):
                used.add(i)
                found = True
                break
        if not found:
            return False
    return True


def _strip_synthetic_vlm_images(text: str) -> str:
    """Remove dead placeholder image links emitted by VLM readers (e.g. ``![image](image_1.png)``,
    ``![chart: ...](image)``, ``https://i.imgur.com/placeholder.png``).

    Preserves any real ``figures/...`` path untouched, and converts descriptive alt text
    (e.g. ``chart: Real GDP``) to a plain ``[chart: Real GDP]`` note so no label is lost.
    """

    def _replace(match: re.Match[str]) -> str:
        alt = match.group(1).strip()
        target = match.group(2).strip()
        if target.startswith("figures/"):
            return match.group(0)
        if alt.lower() in _GENERIC_VLM_IMAGE_ALTS:
            return ""
        return f"[{alt}]"

    return _IMAGE_REF_RE.sub(_replace, text)


def _clean_reading_for_ship(raw_text: str) -> str:
    """Unfence, unwrap custom furniture tags (preserving inner text), strip synthetic VLM
    image placeholders, and convert HTML tables."""
    unfenced, open_fence = _unfenced_if_closed(raw_text)
    body = raw_text if open_fence else unfenced
    body = _FURNITURE_WRAPPER_RE.sub("", body)
    body = _strip_synthetic_vlm_images(body)
    converted = convert_html_tables(body)
    converted = re.sub(r"\n{3,}", "\n\n", converted).strip()
    return converted


def _strip_table_marks_from_existing(text: str, page_num: int) -> str:
    """Strip ONLY leading table-related mark lines from an existing shipped page body,
    leaving prose, tables, figures, and any non-table marks intact."""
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
                # Non-table canonical mark: keep it (apply_verdict_marks deduplicates).
                out.append(line)
                continue
            if (
                UNVERIFIED_TABLE_MARK_RE.match(stripped)
                or DISPUTED_TABLE_MARK_RE.match(stripped)
                or PAGE_UNCHECKED_MARK_RE.match(stripped)
                or UNACCEPTED_OUTPUT_MARK_RE.match(stripped)
            ):
                continue
            in_leading = False
        # Also remove inline per-table unverified/disputed callout lines immediately above tables.
        if UNVERIFIED_TABLE_MARK_RE.match(stripped) or DISPUTED_TABLE_MARK_RE.match(stripped):
            continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _preserve_figure_links(
    new_body: str,
    old_text: str,
    sidecar: dict,
    *,
    keep_failed_table_image: bool,
) -> str:
    """Preserve existing non-table figure image links so recovering tables never drops charts."""
    page_num = sidecar.get("page_num", "")
    existing_targets = {m.group(2).strip() for m in _IMAGE_REF_RE.finditer(new_body)}
    to_append: list[str] = []

    for match in _IMAGE_REF_RE.finditer(old_text):
        full_md = match.group(0)
        target = match.group(2).strip()
        if target in existing_targets:
            continue
        if _FAILED_TABLE_IMG_RE.search(target):
            if not keep_failed_table_image:
                continue
            # Table is now verified; relabel the kept full-page chart reference cleanly.
            full_md = f"![Page {page_num} image]({target})"
        existing_targets.add(target)
        to_append.append(full_md)

    for ref in sidecar.get("figure_refs") or []:
        if not isinstance(ref, dict):
            continue
        rel = str(ref.get("path") or ref.get("rel_path") or "").strip()
        if not rel or rel in existing_targets:
            continue
        if _FAILED_TABLE_IMG_RE.search(rel):
            if not keep_failed_table_image:
                continue
            caption = f"Page {page_num} image"
        else:
            caption = str(ref.get("caption") or f"Figure on page {page_num}").strip()
        existing_targets.add(rel)
        to_append.append(f"![{caption}]({rel})")

    if not to_append:
        return new_body
    return new_body.rstrip() + "\n\n" + "\n\n".join(to_append)


def _sidecar_has_chart_or_figure(sidecar: dict) -> bool:
    if sidecar.get("figure_refs"):
        return True
    return any("chart" in str(e.get("kind") or "") for e in (sidecar.get("audit_events") or []))


def _load_reader_json(
    readings_dir: Path, reader_key: str, doc_name: str, page_num: int
) -> dict | None:
    subdir = readings_dir / READER_SUBDIRS[reader_key]
    for candidate in (
        subdir / f"{doc_name}__p{page_num:05d}.json",
        subdir / doc_name / f"{page_num:05d}.json",
    ):
        if candidate.is_file():
            try:
                return _read_json(candidate)
            except (OSError, ValueError):
                return None
    return None


def _existing_eligible_with(existing_engine: str, reader_key: str) -> bool:
    """True only when *existing_engine* is a vision engine independent of *reader_key*.

    Rejects non-vision PDF text-layer engines (``native``) and same-family pairings
    (e.g. ``qwen`` with ``qwen3vl``, ``gemini`` with ``gemini``).
    """
    eng = existing_engine.strip().lower()
    if not eng or eng in {"native", "pdf", "existing", "unknown"}:
        return False
    family_tokens = {
        "qwen3vl": "qwen",
        "gemini": "gemini",
        "ocria": "ocria",
        "lighton": "lighton",
    }
    tok = family_tokens.get(reader_key)
    return not (tok and tok in eng)


def verify_page_from_readings(
    doc_name: str,
    page_num: int,
    sidecar: dict,
    *,
    bucket: str,
    checksum: str,
    readings_dir: Path,
) -> VerifiedTableMatch | None:
    """Run live bidirectional verification across available independent readers for one page."""
    loaded: dict[str, tuple[str, str, str]] = {}
    for key in ("ocria", "lighton", "qwen3vl", "gemini"):
        rec = _load_reader_json(readings_dir, key, doc_name, page_num)
        ok, raw, norm, model = _valid_reading(
            rec,
            expected_checksum=checksum,
            expected_doc=doc_name,
            expected_page=page_num,
        )
        if ok:
            loaded[key] = (raw, norm, model or key)

    has_chart_or_fig = _sidecar_has_chart_or_figure(sidecar)
    has_non_resolvable_distrust = any(
        e.get("kind") in NON_RESOLVABLE_DISTRUST_KINDS for e in (sidecar.get("audit_events") or [])
    )
    old_text = str((sidecar.get("winning_output") or {}).get("text") or "")
    # Pages carrying row-binding / non-resolvable distrust must be replaced by two
    # independent external vision readers, never cleared by matching the old text.
    existing_norm = (
        normalize_html_table_for_comparison(old_text)
        if (
            bucket == "unverified"
            and not has_non_resolvable_distrust
            and old_text.strip()
            and not carries_withheld_marker(old_text)
        )
        else ""
    )
    existing_model = str((sidecar.get("winning_output") or {}).get("engine") or "existing")

    # 1. Strict OCRia-1 + LightOnOCR-2 ($0)
    if "ocria" in loaded and "lighton" in loaded:
        raw_a, na, ma = loaded["ocria"]
        raw_b, nb, mb = loaded["lighton"]
        if _bi_agree(na, nb):
            return VerifiedTableMatch(
                tier="1_strict_ab",
                winner_source="ocria",
                winner_pair="ocria+lighton",
                reader_a_model=ma,
                reader_b_model=mb,
                body_markdown=_clean_reading_for_ship(raw_a),
            )
        # 2. OCRia-1 emitted extra synthetic chart tables on a confirmed chart/figure page;
        #    ship LightOnOCR-2's non-hallucinating reading whose tables match OCRia-1 100%!
        if has_chart_or_fig and _subset_tables_match(na, nb):
            return VerifiedTableMatch(
                tier="2_ocria_extra_chart_stripped",
                winner_source="lighton",
                winner_pair="ocria+lighton",
                reader_a_model=mb,
                reader_b_model=ma,
                body_markdown=_clean_reading_for_ship(raw_b),
            )

    # 3. Free 3rd reader Qwen3-VL-30B consensus ($0)
    if "qwen3vl" in loaded:
        raw_c, nc, mc = loaded["qwen3vl"]
        if "ocria" in loaded:
            raw_a, na, ma = loaded["ocria"]
            if _bi_agree(na, nc):
                return VerifiedTableMatch(
                    tier="3a_ocria_qwen3vl_agree",
                    winner_source="ocria",
                    winner_pair="ocria+qwen3vl",
                    reader_a_model=ma,
                    reader_b_model=mc,
                    body_markdown=_clean_reading_for_ship(raw_a),
                )
            if has_chart_or_fig and _subset_tables_match(na, nc):
                return VerifiedTableMatch(
                    tier="3c_ocria_qwen3vl_chart_stripped",
                    winner_source="qwen3vl",
                    winner_pair="ocria+qwen3vl",
                    reader_a_model=mc,
                    reader_b_model=ma,
                    body_markdown=_clean_reading_for_ship(raw_c),
                )
        if "lighton" in loaded:
            _raw_b, nb, mb = loaded["lighton"]
            if _bi_agree(nb, nc):
                return VerifiedTableMatch(
                    tier="3b_lighton_qwen3vl_agree",
                    winner_source="qwen3vl",
                    winner_pair="lighton+qwen3vl",
                    reader_a_model=mc,
                    reader_b_model=mb,
                    body_markdown=_clean_reading_for_ship(raw_c),
                )
        if (
            existing_norm
            and _existing_eligible_with(existing_model, "qwen3vl")
            and _bi_agree(nc, existing_norm)
        ):
            return VerifiedTableMatch(
                tier="3d_existing_qwen3vl_agree",
                winner_source="existing",
                winner_pair="existing+qwen3vl",
                reader_a_model=existing_model,
                reader_b_model=mc,
                body_markdown=_strip_table_marks_from_existing(old_text, page_num),
                keep_existing_body=True,
            )

    # 4. Existing unverified page agrees with OCRia-1 or LightOnOCR-2 ($0)
    if existing_norm:
        for key in ("ocria", "lighton"):
            if key in loaded and _existing_eligible_with(existing_model, key):
                _rk, nk, mk = loaded[key]
                if _bi_agree(nk, existing_norm):
                    return VerifiedTableMatch(
                        tier="4_existing_agrees",
                        winner_source="existing",
                        winner_pair=f"existing+{key}",
                        reader_a_model=existing_model,
                        reader_b_model=mk,
                        body_markdown=_strip_table_marks_from_existing(old_text, page_num),
                        keep_existing_body=True,
                    )

    # 5. Gemini 4 Hydrogen LOW paired with an independent reader (2-of-4 consensus)
    if "gemini" in loaded:
        raw_g, ng, mg = loaded["gemini"]
        if "ocria" in loaded:
            raw_a, na, ma = loaded["ocria"]
            if _bi_agree(ng, na):
                return VerifiedTableMatch(
                    tier="5a_gemini_ocria_agree",
                    winner_source="gemini",
                    winner_pair="gemini+ocria",
                    reader_a_model=mg,
                    reader_b_model=ma,
                    body_markdown=_clean_reading_for_ship(raw_g),
                )
        if "lighton" in loaded:
            _raw_b, nb, mb = loaded["lighton"]
            if _bi_agree(ng, nb):
                return VerifiedTableMatch(
                    tier="5b_gemini_lighton_agree",
                    winner_source="gemini",
                    winner_pair="gemini+lighton",
                    reader_a_model=mg,
                    reader_b_model=mb,
                    body_markdown=_clean_reading_for_ship(raw_g),
                )
        if "qwen3vl" in loaded:
            _raw_c, nc, mc = loaded["qwen3vl"]
            if _bi_agree(ng, nc):
                return VerifiedTableMatch(
                    tier="5c_gemini_qwen3vl_agree",
                    winner_source="gemini",
                    winner_pair="gemini+qwen3vl",
                    reader_a_model=mg,
                    reader_b_model=mc,
                    body_markdown=_clean_reading_for_ship(raw_g),
                )
        if "ocria" in loaded:
            _raw_a, na, ma = loaded["ocria"]
            if has_chart_or_fig and _subset_tables_match(na, ng):
                return VerifiedTableMatch(
                    tier="5d_gemini_matches_ocria_real_tables",
                    winner_source="gemini",
                    winner_pair="gemini+ocria",
                    reader_a_model=mg,
                    reader_b_model=ma,
                    body_markdown=_clean_reading_for_ship(raw_g),
                )
        if (
            existing_norm
            and _existing_eligible_with(existing_model, "gemini")
            and _bi_agree(ng, existing_norm)
        ):
            return VerifiedTableMatch(
                tier="5e_gemini_existing_agree",
                winner_source="existing",
                winner_pair="gemini+existing",
                reader_a_model=existing_model,
                reader_b_model=mg,
                body_markdown=_strip_table_marks_from_existing(old_text, page_num),
                keep_existing_body=True,
            )

    return None


def selects(sidecar: dict, trust_reasons: list[str]) -> str | None:
    """Return ``"withheld"`` or ``"unverified"`` when *sidecar* is eligible for two-reader
    table recovery, or ``None`` when already clean or already refinalized."""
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
    if (tc.withheld or 0) > 0:
        return "withheld"
    if (tc.unverified_text or 0) > 0:
        return "unverified"
    return None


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


def _rebuild_page(
    sidecar: dict,
    match: VerifiedTableMatch,
    *,
    bucket: str,
) -> tuple[dict, str, dict]:
    """Produce ``(new_sidecar, new_text, audit_event_dict)`` through ``apply_verdict_marks``."""
    from socr.core.manifest import apply_verdict_marks
    from socr.core.result import FailureMode, PageOutput, PageStatus
    from socr.core.state import PageState
    from socr.core.verdict import PageVerdict, published_audit_passed

    page_num = int(sidecar["page_num"])
    old_win = sidecar.get("winning_output") or {}
    old_text = str(old_win.get("text") or "")

    surviving = _surviving_non_table_clauses(sidecar)
    keep_failed_img = any(c.check in (Check.FIGURE_TEXT, Check.CHART_REGION) for c in surviving)
    body = match.body_markdown
    if not match.keep_existing_body:
        body = _preserve_figure_links(
            body, old_text, sidecar, keep_failed_table_image=keep_failed_img
        )

    engine_name = (
        str(old_win.get("engine") or "ocria") if match.keep_existing_body else match.winner_source
    )
    base_output = (
        PageOutput.from_dict(old_win)
        if isinstance(old_win, dict) and old_win
        else PageOutput(page_num=page_num, text=body)
    )
    candidate = replace(
        base_output,
        page_num=page_num,
        text=body,
        status=PageStatus.SUCCESS,
        engine=engine_name,
        failure_mode=FailureMode.NONE,
        audit_passed=True,
        table_disputed="",
        table_unverifiable="",
        table_disputed_values=(),
        table_label_unverified="",
    )
    dummy_state = PageState(page_num=page_num)
    if sidecar.get("unshipped_figure_kind"):
        dummy_state.unshipped_figure_kind = str(sidecar["unshipped_figure_kind"])

    published_verdict = PageVerdict(page_num=page_num, clauses=surviving)
    final_output, final_verdict = apply_verdict_marks(
        candidate,
        dummy_state,
        page_num,
        published=published_verdict,
    )
    verdict_dict = final_verdict.to_dict()
    pub_passed = published_audit_passed(
        final_output.status.value,
        final_output.audit_passed,
        verdict_dict,
    )
    final_output.audit_passed = pub_passed

    event_dict = {
        "page_num": page_num,
        "kind": TABLE_TWO_READER_VERIFIED_KIND,
        "engine": engine_name,
        "detail": (
            f"table(s) verified via bidirectional two-reader consensus "
            f"({match.winner_pair}: {match.reader_a_model} + {match.reader_b_model}, "
            f"tier={match.tier}, prior={bucket})"
        ),
        "data": {
            "tier": match.tier,
            "winner_pair": match.winner_pair,
            "winner_source": match.winner_source,
            "two_vision_readers": not match.keep_existing_body,
            "reader_a_model": match.reader_a_model,
            "reader_b_model": match.reader_b_model,
            "prior_bucket": bucket,
        },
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
    new_sidecar["table_ladder_disposition"] = "accepted"
    new_sidecar["table_ladder_incomplete"] = False
    new_sidecar["native_table_unverifiable"] = False
    new_sidecar["native_table_structure_failed"] = False
    new_sidecar["scanned_table_evidence_failed"] = False
    new_sidecar["disposition"] = {
        "ending": "model_output",
        "primary_reason": "two_reader_table_verified",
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


def _write_audit_and_trust(
    doc_dir: Path,
    meta: dict,
    verified_events: list[dict],
):
    """Update ``audit_log.json`` and ``tables_trust.json`` idempotently (writes only on change)."""
    audit_path = doc_dir / "audit_log.json"
    pdf_filename = Path(str(meta.get("key") or doc_dir.name)).name
    had_audit = audit_path.is_file()
    old_audit: dict[str, Any] = (
        _read_json(audit_path)
        if had_audit
        else {"pdf_filename": pdf_filename, "event_count": 0, "counts": {}, "events": []}
    )
    events: list[dict[str, Any]] = list(old_audit.get("events") or [])
    verified_pages = {int(e["page_num"]) for e in verified_events}
    events = [
        e
        for e in events
        if not (
            e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
            and int(e.get("page_num") or 0) in verified_pages
        )
    ]
    events.extend(verified_events)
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
    trust = build_tables_trust(pdf_filename, event_objs)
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
    all_clean = bool(all_sidecars) and all(
        sc.get("terminal") is True
        and sc.get("status") == "success"
        and sc.get("audit_passed") is True
        for sc in all_sidecars
    )
    new_trust_note = trust_note(trust)

    def _update_meta_record(record: dict) -> bool:
        changed = False
        err_parts = [
            part.strip()
            for part in str(record.get("error") or "").split("; ")
            if part.strip() and not part.strip().startswith(TRUST_NOTE_PREFIX)
        ]
        if new_trust_note:
            err_parts.append(new_trust_note)
        if all_clean and not trust.untrusted_pages:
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
    checksum = str(meta.get("checksum") or "")
    trust_path = doc_dir / "tables_trust.json"
    trust_pages: dict[int, list[str]] = {}
    if trust_path.is_file():
        for k, v in (_read_json(trust_path).get("pages") or {}).items():
            trust_pages[int(k)] = list((v or {}).get("reasons") or [])

    sidecar_paths = page_sidecar_paths(pages_dir, "[0-9]*.json")
    doc_md = md_paths[0].read_text(encoding="utf-8")
    results: list[PageRecoveryResult] = []
    planned: list[
        tuple[Path, str, dict, dict, dict]
    ] = []  # (sc_path, new_text, new_sc, ev, log_rec)

    for sc_path in sidecar_paths:
        sidecar = _read_json(sc_path)
        page_num = int(sidecar.get("page_num") or int(sc_path.stem))
        bucket = selects(sidecar, trust_pages.get(page_num, []))
        if bucket is None:
            continue

        page_checksum = str(sidecar.get("input_checksum") or checksum)
        match = verify_page_from_readings(
            doc_dir.name,
            page_num,
            sidecar,
            bucket=bucket,
            checksum=page_checksum,
            readings_dir=readings_dir,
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

        new_sidecar, new_text, event_dict = _rebuild_page(sidecar, match, bucket=bucket)
        old_text = str((sidecar.get("winning_output") or {}).get("text") or "")
        frag_path = sc_path.with_suffix(".md")
        old_frag = frag_path.read_text(encoding="utf-8")
        if old_frag not in (old_text, new_text):
            raise RuntimeError(f"{frag_path}: fragment does not match sidecar text")
        doc_md = _swap_page_in_doc_md(doc_md, page_num, old_text, new_text, md_paths[0])

        log_rec = {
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
            )
        )

    if not apply:
        return results

    if not planned:
        # Crash recovery: if a prior run committed sidecars and crashed before updating
        # audit_log / tables_trust / metadata, reconcile them idempotently here.
        committed_events = _sidecar_verified_events(sidecar_paths)
        if committed_events:
            trust = _write_audit_and_trust(doc_dir, meta, committed_events)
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
        from socr.core.result import PageOutput

        store = BlobStore(doc_dir / "cache")
        for _sc_path, _new_text, new_sc, _ev, _lr in planned:
            entry = manifest["entries"][str(new_sc["page_num"])]
            entry["blob_ref"] = store.put_page(PageOutput.from_dict(new_sc["winning_output"]))
        _write_json(manifest_path, manifest)

    trust = _write_audit_and_trust(doc_dir, meta, [ev for _p, _t, _sc, ev, _lr in planned])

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
        help="Directory holding out_ocria/, out_lighton/, optional out_qwen3vl/, out_gemini/",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write verified tables back into out_dir (default: dry-run)",
    )
    args = parser.parse_args(argv)

    counts: Counter = Counter()
    transitions: Counter = Counter()
    skipped: Counter = Counter()
    failed: list[tuple[Path, str]] = []

    for doc_dir in _iter_doc_dirs(args.out_dir):
        try:
            res = refinalize_document(doc_dir, args.readings_dir, apply=args.apply, skipped=skipped)
        except Exception as exc:  # noqa: BLE001
            failed.append((doc_dir, f"{type(exc).__name__}: {exc}"))
            continue
        for r in res:
            counts[(r.bucket, r.outcome, r.tier)] += 1
            if r.outcome == "verified":
                transitions[(r.before_status, r.after_status)] += 1

    mode = "APPLIED" if args.apply else "DRY-RUN"
    print(f"=== {TOOL} ({mode}) ===")
    for (bucket, outcome, tier), n in sorted(counts.items()):
        print(f"  {n:6d}  [{bucket:10s}] {outcome:10s}  {tier}")
    verified_n = sum(n for (_b, o, _t), n in counts.items() if o == "verified")
    unresolved_n = sum(n for (_b, o, _t), n in counts.items() if o == "unresolved")
    print(f"Total verified: {verified_n}, unresolved: {unresolved_n}")
    for (before, after), n in sorted(transitions.items()):
        print(f"  status {before} -> {after}: {n}")
    for reason, n in sorted(skipped.items()):
        print(f"  skipped ({reason}): {n}")
    for doc_dir, why in failed:
        print(f"FAILED {doc_dir}: {why}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
