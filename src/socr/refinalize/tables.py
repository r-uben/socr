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
import sys
from collections import Counter
from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from socr.core.page_files import page_sidecar_paths
from socr.core.result import PageOutput
from socr.core.tables_trust import (
    TABLE_TWO_READER_VERIFIED_KIND,
    TRUST_NOTE_PREFIX,
    build_tables_trust,
    trust_note,
)
from socr.refinalize import read_json as _read_json
from socr.refinalize import recount_tables as _recount_tables
from socr.refinalize import write_json as _write_json
from socr.refinalize import write_text as _write_text
from socr.refinalize.assets import _ASSET_SUBDIRS as _ASSET_SUBDIRS
from socr.refinalize.assets import _FAILED_TABLE_IMG_RE as _FAILED_TABLE_IMG_RE
from socr.refinalize.assets import _IMAGE_REF_RE as _IMAGE_REF_RE
from socr.refinalize.assets import _URI_SCHEME_RE as _URI_SCHEME_RE
from socr.refinalize.assets import _normalize_body_image_links as _normalize_body_image_links
from socr.refinalize.assets import _normalize_figure_target as _normalize_figure_target
from socr.refinalize.assets import _preserve_figure_links as _preserve_figure_links
from socr.refinalize.table_preservation import _AUTO_FIGURE_HEADER_RE as _AUTO_FIGURE_HEADER_RE
from socr.refinalize.table_preservation import _FURNITURE_BLOCK_RE as _FURNITURE_BLOCK_RE
from socr.refinalize.table_preservation import (
    _FURNITURE_CONTENT_DISQUALIFIER_RE as _FURNITURE_CONTENT_DISQUALIFIER_RE,
)
from socr.refinalize.table_preservation import (
    _FURNITURE_EDGE_LINE_COUNT as _FURNITURE_EDGE_LINE_COUNT,
)
from socr.refinalize.table_preservation import _FURNITURE_SLOT_RE as _FURNITURE_SLOT_RE
from socr.refinalize.table_preservation import _FURNITURE_TAG_RE as _FURNITURE_TAG_RE
from socr.refinalize.table_preservation import _HTML_TABLE_RE as _HTML_TABLE_RE
from socr.refinalize.table_preservation import _MATH_BLOCK_RE as _MATH_BLOCK_RE
from socr.refinalize.table_preservation import (
    _MIN_OTHER_PAGES_FOR_RUNNING_FURNITURE as _MIN_OTHER_PAGES_FOR_RUNNING_FURNITURE,
)
from socr.refinalize.table_preservation import _PAGE_NUMBER_BLOCK_RE as _PAGE_NUMBER_BLOCK_RE
from socr.refinalize.table_preservation import _SIMPLE_PAGE_NUM_RE as _SIMPLE_PAGE_NUM_RE
from socr.refinalize.table_preservation import _TABLE_VERIFIED_CHECKS as _TABLE_VERIFIED_CHECKS
from socr.refinalize.table_preservation import _WORD_RE as _WORD_RE
from socr.refinalize.table_preservation import _clean_reading_for_ship as _clean_reading_for_ship
from socr.refinalize.table_preservation import (
    _corroborates_non_table_content as _corroborates_non_table_content,
)
from socr.refinalize.table_preservation import _doc_running_furniture_pages
from socr.refinalize.table_preservation import _edge_lines as _edge_lines
from socr.refinalize.table_preservation import _extract_non_table_text as _extract_non_table_text
from socr.refinalize.table_preservation import _find_table_spans as _find_table_spans
from socr.refinalize.table_preservation import (
    _furniture_residue_skeleton as _furniture_residue_skeleton,
)
from socr.refinalize.table_preservation import (
    _is_socr_scaffolding_line as _is_socr_scaffolding_line,
)
from socr.refinalize.table_preservation import (
    _safe_stripped_furniture_text as _safe_stripped_furniture_text,
)
from socr.refinalize.table_preservation import (
    _splice_tables_into_existing as _splice_tables_into_existing,
)
from socr.refinalize.table_preservation import (
    _strip_synthetic_vlm_images as _strip_synthetic_vlm_images,
)
from socr.refinalize.table_preservation import (
    _strip_table_marks_from_existing as _strip_table_marks_from_existing,
)
from socr.refinalize.table_readers import _MODEL_FAMILY_MAP as _MODEL_FAMILY_MAP
from socr.refinalize.table_readers import _PURE_VISION_ENGINES as _PURE_VISION_ENGINES
from socr.refinalize.table_readers import _READER_FAMILIES as _READER_FAMILIES
from socr.refinalize.table_readers import READER_SUBDIRS as READER_SUBDIRS
from socr.refinalize.table_readers import VerifiedTableMatch as VerifiedTableMatch
from socr.refinalize.table_readers import _bi_agree as _bi_agree
from socr.refinalize.table_readers import _existing_vision_identity as _existing_vision_identity
from socr.refinalize.table_readers import _find_dissenting_readers as _find_dissenting_readers
from socr.refinalize.table_readers import (
    _has_competing_independent_pair as _has_competing_independent_pair,
)
from socr.refinalize.table_readers import _load_reader_json as _load_reader_json
from socr.refinalize.table_readers import _model_family as _model_family
from socr.refinalize.table_readers import _models_independent as _models_independent
from socr.refinalize.table_readers import _parse_reading_status as _parse_reading_status
from socr.refinalize.table_readers import verify_page_from_readings
from socr.refinalize.table_rebuild import _TABLE_FAILURE_MODES as _TABLE_FAILURE_MODES
from socr.refinalize.table_rebuild import _is_native_only_document, _rebuild_page, selects
from socr.refinalize.table_rebuild import _parse_failure_mode as _parse_failure_mode
from socr.refinalize.table_rebuild import _parse_page_status as _parse_page_status
from socr.refinalize.table_rebuild import _shipped_engine_name as _shipped_engine_name
from socr.refinalize.table_rebuild import (
    _surviving_non_table_clauses as _surviving_non_table_clauses,
)

LOG_NAME = "refinalized_tables.json"
TOOL = "socr-refinalize-tables"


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
) -> tuple[frozenset[int], frozenset[int], dict[int, bool]]:
    """Derive current ``(label_unverified_pages, ditto_unresolved_pages, row_corroborated_by_page)``
    from final sidecars.

    ``row_corroborated_by_page`` maps only pages whose sidecar carries a
    ``winning_output`` dict so pages with missing/unavailable sidecars fall
    back to chronological history rather than silently retiring distrust.
    """
    overrides = planned_overrides or {}
    label_pages: set[int] = set()
    ditto_pages: set[int] = set()
    row_corrob_by_page: dict[int, bool] = {}
    for p in sidecar_paths:
        raw_sc = _read_json(p)
        pn = int(raw_sc.get("page_num") or int(p.stem))
        sc = overrides.get(pn, raw_sc)
        win = sc.get("winning_output")
        if not isinstance(win, dict):
            continue
        if win.get("table_label_unverified"):
            label_pages.add(pn)
        if win.get("table_ditto_columns"):
            ditto_pages.add(pn)
        disp_reason = (sc.get("disposition") or {}).get("primary_reason")
        has_corrob = (
            win.get("table_corroboration") is not None
            and not win.get("table_floor_body")
            and disp_reason != "two_reader_table_verified"
        )
        # A dissenting two-reader rebuild that spliced replacement tables clears
        # stale ``table_corroboration`` from ``winning_output`` (different grid),
        # but the dissent itself resolves nothing -- leave it to chronological
        # history so the dissent distrust is not silently retired.
        if not has_corrob and disp_reason == "two_reader_table_verified_with_dissent":
            continue
        row_corrob_by_page[pn] = has_corrob
    return frozenset(label_pages), frozenset(ditto_pages), row_corrob_by_page


def _write_audit_and_trust(
    doc_dir: Path,
    meta: dict,
    verified_events: list[dict],
    *,
    label_unverified_pages: frozenset[int],
    ditto_unresolved_pages: frozenset[int],
    row_corroborated_pages: Mapping[int, bool] | frozenset[int] | None = None,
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
    # #1506: dedupe by (page_num, kind), not by page alone. Filtering every
    # incoming event by page dropped the qwen3vl distrust event whenever a
    # verified event for that page was already in audit_log.json.
    already_present = {(int(e.get("page_num") or 0), str(e.get("kind") or "")) for e in events}
    to_append: list[dict[str, Any]] = []
    seen = set(already_present)
    for e in verified_events:
        key = (int(e.get("page_num") or 0), str(e.get("kind") or ""))
        if key not in seen:
            seen.add(key)
            to_append.append(e)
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
        row_corroborated_pages=row_corroborated_pages,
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
    """Collect ``table_two_reader_verified`` + qwen distrust events committed in sidecars.

    Crash recovery reconciles audit_log from sidecars that were committed
    before the audit write, so the qwen distrust event must be recovered
    alongside the verified event (#1506).
    """
    from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND

    found: list[dict] = []
    for sc_path in sidecar_paths:
        sc = _read_json(sc_path)
        for ev in sc.get("audit_events") or []:
            if ev.get("kind") in (
                TABLE_TWO_READER_VERIFIED_KIND,
                QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
            ):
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
            lbl_pages, ditto_pages, row_corrob_pages = _live_sidecar_sets(sidecar_paths)
            trust = _write_audit_and_trust(
                doc_dir,
                meta,
                committed_events,
                label_unverified_pages=lbl_pages,
                ditto_unresolved_pages=ditto_pages,
                row_corroborated_pages=row_corrob_pages,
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

    from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND

    planned_events: list[dict[str, Any]] = []
    for _p, _t, new_sc, ev, _lr in planned:
        planned_events.append(ev)
        for extra_ev in new_sc.get("audit_events") or ():
            if (
                isinstance(extra_ev, dict)
                and extra_ev.get("kind") == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
            ):
                planned_events.append(extra_ev)

    planned_overrides = {int(new_sc["page_num"]): new_sc for _p, _t, new_sc, _ev, _lr in planned}
    lbl_pages, ditto_pages, row_corrob_pages = _live_sidecar_sets(sidecar_paths, planned_overrides)
    trust = _write_audit_and_trust(
        doc_dir,
        meta,
        planned_events,
        label_unverified_pages=lbl_pages,
        ditto_unresolved_pages=ditto_pages,
        row_corroborated_pages=row_corrob_pages,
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
