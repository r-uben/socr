"""Offline two-reader recovery refinalizer for ``native_coverage=FAIL`` / ``text_ink_unread`` pages.

    socr-refinalize-ncfail <out_dir> --readings-dir <dir> [--apply]

Replaces pages whose native text layer failed coverage (e.g. rasterized tables pasted as bitmaps
with broken/severed native prose) using strict consensus between two independent vision readers
(``OCRia-1`` + ``LightOnOCR-2``), without re-OCRing clean pages.

Safety invariants (fail closed):
  * DRY-RUN BY DEFAULT: without ``--apply``, verifies and reports counts without writing a byte.
  * Strict identity & independence: every reading must carry a non-empty ``input_checksum``
    matching the page/document, match ``doc`` and ``page``, come from two distinct model families,
    not be truncated (``finish_reason == "length"``), and have closed markup.
  * Strict two-reader consensus:
    - Equal parsed table count (blocks multi-panel charts where one reader hallucinates tables).
    - Strict bidirectional table agreement when tables are present.
    - Zero uncorroborated or dropped prose numbers (allowing only numbers stripped inside
      ``<page_header>`` / ``<page_footer>`` tags).
    - High prose word overlap (``MIN_PROSE_JACCARD_WITH_TABLE`` / ``MIN_PROSE_JACCARD_PROSE_ONLY``).
  * Preserves unrelated verdict clauses & banners: clears only ``native_coverage``; never restamps
    ``success`` when any other ``FAIL`` or ``UNKNOWN`` verdict clause remains.
  * ``--native-only`` runs are skipped untouched.
  * Crash-safe atomic write order: validates fragments and document ``.md`` before writing; writes
    fragments -> doc ``.md`` -> cache + manifest -> ``audit_log.json`` -> provenance log ->
    sidecars (commit point) -> ``metadata.json`` + root index.
  * Idempotent: pages already carrying ``native_coverage_two_reader_verified`` are skipped.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from socr.core.cache import BlobStore
from socr.core.marks import Check, CheckResult, parse_canonical_mark
from socr.core.page_files import (
    page_blob_key,
    page_sidecar_paths,
    socr_source_digest,
    socr_version,
)
from socr.core.result import PageOutput
from socr.refinalize import read_json, recount_tables, write_json, write_text
from socr.refinalize.tables import (
    _WORD_RE,
    _bi_agree,
    _clean_reading_for_ship,
    _extract_non_table_text,
    _is_native_only_document,
    _iter_doc_dirs,
    _load_reader_json,
    _models_independent,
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

_HEADER_TAG_RE = re.compile(r"<page_(?:header|footer)>(.*?)</page_(?:header|footer)>", re.S | re.I)


@dataclass(frozen=True)
class NcfailPageResult:
    """Outcome for one eligible ``native_coverage=FAIL`` page."""

    doc: str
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
    if sidecar.get("failure_mode") == "text_ink_unread":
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
    if not model or rec.get("finish_reason") == "length":
        return False, "", "", ""
    raw = rec.get("text")
    if not isinstance(raw, str) or not raw.strip() or has_unclosed_markup(raw):
        return False, "", "", ""
    norm = normalize_html_table_for_comparison(raw)
    return True, raw, norm, model


def verify_ncfail_page(
    doc_name: str,
    page_num: int,
    checksum: str,
    readings_dir: Path,
    *,
    rel_doc: str = "",
) -> dict[str, Any] | None:
    """Verify two independent vision readings (``ocria`` + ``lighton``) for a full page.

    Returns the verified replacement payload dict, or ``None`` (fail closed) on any missing
    reading, model-family collision, table-count mismatch, table cell disagreement, prose number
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

    body_o = _strip_synthetic_vlm_images(_clean_reading_for_ship(raw_o)).strip()
    body_l = _strip_synthetic_vlm_images(_clean_reading_for_ship(raw_l)).strip()
    if not body_o or not body_l:
        return None

    prose_o = _extract_non_table_text(body_o, page_num)
    prose_l = _extract_non_table_text(body_l, page_num)
    hdr_text = " ".join(_HEADER_TAG_RE.findall(unfenced_if_closed(raw_o)[0]))
    nums_o = Counter(row_numbers(prose_o))
    nums_o_with_hdr = Counter(row_numbers(f"{prose_o}\n{hdr_text}"))
    nums_l = Counter(row_numbers(prose_l))

    # 1. Zero uncorroborated prose numbers in shipped OCRia body.
    for num, cnt in nums_o.items():
        if nums_l.get(num, 0) < cnt:
            return None
    # 2. Zero dropped prose numbers from LightOn (allowing stripped running header/footer tags).
    for num, cnt in nums_l.items():
        if nums_o_with_hdr.get(num, 0) < cnt:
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


def _rebuild_sidecar(sc: dict, match: dict[str, Any]) -> tuple[dict, str, dict]:
    pn = int(sc["page_num"])
    old_clauses = list((sc.get("verdict") or {}).get("clauses") or [])
    kept_clauses = [
        c
        for c in old_clauses
        if not (isinstance(c, dict) and c.get("check") == Check.NATIVE_COVERAGE.value)
    ]

    old_text = str((sc.get("winning_output") or {}).get("text") or "")
    kept_banners: list[str] = []
    for ln in old_text.splitlines():
        s = ln.strip()
        if not s.startswith(">"):
            continue
        if "native_coverage=" in s:
            continue
        if parse_canonical_mark(s, pn) is not None or s.startswith("> [page "):
            kept_banners.append(s)

    body = match["body"]
    new_text = ("\n\n".join(kept_banners) + "\n\n" + body) if kept_banners else body

    still_bad = any(
        isinstance(c, dict)
        and c.get("result") in (CheckResult.FAIL.value, CheckResult.UNKNOWN.value)
        for c in kept_clauses
    )
    new_status = str(sc.get("status") or "warning") if still_bad else "success"
    new_fm = str(sc.get("failure_mode") or "") if still_bad else "none"
    if new_fm == "text_ink_unread" and not still_bad:
        new_fm = "none"

    new_sc = dict(sc)
    new_sc["status"] = new_status
    new_sc["failure_mode"] = new_fm
    new_sc["audit_passed"] = not still_bad
    new_sc["engine"] = "ocria+lighton"
    new_sc["text_coverage"] = "verified_two_reader"
    new_sc["verdict"] = {"page_num": pn, "clauses": kept_clauses}

    new_checks = []
    for ch in sc.get("checks") or []:
        ch_d = dict(ch)
        if ch_d.get("check") == Check.NATIVE_COVERAGE.value:
            ch_d["result"] = CheckResult.PASS.value
            ch_d["reason"] = "two independent vision readers verified full page"
        new_checks.append(ch_d)
    new_sc["checks"] = new_checks

    new_win = dict(sc["winning_output"])
    new_win["text"] = new_text
    new_win["status"] = new_status
    new_win["failure_mode"] = new_fm
    new_win["engine"] = "ocria+lighton"
    new_win["provider_model"] = match["reader_a_model"]
    new_win["audit_passed"] = not still_bad
    new_sc["winning_output"] = new_win
    new_sc["page_fingerprint"] = page_blob_key(new_win)
    new_sc["socr_version"] = socr_version()
    new_sc["socr_source_digest"] = socr_source_digest()

    ev = {
        "kind": NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND,
        "page": pn,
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
    evs = list(sc.get("audit_events") or [])
    evs.append(ev)
    new_sc["audit_events"] = evs
    return new_sc, new_text, ev


def _sync_metadata(
    doc_dir: Path,
    meta_path: Path,
    meta: dict,
    loaded: list[tuple[Path, dict]],
    overrides: dict[int, dict],
) -> None:
    all_scs = [overrides.get(int(sc.get("page_num") or int(p.stem)), sc) for p, sc in loaded]
    n_ok = sum(1 for s in all_scs if s.get("status") == "success")
    n_warn = sum(1 for s in all_scs if s.get("status") == "warning")
    n_err = sum(1 for s in all_scs if s.get("status") == "error")
    meta["pages_succeeded"] = n_ok
    meta["pages_warned"] = n_warn
    meta["pages_failed"] = n_err
    meta["status"] = "completed" if (n_warn == 0 and n_err == 0) else "partial"
    write_json(meta_path, meta)
    root_path = doc_dir.parent / "metadata.json"
    if root_path.is_file():
        root = read_json(root_path)
        entry = (root.get("files") or {}).get(meta.get("key"))
        if isinstance(entry, dict):
            entry["pages_succeeded"] = n_ok
            entry["pages_warned"] = n_warn
            entry["pages_failed"] = n_err
            entry["status"] = meta["status"]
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
        return []

    checksum = str(meta.get("checksum") or "")
    doc_md = md_paths[0].read_text(encoding="utf-8")
    results: list[NcfailPageResult] = []
    planned: list[tuple[Path, str, dict, dict]] = []

    for sp, sc in targets:
        pn = int(sc.get("page_num") or int(sp.stem))
        before_st = str(sc.get("status") or "")
        p_chk = str(sc.get("input_checksum") or checksum)
        match = verify_ncfail_page(doc_dir.name, pn, p_chk, readings_dir, rel_doc=rel_doc)
        if match is None:
            results.append(
                NcfailPageResult(
                    doc=doc_dir.name,
                    page_num=pn,
                    bucket="unresolved",
                    outcome="unresolved",
                    before_status=before_st,
                    after_status=before_st,
                )
            )
            continue

        old_text = str((sc.get("winning_output") or {}).get("text") or "")
        frag_path = sp.with_suffix(".md")
        if not frag_path.is_file() or frag_path.read_text(encoding="utf-8") != old_text:
            skipped["fragment does not match sidecar text"] += 1
            continue

        new_sc, new_text, ev = _rebuild_sidecar(sc, match)
        doc_md = _swap_page_in_doc_md(doc_md, pn, old_text, new_text, md_paths[0])
        planned.append((sp, new_text, new_sc, ev))
        results.append(
            NcfailPageResult(
                doc=doc_dir.name,
                page_num=pn,
                bucket=match["bucket"],
                outcome="verified",
                before_status=before_st,
                after_status=new_sc["status"],
            )
        )

    if not apply or not planned:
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
    # fragments -> doc.md -> cache+manifest -> audit_log -> provenance -> sidecars (commit) -> meta.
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
        evs.extend(ev for _sp, _nt, _nsc, ev in planned)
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
