"""Tests for ``socr-refinalize-ncfail`` (two-reader recovery for ``native_coverage=FAIL`` pages).

Hermetic: no live provider or ollama. Pins fail-closed invariants (native partial-witness anchoring,
bounded header/footer exemptions, Jaccard gates per bucket, real figure-link preservation,
failure-mode allowlist & stale-flag cleanup, crash-safe write order & idempotent re-entry,
real ``UnifiedPipeline.process()`` resume behavior, and resume replay allowlist membership).
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from socr.core import text_coverage
from socr.core.audit_log import AuditEvent, RunAudit
from socr.core.config import EngineType, PipelineConfig
from socr.core.marks import Check, CheckResult, page_unchecked_clause_mark
from socr.core.providers import PROFILE_QWEN_LOCAL
from socr.core.refinalize_parity import pages_not_success_note
from socr.core.result import FailureMode
from socr.core.tables_trust import build_tables_trust, trust_note
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.refinalize import ncfail

_CHECKSUM = "sha256:abc123deadbeef"
_DOC = "fed-2003-greenbook"

_BROKEN_NATIVE = (
    "> [page 1 unchecked: native_coverage=FAIL; scope=page; "
    "reason=text-like ink on this page has no visible text layer over it]\n\n"
    "II-7\n\n"
    "Total industrial production edged up 0.1 percent in May.\n\n"
    "[page 1: uncovered text — see image]\n\n"
    "![Uncovered text page 1 region 1](figures/uncovered_text_p1_r1.png)"
)

_OCRIA_GOOD = (
    "```markdown\n"
    "<page_header><page_number>II-7</page_number></page_header>\n\n"
    "### LABOR PRODUCTIVITY\n"
    "<table><tr><th>Sector</th><th>2002</th><th>2003</th></tr>"
    "<tr><td>Total business</td><td>4.0</td><td>2.5</td></tr>"
    "<tr><td>Manufacturing</td><td>4.2</td><td>1.9</td></tr></table>\n\n"
    "Total industrial production edged up 0.1 percent in May, and manufacturing output rose.\n"
    "```"
)

_LIGHTON_GOOD = (
    "II-7\n\n"
    "## LABOR PRODUCTIVITY\n\n"
    "<table><thead><tr><th>Sector</th><th>2002</th><th>2003</th></tr></thead>"
    "<tbody><tr><td>Total business</td><td>4.0</td><td>2.5</td></tr>"
    "<tr><td>Manufacturing</td><td>4.2</td><td>1.9</td></tr></tbody></table>\n\n"
    "Total industrial production edged up 0.1 percent in May, and manufacturing output rose."
)

_PROSE_ONLY_NATIVE = (
    "> [page 1 unchecked: native_coverage=FAIL; scope=page; "
    "reason=text-like ink on this page has no visible text layer over it]\n\n"
    "II-7\n\n"
    "Total industrial production edged up 0.1 percent in May.\n\n"
    "[page 1: uncovered text — see image]\n\n"
    "![Uncovered text page 1 region 1](figures/uncovered_text_p1_r1.png)"
)

_PROSE_ONLY_TEXT = (
    "Total industrial production edged up 0.1 percent in May, reflecting stronger domestic "
    "orders across durable goods, machinery, chemicals, and semiconductors during the spring "
    "expansion across every Federal Reserve district."
)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _make_run(
    tmp_path: Path,
    *,
    body: str = _BROKEN_NATIVE,
    status: str = "warning",
    failure_mode: str = "text_ink_unread",
    include_coverage_clause: bool = True,
    extra_clauses: list[dict] | None = None,
    figure_refs: list[dict] | None = None,
    winning_extras: dict | None = None,
    sidecar_extras: dict | None = None,
    native_only: bool = False,
    frag_text: str | None = None,
    doc_md_text: str | None = None,
) -> tuple[Path, Path]:
    out = tmp_path / "out"
    doc_dir = out / _DOC
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True)

    clauses: list[dict] = []
    if include_coverage_clause:
        clauses.append(
            {
                "check": Check.NATIVE_COVERAGE.value,
                "result": CheckResult.FAIL.value,
                "scope": "page",
                "reason": "text-like ink on this page has no visible text layer over it",
            }
        )
    clauses.extend(extra_clauses or [])
    winning = {
        "page_num": 1,
        "text": body,
        "status": status,
        "failure_mode": failure_mode,
        "engine": "native",
        "audit_passed": False,
        **(winning_extras or {}),
    }
    sidecar: dict = {
        "page_num": 1,
        "status": status,
        "failure_mode": failure_mode,
        "audit_passed": False,
        "terminal": True,
        "engine": "native",
        "input_checksum": _CHECKSUM,
        "text_coverage": "flagged",
        "verdict": {"page_num": 1, "clauses": clauses},
        "checks": [
            {
                "check": Check.NATIVE_COVERAGE.value,
                "result": CheckResult.FAIL.value,
                "scope": "page",
                "reason": "text-like ink on this page has no visible text layer over it",
            }
        ],
        "winning_output": winning,
        "audit_events": [
            {"page_num": 1, "kind": "text_ink_unread_retained", "engine": "native", "detail": ""}
        ],
        **(sidecar_extras or {}),
    }
    if figure_refs is not None:
        sidecar["figure_refs"] = figure_refs
    (pages_dir / "00001.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (pages_dir / "00001.md").write_text(body if frag_text is None else frag_text, encoding="utf-8")
    (doc_dir / f"{_DOC}.md").write_text(
        f"## Page 1\n\n{body}\n" if doc_md_text is None else doc_md_text, encoding="utf-8"
    )
    (doc_dir / "manifest.json").write_text(
        json.dumps({"entries": {"1": {"blob_ref": "old"}}}, indent=2) + "\n", encoding="utf-8"
    )
    (doc_dir / "audit_log.json").write_text(
        json.dumps({"events": list(sidecar["audit_events"])}, indent=2), encoding="utf-8"
    )
    meta = {
        "key": f"{_DOC}.pdf",
        "checksum": _CHECKSUM,
        "status": "partial",
        "pages": 1,
        "pages_succeeded": 0,
        "pages_warned": 1 if status == "warning" else 0,
        "pages_failed": 1 if status == "error" else 0,
        **({"native_only": True} if native_only else {}),
    }
    (doc_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "metadata.json").write_text(
        json.dumps({"files": {f"{_DOC}.pdf": dict(meta)}}, indent=2), encoding="utf-8"
    )
    return out, doc_dir


def _write_readings(
    tmp_path: Path,
    *,
    doc: str = _DOC,
    ocria_text: str = _OCRIA_GOOD,
    lighton_text: str = _LIGHTON_GOOD,
    ocria_model: str = "llamaindex/OCRia-1",
    lighton_model: str = "lightonai/LightOnOCR-2-1B",
    checksum: str = _CHECKSUM,
    ocria_finish: str | None = "stop",
    lighton_finish: str = "stop",
) -> Path:
    rdir = tmp_path / "readings"
    for sub, text, model, fr in (
        ("out_ocria", ocria_text, ocria_model, ocria_finish),
        ("out_lighton", lighton_text, lighton_model, lighton_finish),
    ):
        d = rdir / sub
        d.mkdir(parents=True, exist_ok=True)
        rec = {
            "doc": doc,
            "page": 1,
            "input_checksum": checksum,
            "model": model,
            "finish_reason": fr,
            "text": text,
        }
        (d / f"{doc}__p00001.json").write_text(json.dumps(rec), encoding="utf-8")
    return rdir


def test_event_kind_is_in_resume_restore_kinds() -> None:
    """AGENTS.md: new persistent audit event kind must survive resume replay."""
    assert ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND in UnifiedPipeline.resume_restore_kinds()
    assert ncfail._ordered_tokens("<tr><td>Total business</td><td>4.0</td></tr>") == (
        "total",
        "business",
        "4.0",
    )


def test_dry_run_apply_idempotence_and_stale_flag_reset_on_verified_table_page(
    tmp_path: Path,
) -> None:
    out, doc_dir = _make_run(
        tmp_path,
        winning_extras={
            "table_disputed": "stale dispute",
            "table_unverifiable": "stale unv",
            "table_disputed_values": ["1.2"],
        },
        sidecar_extras={
            "native_table_unverifiable": True,
            "native_table_structure_failed": True,
            "scanned_table_evidence_failed": True,
        },
    )
    rdir = _write_readings(tmp_path)
    before = _snapshot(out)

    # Default CLI is dry-run: writes 0 bytes.
    assert ncfail.main([str(out), "--readings-dir", str(rdir)]) == 0
    assert _snapshot(out) == before

    # Apply replaces broken native page atomically.
    assert ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"]) == 0

    frag = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    doc_md = (doc_dir / f"{_DOC}.md").read_text(encoding="utf-8")
    assert "native_coverage=FAIL" not in frag
    assert "uncovered_text_p1_r1.png" not in frag
    assert "Total industrial production edged up 0.1 percent in May" in frag
    assert "| Total business | 4.0 | 2.5 |" in frag
    assert frag in doc_md

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "success"
    assert sc["failure_mode"] == "none"
    assert sc["audit_passed"] is True
    assert sc["engine"] == "ocria+lighton"
    assert sc["text_coverage"] == "verified_two_reader"
    assert sc["verdict"]["clauses"] == []
    # Stale table/native failure flags must be cleared under clean SUCCESS.
    assert not sc["winning_output"].get("table_disputed")
    assert not sc["winning_output"].get("table_unverifiable")
    assert not sc["winning_output"].get("table_disputed_values")
    assert sc["native_table_unverifiable"] is False
    assert sc["native_table_structure_failed"] is False
    assert sc["scanned_table_evidence_failed"] is False
    verified_evs = [
        e
        for e in sc["audit_events"]
        if e.get("kind") == ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND
    ]
    assert len(verified_evs) == 1 and verified_evs[0]["page_num"] == 1

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed" and meta["pages_succeeded"] == 1
    assert root_meta["files"][f"{_DOC}.pdf"]["status"] == "completed"
    assert (doc_dir / ncfail.LOG_NAME).is_file()

    # Second apply is an exact 0-byte no-op.
    after = _snapshot(out)
    assert ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"]) == 0
    assert _snapshot(out) == after


def test_prose_only_bucket_and_failure_mode_without_clause_selection(tmp_path: Path) -> None:
    """Medium #5: exercises the ``prose_only`` bucket (0 tables) AND selection via
    ``failure_mode == text_ink_unread`` when ``verdict.clauses`` is empty."""
    out, doc_dir = _make_run(
        tmp_path,
        body=_PROSE_ONLY_NATIVE,
        failure_mode="text_ink_unread",
        include_coverage_clause=False,
    )
    rdir = _write_readings(
        tmp_path,
        ocria_text=f"<page_header><page_number>II-7</page_number></page_header>\n\n{_PROSE_ONLY_TEXT}",
        lighton_text=f"II-7\n\n{_PROSE_ONLY_TEXT}",
    )

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert len(res) == 1
    assert res[0].bucket == "prose_only"
    assert res[0].outcome == "verified"
    assert res[0].after_status == "success"
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "success" and sc["failure_mode"] == "none"


def test_bounded_header_exemption_accepts_edge_page_number_and_rejects_body_smuggling(
    tmp_path: Path,
) -> None:
    """Medium #6: valid single-line edge page-number furniture in ``<page_header>`` excuses
    a matching edge-line number in LightOn, while body data lines or interior numbers wrapped
    in ``<page_header>`` MUST fail closed."""
    # Positive: legitimate edge page number II-7 in <page_header> matches LightOn's line 1.
    out_ok, doc_ok = _make_run(tmp_path / "ok", body=_PROSE_ONLY_NATIVE)
    rdir_ok = _write_readings(
        tmp_path / "ok",
        ocria_text=f"<page_header><page_number>II-7</page_number></page_header>\n\n{_PROSE_ONLY_TEXT}",
        lighton_text=f"II-7\n\n{_PROSE_ONLY_TEXT}",
    )
    res_ok = ncfail.refinalize_document(doc_ok, rdir_ok, apply=True)
    assert [r.outcome for r in res_ok] == ["verified"]

    # Negative A: OCRia wraps a body data line ("Total households 1,234") in <page_header>.
    out_a, doc_a = _make_run(tmp_path / "smug_data", body=_PROSE_ONLY_NATIVE)
    rdir_a = _write_readings(
        tmp_path / "smug_data",
        ocria_text=f"<page_header>Total households 1,234</page_header>\n\n{_PROSE_ONLY_TEXT}",
        lighton_text=f"Total households 1,234\n\n{_PROSE_ONLY_TEXT}",
    )
    before_a = _snapshot(out_a)
    assert [r.outcome for r in ncfail.refinalize_document(doc_a, rdir_a, apply=True)] == [
        "unresolved"
    ]
    assert _snapshot(out_a) == before_a

    # Negative B: OCRia puts "Page 7" in <page_header>, while "7" appears ONLY on an interior
    # body line of LightOn (outside edge lines) and was dropped from OCRia's body.
    out_b, doc_b = _make_run(tmp_path / "interior_num", body=_PROSE_ONLY_NATIVE)
    lighton_lines = (
        "Lead heading line one\n"
        "Lead heading line two\n"
        f"{_PROSE_ONLY_TEXT} Regional surveys counted 7 expansions.\n"
        "Trailing closing line one\n"
        "Trailing closing line two"
    )
    ocria_lines = (
        "<page_header>Page 7</page_header>\n\n"
        "Lead heading line one\n"
        "Lead heading line two\n"
        f"{_PROSE_ONLY_TEXT} Regional surveys counted expansions.\n"
        "Trailing closing line one\n"
        "Trailing closing line two"
    )
    rdir_b = _write_readings(
        tmp_path / "interior_num", ocria_text=ocria_lines, lighton_text=lighton_lines
    )
    before_b = _snapshot(out_b)
    assert [r.outcome for r in ncfail.refinalize_document(doc_b, rdir_b, apply=True)] == [
        "unresolved"
    ]
    assert _snapshot(out_b) == before_b


@pytest.mark.parametrize(
    ("run_kwargs", "read_kwargs", "reason"),
    [
        (
            {},
            {"lighton_text": _LIGHTON_GOOD.replace("0.1 percent", "0.9 percent")},
            "prose digit mismatch",
        ),
        (
            {},
            {"ocria_text": _OCRIA_GOOD.replace("0.1 percent", "0.1 percent (99)")},
            "ocria uncorroborated extra prose digit",
        ),
        (
            {},
            {"lighton_text": _LIGHTON_GOOD.replace("4.0", "4.8")},
            "table cell disagreement",
        ),
        (
            {},
            {
                "lighton_text": (
                    "II-7\n\nTotal industrial production edged up 0.1 percent in May, "
                    "and manufacturing output rose."
                )
            },
            "table count mismatch (1 vs 0)",
        ),
        (
            {},
            {"lighton_model": "Qwen/Qwen3-VL-30B-A3B-Instruct"},
            "same base model family (qwen + ocria)",
        ),
        ({}, {"checksum": "sha256:wrong"}, "checksum mismatch"),
        ({}, {"ocria_finish": "length"}, "truncated reading"),
        ({}, {"ocria_text": "<table><tr><td>unclosed"}, "unclosed markup"),
        # Blocking #1: shared omission of native number, native word, native display math,
        # full native lines whose tokens recur scattered elsewhere, or short words ("not", "GDP").
        (
            {"body": f"{_BROKEN_NATIVE}\n\nFootnote: excludes Alaska 17.4 percent."},
            {},
            "shared omission of native number 17.4 by both readers",
        ),
        (
            {"body": f"{_BROKEN_NATIVE}\n\nStrictly confidential memorandum."},
            {},
            "shared omission of native 4+-letter word by both readers",
        ),
        (
            {"body": f"{_BROKEN_NATIVE}\n\n$$x^2 + y^2$$"},
            {
                "ocria_text": _OCRIA_GOOD.replace("output rose.", "output rose.\n\nPlain x 2 y 2."),
                "lighton_text": _LIGHTON_GOOD.replace(
                    "output rose.", "output rose.\n\nPlain x 2 y 2."
                ),
            },
            "shared omission of native display math block even when tokens recur in order",
        ),
        (
            {"body": f"{_BROKEN_NATIVE}\n\nTotal business 4.0 percent.\n\nNot in GDP."},
            {},
            "shared omission of whole native lines whose tokens recur scattered in table+prose",
        ),
        (
            {"body": f"{_BROKEN_NATIVE}\n\nNote: 1. Annual rate."},
            {
                "ocria_text": _OCRIA_GOOD.replace(
                    "<th>2002</th><th>2003</th>", "<th>Annual rate</th><th>1</th>"
                ),
                "lighton_text": _LIGHTON_GOOD.replace(
                    "<th>2002</th><th>2003</th>", "<th>Annual rate</th><th>1</th>"
                ),
            },
            "shared omission of native footnote whose words/digits recur in table header+cell",
        ),
        (
            {"body": (f"{_PROSE_ONLY_NATIVE}\n\nAnnual rate\n\nNote: 1. Annual rate.")},
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT}\n\nNote: 1. Annual rate."
                ),
                "lighton_text": (f"II-7\n\n{_PROSE_ONLY_TEXT}\n\nNote: 1. Annual rate."),
            },
            "dropped native header 'Annual rate' whose tokens appear inside surviving footnote",
        ),
        (
            {"body": (f"{_PROSE_ONLY_NATIVE}\n\nThe growth was\nwas robust")},
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT}\n\nThe growth was robust."
                ),
                "lighton_text": (f"II-7\n\n{_PROSE_ONLY_TEXT}\n\nThe growth was robust."),
            },
            "overlapping native lines reusing a single 'was' token in replacement",
        ),
        (
            {"body": (f"{_PROSE_ONLY_NATIVE}\n\nLabel sup 1")},
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT}\n\nLabel <sup>1</sup>"
                ),
                "lighton_text": (f"II-7\n\n{_PROSE_ONLY_TEXT}\n\nLabel <sup>1</sup>"),
            },
            "HTML tag name <sup> must not satisfy dropped native word 'sup'",
        ),
        (
            {"body": f"{_PROSE_ONLY_NATIVE}\n\nGrowth < 2 percent, not > 3."},
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT}\n\nGrowth < 2 percent, > 3."
                ),
                "lighton_text": f"II-7\n\n{_PROSE_ONLY_TEXT}\n\nGrowth < 2 percent, > 3.",
            },
            "inequality prose '< 2 percent, not > 3' must not be stripped as an HTML tag",
        ),
        (
            {"body": f"{_PROSE_ONLY_NATIVE}\n\nGrowth was -4.0 percent."},
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT}\n\nGrowth was 4.0 percent."
                ),
                "lighton_text": f"II-7\n\n{_PROSE_ONLY_TEXT}\n\nGrowth was 4.0 percent.",
            },
            "dropped minus sign (-4.0 -> 4.0) must fail native anchor",
        ),
        (
            {"body": f"{_PROSE_ONLY_NATIVE}\n\nGrowth was -4.0 then 4.0 percent."},
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT}\n\nGrowth was 4.0 then -4.0 percent."
                ),
                "lighton_text": (
                    f"II-7\n\n{_PROSE_ONLY_TEXT}\n\nGrowth was 4.0 then -4.0 percent."
                ),
            },
            "swapped minus sign (-4.0 then 4.0 -> 4.0 then -4.0) must fail ordered token anchor",
        ),
        (
            {"body": f"{_PROSE_ONLY_NATIVE}\n\nOutput rose before inflation fell."},
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT}\n\nInflation fell before output rose."
                ),
                "lighton_text": (
                    f"II-7\n\n{_PROSE_ONLY_TEXT}\n\nInflation fell before output rose."
                ),
            },
            "reordered tokens with identical multiset must fail contiguous sequence anchor",
        ),
        (
            {"body": f"{_PROSE_ONLY_NATIVE}\n\nOutput did not fall in May."},
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT}\n\nOutput did fall in May."
                ),
                "lighton_text": f"II-7\n\n{_PROSE_ONLY_TEXT}\n\nOutput did fall in May.",
            },
            "shared omission of short negation word 'not'",
        ),
        (
            {
                "body": (
                    "> [page 1 unchecked: native_coverage=FAIL; scope=page; "
                    "reason=text-like ink on this page has no visible text layer over it]\n\n"
                    "Lead line one\n"
                    "Lead line two\n"
                    "II-7\n"
                    "Tail line one\n"
                    "Tail line two\n\n"
                    "[page 1: uncovered text — see image]\n\n"
                    "![Uncovered text page 1 region 1](figures/uncovered_text_p1_r1.png)"
                )
            },
            {
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    "Lead line one\nLead line two\nTail line one\nTail line two"
                ),
                "lighton_text": (
                    "II-7\n\nLead line one\nLead line two\nTail line one\nTail line two"
                ),
            },
            "interior line 'II-7' must not be excused by stripped <page_header> furniture",
        ),
        # Medium #5: Jaccard thresholds pinned per bucket.
        (
            {},
            {
                "ocria_text": _OCRIA_GOOD.replace(
                    "and manufacturing output rose.",
                    "while domestic factory shipments expanded rapidly across regions.",
                ),
                "lighton_text": _LIGHTON_GOOD.replace(
                    "and manufacturing output rose.",
                    "and commercial construction inventories declined modestly.",
                ),
            },
            "with_table low prose Jaccard (< 0.85)",
        ),
        (
            {"body": _PROSE_ONLY_NATIVE},
            {
                # 18 shared words, 3 differing words -> Jaccard = 18/21 = 0.857 (between 0.85 and 0.90)
                "ocria_text": (
                    "<page_header><page_number>II-7</page_number></page_header>\n\n"
                    f"{_PROSE_ONLY_TEXT} Alpha beta."
                ),
                "lighton_text": f"II-7\n\n{_PROSE_ONLY_TEXT} Gamma.",
            },
            "prose_only Jaccard between 0.85 and 0.90 (< MIN_PROSE_JACCARD_PROSE_ONLY)",
        ),
    ],
)
def test_fail_closed_rejections_leave_output_untouched(
    tmp_path: Path, run_kwargs: dict, read_kwargs: dict, reason: str
) -> None:
    out, doc_dir = _make_run(tmp_path, **run_kwargs)
    rdir = _write_readings(tmp_path, **read_kwargs)
    before = _snapshot(out)

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["unresolved"], f"must reject: {reason}"
    assert _snapshot(out) == before


def test_preserves_real_figure_links_while_removing_only_uncovered_crops(tmp_path: Path) -> None:
    """Blocking #2 + cubic P1: replacing an ncfail page removes ONLY ``uncovered_text_pN_rM.png``
    crops; real figure/chart links from ``old_text`` and ``figure_refs`` survive with doc-relative
    paths and non-orphaned ``figure_refs``."""
    abs_fig2 = f"/scratch/3179349/run/{_DOC}/figures/figure_2_page1.png"
    body_with_real_chart = (
        f"{_BROKEN_NATIVE}\n\n"
        "![Figure 1: Yields](figures/figure_1_page1.png)\n\n"
        "![Chart crop](figures/chart_region_p1_1.png)"
    )
    out, doc_dir = _make_run(
        tmp_path,
        body=body_with_real_chart,
        figure_refs=[
            {
                "figure_num": 1,
                "page_num": 1,
                "caption": "Figure 1: Yields",
                "image_path": "figures/figure_1_page1.png",
            },
            {
                "figure_num": 2,
                "page_num": 1,
                "caption": "Figure 2: Spreads",
                "image_path": abs_fig2,
            },
            {
                "figure_num": 99,
                "page_num": 1,
                "caption": "Uncovered",
                "image_path": "figures/uncovered_text_p1_r1.png",
            },
        ],
    )
    (doc_dir / "figures").mkdir(parents=True, exist_ok=True)
    for fn in ("figure_1_page1.png", "figure_2_page1.png", "chart_region_p1_1.png"):
        (doc_dir / "figures" / fn).write_bytes(b"PNG")

    rdir = _write_readings(tmp_path)
    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]

    frag = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    doc_md = (doc_dir / f"{_DOC}.md").read_text(encoding="utf-8")
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    for label, text in (
        ("frag", frag),
        ("doc_md", doc_md),
        ("sidecar", sc["winning_output"]["text"]),
    ):
        assert "uncovered_text_p1_r1.png" not in text, f"uncovered crop leaked in {label}"
        assert "/scratch/" not in text, f"cluster path leaked in {label}"
        assert "![Figure 1: Yields](figures/figure_1_page1.png)" in text, (
            f"chart 1 dropped in {label}"
        )
        assert "![Chart crop](figures/chart_region_p1_1.png)" in text, (
            f"chart crop dropped in {label}"
        )
        assert "![Figure 2: Spreads](figures/figure_2_page1.png)" in text, (
            f"figure_refs 2 dropped in {label}"
        )
    # Uncovered crop entry removed from figure_refs; real figure refs preserved.
    kept_paths = [r["image_path"] for r in sc["figure_refs"]]
    assert "figures/figure_1_page1.png" in kept_paths
    assert abs_fig2 in kept_paths
    assert "figures/uncovered_text_p1_r1.png" not in kept_paths


@pytest.mark.parametrize(
    ("bad_fm", "expected_fm"),
    [
        ("truncated", "truncated"),
        ("witness_disagrees", "witness_disagrees"),
        ("bogus_unknown_mode", "audit_failed"),
    ],
)
def test_non_allowlisted_failure_modes_are_never_restamped_success(
    tmp_path: Path, bad_fm: str, expected_fm: str
) -> None:
    """Blocking #3: non-allowlisted or unrecognized ``failure_mode`` with no other clause must
    NEVER be restamped ``success`` / ``none``."""
    out, doc_dir = _make_run(tmp_path, status="warning", failure_mode=bad_fm)
    rdir = _write_readings(tmp_path)

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]
    assert res[0].after_status == "warning"

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "warning"
    assert sc["failure_mode"] == expected_fm
    assert sc["audit_passed"] is False
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"


def test_preserves_unrelated_verdict_clause_and_clears_stale_text_ink_unread_fm(
    tmp_path: Path,
) -> None:
    """Blocking #3: when another clause survives, page stays WARNING / partial and MUST NOT
    leave stale ``failure_mode=text_ink_unread`` next to ``text_coverage=verified_two_reader``."""
    fig_clause = {
        "check": Check.FIGURE_TEXT.value,
        "result": CheckResult.UNKNOWN.value,
        "scope": "figure:1",
        "reason": "uncaptioned chart: picture not read",
    }
    fig_banner = page_unchecked_clause_mark(
        1, fig_clause["check"], fig_clause["result"], fig_clause["scope"], fig_clause["reason"]
    )
    out, doc_dir = _make_run(
        tmp_path, body=f"{fig_banner}\n\n{_BROKEN_NATIVE}", extra_clauses=[fig_clause]
    )
    rdir = _write_readings(tmp_path)

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]
    assert res[0].after_status == "warning"

    frag = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    assert fig_banner in frag, "unrelated banner must survive"
    assert "native_coverage=FAIL" not in frag
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "warning"
    assert sc["audit_passed"] is False
    assert sc["text_coverage"] == "verified_two_reader"
    assert sc["failure_mode"] != FailureMode.TEXT_INK_UNREAD.value
    assert [c["check"] for c in sc["verdict"]["clauses"]] == [Check.FIGURE_TEXT.value]
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"


@pytest.mark.parametrize("fail_target", ["manifest.json", "audit_log.json"])
def test_crash_mid_apply_keeps_old_sidecar_and_rerun_recovers_cleanly(
    tmp_path: Path, monkeypatch, fail_target: str
) -> None:
    """Blocking #4 + cubic P2: a crash after fragment/doc.md writes and before sidecar commit
    leaves the old unverified sidecar intact, returns CLI exit 1, and a subsequent ``--apply``
    recovers cleanly (idempotent fragment + doc.md swap, deduplicated audit_log)."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    old_sidecar_bytes = (doc_dir / "pages" / "00001.json").read_bytes()

    real_write_json = ncfail.write_json

    def failing_write_json(path: Path, data: dict) -> None:
        if path.name == fail_target:
            raise OSError(f"simulated crash writing {fail_target}")
        real_write_json(path, data)

    with monkeypatch.context() as m:
        m.setattr(ncfail, "write_json", failing_write_json)
        rc = ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"])
    assert rc == 1, "mid-apply crash must fail the CLI"

    # Sidecar MUST still be the old unverified one (not committed as verified).
    assert (doc_dir / "pages" / "00001.json").read_bytes() == old_sidecar_bytes
    # Fragment and doc.md already hold the new text.
    assert "| Total business | 4.0 | 2.5 |" in (doc_dir / "pages" / "00001.md").read_text()
    assert "| Total business | 4.0 | 2.5 |" in (doc_dir / f"{_DOC}.md").read_text()

    # Rerun without the fault: must recover cleanly instead of wedging!
    assert ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"]) == 0
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "success" and sc["audit_passed"] is True
    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    v_evs = [
        e
        for e in alog["events"]
        if e.get("kind") == ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND
    ]
    assert len(v_evs) == 1, f"crash recovery must not duplicate audit_log events: {v_evs}"


def test_crash_after_sidecar_commit_in_sync_metadata_heals_on_rerun(
    tmp_path: Path, monkeypatch
) -> None:
    """Medium #2: a crash inside ``_sync_metadata`` AFTER sidecar commit leaves the verified
    sidecar on disk beside stale ``metadata.json`` / root index; rerunning ``--apply`` must
    detect the mismatch and heal both metadata files instead of returning early forever."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    real_write_json = ncfail.write_json

    def crash_on_metadata(path: Path, data: dict) -> None:
        if path == doc_dir / "metadata.json":
            raise OSError("simulated crash writing metadata.json after sidecar commit")
        real_write_json(path, data)

    with monkeypatch.context() as m:
        m.setattr(ncfail, "write_json", crash_on_metadata)
        rc = ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"])
    assert rc == 1

    # Sidecar IS committed as verified, while metadata.json & root index are still stale.
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "success"
    stale_meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert stale_meta["status"] == "partial" and stale_meta["pages_succeeded"] == 0

    # Dry-run writes 0 bytes even with stale metadata.
    before_dry = _snapshot(out)
    assert ncfail.main([str(out), "--readings-dir", str(rdir)]) == 0
    assert _snapshot(out) == before_dry

    # Rerun with --apply heals metadata.json + root index cleanly.
    assert ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"]) == 0
    healed_meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    healed_root = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert healed_meta["status"] == "completed" and healed_meta["pages_succeeded"] == 1
    assert healed_root["files"][f"{_DOC}.pdf"]["status"] == "completed"
    assert healed_root["files"][f"{_DOC}.pdf"]["pages_succeeded"] == 1

    # Subsequent --apply is an exact 0-byte no-op.
    after = _snapshot(out)
    assert ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"]) == 0
    assert _snapshot(out) == after


def test_crash_in_recount_tables_and_with_unresolved_sibling_heals_on_rerun(
    tmp_path: Path, monkeypatch
) -> None:
    """Medium #2 + cubic P2 #2/#3:
    1. A crash inside ``recount_tables`` (after page counts/status in metadata.json already
       match!) leaves ``meta["tables"]`` stale; rerun must detect stale table counts and heal
       both doc and root metadata.json.
    2. When a doc has a second unresolved ncfail page (so ``planned == []`` on rerun), rerun
       must still heal stale metadata left by an interrupted prior commit."""
    # Case 1: crash inside recount_tables after counts/status already updated.
    out1, doc1 = _make_run(tmp_path / "rc")
    for p in (doc1 / "metadata.json", out1 / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        empty_tables = {
            "shipped_text": 0,
            "verified_text": 0,
            "unverified_text": 0,
            "withheld": 0,
        }
        if "files" in data:
            data["files"][f"{_DOC}.pdf"]["tables"] = dict(empty_tables)
        else:
            data["tables"] = dict(empty_tables)
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    rdir1 = _write_readings(tmp_path / "rc")

    def boom_recount(*args, **kwargs) -> None:
        raise OSError("simulated crash inside recount_tables")

    with monkeypatch.context() as m:
        m.setattr(ncfail, "recount_tables", boom_recount)
        assert ncfail.main([str(out1), "--readings-dir", str(rdir1), "--apply"]) == 1

    meta1 = json.loads((doc1 / "metadata.json").read_text(encoding="utf-8"))
    assert meta1["status"] == "completed" and meta1["pages_succeeded"] == 1
    assert meta1["tables"]["shipped_text"] == 0, "tables must still be stale before heal"

    assert ncfail.main([str(out1), "--readings-dir", str(rdir1), "--apply"]) == 0
    healed1 = json.loads((doc1 / "metadata.json").read_text(encoding="utf-8"))
    root1 = json.loads((out1 / "metadata.json").read_text(encoding="utf-8"))
    assert healed1["tables"]["shipped_text"] == 1
    assert root1["files"][f"{_DOC}.pdf"]["tables"]["shipped_text"] == 1

    # Case 2: doc has page 1 (verified, committed) + page 2 (still unresolved ncfail),
    # and crashed before updating metadata.json. Rerun sees targets=[page 2], planned=[].
    out2, doc2 = _make_run(tmp_path / "sib")
    sc2 = json.loads((doc2 / "pages" / "00001.json").read_text(encoding="utf-8"))
    sc2["page_num"] = 2
    sc2["winning_output"]["page_num"] = 2
    sc2["verdict"]["page_num"] = 2
    (doc2 / "pages" / "00002.json").write_text(json.dumps(sc2, indent=2), encoding="utf-8")
    (doc2 / "pages" / "00002.md").write_text(_BROKEN_NATIVE, encoding="utf-8")
    (doc2 / f"{_DOC}.md").write_text(
        f"## Page 1\n\n{_BROKEN_NATIVE}\n\n## Page 2\n\n{_BROKEN_NATIVE}\n", encoding="utf-8"
    )
    mf2 = json.loads((doc2 / "manifest.json").read_text(encoding="utf-8"))
    mf2["entries"]["2"] = {"blob_ref": "old2"}
    (doc2 / "manifest.json").write_text(json.dumps(mf2, indent=2) + "\n", encoding="utf-8")
    meta2_init = json.loads((doc2 / "metadata.json").read_text(encoding="utf-8"))
    meta2_init["pages"] = 2
    meta2_init["pages_warned"] = 2
    (doc2 / "metadata.json").write_text(json.dumps(meta2_init, indent=2), encoding="utf-8")

    # Readings exist ONLY for page 1, so page 2 stays unresolved.
    rdir2 = _write_readings(tmp_path / "sib")
    real_write_json = ncfail.write_json

    def crash_meta2(path: Path, data: dict) -> None:
        if path == doc2 / "metadata.json":
            raise OSError("crash on metadata.json with unresolved sibling")
        real_write_json(path, data)

    with monkeypatch.context() as m:
        m.setattr(ncfail, "write_json", crash_meta2)
        assert ncfail.main([str(out2), "--readings-dir", str(rdir2), "--apply"]) == 1

    assert json.loads((doc2 / "metadata.json").read_text(encoding="utf-8"))["pages_succeeded"] == 0
    # Rerun: page 1 already verified, page 2 unresolved -> planned==[], yet metadata heals!
    assert ncfail.main([str(out2), "--readings-dir", str(rdir2), "--apply"]) == 0
    healed2 = json.loads((doc2 / "metadata.json").read_text(encoding="utf-8"))
    assert healed2["pages_succeeded"] == 1 and healed2["pages_warned"] == 1


def test_genuine_fragment_mismatch_fails_loud_with_exit_1_and_skips_native_only(
    tmp_path: Path,
) -> None:
    """Blocking #4: a genuinely diverged fragment raises and fails the doc (exit 1), rather
    than silently counting a skip and exiting 0; ``--native-only`` docs remain skipped cleanly."""
    out1, doc1 = _make_run(tmp_path / "no", native_only=True)
    rdir1 = _write_readings(tmp_path / "no")
    before1 = _snapshot(out1)
    assert ncfail.refinalize_document(doc1, rdir1, apply=True) == []
    assert _snapshot(out1) == before1

    out2, doc2 = _make_run(tmp_path / "fm", frag_text="diverged unrelated fragment")
    rdir2 = _write_readings(tmp_path / "fm")
    before2 = _snapshot(out2)
    with pytest.raises(RuntimeError, match="fragment does not match sidecar text"):
        ncfail.refinalize_document(doc2, rdir2, apply=True)
    assert ncfail.main([str(out2), "--readings-dir", str(rdir2), "--apply"]) == 1
    assert _snapshot(out2) == before2


def test_real_process_resume_preserves_verified_status_verdict_and_text_coverage(
    tmp_path: Path, monkeypatch
) -> None:
    """Medium #7: drive a real ``UnifiedPipeline.process()`` run that emits a genuine
    ``native_coverage=FAIL`` / ``text_ink_unread_retained`` page, apply
    ``socr-refinalize-ncfail --apply``, then run a real ``UnifiedPipeline.process()`` resume
    over the same PDF (with text coverage still flagging page 1) and assert page 1 keeps
    ``status=success``, ``verdict.clauses=[]``, ``text_coverage=verified_two_reader``, and
    replays ``native_coverage_two_reader_verified`` without regressing."""
    pdf = tmp_path / "fed_resume.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(
        (72, 72),
        "Total industrial production edged up 0.1 percent in May.",
        fontname="helv",
        fontsize=11,
    )
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text(
        (72, 72),
        "Second page clean native narrative with no uncovered ink.",
        fontname="helv",
        fontsize=11,
    )
    doc.save(pdf)
    doc.close()

    flagged_region = text_coverage.CoverageRegion(
        pdf=(72.0, 200.0, 400.0, 320.0),
        px=(150, 400, 800, 650),
        glyphs=42,
        band="body",
        kind="text",
    )

    def fake_coverage(fdoc, *, group: bool = True):
        return [
            text_coverage.CoveragePage(verdict="flagged", regions=[flagged_region]),
            text_coverage.CoveragePage(verdict="passed", ink_fully_accounted=True),
        ]

    monkeypatch.setattr(text_coverage, "coverage_for_document", fake_coverage)

    out = tmp_path / "out"

    def make_pipe() -> UnifiedPipeline:
        cfg = PipelineConfig(
            agentic=True,
            quiet=True,
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            native_first=True,
            judge_backend="heuristic",
            dual_pass_tables=False,
            detect_equations=False,
            save_figures=False,
        )
        pipe = UnifiedPipeline(cfg)
        pipe._available_engines_for_agentic = lambda: [PROFILE_QWEN_LOCAL]
        pipe._resolve_judge_model = lambda *a, **k: ""
        pipe._resolve_crop_vlm_model = lambda: None
        return pipe

    # Run 1: produces a real terminal native_coverage=FAIL / text_ink_unread_retained page 1.
    make_pipe().process(pdf, output_dir=out)
    doc_dir = out / pdf.stem
    sc1_before = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc1_before["status"] == "warning"
    assert sc1_before["failure_mode"] == FailureMode.TEXT_INK_UNREAD.value
    assert sc1_before["text_coverage"] == "flagged"
    assert any(
        c.get("check") == Check.NATIVE_COVERAGE.value and c.get("result") == CheckResult.FAIL.value
        for c in sc1_before["verdict"]["clauses"]
    )
    assert any(e.get("kind") == "text_ink_unread_retained" for e in sc1_before["audit_events"])

    # Apply socr-refinalize-ncfail on page 1 using the real checksum from Run 1.
    real_checksum = sc1_before["input_checksum"]
    rdir = _write_readings(
        tmp_path,
        doc=pdf.stem,
        checksum=real_checksum,
        ocria_text=_PROSE_ONLY_TEXT,
        lighton_text=_PROSE_ONLY_TEXT,
    )
    applied = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert len(applied) == 1 and applied[0].outcome == "verified"

    sc1_mid = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc1_mid["status"] == "success"
    assert sc1_mid["text_coverage"] == "verified_two_reader"
    assert any(e.get("kind") == "text_ink_unread_retained" for e in sc1_mid["audit_events"])

    # Force a real partial-doc resume (remove RootIndex + page 2 sidecar so process()
    # cannot short-circuit at RootIndex and MUST re-enter _phase_agentic ->
    # _load_terminal_page(page 1) -> _restore_terminal_page_state -> _phase_assemble).
    (doc_dir / "pages" / "00002.json").unlink()
    root_meta_path = out / "metadata.json"
    if root_meta_path.is_file():
        root_meta_path.unlink()

    # Run 2: resume over the same PDF while coverage_for_document STILL flags page 1!
    resumed_result = make_pipe().process(pdf, output_dir=out)
    assert (doc_dir / "pages" / "00002.json").is_file(), "Run 2 must have re-run assemble"

    sc1_after = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    frag1_after = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    alog_after = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))

    assert sc1_after["status"] == "success"
    assert sc1_after["failure_mode"] == "none"
    assert sc1_after["audit_passed"] is True
    assert sc1_after["verdict"]["clauses"] == [], "verdict must not regress to native_coverage=FAIL"
    assert sc1_after["text_coverage"] == "verified_two_reader", (
        "assemble re-flush must not overwrite verified_two_reader back to flagged"
    )
    assert any(
        e.get("kind") == ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND
        for e in sc1_after["audit_events"]
    )
    assert any(
        e.get("kind") == ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND
        for e in alog_after.get("events", [])
    )
    assert not any(
        e.get("kind") == "text_ink_unread_retained" and e.get("page_num") == 1
        for e in alog_after.get("events", [])
    )
    assert "native_coverage=FAIL" not in frag1_after
    assert _PROSE_ONLY_TEXT in frag1_after
    assert resumed_result.status.value == "success"


def test_content_filtered_reader_cannot_verify_page(tmp_path: Path) -> None:
    readings = _write_readings(tmp_path, ocria_finish="content_filter")
    assert ncfail.verify_ncfail_page(_DOC, 1, _CHECKSUM, readings) is None


@pytest.mark.parametrize("reason", ["STOP", None, ""])
def test_reader_accepts_clean_finish_reason(tmp_path: Path, reason: str | None) -> None:
    readings = _write_readings(tmp_path, ocria_finish=reason)
    assert ncfail.verify_ncfail_page(_DOC, 1, _CHECKSUM, readings) is not None


@pytest.mark.parametrize("retry", [False, True], ids=["apply", "retry"])
@pytest.mark.parametrize(
    "blocker",
    [
        "missing",
        "audit",
        "trust",
        "error",
        "missing-with-error",
        "pre-figures",
        "non-terminal",
        "malformed-trust",
        "non-object-trust",
        "unreadable-trust",
        *(
            f"{record}-{latch}"
            for record in ("doc", "root")
            for latch in (
                "halt_retry_pending",
                "equation_lane_retry_pending",
                "table_escalation_retry_pending",
                "table_judge_retry_pending",
            )
        ),
    ],
)
def test_incomplete_document_stays_partial(tmp_path: Path, retry: bool, blocker: str) -> None:
    out, doc = _make_run(tmp_path)
    readings = _write_readings(tmp_path)
    if retry:
        # The verified sidecar is already committed. Both metadata files now need checking.
        ncfail.refinalize_document(doc, readings, apply=True)
    meta_path = doc / "metadata.json"
    meta = json.loads(meta_path.read_text())
    if blocker in ("missing", "missing-with-error", "audit", "non-terminal", "trust"):
        meta["pages"] = 2
    if blocker in ("error", "missing-with-error"):
        meta["error"] = "missing page"
    if blocker in ("audit", "non-terminal", "trust"):
        sibling = {
            "page_num": 2,
            "terminal": blocker != "non-terminal",
            "status": "success",
            "audit_passed": blocker != "audit",
        }
        (doc / "pages" / "00002.json").write_text(json.dumps(sibling))
    if blocker == "pre-figures":
        meta["fingerprint"] = "run:pre-figures"
    if blocker.startswith("doc-"):
        meta[blocker.removeprefix("doc-")] = True
    if blocker.startswith("root-"):
        root_path = out / "metadata.json"
        root = json.loads(root_path.read_text())
        root["files"][meta["key"]][blocker.removeprefix("root-")] = True
        root_path.write_text(json.dumps(root))
    if blocker == "malformed-trust":
        (doc / "tables_trust.json").write_text("{")
    if blocker == "non-object-trust":
        (doc / "tables_trust.json").write_text("[]")
    if blocker == "unreadable-trust":
        (doc / "tables_trust.json").mkdir()
    if blocker == "trust":
        (doc / "tables_trust.json").write_text(
            json.dumps({"untrusted_pages": [2], "pages": {"2": {"reasons": ["disputed table"]}}})
        )
    meta_path.write_text(json.dumps(meta))

    results = ncfail.refinalize_document(doc, readings, apply=True)
    assert [r.outcome for r in results] == ([] if retry else ["verified"])
    doc_status = json.loads(meta_path.read_text())["status"]
    root_status = json.loads((out / "metadata.json").read_text())["files"][meta["key"]]["status"]
    assert (doc_status, root_status) == ("partial", "partial")


def test_retry_repairs_stale_document_status_with_correct_root(tmp_path: Path) -> None:
    out, doc = _make_run(tmp_path)
    readings = _write_readings(tmp_path)
    meta_path = doc / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["error"] = "interrupted"
    meta_path.write_text(json.dumps(meta))
    ncfail.refinalize_document(doc, readings, apply=True)
    root_path = out / "metadata.json"
    root = json.loads(root_path.read_text())
    entry = root["files"][meta["key"]]
    assert (
        entry["status"],
        entry["pages_succeeded"],
        entry["pages_warned"],
        entry["pages_failed"],
    ) == ("partial", 1, 0, 0)
    meta = json.loads(meta_path.read_text())
    meta["status"] = "completed"
    meta_path.write_text(json.dumps(meta))

    assert ncfail.refinalize_document(doc, readings, apply=True) == []
    assert json.loads(meta_path.read_text())["status"] == "partial"
    assert json.loads(root_path.read_text()) == root


def test_asset_target_normalization_is_shared() -> None:
    from socr.refinalize import tables

    assert ncfail._normalize_asset_target is tables._normalize_figure_target


@pytest.mark.parametrize(
    "initial_error",
    [
        (
            "page(s) 1 did not finish with status success and a passing audit; "
            "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)"
        ),
        "page(s) 1 produced no usable output",
    ],
)
def test_resolved_ncfail_page_clears_stale_error_and_tables_trust_to_completed(
    tmp_path: Path, initial_error: str
) -> None:
    """GH-1462: a doc whose only failure was the ncfail page (with stale ``meta['error']``
    and stale ``tables_trust.json`` entry on that page) becomes ``completed`` with empty error."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)

    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    alog["events"].insert(
        0, {"page_num": 1, "kind": "table_structure_failed", "detail": "native split"}
    )
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")

    (doc_dir / "tables_trust.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{_DOC}.pdf",
                "untrusted_page_count": 1,
                "untrusted_pages": [1],
                "table_flags_n": 1,
                "counts_by_kind": {"table_structure_failed": 1},
                "resolved_by_escalation": [],
                "patch_eligible_pages": [],
                "pages": {
                    "1": {
                        "flagged": True,
                        "reasons": ["table_structure_failed"],
                        "patch_eligible": False,
                        "details": ["table_structure_failed: native split"],
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["error"] = initial_error
        target["tables"] = {
            "shipped_text": 0,
            "verified_text": 0,
            "unverified_text": 0,
            "withheld": 0,
        }
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    assert meta["status"] == "completed"
    assert not meta.get("error")
    assert root_entry["status"] == "completed"
    assert not root_entry.get("error")
    assert meta["tables"] == {
        "shipped_text": 1,
        "verified_text": 1,
        "unverified_text": 0,
        "withheld": 0,
    }

    trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust["untrusted_pages"] == []
    assert trust["untrusted_page_count"] == 0
    assert trust["table_flags_n"] == 0
    assert trust["counts_by_kind"] == {}
    assert trust["pages"] == {}

    # Subsequent apply is an exact 0-byte no-op.
    after = _snapshot(out)
    assert ncfail.refinalize_document(doc_dir, rdir, apply=True) == []
    assert _snapshot(out) == after


def test_unresolved_sibling_or_other_page_trust_stays_partial_with_error_and_trust_intact(
    tmp_path: Path,
) -> None:
    """GH-1462: a doc with a second unresolved failure or an untrusted table on another page
    stays ``partial`` with its unresolved error and non-rebuilt trust entry intact."""
    # Case A: page 1 verified by ncfail; page 2 has an unresolved warning + unshipped figure note.
    out_a, doc_a = _make_run(tmp_path / "unresolved_p2")
    p2_sidecar = {
        "page_num": 2,
        "terminal": True,
        "status": "warning",
        "failure_mode": "audit_failed",
        "audit_passed": False,
        "engine": "native",
        "winning_output": {"page_num": 2, "text": "Page 2 text", "status": "warning"},
    }
    (doc_a / "pages" / "00002.json").write_text(json.dumps(p2_sidecar, indent=2), encoding="utf-8")
    (doc_a / "pages" / "00002.md").write_text("Page 2 text", encoding="utf-8")
    (doc_a / f"{_DOC}.md").write_text(
        f"## Page 1\n\n{_BROKEN_NATIVE}\n\n## Page 2\n\nPage 2 text\n", encoding="utf-8"
    )
    for p in (doc_a / "metadata.json", out_a / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["pages"] = 2
        target["pages_warned"] = 2
        target["error"] = (
            "page(s) 1, 2 did not finish with status success and a passing audit; "
            "unshipped figures on page 2"
        )
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    rdir_a = _write_readings(tmp_path / "unresolved_p2")
    res_a = ncfail.refinalize_document(doc_a, rdir_a, apply=True)
    assert [r.outcome for r in res_a] == ["verified"]

    meta_a = json.loads((doc_a / "metadata.json").read_text(encoding="utf-8"))
    root_a = json.loads((out_a / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    expected_err_a = (
        "page(s) 2 did not finish with status success and a passing audit; "
        "unshipped figures on page 2"
    )
    assert meta_a["status"] == "partial"
    assert meta_a["error"] == expected_err_a
    assert root_a["status"] == "partial"
    assert root_a["error"] == expected_err_a

    # Case B: page 1 verified by ncfail; page 2 is clean success in sidecar, but carries an
    # untrusted table in tables_trust.json. Page 1 trust clears, page 2 trust stays intact.
    out_b, doc_b = _make_run(tmp_path / "trust_p2")
    p2_clean = {
        "page_num": 2,
        "terminal": True,
        "status": "success",
        "failure_mode": "none",
        "audit_passed": True,
        "engine": "qwen",
        "winning_output": {"page_num": 2, "text": "Page 2 table", "status": "success"},
    }
    (doc_b / "pages" / "00002.json").write_text(json.dumps(p2_clean, indent=2), encoding="utf-8")
    (doc_b / "pages" / "00002.md").write_text("Page 2 table", encoding="utf-8")
    (doc_b / f"{_DOC}.md").write_text(
        f"## Page 1\n\n{_BROKEN_NATIVE}\n\n## Page 2\n\nPage 2 table\n", encoding="utf-8"
    )
    alog_b = json.loads((doc_b / "audit_log.json").read_text(encoding="utf-8"))
    alog_b["events"].insert(
        0, {"page_num": 1, "kind": "table_structure_failed", "detail": "native split"}
    )
    (doc_b / "audit_log.json").write_text(json.dumps(alog_b, indent=2), encoding="utf-8")
    (doc_b / "tables_trust.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{_DOC}.pdf",
                "untrusted_page_count": 2,
                "untrusted_pages": [1, 2],
                "table_flags_n": 2,
                "counts_by_kind": {"table_structure_failed": 1, "dualpass_flagged": 1},
                "resolved_by_escalation": [],
                "patch_eligible_pages": [2],
                "pages": {
                    "1": {
                        "flagged": True,
                        "reasons": ["table_structure_failed"],
                        "patch_eligible": False,
                        "details": ["table_structure_failed: native split"],
                    },
                    "2": {
                        "flagged": True,
                        "reasons": ["dualpass_flagged"],
                        "patch_eligible": True,
                        "details": ["dualpass_flagged: number mismatch"],
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for p in (doc_b / "metadata.json", out_b / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["pages"] = 2
        target["pages_succeeded"] = 1
        target["pages_warned"] = 1
        target["error"] = (
            "page(s) 1 did not finish with status success and a passing audit; "
            "untrusted tables on 2 page(s), 2 flag(s) (see tables_trust.json)"
        )
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    rdir_b = _write_readings(tmp_path / "trust_p2")
    res_b = ncfail.refinalize_document(doc_b, rdir_b, apply=True)
    assert [r.outcome for r in res_b] == ["verified"]

    meta_b = json.loads((doc_b / "metadata.json").read_text(encoding="utf-8"))
    root_b = json.loads((out_b / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    expected_err_b = "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)"
    assert meta_b["status"] == "partial"
    assert meta_b["error"] == expected_err_b
    assert root_b["status"] == "partial"
    assert root_b["error"] == expected_err_b

    trust_b = json.loads((doc_b / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust_b["untrusted_pages"] == [2]
    assert trust_b["untrusted_page_count"] == 1
    assert trust_b["table_flags_n"] == 1
    assert trust_b["counts_by_kind"] == {"dualpass_flagged": 1}
    assert trust_b["patch_eligible_pages"] == [2]
    assert list(trust_b["pages"]) == ["2"]


def test_crash_recovery_heals_stale_tables_trust_and_error_note(tmp_path: Path) -> None:
    """GH-1462: when sidecar 1 was already committed with ``native_coverage_two_reader_verified``
    but ``tables_trust.json`` and ``metadata.json`` still carry stale pre-commit entries,
    dry-run writes nothing and ``apply=True`` heals trust, error, and status."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    alog["events"].insert(
        0, {"page_num": 1, "kind": "table_structure_failed", "detail": "native split"}
    )
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")
    assert [r.outcome for r in ncfail.refinalize_document(doc_dir, rdir, apply=True)] == [
        "verified"
    ]

    # Simulate pre-sync crash state after sidecar commit.
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{_DOC}.pdf",
                "untrusted_page_count": 1,
                "untrusted_pages": [1],
                "table_flags_n": 1,
                "counts_by_kind": {"table_structure_failed": 1},
                "pages": {"1": {"flagged": True, "reasons": ["table_structure_failed"]}},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["status"] = "partial"
        target["error"] = (
            "page(s) 1 did not finish with status success and a passing audit; "
            "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)"
        )
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    before_dry = _snapshot(out)
    assert ncfail.refinalize_document(doc_dir, rdir, apply=False) == []
    assert _snapshot(out) == before_dry

    assert ncfail.refinalize_document(doc_dir, rdir, apply=True) == []
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed" and not meta.get("error")
    assert root_entry["status"] == "completed" and not root_entry.get("error")
    assert trust["untrusted_pages"] == []
    assert trust["pages"] == {}


@pytest.mark.parametrize("fail_target", [ncfail.LOG_NAME, "00001.json"])
def test_crash_before_sidecar_commit_leaves_tables_trust_intact_and_recovers(
    tmp_path: Path, monkeypatch, fail_target: str
) -> None:
    """Blocker #1: crashing after ``audit_log.json`` write and before/at sidecar commit must
    NOT prune ``tables_trust.json``; rerun recovers cleanly and prunes only after commit."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)

    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    alog["events"].insert(
        0, {"page_num": 1, "kind": "table_structure_failed", "detail": "native split"}
    )
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")

    trust_payload = {
        "pdf_filename": f"{_DOC}.pdf",
        "untrusted_page_count": 1,
        "untrusted_pages": [1],
        "table_flags_n": 1,
        "counts_by_kind": {"table_structure_failed": 1},
        "resolved_by_escalation": [],
        "patch_eligible_pages": [],
        "pages": {
            "1": {
                "flagged": True,
                "reasons": ["table_structure_failed"],
                "patch_eligible": False,
                "details": ["table_structure_failed: native split"],
            }
        },
    }
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(trust_payload, indent=2), encoding="utf-8"
    )
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["error"] = (
            "page(s) 1 did not finish with status success and a passing audit; "
            "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)"
        )
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    old_sidecar_bytes = (doc_dir / "pages" / "00001.json").read_bytes()
    old_trust_bytes = (doc_dir / "tables_trust.json").read_bytes()
    real_write_json = ncfail.write_json

    def crash_before_sidecar(path: Path, data: dict) -> None:
        if path.name == fail_target:
            raise OSError(f"simulated crash writing {fail_target}")
        real_write_json(path, data)

    with monkeypatch.context() as m:
        m.setattr(ncfail, "write_json", crash_before_sidecar)
        rc = ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"])
    assert rc == 1

    # audit_log.json was already updated, yet sidecar and tables_trust.json remain intact.
    alog_mid = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    assert any(
        e.get("kind") == ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND for e in alog_mid["events"]
    )
    assert (doc_dir / "pages" / "00001.json").read_bytes() == old_sidecar_bytes
    assert (doc_dir / "tables_trust.json").read_bytes() == old_trust_bytes

    # Rerun without the fault: commits sidecar, then prunes tables_trust.json & heals metadata.
    assert ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"]) == 0
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "success" and sc["audit_passed"] is True
    trust_after = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust_after["untrusted_pages"] == [] and trust_after["pages"] == {}
    meta_after = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta_after["status"] == "completed" and not meta_after.get("error")
    alog_after = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    assert (
        sum(
            1
            for e in alog_after["events"]
            if e.get("kind") == ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND
        )
        == 1
    )


@pytest.mark.parametrize(
    "trust_text",
    [
        json.dumps({"pages": "damaged", "untrusted_pages": []}),
        json.dumps({"pages": []}),
        json.dumps({}),
        json.dumps({"pages": {}, "untrusted_pages": [], "untrusted_page_count": 1}),
        json.dumps(
            {
                "pages": {},
                "untrusted_pages": [],
                "counts_by_kind": {"table_structure_failed": 1},
                "patch_eligible_pages": [2],
            }
        ),
        json.dumps(
            {
                "pages": {"1": {"reasons": ["table_structure_failed"]}},
                "untrusted_pages": [1],
                "counts_by_kind": {},
            }
        ),
        json.dumps(
            {
                "pages": {"1": {"reasons": ["table_structure_failed"]}},
                "untrusted_pages": [1],
                "patch_eligible_pages": [2],
            }
        ),
        json.dumps(
            {
                "pages": {"1": {"reasons": ["table_structure_failed"]}},
                "untrusted_pages": [1],
                "patch_eligible_pages": [0],
            }
        ),
        json.dumps(
            {
                "pages": {"1": {"reasons": ["table_structure_failed"]}},
                "untrusted_pages": [1],
                "counts_by_kind": {"table_structure_failed": -1},
            }
        ),
        json.dumps(
            {
                "pages": {
                    "1": {"reasons": ["table_structure_failed"]},
                    "2": {"reasons": ["dualpass_flagged"], "row_corroboration_failed": False},
                },
                "untrusted_pages": [1, 2],
                "row_corroboration_failed_pages": [2],
            }
        ),
        json.dumps(
            {
                "pages": {
                    "1": {"reasons": ["table_structure_failed"]},
                    "2": {"reasons": ["dualpass_flagged"], "patch_eligible": False},
                },
                "untrusted_pages": [1, 2],
                "patch_eligible_pages": [2],
            }
        ),
        None,
    ],
    ids=[
        "pages-str",
        "pages-list",
        "empty-dict",
        "mismatched-count",
        "contradictory-empty-with-counts-and-patch-eligible",
        "contradictory-nonempty-with-zero-counts",
        "contradictory-patch-eligible-not-subset",
        "contradictory-patch-eligible-non-positive",
        "contradictory-negative-count",
        "contradictory-row-corroboration-failed-bool",
        "contradictory-patch-eligible-bool",
        "missing-file",
    ],
)
def test_malformed_or_missing_tables_trust_preserves_file_note_and_partial_status(
    tmp_path: Path, trust_text: str | None
) -> None:
    """Blocker #2: missing or structurally malformed ``tables_trust.json`` must NEVER drop an
    existing trust warning note or promote the document to ``completed``."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    trust_note_str = "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)"
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["error"] = (
            f"page(s) 1 did not finish with status success and a passing audit; {trust_note_str}"
        )
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    trust_path = doc_dir / "tables_trust.json"
    if trust_text is not None:
        trust_path.write_text(trust_text, encoding="utf-8")

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]

    if trust_text is not None:
        assert trust_path.read_text(encoding="utf-8") == trust_text
    else:
        assert not trust_path.exists()

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    assert meta["status"] == "partial"
    assert meta.get("error") == trust_note_str
    assert root_entry["status"] == "partial"
    assert root_entry.get("error") == trust_note_str

    # Re-applying is a 0-byte no-op and still preserves file, warning note, and partial status.
    snap = _snapshot(out)
    assert ncfail.refinalize_document(doc_dir, rdir, apply=True) == []
    assert _snapshot(out) == snap


@pytest.mark.parametrize(
    "case",
    [
        "sidecar_distrust_after_verified",
        "audit_log_distrust_without_verified",
        "audit_log_distrust_after_verified",
        "missing_audit_log",
        "empty_audit_log",
        "sibling_only_verified_in_audit_log",
    ],
)
def test_distrust_after_verified_or_unlogged_verification_never_prunes_tables_trust(
    tmp_path: Path, case: str
) -> None:
    """Blocker #3 + Astra P0: ``_verified_ncfail_pages`` must fail closed unless verification
    for the page itself supersedes distrust in both sidecar and ``audit_log.json``."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    assert [r.outcome for r in ncfail.refinalize_document(doc_dir, rdir, apply=True)] == [
        "verified"
    ]

    distrust_ev = {
        "page_num": 1,
        "kind": "table_structure_failed",
        "detail": "late table distrust",
    }
    verified_ev = {
        "page_num": 1,
        "kind": ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND,
        "engine": ncfail.TOOL,
        "detail": "verified",
    }

    sc_path = doc_dir / "pages" / "00001.json"
    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    alog_path = doc_dir / "audit_log.json"
    if case == "sidecar_distrust_after_verified":
        sc["audit_events"].append(distrust_ev)
        sc_path.write_text(json.dumps(sc, indent=2), encoding="utf-8")
    elif case == "audit_log_distrust_without_verified":
        alog_path.write_text(json.dumps({"events": [distrust_ev]}, indent=2), encoding="utf-8")
    elif case == "audit_log_distrust_after_verified":
        alog_path.write_text(
            json.dumps({"events": [verified_ev, distrust_ev]}, indent=2), encoding="utf-8"
        )
    elif case == "missing_audit_log":
        alog_path.unlink()
    elif case == "empty_audit_log":
        alog_path.write_text(json.dumps({"events": []}, indent=2), encoding="utf-8")
    elif case == "sibling_only_verified_in_audit_log":
        sib_verified = {**verified_ev, "page_num": 2}
        alog_path.write_text(
            json.dumps({"events": [distrust_ev, sib_verified]}, indent=2), encoding="utf-8"
        )

    trust_payload = {
        "pdf_filename": f"{_DOC}.pdf",
        "untrusted_page_count": 1,
        "untrusted_pages": [1],
        "table_flags_n": 1,
        "counts_by_kind": {"table_structure_failed": 1},
        "pages": {"1": {"flagged": True, "reasons": ["table_structure_failed"]}},
    }
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(trust_payload, indent=2), encoding="utf-8"
    )
    trust_note_str = "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)"
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["status"] = "partial"
        target["error"] = trust_note_str
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    old_trust_bytes = (doc_dir / "tables_trust.json").read_bytes()
    assert ncfail.refinalize_document(doc_dir, rdir, apply=True) == []

    assert (doc_dir / "tables_trust.json").read_bytes() == old_trust_bytes
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    assert meta["status"] == "partial" and meta.get("error") == trust_note_str
    assert root_entry["status"] == "partial" and root_entry.get("error") == trust_note_str


@pytest.mark.parametrize("trigger", ["only_stale_error", "only_stale_trust"])
def test_isolated_recovery_triggers_heal_stale_error_or_stale_trust(
    tmp_path: Path, trigger: str
) -> None:
    """Blocker #4: when page counts and ``status='completed'`` are already current and ONLY a
    stale error note OR ONLY stale ``tables_trust.json`` remains, ``apply=True`` heals it."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    alog["events"].insert(
        0, {"page_num": 1, "kind": "table_structure_failed", "detail": "native split"}
    )
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")
    assert [r.outcome for r in ncfail.refinalize_document(doc_dir, rdir, apply=True)] == [
        "verified"
    ]

    if trigger == "only_stale_error":
        for p in (doc_dir / "metadata.json", out / "metadata.json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
            assert target["status"] == "completed" and target["pages_succeeded"] == 1
            target["error"] = "page(s) 1 did not finish with status success and a passing audit"
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        (doc_dir / "tables_trust.json").write_text(
            json.dumps(
                {
                    "pdf_filename": f"{_DOC}.pdf",
                    "untrusted_page_count": 1,
                    "untrusted_pages": [1],
                    "table_flags_n": 1,
                    "counts_by_kind": {"table_structure_failed": 1},
                    "pages": {"1": {"flagged": True, "reasons": ["table_structure_failed"]}},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    before_dry = _snapshot(out)
    assert ncfail.refinalize_document(doc_dir, rdir, apply=False) == []
    assert _snapshot(out) == before_dry

    assert ncfail.refinalize_document(doc_dir, rdir, apply=True) == []
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    assert meta["status"] == "completed" and not meta.get("error")
    assert root_entry["status"] == "completed" and not root_entry.get("error")
    if trigger == "only_stale_trust":
        trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
        assert trust["untrusted_pages"] == [] and trust["pages"] == {}

    after = _snapshot(out)
    assert ncfail.refinalize_document(doc_dir, rdir, apply=True) == []
    assert _snapshot(out) == after


@pytest.mark.parametrize(
    ("reasons", "pre_distrust_kinds", "expected_reasons"),
    [
        (["disputed table"], [], ["disputed table"]),
        (["disputed table"], ["table_structure_failed"], ["disputed table"]),
        (["dualpass_flagged"], ["table_structure_failed"], ["dualpass_flagged"]),
        (
            ["table_structure_failed", "disputed table"],
            ["table_structure_failed"],
            ["disputed table"],
        ),
    ],
    ids=[
        "disputed-table-no-log-distrust",
        "disputed-table-with-unrelated-log-distrust",
        "unbacked-kind-with-other-log-distrust",
        "mixed-prunes-only-backed-reason",
    ],
)
def test_unexplained_or_unbacked_trust_reasons_stay_partial(
    tmp_path: Path,
    reasons: list[str],
    pre_distrust_kinds: list[str],
    expected_reasons: list[str],
) -> None:
    """Fable P0: only reasons backed by pre-verification ``TABLE_DISTRUST_KINDS`` events in
    ``audit_log.json`` may be pruned; unexplained reasons (e.g. ``'disputed table'``) remain
    and keep the document ``partial``."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    for kind in pre_distrust_kinds:
        alog["events"].insert(0, {"page_num": 1, "kind": kind, "detail": f"{kind} detail"})
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")

    trust_payload = {
        "pdf_filename": f"{_DOC}.pdf",
        "untrusted_page_count": 1,
        "untrusted_pages": [1],
        "table_flags_n": len(reasons),
        "counts_by_kind": {r: 1 for r in reasons},
        "pages": {
            "1": {
                "flagged": True,
                "reasons": list(reasons),
                "details": [f"{r}: detail" for r in reasons],
            }
        },
    }
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(trust_payload, indent=2), encoding="utf-8"
    )
    trust_note_str = (
        f"untrusted tables on 1 page(s), {len(reasons)} flag(s) (see tables_trust.json)"
    )
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["error"] = f"{pages_not_success_note([1])}; {trust_note_str}"
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    before_trust_bytes = (doc_dir / "tables_trust.json").read_bytes()
    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]

    if expected_reasons == reasons:
        assert (doc_dir / "tables_trust.json").read_bytes() == before_trust_bytes
    trust_after = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust_after["untrusted_pages"] == [1]
    assert trust_after["pages"]["1"]["reasons"] == expected_reasons
    assert trust_after["table_flags_n"] == len(expected_reasons)
    assert trust_after["counts_by_kind"] == {r: 1 for r in expected_reasons}

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    expected_note = (
        f"untrusted tables on 1 page(s), {len(expected_reasons)} flag(s) (see tables_trust.json)"
    )
    assert meta["status"] == "partial" and meta.get("error") == expected_note
    assert root_entry["status"] == "partial" and root_entry.get("error") == expected_note


@pytest.mark.parametrize(
    ("trust_payload", "pre_distrust"),
    [
        (
            {
                "untrusted_pages": [1],
                "untrusted_page_count": 1,
                "table_flags_n": 1,
                "counts_by_kind": {"table_structure_failed": 1},
            },
            True,
        ),
        (
            {"untrusted_pages": [1]},
            True,
        ),
        (
            {"untrusted_pages": [1]},
            False,
        ),
        (
            {"untrusted_pages": [{"page_num": 1, "reasons": ["disputed table"]}]},
            True,
        ),
        (
            {
                "untrusted_pages": [1, 2],
                "untrusted_page_count": 2,
                "table_flags_n": 5,
            },
            True,
        ),
    ],
    ids=[
        "list-only-with-counts-and-backing-event",
        "list-only-bare-int-with-backing-event",
        "list-only-bare-int-without-backing-event",
        "list-only-dict-entry",
        "list-only-remaining-pages",
    ],
)
def test_list_only_tables_trust_respects_backing_events_and_preserves_counts(
    tmp_path: Path,
    trust_payload: dict,
    pre_distrust: bool,
) -> None:
    """Fable P0/P1 + Astra P0 #1: list-only ``tables_trust.json`` shapes (no ``pages`` dict)
    are NEVER pruned — preserved byte-for-byte and keep the document ``partial``."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    if any(ncfail._trust_entry_page(item) == 2 for item in trust_payload["untrusted_pages"]):
        p2 = {
            "page_num": 2,
            "terminal": True,
            "status": "success",
            "failure_mode": "none",
            "audit_passed": True,
            "engine": "qwen",
            "winning_output": {"page_num": 2, "text": "Page 2", "status": "success"},
        }
        (doc_dir / "pages" / "00002.json").write_text(json.dumps(p2, indent=2), encoding="utf-8")
        (doc_dir / "pages" / "00002.md").write_text("Page 2", encoding="utf-8")
        (doc_dir / f"{_DOC}.md").write_text(
            f"## Page 1\n\n{_BROKEN_NATIVE}\n\n## Page 2\n\nPage 2\n", encoding="utf-8"
        )
        for p in (doc_dir / "metadata.json", out / "metadata.json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
            target["pages"] = 2
            target["pages_succeeded"] = 1
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    if pre_distrust:
        alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
        alog["events"].insert(
            0, {"page_num": 1, "kind": "table_structure_failed", "detail": "native split"}
        )
        (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")

    (doc_dir / "tables_trust.json").write_text(
        json.dumps(trust_payload, indent=2), encoding="utf-8"
    )
    before_bytes = (doc_dir / "tables_trust.json").read_bytes()

    ncfail.refinalize_document(doc_dir, rdir, apply=True)
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    assert meta["status"] == "partial"
    assert root_entry["status"] == "partial"
    assert (doc_dir / "tables_trust.json").read_bytes() == before_bytes


def test_advisory_block_with_mismatched_pages_and_pages_detail_is_preserved_intact(
    tmp_path: Path,
) -> None:
    """Astra P1 #4: when ``native_cell_advisory['pages']`` has [1, 2] but ``pages_detail``
    only covers page 1, verifying page 1 MUST preserve the advisory block intact."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    alog["events"].insert(
        0, {"page_num": 1, "kind": "native_cell_check_contradicted", "detail": "cell mismatch"}
    )
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")

    advisory_block = {
        "page_count": 2,
        "pages": [1, 2],
        "table_flags_n": 2,
        "counts_by_kind": {"native_cell_check_contradicted": 2},
        "pages_detail": {
            "1": {
                "flagged": True,
                "reasons": ["native_cell_check_contradicted"],
                "details": ["advisory: native_cell_check_contradicted: cell mismatch"],
            }
        },
    }
    trust_payload = {
        "pdf_filename": f"{_DOC}.pdf",
        "untrusted_page_count": 0,
        "untrusted_pages": [],
        "table_flags_n": 0,
        "counts_by_kind": {},
        "pages": {},
        "native_cell_advisory": advisory_block,
    }
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(trust_payload, indent=2), encoding="utf-8"
    )
    before_bytes = (doc_dir / "tables_trust.json").read_bytes()

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]
    assert (doc_dir / "tables_trust.json").read_bytes() == before_bytes


def test_higher_multiplicity_untouched_pages_preserves_tables_trust_byte_for_byte(
    tmp_path: Path,
) -> None:
    """Astra P1 #2 + Fable P2: when page 1 has reasons [A], page 2 has reasons [B], and
    ``counts_by_kind`` has ``{A: 1, B: 3}`` with ``table_flags_n=4``, verifying page 1 MUST
    preserve ``tables_trust.json`` byte-for-byte instead of shrinking B to 1."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    p2 = {
        "page_num": 2,
        "terminal": True,
        "status": "success",
        "failure_mode": "none",
        "audit_passed": True,
        "engine": "qwen",
        "winning_output": {"page_num": 2, "text": "Page 2", "status": "success"},
    }
    (doc_dir / "pages" / "00002.json").write_text(json.dumps(p2, indent=2), encoding="utf-8")
    (doc_dir / "pages" / "00002.md").write_text("Page 2", encoding="utf-8")
    (doc_dir / f"{_DOC}.md").write_text(
        f"## Page 1\n\n{_BROKEN_NATIVE}\n\n## Page 2\n\nPage 2\n", encoding="utf-8"
    )

    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    alog["events"].insert(
        0, {"page_num": 1, "kind": "table_structure_failed", "detail": "native split"}
    )
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")

    trust_payload = {
        "pdf_filename": f"{_DOC}.pdf",
        "untrusted_page_count": 2,
        "untrusted_pages": [1, 2],
        "table_flags_n": 4,
        "counts_by_kind": {"table_structure_failed": 1, "dualpass_flagged": 3},
        "pages": {
            "1": {
                "flagged": True,
                "reasons": ["table_structure_failed"],
                "details": ["table_structure_failed: native split"],
            },
            "2": {
                "flagged": True,
                "reasons": ["dualpass_flagged"],
                "details": ["dualpass_flagged: cell mismatch"],
            },
        },
    }
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(trust_payload, indent=2), encoding="utf-8"
    )
    before_bytes = (doc_dir / "tables_trust.json").read_bytes()

    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["pages"] = 2
        target["pages_succeeded"] = 1
        target["error"] = (
            f"{pages_not_success_note([1])}; untrusted tables on 2 page(s), 4 flag(s) "
            "(see tables_trust.json)"
        )
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]
    assert (doc_dir / "tables_trust.json").read_bytes() == before_bytes
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert meta["error"] == "untrusted tables on 2 page(s), 4 flag(s) (see tables_trust.json)"


def test_prune_page_trust_record_avoids_detail_prefix_collision() -> None:
    """Fable P2: pruning reason ``foo`` must not strip detail ``foo_bar: ...``."""
    rec = {
        "flagged": True,
        "reasons": ["foo", "foo_bar"],
        "details": [
            "foo",
            "foo: exact match",
            "foo space detail",
            "foo_bar: must survive",
            "advisory: foo: adv match",
            "advisory: foo_bar: adv must survive",
        ],
    }
    updated, changed = ncfail._prune_page_trust_record(rec, {"foo"}, advisory=True)
    assert changed is True
    assert updated is not None
    assert updated["reasons"] == ["foo_bar"]
    assert updated["details"] == ["foo_bar: must survive", "advisory: foo_bar: adv must survive"]


def test_untouched_tables_trust_preserves_exact_bytes_and_multi_flag_counts(
    tmp_path: Path,
) -> None:
    """Astra P1: when no page/reason in ``tables_trust.json`` is removed, the file must be
    preserved byte-identically without rewriting ``table_flags_n`` or ``counts_by_kind``."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    p2 = {
        "page_num": 2,
        "terminal": True,
        "status": "success",
        "failure_mode": "none",
        "audit_passed": True,
        "engine": "qwen",
        "winning_output": {"page_num": 2, "text": "Page 2", "status": "success"},
    }
    (doc_dir / "pages" / "00002.json").write_text(json.dumps(p2, indent=2), encoding="utf-8")
    (doc_dir / "pages" / "00002.md").write_text("Page 2", encoding="utf-8")
    (doc_dir / f"{_DOC}.md").write_text(
        f"## Page 1\n\n{_BROKEN_NATIVE}\n\n## Page 2\n\nPage 2\n", encoding="utf-8"
    )
    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    alog["events"].insert(
        0, {"page_num": 1, "kind": "table_structure_failed", "detail": "native split"}
    )
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")

    # Page 2 had 2 dualpass_flagged events (deduped in reasons, counted as 2 in summary fields).
    trust_payload = {
        "pdf_filename": f"{_DOC}.pdf",
        "untrusted_page_count": 1,
        "untrusted_pages": [2],
        "table_flags_n": 2,
        "counts_by_kind": {"dualpass_flagged": 2},
        "pages": {
            "2": {
                "flagged": True,
                "reasons": ["dualpass_flagged"],
                "details": ["dualpass_flagged: t1", "dualpass_flagged: t2"],
            }
        },
    }
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(trust_payload, indent=2), encoding="utf-8"
    )
    before_trust_bytes = (doc_dir / "tables_trust.json").read_bytes()

    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["pages"] = 2
        target["pages_succeeded"] = 1
        target["error"] = (
            f"{pages_not_success_note([1])}; untrusted tables on 1 page(s), 2 flag(s) "
            "(see tables_trust.json)"
        )
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert (doc_dir / "tables_trust.json").read_bytes() == before_trust_bytes
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert meta["error"] == "untrusted tables on 1 page(s), 2 flag(s) (see tables_trust.json)"


@pytest.mark.parametrize("case", ["failing_verdict_dict", "winning_audit_false"])
def test_unfinished_pages_uses_production_published_audit_passed_predicate(
    tmp_path: Path, case: str
) -> None:
    """Fable P1: a sidecar claiming ``status='success'`` and ``audit_passed=True`` while its
    ``verdict`` still carries a ``FAIL`` clause (or ``winning_output.audit_passed=False``) is
    unfinished under ``published_audit_passed`` and keeps ``pages_not_success_note``."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)
    if case == "failing_verdict_dict":
        verdict = {
            "page_num": 2,
            "clauses": [
                {
                    "check": Check.TEXT_LAYER_NUMBERS.value,
                    "result": CheckResult.FAIL.value,
                    "scope": "page",
                    "reason": "stale fail clause",
                }
            ],
        }
        win_audit_passed = True
    else:
        verdict = {"page_num": 2, "clauses": []}
        win_audit_passed = False
    p2_bad = {
        "page_num": 2,
        "terminal": True,
        "status": "success",
        "failure_mode": "none",
        "audit_passed": True,
        "engine": "qwen",
        "verdict": verdict,
        "winning_output": {
            "page_num": 2,
            "text": "Page 2",
            "status": "success",
            "audit_passed": win_audit_passed,
        },
    }
    (doc_dir / "pages" / "00002.json").write_text(json.dumps(p2_bad, indent=2), encoding="utf-8")
    (doc_dir / "pages" / "00002.md").write_text("Page 2", encoding="utf-8")
    (doc_dir / f"{_DOC}.md").write_text(
        f"## Page 1\n\n{_BROKEN_NATIVE}\n\n## Page 2\n\nPage 2\n", encoding="utf-8"
    )
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["pages"] = 2
        target["pages_succeeded"] = 1
        target["error"] = pages_not_success_note([1, 2])
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    ncfail.refinalize_document(doc_dir, rdir, apply=True)
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    assert meta["status"] == "partial"
    assert meta["error"] == pages_not_success_note([2])
    assert root_entry["status"] == "partial"
    assert root_entry["error"] == pages_not_success_note([2])


def test_production_writer_tables_trust_heals_cleanly_to_completed(tmp_path: Path) -> None:
    """Fable P1: ``tables_trust.json`` and ``audit_log.json`` emitted by the production
    ``build_tables_trust`` / ``RunAudit`` writers heal cleanly to ``completed``."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)

    events = [
        AuditEvent(
            page_num=1,
            kind="table_structure_failed",
            engine="native",
            detail="native grid split",
        ),
        AuditEvent(
            page_num=1,
            kind="text_ink_unread_retained",
            engine="native",
            detail="uncovered ink",
        ),
    ]
    RunAudit(pdf_filename=f"{_DOC}.pdf", events=events).save(doc_dir / "audit_log.json")
    trust = build_tables_trust(f"{_DOC}.pdf", events)
    trust.save(doc_dir / "tables_trust.json")
    initial_err = f"{pages_not_success_note([1])}; {trust_note(trust)}"
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["error"] = initial_err
        target["tables"] = {
            "shipped_text": 0,
            "verified_text": 0,
            "unverified_text": 0,
            "withheld": 0,
        }
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    trust_after = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed" and not meta.get("error")
    assert root_entry["status"] == "completed" and not root_entry.get("error")
    assert trust_after["untrusted_pages"] == []
    assert trust_after["untrusted_page_count"] == 0
    assert trust_after["table_flags_n"] == 0
    assert trust_after["counts_by_kind"] == {}
    assert trust_after["patch_eligible_pages"] == []
    assert trust_after["pages"] == {}

    snap = _snapshot(out)
    assert ncfail.refinalize_document(doc_dir, rdir, apply=True) == []
    assert _snapshot(out) == snap


def test_non_resolvable_distrust_kinds_and_well_formed_advisory_are_never_pruned(
    tmp_path: Path,
) -> None:
    """GH-1462 (gitty #1): two-reader consensus NEVER clears
    ``NON_RESOLVABLE_DISTRUST_KINDS`` (such as ``table_row_binding_contradicted``
    or ``native_cell_check_contradicted`` in a well-formed ``native_cell_advisory``
    block), so the trust entry, warning note, and ``partial`` status survive."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)

    events = [
        AuditEvent(
            page_num=1,
            kind="table_row_binding_contradicted",
            engine="native",
            detail="row label mismatch",
        ),
        AuditEvent(
            page_num=1,
            kind="native_cell_check_contradicted",
            engine="native",
            detail="cell mismatch",
        ),
    ]
    RunAudit(pdf_filename=f"{_DOC}.pdf", events=events).save(doc_dir / "audit_log.json")
    trust = build_tables_trust(f"{_DOC}.pdf", events)
    trust_dict = trust.to_dict()
    trust_dict["native_cell_advisory"] = {
        "pages": [1],
        "page_count": 1,
        "counts_by_kind": {"native_cell_check_contradicted": 1},
        "pages_detail": {
            "1": {
                "reasons": ["native_cell_check_contradicted"],
                "details": ["native_cell_check_contradicted: cell mismatch"],
            }
        },
    }
    (doc_dir / "tables_trust.json").write_text(json.dumps(trust_dict, indent=2), encoding="utf-8")
    initial_err = f"{pages_not_success_note([1])}; {trust_note(trust)}"
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["error"] = initial_err
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_entry = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["files"][
        f"{_DOC}.pdf"
    ]
    trust_after = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert root_entry["status"] == "partial"
    assert "untrusted tables on 1 page(s)" in (meta.get("error") or "")
    assert "untrusted tables on 1 page(s)" in (root_entry.get("error") or "")
    assert 1 in trust_after["untrusted_pages"]
    assert "table_row_binding_contradicted" in trust_after["pages"]["1"]["reasons"]
    assert trust_after["native_cell_advisory"]["pages"] == [1]
    assert "1" in trust_after["native_cell_advisory"]["pages_detail"]


def test_surviving_table_doubt_or_warn_table_clause_blocks_trust_pruning(
    tmp_path: Path,
) -> None:
    """GH-1462 (gitty #2): a SUCCESS, ``audit_passed=True`` verified page that
    still carries ``table_disputed`` on its winner (so ``_sidecar_is_finished``
    is True and only the table-doubt skip blocks pruning) must NOT have its
    ``tables_trust.json`` entry pruned."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)

    # First run ncfail apply so page 1 is verified, SUCCESS, audit_passed=True,
    # then set table_disputed on the winning_output alongside a pre-verification
    # table_structure_failed distrust event and stale tables_trust.json so
    # _sidecar_is_finished is True and only the table-doubt skip blocks pruning.
    events = [
        AuditEvent(
            page_num=1,
            kind="table_structure_failed",
            engine="native",
            detail="native grid split",
        )
    ]
    RunAudit(pdf_filename=f"{_DOC}.pdf", events=events).save(doc_dir / "audit_log.json")
    trust = build_tables_trust(f"{_DOC}.pdf", events)
    trust.save(doc_dir / "tables_trust.json")
    initial_err = f"{pages_not_success_note([1])}; {trust_note(trust)}"
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["error"] = initial_err
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # Mark page 1 already verified + SUCCESS + audit_passed=True, with table_disputed set.
    sp = next((doc_dir / "pages").glob("*.json"))
    sc = json.loads(sp.read_text(encoding="utf-8"))
    sc["status"] = "success"
    sc["audit_passed"] = True
    sc["verdict"] = {"page_num": 1, "clauses": []}
    sc["audit_events"] = [
        {"page_num": 1, "kind": "table_structure_failed", "engine": "native"},
        {"page_num": 1, "kind": ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND},
    ]
    sc["winning_output"]["status"] = "success"
    sc["winning_output"]["audit_passed"] = True
    sc["winning_output"]["table_disputed"] = "column mismatch unresolved"
    sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")

    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    alog["events"].append({"page_num": 1, "kind": ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND})
    (doc_dir / "audit_log.json").write_text(json.dumps(alog, indent=2), encoding="utf-8")

    ncfail.refinalize_document(doc_dir, rdir, apply=True)

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    trust_after = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert 1 in trust_after["untrusted_pages"]
    assert "table_structure_failed" in trust_after["pages"]["1"]["reasons"]
    assert "untrusted tables on 1 page(s)" in (meta.get("error") or "")


def test_legacy_missing_pages_count_preserves_not_success_note(tmp_path: Path) -> None:
    """GH-1462 (gitty #3): when legacy ``metadata.json`` lacks ``pages`` (0),
    recomputing ``error`` must preserve the existing not-success note rather than
    dropping the reason while staying ``partial``."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)

    initial_note = pages_not_success_note([1, 2])
    for p in (doc_dir / "metadata.json", out / "metadata.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        target = data["files"][f"{_DOC}.pdf"] if "files" in data else data
        target["pages"] = 0
        target["error"] = initial_note
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["verified"]

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert meta.get("error") == initial_note


def test_ncfail_clears_stale_root_only_tables_when_counts_unknown_and_converges(
    tmp_path: Path,
) -> None:
    """GH-1419 (Fable + Astra): when metadata is otherwise synchronized, page
    counts are unknown (corrupt sibling sidecar), and stale ``tables`` remains
    only in the root index entry, ``ncfail`` clears it and a second run converges
    with zero further changes."""
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path)

    # Start with a 2-page doc where page 1 is already cleanly synced and page 2's
    # sidecar is corrupted on disk (so count_from_sidecars returns None).
    sp1 = next((doc_dir / "pages").glob("*.json"))
    sc1 = json.loads(sp1.read_text(encoding="utf-8"))
    sc1["status"] = "success"
    sc1["audit_passed"] = True
    sc1["failure_mode"] = "none"
    sc1["text_coverage"] = "verified_two_reader"
    sc1["audit_events"] = [{"page_num": 1, "kind": ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND}]
    sc1["verdict"] = {"page_num": 1, "clauses": []}
    sc1["winning_output"]["status"] = "success"
    sc1["winning_output"]["audit_passed"] = True
    sp1.write_text(json.dumps(sc1, indent=2), encoding="utf-8")
    # Page 2's sidecar is absent on disk while metadata declares pages=2,
    # so count_from_sidecars returns None.

    # Sync doc metadata (no "tables" key) and put stale "tables" ONLY in root entry.
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    meta["pages"] = 2
    meta["status"] = "partial"
    meta["pages_succeeded"] = 1
    meta["pages_failed"] = 0
    meta["pages_warning"] = 0
    meta.pop("tables", None)
    meta.pop("error", None)
    (doc_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    root = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    entry = root["files"][f"{_DOC}.pdf"]
    entry["pages"] = 2
    entry["status"] = "partial"
    entry["pages_succeeded"] = 1
    entry["pages_failed"] = 0
    entry["pages_warning"] = 0
    entry.pop("error", None)
    entry["tables"] = {
        "shipped_text": 1,
        "verified_text": 1,
        "unverified_text": 0,
        "withheld": 0,
    }
    (out / "metadata.json").write_text(json.dumps(root, indent=2), encoding="utf-8")

    # First apply clears stale root-only tables block.
    ncfail.refinalize_document(doc_dir, rdir, apply=True)
    root_after = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert "tables" not in root_after["files"][f"{_DOC}.pdf"]
    meta_after = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "tables" not in meta_after

    # Second apply converges cleanly (no further sync needed, exact snapshot unchanged).
    snap = _snapshot(out)
    assert ncfail.refinalize_document(doc_dir, rdir, apply=True) == []
    assert _snapshot(out) == snap
