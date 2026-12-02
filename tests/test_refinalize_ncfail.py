"""Tests for ``socr-refinalize-ncfail`` (two-reader recovery for ``native_coverage=FAIL`` pages).

Hermetic: no live provider or ollama. Pins fail-closed invariants, atomic writes, idempotence,
unrelated-clause preservation, and resume replay allowlist membership.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from socr.core.marks import Check, CheckResult, page_unchecked_clause_mark
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.refinalize import ncfail

_CHECKSUM = "sha256:abc123deadbeef"
_DOC = "fed-2003-greenbook"

_BROKEN_NATIVE = (
    "> [page 1 unchecked: native_coverage=FAIL; scope=page; "
    "reason=text-like ink on this page has no visible text layer over it]\n\n"
    "II-7\n\n"
    "l production edged up 0.1 percent in May.\n\n"
    "Total industria\n\n"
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


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _make_run(
    tmp_path: Path,
    *,
    body: str = _BROKEN_NATIVE,
    extra_clauses: list[dict] | None = None,
    native_only: bool = False,
    frag_text: str | None = None,
) -> tuple[Path, Path]:
    out = tmp_path / "out"
    doc_dir = out / _DOC
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True)

    clauses = [
        {
            "check": Check.NATIVE_COVERAGE.value,
            "result": CheckResult.FAIL.value,
            "scope": "page",
            "reason": "text-like ink on this page has no visible text layer over it",
        },
        *(extra_clauses or []),
    ]
    sidecar = {
        "page_num": 1,
        "status": "warning",
        "failure_mode": "text_ink_unread",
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
        "winning_output": {
            "page_num": 1,
            "text": body,
            "status": "warning",
            "failure_mode": "text_ink_unread",
            "engine": "native",
            "audit_passed": False,
        },
        "audit_events": [{"kind": "text_ink_unread_retained", "engine": "native", "detail": ""}],
    }
    (pages_dir / "00001.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (pages_dir / "00001.md").write_text(body if frag_text is None else frag_text, encoding="utf-8")
    (doc_dir / f"{_DOC}.md").write_text(f"## Page 1\n\n{body}\n", encoding="utf-8")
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
        "pages_succeeded": 0,
        "pages_warned": 1,
        "pages_failed": 0,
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
    ocria_text: str = _OCRIA_GOOD,
    lighton_text: str = _LIGHTON_GOOD,
    ocria_model: str = "llamaindex/OCRia-1",
    lighton_model: str = "lightonai/LightOnOCR-2-1B",
    checksum: str = _CHECKSUM,
    ocria_finish: str = "stop",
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
            "doc": _DOC,
            "page": 1,
            "input_checksum": checksum,
            "model": model,
            "finish_reason": fr,
            "text": text,
        }
        (d / f"{_DOC}__p00001.json").write_text(json.dumps(rec), encoding="utf-8")
    return rdir


def test_event_kind_is_in_resume_restore_kinds() -> None:
    """AGENTS.md: new persistent audit event kind must survive resume replay."""
    assert ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND in UnifiedPipeline.resume_restore_kinds()


def test_dry_run_apply_and_idempotence_on_verified_table_page(tmp_path: Path) -> None:
    out, doc_dir = _make_run(tmp_path)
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
    assert sc["verdict"]["clauses"] == []
    assert any(
        e.get("kind") == ncfail.NATIVE_COVERAGE_TWO_READER_VERIFIED_KIND for e in sc["audit_events"]
    )

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    root_meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed" and meta["pages_succeeded"] == 1
    assert root_meta["files"][f"{_DOC}.pdf"]["status"] == "completed"
    assert (doc_dir / ncfail.LOG_NAME).is_file()

    # Second apply is an exact 0-byte no-op.
    after = _snapshot(out)
    assert ncfail.main([str(out), "--readings-dir", str(rdir), "--apply"]) == 0
    assert _snapshot(out) == after


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        (
            {"lighton_text": _LIGHTON_GOOD.replace("0.1 percent", "0.9 percent")},
            "prose digit mismatch",
        ),
        (
            {"ocria_text": _OCRIA_GOOD.replace("0.1 percent", "0.1 percent (99)")},
            "ocria uncorroborated extra prose digit",
        ),
        (
            {"lighton_text": _LIGHTON_GOOD.replace("4.0", "4.8")},
            "table cell disagreement",
        ),
        (
            {
                "lighton_text": (
                    "II-7\n\nTotal industrial production edged up 0.1 percent in May, "
                    "and manufacturing output rose."
                )
            },
            "table count mismatch (1 vs 0)",
        ),
        (
            {"lighton_model": "Qwen/Qwen3-VL-30B-A3B-Instruct"},
            "same base model family (qwen + ocria)",
        ),
        ({"checksum": "sha256:wrong"}, "checksum mismatch"),
        ({"ocria_finish": "length"}, "truncated reading"),
        ({"ocria_text": "<table><tr><td>unclosed"}, "unclosed markup"),
    ],
)
def test_fail_closed_rejections_leave_output_untouched(
    tmp_path: Path, kwargs: dict, reason: str
) -> None:
    out, doc_dir = _make_run(tmp_path)
    rdir = _write_readings(tmp_path, **kwargs)
    before = _snapshot(out)

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert [r.outcome for r in res] == ["unresolved"], f"must reject: {reason}"
    assert _snapshot(out) == before


def test_preserves_unrelated_verdict_clause_and_never_restamps_success(tmp_path: Path) -> None:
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
    assert [c["check"] for c in sc["verdict"]["clauses"]] == [Check.FIGURE_TEXT.value]
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"


def test_skips_native_only_and_fragment_mismatch(tmp_path: Path) -> None:
    out1, doc1 = _make_run(tmp_path / "no", native_only=True)
    rdir1 = _write_readings(tmp_path / "no")
    before1 = _snapshot(out1)
    assert ncfail.refinalize_document(doc1, rdir1, apply=True) == []
    assert _snapshot(out1) == before1

    out2, doc2 = _make_run(tmp_path / "fm", frag_text="diverged fragment")
    rdir2 = _write_readings(tmp_path / "fm")
    before2 = _snapshot(out2)
    assert ncfail.refinalize_document(doc2, rdir2, apply=True) == []
    assert _snapshot(out2) == before2
