"""GH-1509 regression tests for ``socr.refinalize.ncfail`` header alignment guard.

Ensures ``verify_ncfail_page`` (and therefore ``socr-refinalize-ncfail``) runs
``_table_header_alignment_reason(norm_o)`` on the ``with_table`` bucket and fails
closed (returns ``None`` / ``unresolved``) when a spanning 4-digit year super-header
rolls backward across sub-headers or spans trailing blank columns, even when both
independent vision readers (``ocria`` + ``lighton``) agree on all cell values.
"""

from __future__ import annotations

import json
from pathlib import Path

from socr.core.marks import Check, CheckResult
from socr.refinalize import ncfail

_DOC = "fed-2007-greenbook"
_CHECKSUM = "sha256:gh1509deadbeef"

_PROSE = "Total industrial production edged up 0.1 percent in August."

_BROKEN_NATIVE = (
    "> [page 1 unchecked: native_coverage=FAIL; scope=page; "
    "reason=text-like ink on this page has no visible text layer over it]\n\n"
    f"{_PROSE}\n\n"
    "[page 1: uncovered text — see image]\n\n"
    "![Uncovered text page 1 region 1](figures/uncovered_text_p1_r1.png)"
)

_SHIFTED_SPANNING_HTML = (
    "<table>"
    "<thead>"
    "<tr><th>Indicator</th><th colspan='3'>2006</th><th colspan='3'>2007</th><th colspan='3'>2007</th></tr>"
    "<tr><th></th><th>Q4</th><th>Q1</th><th>Q2</th><th>May</th><th>June</th><th>July</th><th>Aug.</th><th></th><th></th></tr>"
    "</thead>"
    "<tbody>"
    "<tr><td>Housing starts</td><td>3.4</td><td>-4.6</td><td>1.2</td><td>-10.6</td><td>17.3</td><td>-30.1</td><td>n.a.</td><td></td><td></td></tr>"
    "</tbody>"
    "</table>\n\n"
    f"{_PROSE}"
)

_TRAILING_BLANK_MD = (
    "| Indicator | 2007 |  |  |\n"
    "|---|---|---|---|\n"
    "|  | Aug. |  |  |\n"
    "| Housing starts | n.a. |  |  |\n\n"
    f"{_PROSE}"
)

_ALIGNED_SPANNING_HTML = (
    "<table>"
    "<thead>"
    "<tr><th>Indicator</th><th>2006</th><th colspan='6'>2007</th></tr>"
    "<tr><th></th><th>Q4</th><th>Q1</th><th>Q2</th><th>May</th><th>June</th><th>July</th><th>Aug.</th></tr>"
    "</thead>"
    "<tbody>"
    "<tr><td>Housing starts</td><td>3.4</td><td>-4.6</td><td>1.2</td><td>-10.6</td><td>17.3</td><td>-30.1</td><td>n.a.</td></tr>"
    "</tbody>"
    "</table>\n\n"
    f"{_PROSE}"
)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _make_ncfail_run(tmp_path: Path, name: str) -> Path:
    out = tmp_path / name
    doc_dir = out / _DOC
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True)

    clauses = [
        {
            "check": Check.NATIVE_COVERAGE.value,
            "result": CheckResult.FAIL.value,
            "scope": "page",
            "reason": "text-like ink on this page has no visible text layer over it",
        }
    ]
    winning = {
        "page_num": 1,
        "text": _BROKEN_NATIVE,
        "status": "warning",
        "failure_mode": "text_ink_unread",
        "engine": "native",
        "audit_passed": False,
    }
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
        "checks": list(clauses),
        "winning_output": winning,
        "audit_events": [
            {"page_num": 1, "kind": "text_ink_unread_retained", "engine": "native", "detail": ""}
        ],
    }
    (pages_dir / "00001.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (pages_dir / "00001.md").write_text(_BROKEN_NATIVE, encoding="utf-8")
    (doc_dir / f"{_DOC}.md").write_text(f"## Page 1\n\n{_BROKEN_NATIVE}\n", encoding="utf-8")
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
        "pages_warned": 1,
        "pages_failed": 0,
    }
    (doc_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "metadata.json").write_text(
        json.dumps({"files": {f"{_DOC}.pdf": dict(meta)}}, indent=2), encoding="utf-8"
    )
    return doc_dir


def _write_agreeing_readings(tmp_path: Path, name: str, text: str) -> Path:
    rdir = tmp_path / name
    for sub, model in (
        ("out_ocria", "llamaindex/OCRia-1"),
        ("out_lighton", "lightonai/LightOnOCR-2-1B"),
    ):
        d = rdir / sub
        d.mkdir(parents=True, exist_ok=True)
        rec = {
            "doc": _DOC,
            "page": 1,
            "input_checksum": _CHECKSUM,
            "model": model,
            "finish_reason": "stop",
            "text": text,
        }
        (d / f"{_DOC}__p00001.json").write_text(json.dumps(rec), encoding="utf-8")
    return rdir


def test_gh1509_shifted_spanning_year_grid_fails_closed_even_when_readers_agree(
    tmp_path: Path,
) -> None:
    """Shifted spanning year super-header (2006 over Q4 | Q1 | Q2) must not ship."""
    doc_dir = _make_ncfail_run(tmp_path, "out_shifted")
    rdir = _write_agreeing_readings(tmp_path, "readings_shifted", _SHIFTED_SPANNING_HTML)
    before = _snapshot(doc_dir)

    assert ncfail.verify_ncfail_page(_DOC, 1, _CHECKSUM, rdir, old_text=_BROKEN_NATIVE) is None

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "unresolved"
    assert res[0].bucket == "unresolved"
    assert _snapshot(doc_dir) == before


def test_gh1509_trailing_blank_columns_under_spanning_year_fails_closed(tmp_path: Path) -> None:
    """Spanning year covering trailing blank columns must fail closed."""
    doc_dir = _make_ncfail_run(tmp_path, "out_trailing_blank")
    rdir = _write_agreeing_readings(tmp_path, "readings_trailing_blank", _TRAILING_BLANK_MD)
    before = _snapshot(doc_dir)

    assert ncfail.verify_ncfail_page(_DOC, 1, _CHECKSUM, rdir, old_text=_BROKEN_NATIVE) is None

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "unresolved"
    assert res[0].bucket == "unresolved"
    assert _snapshot(doc_dir) == before


def test_gh1509_positive_control_aligned_spanning_year_ships_cleanly(tmp_path: Path) -> None:
    """Positive control: properly aligned spanning year headers still verify and ship."""
    doc_dir = _make_ncfail_run(tmp_path, "out_aligned")
    rdir = _write_agreeing_readings(tmp_path, "readings_aligned", _ALIGNED_SPANNING_HTML)

    match = ncfail.verify_ncfail_page(_DOC, 1, _CHECKSUM, rdir, old_text=_BROKEN_NATIVE)
    assert match is not None
    assert match["bucket"] == "with_table"

    res = ncfail.refinalize_document(doc_dir, rdir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"
    assert res[0].bucket == "with_table"
    assert res[0].after_status == "success"

    frag = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "Housing starts" in frag
    assert "native_coverage=FAIL" not in frag
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "success"
    assert sc["text_coverage"] == "verified_two_reader"
