"""Contracts for the files consumed by resume, refinalizers, and citation readers."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from ocr_output_contract import RootIndex, Status

from socr.core.audit_log import PROVIDER_EMPTY_RESPONSE_KIND, AuditEvent
from socr.core.config import EngineType
from socr.core.providers import PROFILE_GEMINI
from socr.core.result import DocumentStatus, EngineResult
from socr.pipeline.orchestrator import UnifiedPipeline
from test_p0_data_integrity import _hermetic_pipeline
from test_pp5_resume_ledger import (
    _PAGE_TEXTS,
    _bd_assessment,
    _born_digital_layer,
    _make_config,
    _real_pdf,
    _run,
)


def _native_first_pipeline(page_count, **overrides):
    pipe = _hermetic_pipeline(**overrides)
    pipe.bd_detector = MagicMock()
    pipe.bd_detector.detect.return_value = _bd_assessment(page_count, born_digital_pages={1})
    pipe._build_table_judge_rungs = lambda: []
    return pipe


def test_mixed_pages_ship_consistent_artifacts(tmp_path: Path):
    pdf = _real_pdf(tmp_path, 2)
    table = "| Year | Sales |\n| --- | --- |\n| 2020 | 19 |\n| 2021 | 23 |"
    pipe = _native_first_pipeline(2)
    calls = []
    result = _run(pipe, pdf, tmp_path, calls, {2: _PAGE_TEXTS[2] + "\n\n" + table})
    assert calls == [2]
    assert result.status == DocumentStatus.AUDIT_FAILED

    doc = tmp_path / pdf.stem
    pages = doc / "pages"
    meta = json.loads((doc / "metadata.json").read_bytes())
    manifest = json.loads((doc / "manifest.json").read_bytes())
    trust = json.loads((doc / "tables_trust.json").read_bytes())
    audit = json.loads((doc / "audit_log.json").read_bytes())
    assert meta["pages"] == manifest["page_count"] == 2
    root = RootIndex(tmp_path).files[pdf.name]
    assert root["status"] == meta["status"] == Status.PARTIAL.value
    assert root["error"] == meta["error"]
    assert "page(s) 2: table_unverified" in meta["error"]
    assert meta["tables"] == dict(shipped_text=1, verified_text=0, unverified_text=1, withheld=0)
    assert trust["untrusted_pages"] == [2]
    assert trust["pages"]["2"]["reasons"] == ["table_ladder_unverified"]

    fragments = sorted(pages.glob("*.md"))
    assert (
        [p.stem for p in fragments]
        == [p.stem for p in sorted(pages.glob("*.json"))]
        == ["00001", "00002"]
    )
    assert set(manifest["entries"]) == {"1", "2"}
    sections = []
    for n, fragment in enumerate(fragments, start=1):
        sidecar = json.loads(fragment.with_suffix(".json").read_bytes())
        entry = manifest["entries"][str(n)]
        assert sidecar["page_num"] == entry["page_num"] == n
        assert sidecar["terminal"] is True
        assert (
            sidecar["input_checksum"] == meta["checksum"] == "sha256:" + manifest["pdf_file_hash"]
        )
        ref = entry["blob_ref"]
        assert sidecar["page_fingerprint"] == "sha256:" + ref
        cached = json.loads((doc / "cache" / ref[:2] / (ref + ".json")).read_bytes())
        assert cached == sidecar["winning_output"]
        body = fragment.read_bytes()
        assert body == cached["text"].encode()
        assert sidecar["status"] == cached["status"]
        assert sidecar["failure_mode"] == cached["failure_mode"]
        assert sidecar["audit_passed"] == (n == 1)
        assert entry["disposition"] == sidecar["disposition"]
        logged = [e for e in audit["events"] if e["page_num"] == n]
        assert logged == [dict(e, page_num=n) for e in sidecar["audit_events"]]
        if n == 1:
            assert sidecar["engine"] == "native"
            assert (
                body == pipe.bd_detector.detect.return_value.pages[0].native_text.strip().encode()
            )
            assert sidecar["status"] == "success"
        else:
            assert table.encode() in body and _PAGE_TEXTS[2].encode() in body
            assert b"[table unverified:" in body
            assert sidecar["status"] == "warning"
            assert sidecar["failure_mode"] == "table_unverified"
            assert any(e["kind"] == "table_ladder_unverified" for e in logged)
        sections.append(f"## Page {n}\n\n".encode() + body)

    stitched = b"\n\n".join(sections) + b"\n"
    assert Path(meta["output_path"]) == doc / "doc.md"
    assert (doc / "doc.md").read_bytes() == result.markdown.encode() == stitched


def test_interrupted_rerun_invalidates_completed_root_before_replacement(tmp_path: Path):
    pdf = _real_pdf(tmp_path, 1)
    fresh = _run(_native_first_pipeline(1), pdf, tmp_path, [])
    assert fresh.status == DocumentStatus.SUCCESS
    assert RootIndex(tmp_path).files[pdf.name]["status"] == Status.COMPLETED.value
    assert _run(_native_first_pipeline(1), pdf, tmp_path, []).status == DocumentStatus.SKIPPED

    doc = tmp_path / pdf.stem
    original = {p: p.read_bytes() for p in doc.rglob("*") if p.is_file()}
    rerun = _native_first_pipeline(1, reprocess=True)
    with (
        patch.object(rerun, "_phase_analyze", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        _run(rerun, pdf, tmp_path, [])
    assert {p: p.read_bytes() for p in doc.rglob("*") if p.is_file()} == original
    assert RootIndex(tmp_path).files[pdf.name]["status"] == Status.FAILED.value

    retry = _run(_native_first_pipeline(1), pdf, tmp_path, [])
    assert retry.status == fresh.status
    assert retry.markdown == fresh.markdown
    assert RootIndex(tmp_path).files[pdf.name]["status"] == Status.COMPLETED.value


def test_resume_replays_audit_spend_and_retry_latch(tmp_path, monkeypatch):
    pdf = _real_pdf(tmp_path, page_count=1)
    out = tmp_path / "out"
    text = _PAGE_TEXTS[1] + " The estimate is 4.25."
    event = AuditEvent(
        page_num=1,
        kind=PROVIDER_EMPTY_RESPONSE_KIND,
        engine="gemini",
        detail="Empty answer before a successful retry",
        data={"retried": True},
    )

    def pipeline(*, reprocess=False):
        config = _make_config(
            primary_engine=EngineType.DEEPSEEK,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.GEMINI],
            reprocess=reprocess,
        )
        instance = UnifiedPipeline(config)
        assessment = _born_digital_layer(_bd_assessment(1, own_layers={1: text}))
        monkeypatch.setattr(instance.bd_detector, "detect", lambda *a, **kw: assessment)
        monkeypatch.setattr(instance, "_resolve_judge_model", lambda *a, **kw: "")
        monkeypatch.setattr(instance, "_table_judge_rung_available_now", lambda *a, **kw: False)
        return instance

    fresh = pipeline()
    run_agentic = fresh._phase_agentic

    def record_provider_outcome(state, output_dir):
        run_agentic(state, output_dir)
        # Supply the provider's outcome only on the live run, before the real terminal write.
        state.record_engine_run(
            EngineResult(
                document_path=pdf,
                engine=event.engine,
                cost=PROFILE_GEMINI.cost_per_page_usd,
                status=DocumentStatus.AUDIT_FAILED,
            ),
            page_nums=[1],
        )
        state.events.append(event)
        state.pages[1].table_judge_retry_pending = True
        state.pages[1].table_judge_retry_rungs = ["gemini"]

    monkeypatch.setattr(fresh, "_phase_agentic", record_provider_outcome)
    calls = []
    first = _run(fresh, pdf, out, calls, texts={1: text})
    assert calls == [1]
    assert first.cost > 0

    def assert_shipped(result):
        sidecar = json.loads((out / "doc/pages/00001.json").read_text())
        audit_path = out / "doc/audit_log.json"
        assert audit_path.is_file(), (
            "expected the persisted provider event in the shipped audit log"
        )
        audit = json.loads(audit_path.read_bytes())
        events = [e for e in audit["events"] if e["kind"] == event.kind]
        assert events == [event.to_dict()]
        assert [e for e in sidecar["audit_events"] if e["kind"] == event.kind] == [
            {key: value for key, value in event.to_dict().items() if key != "page_num"}
        ]
        assert sidecar["terminal"] is True
        assert result.cost > sidecar["cost_usd"]
        assert sidecar["page_cost_usd"] == result.cost == first.cost
        for record in (sidecar, RootIndex(out).files[pdf.name]):
            assert record["table_judge_retry_pending"] is True
            assert record["table_judge_retry_rungs"] == ["gemini"]

    assert_shipped(first)
    calls.clear()
    skipped = _run(pipeline(), pdf, out, calls, texts={1: text})
    assert skipped.status == DocumentStatus.SKIPPED
    assert calls == []

    # Remove the prior receiving artifact. The page ledger must repopulate it from disk.
    (out / "doc/audit_log.json").unlink()
    replay = _run(pipeline(reprocess=True), pdf, out, calls, texts={1: text})
    assert calls == []
    assert_shipped(replay)
