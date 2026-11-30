"""Fresh numeric scans and model-reading resume."""

import json

import fitz
import pytest

from socr.core import born_digital
from socr.core.native_numeric_defects import NativeNumericDefect, NativeNumericDefectReport
from socr.core.result import PageOutput, PageStatus
from socr.pipeline.orchestrator import UnifiedPipeline
from test_gh960_garbled_math import _e2e, _sidecar, _spy_restores, _StubEngine, _PROSE


def _hit(page):
    return NativeNumericDefectReport(
        (NativeNumericDefect("detached_sign_unary", "unresolved", "test", "-0.5"),)
    )


def _read(self, pdf_path, page_nums, config, dpi, **kwargs):
    self.calls += 1
    return [
        PageOutput(
            page_num=n,
            text=_PROSE * 8 + "The coefficient is -0.5.",
            status=PageStatus.SUCCESS,
            engine="qwen",
        )
        for n in page_nums
    ]


def test_same_numeric_warning_resumes_and_keeps_second_reader_disagreement(tmp_path, monkeypatch):
    from socr.refinalize import second_reader
    from socr.refinalize.own_text import _analyse_pdf

    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _hit)
    monkeypatch.setattr(_StubEngine, "process_pages", _read)
    line = "The coefficient is 0.5."
    _, first_engine = _e2e(tmp_path, "warning", monkeypatch, provider=True, line=line)
    assert first_engine.calls == 1
    side = _sidecar(tmp_path, "warning")
    assert side["failure_mode"] == "numbers_unchecked"
    out = tmp_path / "out-warning"
    side_path = next(out.rglob("pages/00001.json"))
    meta = json.loads((side_path.parent.parent / "metadata.json").read_text())
    assessment, reason = _analyse_pdf(tmp_path, meta)
    assert assessment is not None, reason
    reading = second_reader.reading_record(
        page_num=1,
        input_checksum=meta["checksum"],
        text=_PROSE * 8 + "The coefficient is -0.6.",
        finish_reason="stop",
        reader_model="stub",
        prompt_sha256=None,
        render_dpi=None,
    )
    # The public offline selector currently admits clean pages only. Exercise its actual
    # comparison/finalization seam directly for an already-marked imported disagreement.
    with fitz.open(tmp_path / "warning.pdf") as pdf:
        compared = second_reader.compare_page(
            "warning", side_path, side, assessment.pages[0], pdf[0], reading, False
        )
    assert compared.new_sidecar is not None
    assert "second_reader_numbers=FAIL" in compared.output.text
    side_path.write_text(json.dumps(compared.new_sidecar))
    side_path.with_suffix(".md").write_text(compared.output.text)
    restored = _spy_restores(monkeypatch)
    _, second_engine = _e2e(
        tmp_path, "warning", monkeypatch, provider=True, reprocess=True, line=line
    )
    assert second_engine.calls == 0 and len(restored) == 1
    after = _sidecar(tmp_path, "warning")
    assert any(c["check"] == "second_reader_numbers" for c in after["verdict"]["clauses"])
    assert "second_reader_numbers=FAIL" in side_path.with_suffix(".md").read_text()


@pytest.mark.parametrize("changed", ["findings", "scan_failed", "pass"])
def test_changed_evidence_or_cached_pass_reprocesses(tmp_path, monkeypatch, changed):
    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _hit)
    monkeypatch.setattr(_StubEngine, "process_pages", _read)
    line = "The coefficient is 0.5."
    _e2e(tmp_path, "changed", monkeypatch, provider=True, line=line)
    path = next((tmp_path / "out-changed").rglob("pages/00001.json"))
    side = json.loads(path.read_text())
    if changed == "findings":
        side.pop("native_numeric_defects")
    elif changed == "scan_failed":
        side["native_numeric_defect_scan_failed"] = True
    else:
        side["checks"].append(
            {"check": "text_layer_numbers", "result": "PASS", "scope": "page", "reason": "old"}
        )
    path.write_text(json.dumps(side))
    restored = _spy_restores(monkeypatch)
    _, engine = _e2e(tmp_path, "changed", monkeypatch, provider=True, reprocess=True, line=line)
    assert not restored and engine.calls == 1
