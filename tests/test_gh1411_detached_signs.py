"""Shipping boundaries for native numeric defects."""

import json

import pytest

from socr.core import born_digital
from socr.core.native_numeric_defects import NativeNumericDefect, NativeNumericDefectReport
from socr.core.result import DocumentStatus
from test_gh960_garbled_math import _e2e, _page_text, _sidecar, _spy_restores, CONTROL


def _report(page):
    return NativeNumericDefectReport(
        (
            NativeNumericDefect(
                code="detached_sign_unary", disposition="unresolved", locator="test", detail="-0.5"
            ),
        )
    )


def _clean(page):
    return NativeNumericDefectReport()


@pytest.mark.parametrize("provider,native_only", [(False, False), (True, True)])
def test_retained_at_shipping_boundaries(tmp_path, monkeypatch, provider, native_only):
    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _report)
    result, engine = _e2e(
        tmp_path, "retained", monkeypatch, provider=provider, native_only=native_only, line=CONTROL
    )
    side = _sidecar(tmp_path, "retained")
    assert engine.calls == 0
    assert side["status"] != "success"
    assert side["failure_mode"] == "native_numeric_defect"
    assert result.status is not DocumentStatus.SUCCESS
    assert "estimated effect" in _page_text(tmp_path, "retained")
    assert "native_numeric_defect" in json.dumps(side)
    assert "native_numeric_defect=FAIL" in _page_text(tmp_path, "retained")
    metadata = list((tmp_path / "out-retained").rglob("metadata.json"))
    assert metadata and any(json.loads(p.read_text()).get("status") == "partial" for p in metadata)


def test_ocr_replaces_damaged_native(tmp_path, monkeypatch):
    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _report)
    from test_gh960_garbled_math import _StubEngine, _PROSE
    from socr.core.result import PageOutput, PageStatus

    def read(self, pdf_path, page_nums, config, dpi, **kwargs):
        self.calls += 1
        return [
            PageOutput(
                page_num=n,
                text=(_PROSE * 8 + CONTROL + " -0.5"),
                status=PageStatus.SUCCESS,
                engine="qwen",
            )
            for n in page_nums
        ]

    monkeypatch.setattr(_StubEngine, "process_pages", read)
    result, engine = _e2e(tmp_path, "ocr", monkeypatch, provider=True, line=CONTROL)
    assert engine.calls == 1
    side = _sidecar(tmp_path, "ocr")
    assert side["engine"] == "qwen"
    assert "-0.5" in _page_text(tmp_path, "ocr")
    assert "native_numeric_defect=FAIL" not in _page_text(tmp_path, "ocr")
    # An independent reading is still required to certify a number when the native
    # layer is damaged; the provider's corrected value alone cannot certify itself.
    assert side["failure_mode"] == "numbers_unchecked"


def test_fresh_scan_rejects_clean_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _clean)
    _e2e(tmp_path, "resume", monkeypatch, provider=True, native_only=True, line=CONTROL)
    assert _sidecar(tmp_path, "resume")["status"] == "success"
    restored = _spy_restores(monkeypatch)
    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _report)
    _e2e(
        tmp_path,
        "resume",
        monkeypatch,
        provider=True,
        native_only=True,
        reprocess=True,
        line=CONTROL,
    )
    assert not restored
    assert _sidecar(tmp_path, "resume")["status"] != "success"


def test_real_detection_reaches_shipping_boundary(tmp_path, monkeypatch):
    import fitz
    import test_gh960_garbled_math as template

    make_pdf = template._page_pdf

    def detached_pdf(path, line, **kwargs):
        make_pdf(path, line, **kwargs)
        with fitz.open(path) as doc:
            page = doc[0]
            page.insert_text((105, 250), ".5", fontsize=10)
            page.insert_text((102.22, 250), "-", fontsize=10)
            doc.saveIncr()
        return path

    monkeypatch.setattr(template, "_page_pdf", detached_pdf)
    result, _ = _e2e(tmp_path, "actual", monkeypatch, provider=False, line=CONTROL)
    assert result.status is not DocumentStatus.SUCCESS
    assert _sidecar(tmp_path, "actual")["failure_mode"] == "native_numeric_defect"
    assert "native_numeric_defect=FAIL" in _page_text(tmp_path, "actual")
    assert "native_numeric_defect_retained" in template._audit_kinds(tmp_path, "actual")


def test_decimal_split_between_fonts_reaches_shipping_boundary(tmp_path, monkeypatch):
    import fitz
    import test_gh960_garbled_math as template

    make_pdf = template._page_pdf

    def split_pdf(path, line, **kwargs):
        make_pdf(path, line, **kwargs)
        with fitz.open(path) as doc:
            page = doc[0]
            x = 105
            page.insert_text((x, 250), ".", fontname="helv", fontsize=10)
            page.insert_text(
                (x + fitz.get_text_length(".", fontname="helv", fontsize=10), 250),
                "5",
                fontname="hebo",
                fontsize=10,
            )
            page.insert_text(
                (x - fitz.get_text_length("-", fontname="helv", fontsize=10), 250),
                "-",
                fontname="helv",
                fontsize=10,
            )
            doc.saveIncr()
        return path

    monkeypatch.setattr(template, "_page_pdf", split_pdf)
    _e2e(tmp_path, "split", monkeypatch, provider=False, line=CONTROL)
    assert _sidecar(tmp_path, "split")["failure_mode"] == "native_numeric_defect"
    assert "native_numeric_defect=FAIL" in _page_text(tmp_path, "split")


def test_failed_scan_marks_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(
        born_digital,
        "detect_native_numeric_defects",
        lambda page: NativeNumericDefectReport(scan_failed=True),
    )
    _e2e(tmp_path, "failed", monkeypatch, provider=False, line=CONTROL)
    assert "native_numeric_defect=UNKNOWN" in _page_text(tmp_path, "failed")


def test_cached_model_pass_is_rechecked_against_fresh_scan(tmp_path, monkeypatch):
    from socr.core.result import PageOutput, PageStatus
    from socr.pipeline.orchestrator import UnifiedPipeline
    from test_gh960_garbled_math import _StubEngine, _PROSE

    line = "The coefficient is 0.5."

    def read(self, pdf_path, page_nums, config, dpi, **kwargs):
        self.calls += 1
        return [
            PageOutput(page_num=n, text=_PROSE * 8 + line, status=PageStatus.SUCCESS, engine="qwen")
            for n in page_nums
        ]

    monkeypatch.setattr(_StubEngine, "process_pages", read)
    monkeypatch.setattr(UnifiedPipeline, "_is_agentic_trusted_native", lambda *args: False)
    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _clean)
    _e2e(tmp_path, "cached_model", monkeypatch, provider=True, line=line)
    first = _sidecar(tmp_path, "cached_model")
    assert first["status"] == "success" and first["engine"] == "qwen"
    assert any(
        c["check"] == "text_layer_numbers" and c["result"] == "PASS" for c in first["checks"]
    )
    restored = _spy_restores(monkeypatch)
    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _report)
    warm, engine = _e2e(
        tmp_path, "cached_model", monkeypatch, provider=True, reprocess=True, line=line
    )
    cold, _ = _e2e(tmp_path, "cold_model", monkeypatch, provider=True, line=line)
    assert not restored and engine.calls == 1
    assert warm.status == cold.status
    assert (
        _sidecar(tmp_path, "cached_model")["verdict"] == _sidecar(tmp_path, "cold_model")["verdict"]
    )


def test_sidecar_offline_rebuild_and_event_is_unique(tmp_path, monkeypatch):
    from socr.core.manifest import _select_and_finalize_page
    from socr.refinalize.prior_ocr import _rebuild_state

    monkeypatch.setattr(born_digital, "detect_native_numeric_defects", _report)
    _e2e(tmp_path, "persist", monkeypatch, provider=False, native_only=True, line=CONTROL)
    _e2e(
        tmp_path,
        "persist",
        monkeypatch,
        provider=False,
        native_only=True,
        reprocess=True,
        line=CONTROL,
    )
    side = _sidecar(tmp_path, "persist")
    assert side["native_numeric_defects"] == _report(None).to_dicts()
    events = [e for e in side["audit_events"] if e["kind"] == "native_numeric_defect_retained"]
    assert len(events) == 1
    assert "detached_sign_unary" in events[0]["detail"] and "test" in events[0]["detail"]
    side["prior_ocr_layer_text"] = "A retained native layer has 0.5 percent."
    state, page_num = _rebuild_state(side, 1)
    assert state.pages[page_num].native_numeric_defects == side["native_numeric_defects"]
    record = _select_and_finalize_page(state, page_num)
    assert any(c.check.value == "native_numeric_defect" for c in record.verdict.clauses)

    side["native_numeric_defects"] = []
    side["native_numeric_defect_scan_failed"] = True
    state, page_num = _rebuild_state(side, 1)
    record = _select_and_finalize_page(state, page_num)
    assert any(
        c.check.value == "native_numeric_defect" and c.result.value == "UNKNOWN"
        for c in record.verdict.clauses
    )
