"""Native numeric defects must reach assessment and evidence gates."""

import fitz
import pytest

from socr.core.born_digital import BornDigitalDetector
from socr.core.native_numeric_defects import NativeNumericDefect, NativeNumericDefectReport
from socr.core.state import PageState, layer_is_admissible_evidence


@pytest.mark.parametrize("scan_failed", [False, True])
def test_assessment_and_evidence_fail_closed(monkeypatch, scan_failed):
    defect = NativeNumericDefect("detached_sign_unary", "unresolved", "line", "sign")
    report = NativeNumericDefectReport(() if scan_failed else (defect,), scan_failed)
    monkeypatch.setattr("socr.core.born_digital.detect_native_numeric_defects", lambda page: report)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Some ordinary native text " * 20)
    assessment = BornDigitalDetector()._assess_page(page, 1)
    assert assessment.is_born_digital
    assert assessment.needs_ocr_enhancement
    assert assessment.native_numeric_defects == report.to_dicts()
    assert assessment.native_numeric_defect_scan_failed == scan_failed
    state = PageState(
        page_num=1,
        native_numeric_defects=report.to_dicts(),
        native_numeric_defect_scan_failed=scan_failed,
    )
    assert not layer_is_admissible_evidence(state)
    doc.close()


def test_shape_refusal_reuses_scan_and_direct_call_scans(monkeypatch):
    calls = []

    def scan(page):
        calls.append(page)
        return NativeNumericDefectReport()

    monkeypatch.setattr("socr.core.born_digital.detect_native_numeric_defects", scan)
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Short")
        detector = BornDigitalDetector()
        assessment = detector._assess_page(page, 1)
        assert not assessment.is_born_digital
        assert len(calls) == 1
        detector._shape_refusal_layer_is_clean(page, "Short", (False, False))
        assert len(calls) == 2
