"""Offline prior-OCR rebuild records native numeric defects exactly once."""

import json

import pytest

from socr.refinalize.prior_ocr import refinalize_document
from test_gh1156b_masked_layer import _run


@pytest.mark.parametrize("scan_failed", [False, True])
def test_offline_retained_event_is_written_once(tmp_path, monkeypatch, scan_failed):
    doc = _run(tmp_path, monkeypatch, "old", masked=False)
    sidecar_path = doc / "pages" / "00001.json"
    sidecar = json.loads(sidecar_path.read_text())
    if scan_failed:
        sidecar["native_numeric_defect_scan_failed"] = True
    else:
        sidecar["native_numeric_defects"] = [
            {
                "code": "detached_sign_unary",
                "disposition": "unresolved",
                "locator": "block 3, span 2",
                "detail": "sign before .5",
            }
        ]
    sidecar_path.write_text(json.dumps(sidecar))
    assert refinalize_document(doc)
    assert refinalize_document(doc) == []
    sidecar = json.loads(sidecar_path.read_text())
    side_events = [
        e for e in sidecar["audit_events"] if e["kind"] == "native_numeric_defect_retained"
    ]
    audit = json.loads((doc / "audit_log.json").read_text())
    audit_events = [
        e
        for e in audit["events"]
        if e["kind"] == "native_numeric_defect_retained" and e["page_num"] == 1
    ]
    assert len(side_events) == len(audit_events) == 1
    assert audit_events[0] == {"page_num": 1, **side_events[0]}
    assert side_events[0]["data"]["scan_failed"] is scan_failed
    if scan_failed:
        assert "scan failed" in side_events[0]["detail"]
    else:
        assert "detached_sign_unary" in side_events[0]["detail"]
        assert "block 3, span 2" in side_events[0]["detail"]
