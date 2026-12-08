"""R174b acceptance tests: attempt history contract (Task t14).

(Dual-pass `_reread_page_tables` tests retired in GH-1468 / W5-01;
DocumentState.apply_result and _winning_page_output attempt-history contract
preserved here.)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from socr.core.document import DocumentHandle
from socr.core.manifest import _winning_page_output
from socr.core.result import DocumentStatus, EngineResult, PageOutput, PageStatus
from socr.core.state import DocumentState


def _real_pdf(path: Path, n_pages: int = 1) -> Path:
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    for i in range(n_pages):
        doc.new_page().insert_text((72, 72), f"Table page {i + 1} content")
    doc.save(str(path))
    doc.close()
    return path


class TestAttemptHistoryContract:
    def test_winning_page_output_selects_best_attempt_without_repair(self, tmp_path: Path):
        """DocumentState and _winning_page_output correctly evaluate multi-attempt history."""
        pdf_path = _real_pdf(tmp_path / "multi_attempt.pdf", n_pages=1)
        handle = DocumentHandle.from_path(pdf_path)
        state = DocumentState(handle=handle)

        # First attempt: failed or degraded
        out1 = PageOutput(
            page_num=1,
            text="short",
            status=PageStatus.WARNING,
            engine="glm",
            audit_passed=False,
            confidence=0.3,
        )
        # Second attempt: good
        out2 = PageOutput(
            page_num=1,
            text="Longer and high quality text that passes audit",
            status=PageStatus.SUCCESS,
            engine="gemini",
            audit_passed=True,
            confidence=0.95,
        )

        state.apply_result(
            EngineResult(
                document_path=pdf_path,
                engine="glm",
                status=DocumentStatus.AUDIT_FAILED,
                pages=[out1],
            )
        )
        state.apply_result(
            EngineResult(
                document_path=pdf_path,
                engine="gemini",
                status=DocumentStatus.SUCCESS,
                pages=[out2],
            )
        )

        winner = _winning_page_output(state, 1)
        assert winner is not None
        assert winner.engine == "gemini"
        assert winner.audit_passed is True
