"""Cold review round 4 on the P3+P5 branch (`fix/p3-p5-judged-bytes-ship`).

Round 3 closed five of the six open items. Two remain:

1. **The fabricated-ref marker was a test oracle, not a contract.** `SOCR_MARKER_RE`
   recognised socr's marker prose, but `url_provenance` still built its replacement
   ad hoc, so the recognizer only changed what the test compared. The marker
   exception stands -- socr's own receipt for a removal is not document content --
   but it has to be a shipping contract: one definition, and the emitter built from
   it, so a marker the recognizer would not match cannot be emitted at all.
2. **An exhausted multi-rung page regained paid budget on resume.** Live routing
   journals every attempted rung, but the terminal sidecar persisted only the
   WINNING output's per-attempt cost. On the branch's own recovery path -- both
   rungs rejected, the paid rung spent, the crop repairs the table, the re-judge
   promotes the free local winner -- the page's real spend was recorded against a
   rejected attempt and vanished on resume.

Hermetic: no provider, no network, no live model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import patch

import pytest

fitz = pytest.importorskip("fitz")

from socr.core.config import PipelineConfig  # noqa: E402
from socr.core.document import DocumentHandle  # noqa: E402
from socr.core.manifest import SOCR_MARKER_RE, socr_marker  # noqa: E402
from socr.core.providers import PROFILE_GEMINI, PROFILE_MISTRAL  # noqa: E402
from socr.core.result import (  # noqa: E402
    DocumentStatus,
    EngineResult,
    PageOutput,
    PageStatus,
)
from socr.core.state import DocumentState  # noqa: E402
from socr.core.url_provenance import FABRICATED_IMAGE_MARKER  # noqa: E402
from socr.pipeline.agentic import AcceptDecision  # noqa: E402
from socr.pipeline.orchestrator import UnifiedPipeline  # noqa: E402

from test_p35_cold_review_round2 import (  # noqa: E402
    _CERTAIN_FAIL,
    _PERFECT,
    _run_pipeline,
)

_CONTENT_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)?")


def _tokens(text: str) -> set[str]:
    return set(_CONTENT_TOKEN_RE.findall(text or ""))


def _content_tokens(text: str) -> set[str]:
    """Tokens outside every span socr itself authored."""
    return _tokens(SOCR_MARKER_RE.sub(" ", text or ""))


# ---------------------------------------------------------------------------
# 1 — the marker is a contract, not a test oracle
# ---------------------------------------------------------------------------


class TestSocrMarkerIsAContract:
    def test_every_marker_the_builder_emits_is_recognised(self) -> None:
        """The property that makes the exception safe: the emitter cannot
        produce a marker the recognizer would miss, so a sanitizer can never
        smuggle free prose past the content-token check."""
        for note in [
            "fabricated image reference removed",
            "a note with ] a closing bracket",
            "a note with\na newline",
            "",
            "   ",
        ]:
            marker = socr_marker(note)
            match = SOCR_MARKER_RE.fullmatch(marker)
            assert match is not None, f"builder emitted an unrecognised marker: {marker!r}"

    def test_the_fabricated_ref_marker_is_built_from_the_shared_definition(self) -> None:
        """A value check cannot tell "built from the contract" from "happens to
        look like it today", and that difference is the whole finding. So this
        pins the SOURCE, the way tests/test_gh169_judge_reason_persists.py pins
        its production site."""
        import pathlib

        src = pathlib.Path(__file__).resolve().parents[1] / "src" / "socr"
        provenance = (src / "core" / "url_provenance.py").read_text()
        assert "socr_marker(" in provenance, (
            "url_provenance must BUILD its replacement through the shared marker "
            "builder, not assemble its own prose"
        )
        assert "[socr:" not in provenance, (
            "url_provenance still hand-writes the marker shape; a second copy is "
            "how the recognizer and the emitter drift apart"
        )
        assert SOCR_MARKER_RE.fullmatch(FABRICATED_IMAGE_MARKER)

    def test_a_marker_is_one_span_so_stripping_cannot_swallow_content(self) -> None:
        text = f"Revenue 42.8. {FABRICATED_IMAGE_MARKER} Costs 13.1."
        assert _content_tokens(text) == _tokens("Revenue 42.8. Costs 13.1.")


class TestFabricatedRefSanitizerIsSubtractiveOnContent:
    """The cold reviewer's round-2 canary, as the CONTENT-token check."""

    def _run(self, tmp_path: Path):
        pipeline = UnifiedPipeline(
            PipelineConfig(
                quiet=True,
                save_figures=False,
                table_judge_ladder=False,  # docs/log/2026-09-03_p1-prep-latch-and-audit.md
            )
        )
        state = type("_State", (), {"events": [], "pages": {}})()
        before = "Revenue 42.8.\n\n![chart](https://example.invalid/invented999.png)"
        out = PageOutput(page_num=1, text=before, status=PageStatus.SUCCESS, engine="qwen")
        with patch.object(pipeline, "_source_url_index", return_value=frozenset()):
            pipeline._sanitize_agentic_page_image_refs(state, 1, out, tmp_path)
        return before, out

    def test_only_added_tokens_lie_inside_a_recognised_marker(self, tmp_path: Path) -> None:
        before, out = self._run(tmp_path)
        assert out.text != before, "the fixture must actually trigger the fabricated-ref gate"
        assert _content_tokens(out.text) <= _tokens(before)

    def test_the_fabricated_reference_is_removed(self, tmp_path: Path) -> None:
        _before, out = self._run(tmp_path)
        assert "invented999" not in out.text
        assert "example.invalid" not in out.text

    def test_no_content_token_changes(self, tmp_path: Path) -> None:
        """Subtractive means removed or kept -- never rewritten. Everything that
        was NOT the invented reference must survive unaltered."""
        before, out = self._run(tmp_path)
        kept = _tokens("Revenue 42.8.")
        assert kept <= _content_tokens(out.text)
        assert _content_tokens(out.text) <= _tokens(before)
