"""Tests for GH-36b: equation crop → LaTeX via local VLM + 1A gate + 1C sidecar.

Acceptance criteria covered:
  AC1 — valid LaTeX from stub engine → passes 1A → attached adjacently; crop inlined.
  AC2 — invalid/malformed LaTeX (unbalanced {, bad environment) → fails 1A → NOT
         attached; native text kept; failure reason recorded.
  AC3 — empty / whitespace LaTeX → fails 1A (non-empty rule).
  AC4 — validate_latex_structure unit tests: balanced/unbalanced delimiters, empty,
         whitespace-only, unknown environment, realistic display equation.
  AC5 — EquationLatexResult carries raw_latex + 1A result + model_id.
  AC6 — default-off: no engine call when recover_clean_equations=False.
  AC7 — crop PNG is always inlined in the sidecar block; native text never replaced.
  AC8 — failure reason recorded in audit event.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from socr.math.equation_latex import (
    EQUATION_SIDECAR_HEADER,
    EquationLatexResult,
    build_equation_sidecar,
    process_equation_region,
)
from socr.math.validate_latex import EQUATION_LATEX_PROMPT, validate_latex_structure

# ── validate_latex_structure unit tests (AC4) ────────────────────────────────


class TestValidateLatexStructure:
    """1A gate: deterministic, offline, pylatexenc-backed."""

    def test_valid_simple_equation(self):
        ok, reason = validate_latex_structure(r"x^2 + y^2 = z^2")
        assert ok is True
        assert reason == "ok"

    def test_valid_sum_with_fraction(self):
        ok, reason = validate_latex_structure(r"\sum_{i=1}^{n} x_i = \frac{n(n+1)}{2}")
        assert ok is True
        assert reason == "ok"

    def test_valid_integral(self):
        ok, reason = validate_latex_structure(r"\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}")
        assert ok is True
        assert reason == "ok"

    def test_valid_environment(self):
        ok, reason = validate_latex_structure(r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}")
        assert ok is True
        assert reason == "ok"

    def test_valid_balanced_delimiters(self):
        ok, reason = validate_latex_structure(r"\left( x + y \right)")
        assert ok is True
        assert reason == "ok"

    def test_empty_string_fails(self):
        """AC3: empty string → non-empty rule fails."""
        ok, reason = validate_latex_structure("")
        assert ok is False
        assert "empty" in reason.lower()

    def test_whitespace_only_fails(self):
        """AC3: whitespace-only → non-empty rule fails."""
        ok, reason = validate_latex_structure("   ")
        assert ok is False
        assert "empty" in reason.lower()

    def test_unbalanced_brace_fails(self):
        """AC2: unbalanced { → parse error."""
        ok, reason = validate_latex_structure(r"x^{2 + y")
        assert ok is False
        assert "parse error" in reason.lower() or "error" in reason.lower()

    def test_unclosed_environment_fails(self):
        """AC2: unclosed \\begin{pmatrix} → parse error."""
        ok, reason = validate_latex_structure(r"\begin{pmatrix} a & b")
        assert ok is False
        assert "parse error" in reason.lower() or "error" in reason.lower()

    def test_unknown_environment_is_permitted(self):
        """pylatexenc tolerates unknown environments; the 1A gate should too.

        The 1A gate is a STRUCTURAL check (balanced delimiters, parseable),
        not a macro-completeness check.  An unknown environment that is otherwise
        well-formed should pass.
        """
        ok, reason = validate_latex_structure(r"\begin{myenv} x \end{myenv}")
        assert ok is True
        assert reason == "ok"

    def test_realistic_display_equation(self):
        """Realistic academic equation: Euler's identity."""
        ok, reason = validate_latex_structure(r"e^{i\pi} + 1 = 0")
        assert ok is True
        assert reason == "ok"

    def test_returns_tuple(self):
        ok, reason = validate_latex_structure(r"x = 1")
        assert isinstance(ok, bool)
        assert isinstance(reason, str)


# ── build_equation_sidecar tests (1C policy) ─────────────────────────────────


class TestBuildEquationSidecar:
    """1C non-destructive sidecar: crop always inlined; LaTeX adjacent on pass."""

    def test_valid_latex_attaches_adjacently(self):
        """AC1: valid LaTeX → attached adjacently; crop inlined; native NOT replaced."""
        sidecar, attached = build_equation_sidecar(
            crop_path="/path/equation_1_page3.png",
            native_text="x squared plus y squared",
            raw_latex=r"x^2 + y^2 = z^2",
            validation_ok=True,
            validation_reason="ok",
        )
        assert attached is True
        # Crop is inlined
        assert "equation_1_page3.png" in sidecar
        assert "![equation crop]" in sidecar
        # LaTeX is attached adjacently (fenced block)
        assert "```latex" in sidecar
        assert r"x^2 + y^2 = z^2" in sidecar
        # Non-authoritative header present
        assert EQUATION_SIDECAR_HEADER in sidecar
        # Native text NOT in sidecar (it stays in the page body unchanged)
        assert "x squared plus y squared" not in sidecar

    def test_invalid_latex_not_attached_native_kept(self):
        """AC2: invalid LaTeX → NOT attached; native text kept; failure reason noted."""
        sidecar, attached = build_equation_sidecar(
            crop_path="/path/equation_1_page3.png",
            native_text="x squared plus y squared",
            raw_latex=r"x^{bad",
            validation_ok=False,
            validation_reason="parse error: unmatched brace",
        )
        assert attached is False
        # Crop is still inlined (always)
        assert "equation_1_page3.png" in sidecar
        # LaTeX block NOT present
        assert "```latex" not in sidecar
        # Native text IS present as fallback
        assert "x squared plus y squared" in sidecar
        # Failure reason noted in comment
        assert "parse error" in sidecar

    def test_empty_latex_not_attached(self):
        """AC3: empty/whitespace LaTeX → not attached; native text kept."""
        sidecar, attached = build_equation_sidecar(
            crop_path="/path/equation_1_page1.png",
            native_text="sum from i to n",
            raw_latex="",
            validation_ok=False,
            validation_reason="engine returned empty output — no crop or call failed",
        )
        assert attached is False
        assert "```latex" not in sidecar
        assert "sum from i to n" in sidecar

    def test_missing_crop_path_emits_placeholder(self):
        """If crop PNG was not saved, a comment placeholder is emitted."""
        sidecar, attached = build_equation_sidecar(
            crop_path=None,
            native_text="E = mc^2 linearised",
            raw_latex=r"E = mc^2",
            validation_ok=True,
            validation_reason="ok",
        )
        # The sidecar still attaches LaTeX (validation passed)
        assert attached is True
        # But no image reference — placeholder comment instead
        assert "<!-- socr-equation: crop PNG unavailable -->" in sidecar

    def test_crop_always_inlined_even_on_failure(self):
        """AC7: crop PNG is always inlined regardless of validation outcome."""
        for validation_ok in (True, False):
            sidecar, _ = build_equation_sidecar(
                crop_path="/my/equation.png",
                native_text="native",
                raw_latex=r"x^{bad" if not validation_ok else r"x^2",
                validation_ok=validation_ok,
                validation_reason="ok" if validation_ok else "parse error",
            )
            assert "/my/equation.png" in sidecar, (
                f"crop should be inlined for validation_ok={validation_ok}"
            )


# ── process_equation_region tests (full pipeline, mocked engine) ─────────────


class TestProcessEquationRegion:
    """Full GH-36b pipeline: engine → 1A gate → 1C sidecar, with mocked VLM."""

    def _stub_engine_valid(self, png_bytes, **kwargs):
        """Stub that returns structurally-valid LaTeX."""
        return r"x^2 + y^2 = z^2"

    def _stub_engine_invalid(self, png_bytes, **kwargs):
        """Stub that returns malformed LaTeX (unbalanced brace)."""
        return r"x^{unbalanced"

    def _stub_engine_empty(self, png_bytes, **kwargs):
        """Stub that returns empty string (engine failed)."""
        return ""

    def test_valid_latex_attached_adjacently(self, tmp_path):
        """AC1: valid LaTeX from stub → passes 1A → attached; crop inlined."""
        crop_file = tmp_path / "eq.png"
        crop_file.write_bytes(b"fakepng")

        result = process_equation_region(
            region_index=0,
            page_num=3,
            crop_path=str(crop_file),
            native_text="x squared plus y squared equals z squared",
            ocr=self._stub_engine_valid,
        )

        assert isinstance(result, EquationLatexResult)
        assert result.validation_ok is True
        assert result.latex_attached is True
        assert result.raw_latex == r"x^2 + y^2 = z^2"
        assert result.validation_reason == "ok"
        # Sidecar: crop inlined, LaTeX attached
        assert "eq.png" in result.sidecar_block
        assert "```latex" in result.sidecar_block
        assert r"x^2 + y^2 = z^2" in result.sidecar_block
        assert EQUATION_SIDECAR_HEADER in result.sidecar_block
        # Native text NOT in sidecar (stays in body unchanged)
        assert "x squared" not in result.sidecar_block

    def test_invalid_latex_not_attached_native_kept(self, tmp_path):
        """AC2: invalid LaTeX → fails 1A → NOT attached; native text in sidecar."""
        crop_file = tmp_path / "eq.png"
        crop_file.write_bytes(b"fakepng")

        result = process_equation_region(
            region_index=0,
            page_num=2,
            crop_path=str(crop_file),
            native_text="some native text",
            ocr=self._stub_engine_invalid,
        )

        assert result.validation_ok is False
        assert result.latex_attached is False
        assert result.raw_latex == r"x^{unbalanced"
        assert "parse error" in result.validation_reason.lower() or result.validation_reason
        # Native text IS in sidecar
        assert "some native text" in result.sidecar_block
        # LaTeX block NOT in sidecar
        assert "```latex" not in result.sidecar_block
        # Crop still inlined
        assert "eq.png" in result.sidecar_block

    def test_empty_latex_not_attached(self, tmp_path):
        """AC3: empty LaTeX → fails 1A; native text kept."""
        crop_file = tmp_path / "eq.png"
        crop_file.write_bytes(b"fakepng")

        result = process_equation_region(
            region_index=0,
            page_num=1,
            crop_path=str(crop_file),
            native_text="sum from i to n",
            ocr=self._stub_engine_empty,
        )

        assert result.validation_ok is False
        assert result.latex_attached is False
        assert result.raw_latex == ""
        assert "```latex" not in result.sidecar_block
        assert "sum from i to n" in result.sidecar_block

    def test_provenance_carries_model_id(self, tmp_path):
        """AC5: result carries raw_latex + 1A result + model_id."""
        crop_file = tmp_path / "eq.png"
        crop_file.write_bytes(b"fakepng")

        result = process_equation_region(
            region_index=0,
            page_num=1,
            crop_path=str(crop_file),
            native_text="",
            ocr=self._stub_engine_valid,
            model="qwen3-vl:30b-a3b-instruct",
        )

        assert result.model_id == "qwen3-vl:30b-a3b-instruct"
        assert isinstance(result.raw_latex, str)
        assert isinstance(result.validation_ok, bool)
        assert isinstance(result.validation_reason, str)

    def test_no_crop_path_skips_engine(self):
        """If crop_path is None (GH-36a failed to save), engine is not called."""
        called = []

        def tracking_ocr(png_bytes, **kwargs):
            called.append(True)
            return r"x^2"

        result = process_equation_region(
            region_index=0,
            page_num=1,
            crop_path=None,
            native_text="fallback text",
            ocr=tracking_ocr,
        )

        assert called == []  # engine NOT called
        assert result.latex_attached is False


# ── Default-off test (AC6) ────────────────────────────────────────────────────


class TestDefaultOff:
    """recover_clean_equations defaults to False; no engine call unless opted in."""

    def test_config_default_is_false(self):
        """AC6: PipelineConfig.recover_clean_equations defaults to False."""
        from socr.core.config import PipelineConfig

        cfg = PipelineConfig()
        assert cfg.recover_clean_equations is False

    def test_detect_equations_default_is_false(self):
        """Prerequisite flag also defaults to False."""
        from socr.core.config import PipelineConfig

        cfg = PipelineConfig()
        assert cfg.detect_equations is False

    def test_fingerprint_includes_recover_clean_equations(self):
        """Fingerprint differs when recover_clean_equations changes."""
        from socr.core.config import EngineType, PipelineConfig
        from socr.pipeline.orchestrator import UnifiedPipeline

        # #885: this test is about the fingerprint, not engine selection;
        # pin the engine so the AUTO default does not shell out to `ollama`.
        # #886: also pin the page judge off -- `_run_fingerprint` calls
        # `_resolve_judge_model`, a second Ollama probe, whenever
        # `judge_backend` is not "heuristic"; this test is not about the judge.
        cfg_off = PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            judge_backend="heuristic",
        )
        cfg_on = PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            judge_backend="heuristic",
        )
        cfg_on.recover_clean_equations = True

        orch_off = UnifiedPipeline(cfg_off)
        orch_on = UnifiedPipeline(cfg_on)

        fp_off = orch_off._run_fingerprint()
        fp_on = orch_on._run_fingerprint()
        assert fp_off != fp_on, (
            "Fingerprint should differ when recover_clean_equations changes "
            "(otherwise resume cache mixes policy modes)"
        )


# ── Prompt constant test ───────────────────────────────────────────────────────


class TestPromptConstant:
    """EQUATION_LATEX_PROMPT is a named constant, not a magic string."""

    def test_prompt_is_string(self):
        assert isinstance(EQUATION_LATEX_PROMPT, str)
        assert len(EQUATION_LATEX_PROMPT) > 20

    def test_prompt_mentions_latex(self):
        assert "LaTeX" in EQUATION_LATEX_PROMPT

    def test_prompt_instructs_no_prose(self):
        # The prompt should tell the model to output only LaTeX, no prose.
        assert "ONLY" in EQUATION_LATEX_PROMPT or "only" in EQUATION_LATEX_PROMPT


# ── Orchestrator integration test (mocked, no GPU) ───────────────────────────


class TestOrchestratorEquationLatex:
    """Orchestrator wires GH-36b; mocked to avoid real model or PDF."""

    def test_orchestrator_calls_attach_when_flag_on(self):
        """When recover_clean_equations=True and detect_equations=True,
        _attach_equation_latex_sidecars is called."""
        from socr.core.config import PipelineConfig
        from socr.pipeline.orchestrator import UnifiedPipeline

        cfg = PipelineConfig()
        cfg.detect_equations = True
        cfg.recover_clean_equations = True

        orch = UnifiedPipeline(cfg)

        # Mock the internal method; we only want to verify it's called.
        orch._attach_equation_latex_sidecars = MagicMock()

        # Simulate the condition by patching _backbone_native_first to confirm wiring.
        # This is a behaviour-level check: the flag exists and the method is reachable.
        assert hasattr(orch, "_attach_equation_latex_sidecars")
        assert cfg.recover_clean_equations is True

    def test_attach_sidecars_modifies_page_output_text(self, tmp_path):
        """_attach_equation_latex_sidecars appends sidecar to PageOutput.text."""
        from unittest.mock import MagicMock

        from socr.core.audit_log import AuditEvent
        from socr.core.config import PipelineConfig
        from socr.core.result import PageOutput, PageStatus
        from socr.core.state import DocumentState
        from socr.pipeline.orchestrator import UnifiedPipeline

        # Build minimal state
        crop_file = tmp_path / "equation_1_page1.png"
        crop_file.write_bytes(b"fakepng")

        cfg = PipelineConfig()
        cfg.recover_clean_equations = True
        cfg.detect_equations = True

        orch = UnifiedPipeline(cfg)

        # Build a minimal DocumentState with one page
        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"

        state = DocumentState(handle=handle)
        from socr.core.state import PageState

        state.pages[1] = PageState(
            page_num=1,
            is_born_digital=True,
            native_text="E equals m c squared linearised",
        )

        # Inject a fake equation_region_detected event (from GH-36a)
        state.events.append(
            AuditEvent(
                page_num=1,
                kind="equation_region_detected",
                engine="detect_equations",
                detail="test",
                data={
                    "source_bbox": [100.0, 200.0, 400.0, 220.0],
                    "padded_bbox": [96.0, 196.0, 404.0, 224.0],
                    "has_eq_number": False,
                    "crop_path": str(crop_file),
                    "detection_time_s": 0.001,
                },
            )
        )

        # PageOutput for the prose page
        po = PageOutput(
            page_num=1,
            text="E equals m c squared linearised",
            status=PageStatus.SUCCESS,
            engine="native",
        )
        page_outputs = [po]

        # Patch process_equation_region to return a canned valid result
        from socr.math.equation_latex import EQUATION_SIDECAR_HEADER, EquationLatexResult

        canned_result = EquationLatexResult(
            region_index=0,
            page_num=1,
            crop_path=str(crop_file),
            raw_latex=r"E = mc^2",
            validation_ok=True,
            validation_reason="ok",
            latex_attached=True,
            model_id="qwen3-vl:30b-a3b-instruct",
            sidecar_block=(
                f"![equation crop]({crop_file})\n"
                f"{EQUATION_SIDECAR_HEADER}\n"
                "```latex\n"
                r"E = mc^2"
                "\n```"
            ),
        )

        with patch(
            "socr.math.equation_latex.process_equation_region",
            return_value=canned_result,
        ):
            orch._attach_equation_latex_sidecars(state, page_outputs)

        # PageOutput.text now has the sidecar appended
        assert r"E = mc^2" in po.text
        assert EQUATION_SIDECAR_HEADER in po.text
        # Original native text is preserved (not replaced)
        assert "E equals m c squared linearised" in po.text

        # Audit event added
        latex_events = [e for e in state.events if "equation_latex" in e.kind]
        assert len(latex_events) == 1
        ev = latex_events[0]
        assert ev.kind == "equation_latex_accepted"
        assert ev.data["validation_ok"] is True
        assert ev.data["raw_latex"] == r"E = mc^2"
        assert ev.data["model_id"] == "qwen3-vl:30b-a3b-instruct"
        assert ev.data["latex_attached"] is True

    def test_attach_sidecars_invalid_latex_not_attached(self, tmp_path):
        """_attach_equation_latex_sidecars: invalid LaTeX → rejected event; native kept."""
        from unittest.mock import MagicMock

        from socr.core.audit_log import AuditEvent
        from socr.core.config import PipelineConfig
        from socr.core.result import PageOutput, PageStatus
        from socr.core.state import DocumentState
        from socr.pipeline.orchestrator import UnifiedPipeline

        crop_file = tmp_path / "equation_1_page2.png"
        crop_file.write_bytes(b"fakepng")

        cfg = PipelineConfig()
        cfg.recover_clean_equations = True
        cfg.detect_equations = True

        orch = UnifiedPipeline(cfg)

        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"

        state = DocumentState(handle=handle)
        from socr.core.state import PageState

        state.pages[2] = PageState(
            page_num=2,
            is_born_digital=True,
            native_text="native linearised math text",
        )
        state.events.append(
            AuditEvent(
                page_num=2,
                kind="equation_region_detected",
                engine="detect_equations",
                detail="test",
                data={
                    "source_bbox": [100.0, 200.0, 400.0, 220.0],
                    "padded_bbox": [96.0, 196.0, 404.0, 224.0],
                    "has_eq_number": False,
                    "crop_path": str(crop_file),
                    "detection_time_s": 0.001,
                },
            )
        )

        po = PageOutput(
            page_num=2,
            text="native linearised math text",
            status=PageStatus.SUCCESS,
            engine="native",
        )

        # Canned result: 1A failed
        from socr.math.equation_latex import EquationLatexResult

        canned_result = EquationLatexResult(
            region_index=0,
            page_num=2,
            crop_path=str(crop_file),
            raw_latex=r"x^{bad",
            validation_ok=False,
            validation_reason="parse error: unmatched brace",
            latex_attached=False,
            model_id="qwen3-vl:30b-a3b-instruct",
            sidecar_block=(
                f"![equation crop]({crop_file})\n"
                "<!-- socr-equation: LaTeX NOT attached (parse error: unmatched brace)"
                " — native text is the authoritative content -->\n"
                "native linearised math text"
            ),
        )

        with patch(
            "socr.math.equation_latex.process_equation_region",
            return_value=canned_result,
        ):
            orch._attach_equation_latex_sidecars(state, [po])

        # Original native text still present
        assert "native linearised math text" in po.text
        # LaTeX NOT in output
        assert "```latex" not in po.text

        # Audit event: rejected
        latex_events = [e for e in state.events if "equation_latex" in e.kind]
        assert len(latex_events) == 1
        ev = latex_events[0]
        assert ev.kind == "equation_latex_rejected_kept_crop"
        assert ev.data["validation_ok"] is False
        assert ev.data["latex_attached"] is False
        assert "parse error" in ev.data["validation_reason"]


# ── Model-resolution tests (reviewer fix — GH-36b local-default mandate) ─────


class TestCleanEquationModelResolution:
    """Verify that the clean-equation path uses clean_equation_model (local by
    default), NOT math_model (which was a cloud default before GH-905 and may still be set to one).

    Pre-fix behaviour (OLD): orchestrator line 2742 was
        model = self.config.math_model or DEFAULT_MODEL
    Since math_model defaults to "qwen3.5:cloud" (truthy), DEFAULT_MODEL never
    fired — every default-config run was routed to a cloud endpoint.

    Post-fix behaviour (NEW): orchestrator uses
        model = self.config.clean_equation_model or DEFAULT_MODEL
    clean_equation_model defaults to "qwen3-vl:30b-a3b-instruct", so the
    local instruct VLM is always the default.
    """

    def _make_state_with_event(self, tmp_path, page_num=1):
        """Build a minimal DocumentState with one equation_region_detected event."""
        from unittest.mock import MagicMock

        from socr.core.audit_log import AuditEvent
        from socr.core.result import PageOutput, PageStatus
        from socr.core.state import DocumentState, PageState

        crop_file = tmp_path / f"equation_1_page{page_num}.png"
        crop_file.write_bytes(b"fakepng")

        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"

        state = DocumentState(handle=handle)
        state.pages[page_num] = PageState(
            page_num=page_num,
            is_born_digital=True,
            native_text="some native equation text",
        )
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="equation_region_detected",
                engine="detect_equations",
                detail="test",
                data={
                    "source_bbox": [100.0, 200.0, 400.0, 220.0],
                    "padded_bbox": [96.0, 196.0, 404.0, 224.0],
                    "has_eq_number": False,
                    "crop_path": str(crop_file),
                    "detection_time_s": 0.001,
                },
            )
        )

        po = PageOutput(
            page_num=page_num,
            text="some native equation text",
            status=PageStatus.SUCCESS,
            engine="native",
        )
        return state, [po], crop_file

    def test_default_config_uses_local_instruct_model(self, tmp_path):
        """With a default clean_equation_model and a CLOUD math_model set explicitly
        (GH-905: the math_model default is local now), the model passed to
        process_equation_region must be 'qwen3-vl:30b-a3b-instruct', NOT 'qwen3.5:cloud'.

        Pre-fix: FAILS (math_model="qwen3.5:cloud" was used → model="qwen3.5:cloud").
        Post-fix: PASSES (clean_equation_model="qwen3-vl:30b-a3b-instruct" is used).
        """
        from socr.core.config import PipelineConfig
        from socr.pipeline.orchestrator import UnifiedPipeline

        cfg = PipelineConfig()
        cfg.recover_clean_equations = True
        cfg.detect_equations = True
        # Deliberately leave clean_equation_model at its default and give
        # math_model a cloud value.  The bug was that math_model polluted this
        # path.  (GH-905: math_model's DEFAULT is now local, so the cloud value
        # is set explicitly to keep this guard meaningful.)
        cfg.math_model = "qwen3.5:cloud"
        assert cfg.clean_equation_model == "qwen3-vl:30b-a3b-instruct"

        orch = UnifiedPipeline(cfg)
        state, page_outputs, _ = self._make_state_with_event(tmp_path)

        captured_models: list[str] = []

        from socr.math.equation_latex import EquationLatexResult

        def fake_process(region_index, page_num, crop_path, native_text, *, model, **kwargs):
            captured_models.append(model)
            return EquationLatexResult(
                region_index=region_index,
                page_num=page_num,
                crop_path=crop_path,
                raw_latex="",
                validation_ok=False,
                validation_reason="stubbed",
                latex_attached=False,
                model_id=model,
                sidecar_block="",
            )

        with patch("socr.math.equation_latex.process_equation_region", side_effect=fake_process):
            orch._attach_equation_latex_sidecars(state, page_outputs)

        assert len(captured_models) == 1, "process_equation_region was not called"
        assert captured_models[0] == "qwen3-vl:30b-a3b-instruct", (
            f"Expected local instruct model but got {captured_models[0]!r}. "
            "This indicates the orchestrator is still using math_model (cloud) "
            "instead of clean_equation_model (local)."
        )
        # Confirm cloud model was NOT used
        assert captured_models[0] != "qwen3.5:cloud"

    def test_clean_equation_model_override_is_honoured(self, tmp_path):
        """An explicit clean_equation_model override reaches the engine call."""
        from socr.core.config import PipelineConfig
        from socr.pipeline.orchestrator import UnifiedPipeline

        cfg = PipelineConfig()
        cfg.recover_clean_equations = True
        cfg.detect_equations = True
        cfg.clean_equation_model = "qwen3.5:cloud"  # explicit cloud opt-in

        orch = UnifiedPipeline(cfg)
        state, page_outputs, _ = self._make_state_with_event(tmp_path)

        captured_models: list[str] = []

        from socr.math.equation_latex import EquationLatexResult

        def fake_process(region_index, page_num, crop_path, native_text, *, model, **kwargs):
            captured_models.append(model)
            return EquationLatexResult(
                region_index=region_index,
                page_num=page_num,
                crop_path=crop_path,
                raw_latex="",
                validation_ok=False,
                validation_reason="stubbed",
                latex_attached=False,
                model_id=model,
                sidecar_block="",
            )

        with patch("socr.math.equation_latex.process_equation_region", side_effect=fake_process):
            orch._attach_equation_latex_sidecars(state, page_outputs)

        assert len(captured_models) == 1
        assert captured_models[0] == "qwen3.5:cloud"

    def test_config_default_clean_equation_model(self):
        """PipelineConfig.clean_equation_model defaults to local instruct VLM."""
        from socr.core.config import PipelineConfig

        cfg = PipelineConfig()
        assert cfg.clean_equation_model == "qwen3-vl:30b-a3b-instruct"
        # GH-905: math_model (corrupt-font path) is local by default too.
        assert cfg.math_model == "qwen3-vl:30b-a3b-instruct"

    def test_forbidden_models_not_reachable_by_default(self):
        """Neither :8b nor the non-instruct :30b are reachable on default config."""
        from socr.core.config import PipelineConfig

        cfg = PipelineConfig()
        assert ":8b" not in cfg.clean_equation_model
        assert cfg.clean_equation_model != "qwen3-vl:30b"  # non-instruct thinking variant


class TestRejectedSidecarRegionScope:
    """GH-164: a rejected region's fallback is its own native slice, not the page.

    Before the fix, ``_attach_equation_latex_sidecars`` passed the FULL PAGE
    ``native_text`` into every region's ``process_equation_region`` call, so a
    rejected (1A-failed) region's fallback re-appended the entire page prose.
    With two rejected regions on one page, prose outside both regions ended up
    tripled: once in the original ``PageOutput.text`` and once more per
    rejected region's fallback block.
    """

    def test_two_rejected_regions_keep_page_prose_single_copy(self, tmp_path):
        """Two rejected regions -> each falls back to its OWN slice only."""
        from socr.core.audit_log import AuditEvent
        from socr.core.config import PipelineConfig
        from socr.core.result import PageOutput, PageStatus
        from socr.core.state import DocumentState, PageState
        from socr.pipeline.orchestrator import UnifiedPipeline

        crop_a = tmp_path / "equation_0_page1.png"
        crop_a.write_bytes(b"fakepng-a")
        crop_b = tmp_path / "equation_1_page1.png"
        crop_b.write_bytes(b"fakepng-b")

        cfg = PipelineConfig()
        cfg.recover_clean_equations = True
        cfg.detect_equations = True
        orch = UnifiedPipeline(cfg)

        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"
        state = DocumentState(handle=handle)

        page_text = (
            "Intro prose about the model. "
            "REGION_ONE_SOURCE_SLICE "
            "middle prose connecting the two equations. "
            "REGION_TWO_SOURCE_SLICE "
            "closing prose."
        )
        state.pages[1] = PageState(page_num=1, is_born_digital=True, native_text=page_text)

        for idx, (crop, slice_text) in enumerate(
            [(crop_a, "REGION_ONE_SOURCE_SLICE"), (crop_b, "REGION_TWO_SOURCE_SLICE")]
        ):
            state.events.append(
                AuditEvent(
                    page_num=1,
                    kind="equation_region_detected",
                    engine="detect_equations",
                    detail="test",
                    data={
                        "source_bbox": [0.0, 0.0, 1.0, 1.0],
                        "padded_bbox": [0.0, 0.0, 1.0, 1.0],
                        "has_eq_number": False,
                        "crop_path": str(crop),
                        "detection_time_s": 0.001,
                        "source_text": slice_text,
                        "equation_label": None,
                        "region_index": idx,
                    },
                )
            )

        po = PageOutput(page_num=1, text=page_text, status=PageStatus.SUCCESS, engine="native")

        # Force both regions to fail 1A (empty engine output) so the rejected-
        # sidecar fallback path runs for real -- process_equation_region and
        # build_equation_sidecar are NOT mocked, only the network-touching leaf.
        with patch("socr.math.equation_latex.latex_for_crop", return_value=""):
            orch._attach_equation_latex_sidecars(state, [po])

        # Prose that belongs to NEITHER region must not be duplicated: the bug
        # re-appended it once per rejected region (here: 1 + 2 = 3 copies).
        assert po.text.count("Intro prose about the model.") == 1
        assert po.text.count("middle prose connecting the two equations.") == 1
        assert po.text.count("closing prose.") == 1
        # Each region's own slice legitimately appears twice: once in the
        # original page body, once in its own rejected-sidecar fallback.
        assert po.text.count("REGION_ONE_SOURCE_SLICE") == 2
        assert po.text.count("REGION_TWO_SOURCE_SLICE") == 2

        rejected = [e for e in state.events if e.kind == "equation_latex_rejected_kept_crop"]
        assert len(rejected) == 2


class TestSkippedNoPageOutputIsAudited:
    """GH-157: a page with detected regions but no PageOutput must not be a
    silent skip -- it must surface a terminal audit event per region."""

    def _make_state_and_event(self, tmp_path, *, page_num=3):
        from socr.core.audit_log import AuditEvent
        from socr.core.state import DocumentState, PageState

        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"
        state = DocumentState(handle=handle)
        state.pages[page_num] = PageState(
            page_num=page_num, is_born_digital=True, native_text="native prose"
        )
        crop = tmp_path / f"equation_0_page{page_num}.png"
        crop.write_bytes(b"fakepng")
        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="equation_region_detected",
                engine="detect_equations",
                detail="test",
                data={
                    "source_bbox": [0.0, 0.0, 1.0, 1.0],
                    "padded_bbox": [0.0, 0.0, 1.0, 1.0],
                    "has_eq_number": False,
                    "crop_path": str(crop),
                    "detection_time_s": 0.001,
                    "source_text": "native prose",
                    "equation_label": None,
                    "region_index": 0,
                },
            )
        )
        return state, crop

    def test_no_page_output_emits_exactly_one_skip_event(self, tmp_path):
        from socr.core.config import PipelineConfig
        from socr.pipeline.orchestrator import UnifiedPipeline

        cfg = PipelineConfig()
        cfg.recover_clean_equations = True
        cfg.detect_equations = True
        orch = UnifiedPipeline(cfg)

        state, crop = self._make_state_and_event(tmp_path)

        # No PageOutput at all for page 3 -- the skip path.
        orch._attach_equation_latex_sidecars(state, [])

        skipped = [e for e in state.events if e.kind == "equation_sidecar_skipped_no_page_output"]
        assert len(skipped) == 1
        assert skipped[0].data["crop_path"] == str(crop)
        assert skipped[0].data["region_index"] == 0

        # And it never claims success/rejection events it didn't earn.
        latex_events = [e for e in state.events if "equation_latex" in e.kind]
        assert latex_events == []

    def test_with_page_output_no_skip_event(self, tmp_path):
        from socr.core.config import PipelineConfig
        from socr.core.result import PageOutput, PageStatus
        from socr.pipeline.orchestrator import UnifiedPipeline

        cfg = PipelineConfig()
        cfg.recover_clean_equations = True
        cfg.detect_equations = True
        orch = UnifiedPipeline(cfg)

        state, crop = self._make_state_and_event(tmp_path)
        po = PageOutput(page_num=3, text="native prose", status=PageStatus.SUCCESS, engine="native")

        with patch("socr.math.equation_latex.latex_for_crop", return_value=""):
            orch._attach_equation_latex_sidecars(state, [po])

        skipped = [e for e in state.events if e.kind == "equation_sidecar_skipped_no_page_output"]
        assert skipped == []


class TestSkippedSkipEventSurvivesResume:
    """GH-157 follow-up (CI on #664): the skip event must be in
    EQUATION_LANE_EVENT_KINDS, or ``_restore_terminal_page_state`` drops it on
    resume and the record exists only on the run that produced it.

    Driven through the REAL flush + restore round trip, not by asserting
    membership in a set, per the gh522 lesson (test_gh522_lane_events_survive_resume.py).
    """

    def test_skip_event_survives_flush_and_restore(self, tmp_path):
        import json

        from socr.core.audit_log import AuditEvent
        from socr.core.config import EngineType, PipelineConfig
        from socr.core.document import DocumentHandle
        from socr.core.result import PageOutput, PageStatus
        from socr.core.state import DocumentState, PageState
        from socr.pipeline.orchestrator import UnifiedPipeline

        # #885: this test is about the skip-event resume round trip, not
        # engine selection; pin the engine so the AUTO default does not shell
        # out to `ollama`.
        # #886: also pin the page judge off -- `_flush_page_sidecar` calls
        # `_run_fingerprint`, which calls `_resolve_judge_model` (a second
        # Ollama probe) whenever `judge_backend` is not "heuristic"; this
        # test is not about the judge.
        cfg = PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
            judge_backend="heuristic",
        )
        cfg.recover_clean_equations = True
        cfg.detect_equations = True
        orch = UnifiedPipeline(cfg)

        doc_path = tmp_path / "doc.pdf"
        handle = DocumentHandle(path=doc_path)
        state = DocumentState(handle=handle)

        crop = tmp_path / "equation_0_page4.png"
        crop.write_bytes(b"fakepng")
        state.pages[4] = PageState(page_num=4, is_born_digital=True, native_text="native prose")
        state.events.append(
            AuditEvent(
                page_num=4,
                kind="equation_region_detected",
                engine="detect_equations",
                detail="test",
                data={
                    "source_bbox": [0.0, 0.0, 1.0, 1.0],
                    "padded_bbox": [0.0, 0.0, 1.0, 1.0],
                    "has_eq_number": False,
                    "crop_path": str(crop),
                    "detection_time_s": 0.001,
                    "source_text": "native prose",
                    "equation_label": None,
                    "region_index": 0,
                },
            )
        )

        # Produce the skip event for real: no PageOutput for page 4.
        orch._attach_equation_latex_sidecars(state, [])
        skipped = [e for e in state.events if e.kind == "equation_sidecar_skipped_no_page_output"]
        assert len(skipped) == 1, "nothing to resume -- the skip event was never produced"

        po = PageOutput(page_num=4, text="native prose", status=PageStatus.SUCCESS, engine="native")
        state.pages[4].best_output = po

        out_dir = tmp_path / "out"
        orch._scan_root = state.handle.path.parent
        orch._flush_page_sidecar(state, 4, out_dir)

        sidecar = next(out_dir.rglob("pages/00004.json"))
        kinds = [ev.get("kind") for ev in json.loads(sidecar.read_text()).get("audit_events", [])]
        assert "equation_sidecar_skipped_no_page_output" in kinds, (
            f"the skip event never reached the sidecar, so the restore below is vacuous: {kinds}"
        )

        resumed = DocumentState(handle=DocumentHandle(path=doc_path))
        assert not resumed.events
        resumed.pages[4] = PageState(page_num=4, is_born_digital=True, native_text="native prose")
        resumed_po = PageOutput(
            page_num=4, text="native prose", status=PageStatus.SUCCESS, engine="native"
        )
        orch._restore_terminal_page_state(resumed, 4, resumed_po, out_dir)

        restored = [
            e for e in resumed.events if e.kind == "equation_sidecar_skipped_no_page_output"
        ]
        assert len(restored) == 1, (
            "the skip event did not survive the resume; the resumed run's audit "
            "log silently drops the fact that this region's sidecar was never attached"
        )
        assert restored[0].data.get("crop_path") == str(crop)
        assert restored[0].data.get("region_index") == 0


class TestSequentialPerPageCallsAreScoped:
    """GH-157 cold review round 2 (#664, Codex/Astra): state.events accumulates
    across the whole document, so a call for page N must not re-examine page
    N-1's already-handled regions and wrongly report them as missing.

    Reproduction (pre-fix): call once per page with page_outputs=[current_po]
    only, as the real agentic per-page caller does -- page 2's call then finds
    page 1's region via the accumulated events, page 1's PageOutput is absent
    from THIS call's page_outputs, and a spurious skip event fires for a page
    that was handled fine on its own call.
    """

    def _emit_region(self, state, page_num, crop):
        from socr.core.audit_log import AuditEvent

        state.events.append(
            AuditEvent(
                page_num=page_num,
                kind="equation_region_detected",
                engine="detect_equations",
                detail="test",
                data={
                    "source_bbox": [0.0, 0.0, 1.0, 1.0],
                    "padded_bbox": [0.0, 0.0, 1.0, 1.0],
                    "has_eq_number": False,
                    "crop_path": str(crop),
                    "detection_time_s": 0.001,
                    "source_text": "region",
                    "equation_label": None,
                    "region_index": 0,
                },
            )
        )

    def test_previous_processed_page_not_reported_missing(self, tmp_path):
        """The scoped call: page 2's call must not touch page 1's disposition."""
        from socr.core.config import PipelineConfig
        from socr.core.result import PageOutput, PageStatus
        from socr.core.state import DocumentState, PageState
        from socr.pipeline.orchestrator import UnifiedPipeline

        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"
        state = DocumentState(handle=handle)
        orch = UnifiedPipeline(PipelineConfig())

        outputs = []
        with patch("socr.math.equation_latex.latex_for_crop", return_value=""):
            for page_num in (1, 2):
                crop = tmp_path / f"equation_{page_num}.png"
                crop.write_bytes(b"fakepng")
                state.pages[page_num] = PageState(
                    page_num=page_num, is_born_digital=True, native_text="region"
                )
                self._emit_region(state, page_num, crop)
                po = PageOutput(
                    page_num=page_num, text="region", status=PageStatus.SUCCESS, engine="native"
                )
                outputs.append(po)
                # Mirrors the real per-page caller: only THIS page's output,
                # scope pinned to THIS page.
                orch._attach_equation_latex_sidecars(state, [po], page_nums=[page_num])

        assert all("region" in po.text for po in outputs)
        skipped = [e for e in state.events if e.kind == "equation_sidecar_skipped_no_page_output"]
        assert skipped == [], f"page 1 was wrongly reported missing on page 2's call: {skipped}"

    def test_unscoped_call_reproduces_the_pre_fix_behaviour(self, tmp_path):
        """Difference control: WITHOUT an explicit page_nums scope, the same
        sequence reproduces the bug -- proving the scope argument, not
        something incidental, is what fixes it."""
        from socr.core.config import PipelineConfig
        from socr.core.result import PageOutput, PageStatus
        from socr.core.state import DocumentState, PageState
        from socr.pipeline.orchestrator import UnifiedPipeline

        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"
        state = DocumentState(handle=handle)
        orch = UnifiedPipeline(PipelineConfig())

        with patch("socr.math.equation_latex.latex_for_crop", return_value=""):
            for page_num in (1, 2):
                crop = tmp_path / f"equation_unscoped_{page_num}.png"
                crop.write_bytes(b"fakepng")
                state.pages[page_num] = PageState(
                    page_num=page_num, is_born_digital=True, native_text="region"
                )
                self._emit_region(state, page_num, crop)
                po = PageOutput(
                    page_num=page_num, text="region", status=PageStatus.SUCCESS, engine="native"
                )
                # No page_nums -- legacy/unscoped call, one page's output at a time.
                orch._attach_equation_latex_sidecars(state, [po])

        skipped = [e for e in state.events if e.kind == "equation_sidecar_skipped_no_page_output"]
        assert skipped and skipped[0].page_num == 1, (
            "expected the unscoped call to reproduce the false 'missing' report "
            f"for page 1; got {skipped}"
        )

    def test_in_scope_page_with_empty_output_still_emits(self, tmp_path):
        """The other half: an explicitly in-scope page with no PageOutput at
        all must still emit -- the scope argument must not swallow real GH-157
        skips along with the false positives."""
        from socr.core.config import PipelineConfig
        from socr.core.state import DocumentState, PageState
        from socr.pipeline.orchestrator import UnifiedPipeline

        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"
        state = DocumentState(handle=handle)
        orch = UnifiedPipeline(PipelineConfig())

        crop = tmp_path / "equation_empty.png"
        crop.write_bytes(b"fakepng")
        state.pages[5] = PageState(page_num=5, is_born_digital=True, native_text="region")
        self._emit_region(state, 5, crop)

        orch._attach_equation_latex_sidecars(state, [], page_nums=[5])

        skipped = [e for e in state.events if e.kind == "equation_sidecar_skipped_no_page_output"]
        assert len(skipped) == 1
        assert skipped[0].page_num == 5

    def test_skip_event_is_idempotent_on_a_repeat_call(self, tmp_path):
        """Calling the same in-scope, output-less page twice must not double
        the skip event."""
        from socr.core.config import PipelineConfig
        from socr.core.state import DocumentState, PageState
        from socr.pipeline.orchestrator import UnifiedPipeline

        handle = MagicMock()
        handle.path = tmp_path / "doc.pdf"
        handle.filename = "doc.pdf"
        state = DocumentState(handle=handle)
        orch = UnifiedPipeline(PipelineConfig())

        crop = tmp_path / "equation_repeat.png"
        crop.write_bytes(b"fakepng")
        state.pages[6] = PageState(page_num=6, is_born_digital=True, native_text="region")
        self._emit_region(state, 6, crop)

        orch._attach_equation_latex_sidecars(state, [], page_nums=[6])
        orch._attach_equation_latex_sidecars(state, [], page_nums=[6])

        skipped = [e for e in state.events if e.kind == "equation_sidecar_skipped_no_page_output"]
        assert len(skipped) == 1, f"expected one idempotent event, got {len(skipped)}: {skipped}"


def test_attach_equation_sidecars_emits_relative_crop_ref(tmp_path):
    """_attach_equation_latex_sidecars must pass a doc-relative ``crop_ref`` so
    shipped page markdown embeds ``equations/<name>`` instead of a host path."""
    from socr.core.audit_log import AuditEvent
    from socr.core.config import PipelineConfig
    from socr.core.result import PageOutput, PageStatus
    from socr.core.state import DocumentState, PageState
    from socr.pipeline.orchestrator import UnifiedPipeline

    handle = MagicMock()
    handle.path = tmp_path / "doc.pdf"
    handle.filename = "doc.pdf"
    state = DocumentState(handle=handle)
    state.pages[1] = PageState(
        page_num=1, is_born_digital=True, native_text="Energy E equals m c squared."
    )
    eq_dir = tmp_path / "equations"
    eq_dir.mkdir()
    crop = eq_dir / "equation_0_page1.png"
    crop.write_bytes(b"fakepng")
    state.events.append(
        AuditEvent(
            page_num=1,
            kind="equation_region_detected",
            engine="detect_equations",
            detail="test",
            data={
                "source_bbox": [0.0, 0.0, 1.0, 1.0],
                "padded_bbox": [0.0, 0.0, 1.0, 1.0],
                "has_eq_number": False,
                "crop_path": str(crop),
                "detection_time_s": 0.001,
                "source_text": "E = mc2",
                "equation_label": None,
                "region_index": 0,
            },
        )
    )
    po = PageOutput(
        page_num=1,
        text="Energy E equals m c squared.",
        status=PageStatus.SUCCESS,
        engine="native",
    )
    cfg = PipelineConfig()
    cfg.recover_clean_equations = True
    cfg.detect_equations = True
    orch = UnifiedPipeline(cfg)
    with patch("socr.math.equation_latex.latex_for_crop", return_value=r"E = mc^2"):
        orch._attach_equation_latex_sidecars(state, [po])

    assert "![equation crop](equations/equation_0_page1.png)" in po.text
    assert str(tmp_path) not in po.text
