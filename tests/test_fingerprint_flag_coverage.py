"""Issues #229/#230/#232/#233: output-changing config knobs missing from the fingerprint.

``_run_fingerprint`` decides whether an already-finished page may be reused on a
resumed run. Four knobs changed the saved ``.md`` without moving the fingerprint, so
flipping one silently reused output produced under the *other* setting:

* ``auto_patch_tables``      (#229) rewrites table cells
* ``clean_equation_model``   (#230) produces the LaTeX sidecars
* ``figures_engine`` model   (#232) produces figure captions
* ``recover_corrupt_math`` / ``math_model`` (#233) rewrite equation text

Hermetic: no engine, no provider, no ollama. The source digest is pinned so it cannot
mask a missing knob by changing for an unrelated reason.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from socr.core.config import EngineType, PipelineConfig
from socr.pipeline import orchestrator as orch


@pytest.fixture(autouse=True)
def _pin_source_digest(monkeypatch: pytest.MonkeyPatch):
    """Hold socr's own source identity constant so only the knob under test varies."""
    orch._SOURCE_DIGEST_CACHE = None
    monkeypatch.setattr(orch, "_socr_source_digest", lambda: "pinned-digest")
    yield
    orch._SOURCE_DIGEST_CACHE = None


def _base_config() -> PipelineConfig:
    """#885: pin the engine so an AUTO default does not shell out to `ollama`.

    None of the tests in this file are about engine SELECTION -- they are about
    which config knobs move the fingerprint -- so pinning is safe; the one test
    that IS about AUTO resolution already pins ``primary_engine`` explicitly
    itself (see ``test_table_judge_rung1_host_records_the_resolved_host``).

    #886: ``judge_backend="heuristic"`` closes the matching gap for the PAGE
    (vision) judge -- ``_run_fingerprint`` still calls ``_resolve_judge_model``,
    which probes Ollama, whenever ``judge_backend != "heuristic"``. None of
    these tests are about that judge either, so the resolver never needs to
    run; ``test_table_judge_rung1_host_records_the_resolved_host`` covers a
    different judge entirely (the TABLE ladder's rung 1 host), which this
    field does not gate.
    """
    return PipelineConfig(
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN],
        judge_backend="heuristic",
    )


def _fingerprint(**overrides: object) -> str:
    config = _base_config()
    for key, value in overrides.items():
        assert hasattr(config, key), f"PipelineConfig has no field {key!r}"
        setattr(config, key, value)
    return orch.UnifiedPipeline(config)._run_fingerprint()


def _fingerprint_extra(**overrides: object) -> dict[str, object]:
    """The raw ``extra`` dict ``_run_fingerprint`` hands to ``run_fingerprint``.

    ``_run_fingerprint`` returns an opaque hash, so a test that compares two
    hashes cannot tell WHICH key moved. ``recover_corrupt_math`` and
    ``math_model`` move TOGETHER by design (``math_model`` is recorded as
    ``None`` whenever the lane is off), so a hash-only test comparing
    ``recover_corrupt_math=False`` against ``recover_corrupt_math=True``
    would keep passing even if the ``"recover_corrupt_math"`` key were
    deleted from the fingerprint outright -- the ``"math_model"`` key alone
    would still move. Capturing the dict lets a test assert the SPECIFIC key
    it claims to cover, structurally, independent of any other key riding
    along with it.
    """
    config = _base_config()
    for key, value in overrides.items():
        assert hasattr(config, key), f"PipelineConfig has no field {key!r}"
        setattr(config, key, value)
    captured: dict[str, object] = {}

    def _capture(*_args, extra=None, **_kwargs):
        captured.update(extra or {})
        return "unused"

    with patch("ocr_output_contract.run_fingerprint", side_effect=_capture):
        orch.UnifiedPipeline(config)._run_fingerprint()
    return captured


def test_auto_patch_tables_invalidates() -> None:
    """#229: table patching rewrites cells, so the two states are different runs.

    ``dual_pass_tables`` must be on: the flag is read only inside
    ``_reread_page_tables``, and both of its callers sit behind that gate.
    """
    assert _fingerprint(dual_pass_tables=True, auto_patch_tables=False) != _fingerprint(
        dual_pass_tables=True, auto_patch_tables=True
    )


def test_auto_patch_tables_is_ignored_without_dual_pass() -> None:
    """Converse: with dual-pass off the flag is never read, so it must not invalidate."""
    assert _fingerprint(dual_pass_tables=False, auto_patch_tables=False) == _fingerprint(
        dual_pass_tables=False, auto_patch_tables=True
    )


def test_ocria_table_crops_and_subknobs_invalidate_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabling OCRia table crops or changing its resolved reader models/URLs/host/prompt
    moves the fingerprint, while subknobs are ignored when ``ocria_table_crops`` is False."""
    from socr.engines.ocria import (
        DEFAULT_OCRIA_MODEL,
        DEFAULT_OCRIA_SECOND_READER_MODEL,
        OCRIA_BASE_URL_ENV,
        OCRIA_MODEL_ENV,
    )

    monkeypatch.delenv(OCRIA_MODEL_ENV, raising=False)
    monkeypatch.delenv(OCRIA_BASE_URL_ENV, raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    assert _fingerprint(ocria_table_crops=False) != _fingerprint(ocria_table_crops=True)
    # Resolved defaults: blank config matches explicit default tag and records prompt choice.
    extra_default = _fingerprint_extra(ocria_table_crops=True)
    assert extra_default["ocria_model"] == DEFAULT_OCRIA_MODEL
    assert extra_default["ocria_second_reader_model"] == DEFAULT_OCRIA_SECOND_READER_MODEL
    assert extra_default["ocria_second_reader_prompt"] == "glm"
    assert _fingerprint(ocria_table_crops=True) == _fingerprint(
        ocria_table_crops=True,
        ocria_model=DEFAULT_OCRIA_MODEL,
        ocria_second_reader_model=DEFAULT_OCRIA_SECOND_READER_MODEL,
    )
    extra_non_glm = _fingerprint_extra(
        ocria_table_crops=True, ocria_second_reader_model="lighton-ocr-2"
    )
    assert extra_non_glm["ocria_second_reader_prompt"] == "ocria"

    assert _fingerprint(ocria_table_crops=True, ocria_model="model-a") != _fingerprint(
        ocria_table_crops=True, ocria_model="model-b"
    )
    assert _fingerprint(
        ocria_table_crops=True, ocria_base_url="http://node-a:8000/v1"
    ) != _fingerprint(ocria_table_crops=True, ocria_base_url="http://node-b:8000/v1")
    assert _fingerprint(
        ocria_table_crops=True, ocria_second_reader_model="glm-ocr"
    ) != _fingerprint(ocria_table_crops=True, ocria_second_reader_model="lighton-ocr-2")
    assert _fingerprint(
        ocria_table_crops=True, ocria_second_reader_base_url="http://node-a:8001/v1"
    ) != _fingerprint(ocria_table_crops=True, ocria_second_reader_base_url="http://node-b:8001/v1")
    assert _fingerprint(
        ocria_table_crops=True, ollama_host="http://ollama-a:11434"
    ) != _fingerprint(ocria_table_crops=True, ollama_host="http://ollama-b:11434")

    # OLLAMA_HOST env var (with cfg.ollama_host=None) must move the fingerprint too.
    fp_local_env = _fingerprint(ocria_table_crops=True)
    monkeypatch.setenv("OLLAMA_HOST", "http://remote-ollama:11434")
    fp_remote_env = _fingerprint(ocria_table_crops=True)
    assert fp_local_env != fp_remote_env
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    # Ambient OCRIA_BASE_URL is ignored under strict_local so it must not move fingerprint.
    fp_strict_clean = _fingerprint(ocria_table_crops=True, strict_local=True)
    monkeypatch.setenv(OCRIA_BASE_URL_ENV, "http://ambient-remote:8000/v1")
    fp_strict_with_env = _fingerprint(ocria_table_crops=True, strict_local=True)
    assert fp_strict_clean == fp_strict_with_env
    monkeypatch.delenv(OCRIA_BASE_URL_ENV, raising=False)

    assert _fingerprint(ocria_table_crops=False, ocria_model="model-a") == _fingerprint(
        ocria_table_crops=False, ocria_model="model-b"
    )
    assert _fingerprint(
        ocria_table_crops=False, ocria_base_url="http://node-a:8000/v1"
    ) == _fingerprint(ocria_table_crops=False, ocria_base_url="http://node-b:8000/v1")


def test_recover_corrupt_math_invalidates() -> None:
    """#233: the corrupt-font math lane replaces page text."""
    assert _fingerprint(recover_corrupt_math=False) != _fingerprint(recover_corrupt_math=True)


def test_recover_corrupt_math_key_itself_moves() -> None:
    """Structural isolation of the ``"recover_corrupt_math"`` key.

    ``recover_corrupt_math`` and ``math_model`` move together by design (see
    ``_fingerprint_extra``'s docstring), so the hash-only assertion above
    would keep passing even if the ``"recover_corrupt_math"`` key were
    deleted outright. This asserts the SPECIFIC key exists and differs,
    independent of ``math_model``'s coupled value.
    """
    off = _fingerprint_extra(recover_corrupt_math=False)
    on = _fingerprint_extra(recover_corrupt_math=True)
    assert "recover_corrupt_math" in off
    assert "recover_corrupt_math" in on
    assert off["recover_corrupt_math"] != on["recover_corrupt_math"]
    assert off["recover_corrupt_math"] is False
    assert on["recover_corrupt_math"] is True


def test_math_model_invalidates_while_the_lane_is_on() -> None:
    """#233: a different VLM produces different equation text."""
    assert _fingerprint(recover_corrupt_math=True, math_model="model-a") != _fingerprint(
        recover_corrupt_math=True, math_model="model-b"
    )


def test_math_model_is_ignored_while_the_lane_is_off() -> None:
    """Converse: an unused model default must not force a needless reprocess."""
    assert _fingerprint(recover_corrupt_math=False, math_model="model-a") == _fingerprint(
        recover_corrupt_math=False, math_model="model-b"
    )


def test_clean_equation_model_invalidates_while_the_lane_is_on() -> None:
    """#230: the model that writes the LaTeX sidecars changes the saved bytes.

    The lane runs iff ``recover_clean_equations and detect_equations``, so both
    must be on for the model to be able to affect output.
    """
    on = {"recover_clean_equations": True, "detect_equations": True}
    assert _fingerprint(**on, clean_equation_model="model-a") != _fingerprint(
        **on, clean_equation_model="model-b"
    )


def test_clean_equation_model_is_ignored_while_the_lane_is_off() -> None:
    """Converse: no sidecars are produced, so the model identity is irrelevant.

    P4-R gave this model a SECOND consumer -- the default-on equation region
    lane, which reads it whenever ``equation_region_lane`` is set. The converse
    therefore holds only when NEITHER consumer can run, so the region lane is
    switched off here explicitly. The P4-R arms (model swaps with the region
    lane on, with the legacy lane on, and with both off) are pinned in
    tests/test_equation_lane_config_p4r.py.
    """
    off = {
        "recover_clean_equations": False,
        "detect_equations": True,
        "equation_region_lane": False,
    }
    assert _fingerprint(**off, clean_equation_model="model-a") == _fingerprint(
        **off, clean_equation_model="model-b"
    )


def test_clean_equation_model_is_ignored_without_detection() -> None:
    """Converse, second prerequisite: recovery is a no-op when detection is off.

    ``equation_region_lane`` off for the same reason as above: P4-R is the
    model's other consumer.
    """
    off = {
        "recover_clean_equations": True,
        "detect_equations": False,
        "equation_region_lane": False,
    }
    assert _fingerprint(**off, clean_equation_model="model-a") == _fingerprint(
        **off, clean_equation_model="model-b"
    )


def test_caption_fallback_model_invalidates_outside_enabled_engines(monkeypatch) -> None:
    """#232 / #238: the caption engine's model must invalidate, whatever the engine lists say.

    ``figures_engine`` is a decoy: nothing in ``src/`` reads it. Captions come from
    ``_get_vision_engine``, which falls back to a Gemini engine built from
    ``gemini_model``. Under a custom ``enabled_engines`` that excludes GEMINI, and
    with GEMINI absent from every other engine list, that model reached the
    fingerprint through no route at all -- so a swap left stale captions resumable.

    All four engine routes are pinned away from GEMINI, or the test passes vacuously:
    ``fallback_chain`` defaults to ``[GEMINI]``, and ``primary_engine`` /
    ``local_engine`` default to AUTO, which resolves to GEMINI on a machine with no
    local provider -- i.e. exactly CI.

    #238: the fingerprint now records the RESOLVED caption engine identity, not
    the raw ``gemini_model`` field -- so this must pin the reachability that
    makes Gemini the resolved engine (Ollama unreachable, an API key present),
    or it exercises a code path this test does not claim to cover. See
    ``test_gh238_caption_engine_identity.py`` for the reachability resolution
    itself.
    """
    monkeypatch.setattr(
        "socr.engines.gemini_api.OllamaFigureEngine.is_available", lambda self: False
    )
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    common = {
        "describe_figures": True,
        "enabled_engines": [EngineType.QWEN],
        "fallback_chain": [],
        "primary_engine": EngineType.QWEN,
        "local_engine": EngineType.QWEN,
    }
    assert _fingerprint(**common, gemini_model="gemini-a") != _fingerprint(
        **common, gemini_model="gemini-b"
    )


def test_caption_fallback_model_is_ignored_without_descriptions() -> None:
    """Converse: no captions are produced, so the caption model must not invalidate."""
    common = {
        "describe_figures": False,
        "enabled_engines": [EngineType.QWEN],
        "fallback_chain": [],
        "primary_engine": EngineType.QWEN,
        "local_engine": EngineType.QWEN,
    }
    assert _fingerprint(**common, gemini_model="gemini-a") == _fingerprint(
        **common, gemini_model="gemini-b"
    )


def test_table_judge_rung1_host_invalidates() -> None:
    """GH-366: a model TAG is a label, not the thing that answered.

    Two hosts can serve different builds under the same name, so pointing rung 1
    at a different ollama host while keeping the tag would resume a ladder
    verdict a DIFFERENT judge produced. Same shape as #133 (judge identity) and
    #229, in a repo with a history of fingerprint-omission bugs (#214).
    """
    assert _fingerprint(
        table_judge_ladder=True, table_judge_rung1_host="http://alpha:11434"
    ) != _fingerprint(table_judge_ladder=True, table_judge_rung1_host="http://beta:11434")


def test_table_judge_rung1_host_records_the_resolved_host(monkeypatch) -> None:
    """GH-402 review: the RESOLVED host, not the config field.

    ``table_judge_rung1_host`` defaults to None and ``resolve_ollama_host`` then
    falls back to OLLAMA_HOST and finally localhost. Recording the raw field
    means two runs against genuinely different daemons both store None and
    share a fingerprint -- the omission this ticket exists to close, one level
    down. Same distinction ``judge_model`` already makes.
    """
    # primary_engine is pinned: AUTO resolution PROBES the daemon, so pointing
    # OLLAMA_HOST at an unreachable host flips it qwen -> gemini and the
    # fingerprints differ for a reason that has nothing to do with this field.
    # Without this the test passes with the raw config field still recorded.
    from socr.core.config import EngineType

    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    local = _fingerprint(table_judge_ladder=True, primary_engine=EngineType.QWEN)
    monkeypatch.setenv("OLLAMA_HOST", "http://remote:11434")
    remote = _fingerprint(table_judge_ladder=True, primary_engine=EngineType.QWEN)

    assert local != remote, (
        "the same config against two different daemons must not share a "
        "fingerprint; the env var is how the HPC deployment points elsewhere"
    )


def test_table_judge_rung1_host_is_ignored_while_the_ladder_is_off() -> None:
    """Control: the field is recorded only while the gate that reads it is on,
    so flipping a host cannot invalidate cached pages on a run where no ladder
    verdict was ever produced."""
    assert _fingerprint(
        table_judge_ladder=False, table_judge_rung1_host="http://alpha:11434"
    ) == _fingerprint(table_judge_ladder=False, table_judge_rung1_host="http://beta:11434")


def test_gh154_pinned_zero_cap_has_its_own_fingerprint_key() -> None:
    """GH-154 round 3 (Astra/Codex review): an OMITTED ``--max-cost-per-page``
    and an EXPLICIT ``--max-cost-per-page 0`` both leave
    ``max_cost_per_page == 0.0`` on the config, but
    ``zero_cap_pinned_forbids_cloud`` now routes them differently -- the
    pinned run excludes cloud/remote rungs the unpinned default still
    admits. ``_socr_source_digest`` distinguishes CODE versions, not two
    CONFIGURATIONS under the same code, so the pinned bit must be its own
    fingerprint key.
    """
    extra_unpinned = _fingerprint_extra(max_cost_per_page=0.0, max_cost_per_page_pinned=False)
    extra_pinned = _fingerprint_extra(max_cost_per_page=0.0, max_cost_per_page_pinned=True)
    assert extra_unpinned["max_cost_per_page_pinned"] is False
    assert extra_pinned["max_cost_per_page_pinned"] is True

    assert _fingerprint(max_cost_per_page=0.0, max_cost_per_page_pinned=False) != _fingerprint(
        max_cost_per_page=0.0, max_cost_per_page_pinned=True
    ), "omitted-zero and explicit-zero route differently and must not share a fingerprint"


def test_gh154_pinned_bit_recorded_verbatim_above_zero() -> None:
    """Control: the bit is recorded unconditionally (not only near zero), so
    a real positive cap still carries it through into the fingerprint extra
    exactly as set -- there is no hidden gate that only engages near zero.
    """
    extra = _fingerprint_extra(max_cost_per_page=0.05, max_cost_per_page_pinned=True)
    assert extra["max_cost_per_page_pinned"] is True
    assert extra["max_cost_per_page"] == 0.05
