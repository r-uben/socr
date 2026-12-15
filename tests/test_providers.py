"""Provider cost registry tests: the cost-ordered escalation ladder."""

from __future__ import annotations

from socr.core.config import (
    DEFAULT_GEMINI_MODEL,
    RETIRED_GEMINI_MODELS,
    EngineType,
    PipelineConfig,
)
from socr.core.providers import (
    DEFAULT_PROVIDERS,
    GEMINI_COST_PER_PAGE_USD,
    PROFILE_GEMINI,
    PROFILE_NOUGAT,
    PROFILE_QWEN_CLOUD,
    PROFILE_QWEN_LOCAL,
    ProviderProfile,
    cost_of,
    profile_by_model,
    provider_ladder,
)


def test_ladder_is_cheapest_first():
    ladder = provider_ladder(
        {EngineType.GEMINI, EngineType.MISTRAL, EngineType.GLM},
        include_ineligible=True,
    )
    engines = [p.engine for p in ladder]
    # GLM (free) before MISTRAL ($0.001) before GEMINI (measured, #1343)
    assert engines == [EngineType.GLM, EngineType.MISTRAL, EngineType.GEMINI]
    assert [p.cost_per_page_usd for p in ladder] == [0.0, 0.001, GEMINI_COST_PER_PAGE_USD]


def test_free_engines_tie_broken_by_priority():
    # All local/free -> order falls back to ENGINE_PRIORITY (Marker before GLM)
    ladder = provider_ladder(
        {EngineType.MARKER, EngineType.DEEPSEEK, EngineType.GLM},
        include_ineligible=True,
    )
    assert [p.engine for p in ladder] == [
        EngineType.MARKER,
        EngineType.GLM,
        EngineType.DEEPSEEK,
    ]


def test_availability_filters_ladder():
    ladder = provider_ladder({EngineType.GEMINI})
    assert [p.engine for p in ladder] == [EngineType.GEMINI]


def test_none_available_means_all_known():
    ladder = provider_ladder(None, include_ineligible=True)
    assert len(ladder) == len(DEFAULT_PROVIDERS)
    # still cheapest-first overall
    assert ladder[0].cost_per_page_usd <= ladder[-1].cost_per_page_usd


def test_max_cost_per_page_cap():
    # Cap below Gemini's measured price drops it; include_ineligible so Mistral is considered.
    ladder = provider_ladder(
        {EngineType.GLM, EngineType.GEMINI, EngineType.MISTRAL},
        max_cost_per_page=GEMINI_COST_PER_PAGE_USD / 2,
        include_ineligible=True,
    )
    assert EngineType.GEMINI not in [p.engine for p in ladder]
    assert EngineType.MISTRAL in [p.engine for p in ladder]


def test_gh154_zero_cap_pinned_excludes_zero_priced_cloud():
    """GH-154: PROFILE_QWEN_CLOUD is priced at $0.00, so an unpinned cap of 0
    (the PipelineConfig default meaning "no cap") always let it through --
    ``--max-cost-per-page 0`` looked like a cost fence but admitted cloud
    egress regardless. Falsifies main: with ``zero_cap_pinned=True`` (the
    caller's signal that the user explicitly typed 0), the $0 cloud rung is
    dropped; the untouched default (``zero_cap_pinned=False``, matching every
    other caller and every unset run) still includes it.
    """
    profiles = [PROFILE_QWEN_LOCAL, PROFILE_QWEN_CLOUD]

    unpinned = provider_ladder(profiles, max_cost_per_page=0.0, zero_cap_pinned=False)
    assert PROFILE_QWEN_CLOUD in unpinned  # unset default: unaffected, cloud stays

    pinned = provider_ladder(profiles, max_cost_per_page=0.0, zero_cap_pinned=True)
    assert PROFILE_QWEN_CLOUD not in pinned  # explicit zero: cloud excluded
    assert PROFILE_QWEN_LOCAL in pinned  # local/free rungs are untouched


def test_gh154_zero_cap_pinned_is_inert_above_zero():
    # A real positive cap keeps pricing normal rungs by their own $/page; the
    # pinned flag only changes behaviour at the exact 0 sentinel.
    ladder = provider_ladder(
        [PROFILE_QWEN_LOCAL, PROFILE_QWEN_CLOUD, PROFILE_GEMINI],
        max_cost_per_page=GEMINI_COST_PER_PAGE_USD * 2,
        zero_cap_pinned=True,
    )
    assert PROFILE_QWEN_CLOUD in ladder
    assert PROFILE_GEMINI in ladder


def test_per_page_only_filter():
    reg = {
        EngineType.GLM: ProviderProfile(EngineType.GLM, "local", 0.0, supports_per_page=True),
        EngineType.NOUGAT: ProviderProfile(
            EngineType.NOUGAT, "local", 0.0, supports_per_page=False
        ),
    }
    ladder = provider_ladder(None, registry=reg, per_page_only=True)
    assert [p.engine for p in ladder] == [EngineType.GLM]


def test_cost_of():
    assert cost_of(EngineType.GLM, 10) == 0.0
    assert cost_of(EngineType.GEMINI, 5) == GEMINI_COST_PER_PAGE_USD * 5
    assert cost_of(EngineType.MISTRAL, 3) == 0.001 * 3
    assert cost_of(EngineType.AUTO, 10) == 0.0  # unknown -> 0


def test_profile_has_id_backend_model():
    prof = PROFILE_QWEN_LOCAL
    assert prof.id == "qwen-local-instruct"
    assert prof.backend == "ollama"
    assert prof.model == "qwen3-vl:30b-a3b-instruct"
    assert prof.engine == EngineType.QWEN
    assert prof.tier == "local"
    assert prof.cost_per_page_usd == 0.0


def test_auto_eligible_filters_ladder():
    # Default ladder (include_ineligible=False) excludes DeepSeek/Nougat while
    # keeping Mistral auto-eligible (direct REST API, cheaper than Gemini).
    ladder = provider_ladder(
        {
            EngineType.QWEN,
            EngineType.GLM,
            EngineType.NOUGAT,
            EngineType.DEEPSEEK,
            EngineType.MARKER,
            EngineType.GEMINI,
            EngineType.MISTRAL,
        }
    )
    engines = {p.engine for p in ladder}
    assert EngineType.DEEPSEEK not in engines
    assert EngineType.NOUGAT not in engines
    assert EngineType.MISTRAL in engines
    assert EngineType.QWEN in engines
    assert EngineType.GEMINI in engines


def test_include_ineligible_shows_all():
    ladder = provider_ladder(
        {
            EngineType.QWEN,
            EngineType.GLM,
            EngineType.NOUGAT,
            EngineType.DEEPSEEK,
            EngineType.MARKER,
            EngineType.GEMINI,
            EngineType.MISTRAL,
        },
        include_ineligible=True,
    )
    engines = {p.engine for p in ladder}
    assert EngineType.DEEPSEEK in engines
    assert EngineType.MISTRAL in engines


def test_direct_profile_list_makes_qwen_local_cloud_distinct_rungs():
    # QWEN local and QWEN cloud share EngineType.QWEN; only the direct-profile
    # path lets both appear as distinct rungs in the same ladder.
    profiles = [PROFILE_QWEN_LOCAL, PROFILE_QWEN_CLOUD, PROFILE_GEMINI]
    ladder = provider_ladder(profiles)
    assert len(ladder) == 3
    ids = [p.id for p in ladder]
    assert "qwen-local-instruct" in ids
    assert "qwen-cloud" in ids
    assert "gemini" in ids


def test_gemini_profile_model_matches_engine_default():
    assert DEFAULT_GEMINI_MODEL == "gemini-4-hydrogen"
    assert PROFILE_GEMINI.model == DEFAULT_GEMINI_MODEL == PipelineConfig().gemini_model


def test_retired_gemini_model_is_still_priced_as_gemini():
    for model in RETIRED_GEMINI_MODELS:
        assert profile_by_model(model) is PROFILE_GEMINI


# --- B1 verification tests ---
# provider_ladder(None) is the "all known providers" path;
# these confirm DeepSeek/Mistral are excluded by default and reachable explicitly.


def test_default_ladder_excludes_deepseek_and_includes_mistral():
    """Default ladder (include_ineligible=False) omits DeepSeek/Nougat and includes Mistral."""
    ladder = provider_ladder(None)
    engines = {p.engine for p in ladder}
    assert EngineType.DEEPSEEK not in engines
    assert EngineType.NOUGAT not in engines
    assert EngineType.MISTRAL in engines


def test_include_ineligible_includes_deepseek_and_mistral():
    """include_ineligible=True must bring both back into the all-providers ladder."""
    ladder = provider_ladder(None, include_ineligible=True)
    engines = {p.engine for p in ladder}
    assert EngineType.DEEPSEEK in engines
    assert EngineType.MISTRAL in engines


def test_cost_of_deepseek_still_works():
    """DeepSeek remains in DEFAULT_PROVIDERS so cost_of works for replay."""
    assert cost_of(EngineType.DEEPSEEK, 5) == 0.0


def test_cost_of_mistral_still_works():
    """Mistral remains in DEFAULT_PROVIDERS so cost_of works for replay."""
    assert cost_of(EngineType.MISTRAL, 5) == 0.001 * 5


# --- GH-628 (D1): nougat leaves the automatic ladder ---
# 2026-09-06 ECB defect census: nougat took 6+ CPU minutes per rejected table
# page on a Mac and produced nothing, and its one "win" (fed-1989-11-14 p3) was
# a hallucination. Pin the DIFFERENCE (default excludes it, include_ineligible
# brings it back, --primary still resolves it directly) rather than any one
# ladder snapshot -- see CLAUDE.md's no-provider-trap note.


def test_nougat_not_auto_eligible():
    assert PROFILE_NOUGAT.auto_eligible is False


def test_default_ladder_excludes_nougat():
    """Default ladder (include_ineligible=False, all providers) must omit nougat,
    same as DeepSeek/Mistral."""
    ladder = provider_ladder(None)
    engines = {p.engine for p in ladder}
    assert EngineType.NOUGAT not in engines


def test_include_ineligible_includes_nougat():
    """include_ineligible=True must bring nougat back into the all-providers ladder."""
    ladder = provider_ladder(None, include_ineligible=True)
    engines = {p.engine for p in ladder}
    assert EngineType.NOUGAT in engines


def test_cost_of_nougat_still_works():
    """Nougat remains in DEFAULT_PROVIDERS so cost_of works for replay."""
    assert cost_of(EngineType.NOUGAT, 5) == 0.0


def test_primary_nougat_still_resolves():
    """--primary nougat must still resolve to EngineType.NOUGAT directly,
    bypassing the auto ladder entirely -- same mechanism as --primary deepseek."""
    from socr.cli import build_config

    config = build_config(primary="nougat")
    assert config.primary_engine == EngineType.NOUGAT


def test_gemini_model_flag_overrides_default():
    from click.testing import CliRunner

    from socr.cli import build_config, cli

    assert build_config().gemini_model == DEFAULT_GEMINI_MODEL
    assert build_config(gemini_model="gemini-x").gemini_model == "gemini-x"
    help_text = CliRunner().invoke(cli, ["process", "--help"]).output
    assert "--gemini-model" in help_text


def test_process_forwards_gemini_model_to_config(tmp_path, monkeypatch):
    """`socr process --gemini-model X` must reach PipelineConfig, not only build_config."""
    from click.testing import CliRunner

    import socr.cli as cli_mod

    seen = {}

    class _StopError(Exception):
        pass

    real_build_config = cli_mod.build_config

    def _record(**kwargs):
        seen["config"] = real_build_config(**kwargs)
        raise _StopError

    monkeypatch.setattr(cli_mod, "build_config", _record)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    result = CliRunner().invoke(cli_mod.cli, ["process", str(pdf), "--gemini-model", "gemini-x"])
    assert isinstance(result.exception, _StopError)
    assert seen["config"].gemini_model == "gemini-x"


def test_glm_profile_provenance_matches_glm_engine_model():
    """PROFILE_GLM.model must match the Ollama tag that GLMEngine actually runs."""
    from socr.core.providers import PROFILE_GLM, resolved_provenance
    from socr.engines import glm

    assert resolved_provenance(PROFILE_GLM, PipelineConfig()) == ("ollama", glm.OLLAMA_MODEL)
