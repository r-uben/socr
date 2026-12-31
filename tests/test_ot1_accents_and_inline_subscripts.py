"""TeX OT1 spacing-accent composition and born-digital inline subscript preservation."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

import socr
from socr.core.config import EngineType, PipelineConfig
from socr.core.native_extraction import clean_native_text
from socr.core.normalizer import OutputNormalizer
from socr.core.result import DocumentStatus
from socr.core.tex_accents import compose_tex_spacing_accents
from socr.pipeline.orchestrator import UnifiedPipeline


def test_loaded_source_is_this_checkout() -> None:
    root = Path(__file__).resolve().parents[1]
    assert Path(socr.__file__).resolve().is_relative_to(root / "src"), socr.__file__


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "(Gal´ı, 2015; Jord`a, Sch¨uler, and Zakrajˇsek, 2020)",
            "(Galí, 2015; Jordà, Schüler, and Zakrajšek, 2020)",
        ),
        (
            "Jim´enez, Jaroci´nski, Jes´us, and L´opez-Salido",
            "Jiménez, Jarociński, Jesús, and López-Salido",
        ),
        (
            "Espa˜na, Jo˜ao, Gonc¸alves, and Demirg¨uc¸-Kunt",
            "España, João, Gonçalves, and Demirgüç-Kunt",
        ),
        ("GAL´I, JIM´ENEZ, AND ZAKRAJˇSEK", "GALÍ, JIMÉNEZ, AND ZAKRAJŠEK"),
        # Math overbars, math hats, non-precomposable math tildes, and quotes must stay untouched.
        ("Steady state ¯rk and ¯i with ˆR and ˜p", "Steady state ¯rk and ¯i with ˆR and ˜p"),
        ("TeX single-quoted `policy' stays quoted", "TeX single-quoted `policy' stays quoted"),
    ],
)
def test_clean_native_text_composes_ot1_accents_without_touching_math(
    raw: str, expected: str
) -> None:
    cleaned, _, _ = clean_native_text(raw)
    assert cleaned == expected


def test_normalizer_composes_ot1_accents_before_nfkc_and_skips_code_and_math() -> None:
    norm = OutputNormalizer()
    md = "See Gal´ı (2015), Jord`a (2005), inline `code` and `a` variable, plus math $Gal´ı + `a$."
    out = norm.normalize(md, engine="qwen")
    assert "Galí (2015)" in out
    assert "Jordà (2005)" in out
    assert "`code`" in out and "`a`" in out
    assert compose_tex_spacing_accents("$`a$", markdown=True) == "$`a$"


def test_born_digital_native_pipeline_preserves_inline_subscripts_and_ot1_accents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bernanke (2010) p. 3 shape: italic ``i`` + lowered ``t`` ships ``i_t`` (not ``it``),
    raised footnote ``5`` stays ``mind.5`` (not ``mind._5``), and ``Jim´enez``/``Jord`a``
    ship ``Jiménez``/``Jordà`` with clean ``SUCCESS`` (no ``words_missing_from_page`` regression).
    """
    pdf = tmp_path / "bernanke_p3.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (85.0, 120.0),
            "Simple monetary policy rules studied by Jim´enez and Jord`a relate rates to output.",
            fontname="helv",
            fontsize=11.0,
        )
        # Footnote superscript: dy = -4.97 < 0 -> must NOT become subscript
        page.insert_text((85.0, 150.0), "mind.", fontname="helv", fontsize=10.98)
        page.insert_text((112.5, 145.03), "5", fontname="helv", fontsize=7.02)
        page.insert_text(
            (118.0, 150.0),
            "Notably, simple policy rules like the Taylor rule are only rules of thumb.",
            fontname="helv",
            fontsize=10.98,
        )
        # Inline subscript i_t and multi-letter R-zone_{it}: italic base + lowered smaller span
        page.insert_text((85.0, 180.0), "In this equation, ", fontname="helv", fontsize=10.98)
        page.insert_text((173.0, 180.0), "i", fontname="heit", fontsize=10.98)
        page.insert_text((176.0, 181.51), "t", fontname="helv", fontsize=7.02)
        page.insert_text(
            (179.0, 180.0),
            " is the prescribed value of the policy interest rate for ",
            fontname="helv",
            fontsize=10.98,
        )
        page.insert_text((442.0, 180.0), "R-zone", fontname="heit", fontsize=10.98)
        page.insert_text((477.5, 181.5), "it", fontname="helv", fontsize=7.02)
        page.insert_text((484.0, 180.0), ".", fontname="helv", fontsize=10.98)
        doc.save(pdf)

    monkeypatch.setattr(UnifiedPipeline, "_available_engines_for_agentic", lambda self: [])
    monkeypatch.setattr(UnifiedPipeline, "_resolve_judge_model", lambda self, *a, **kw: "")
    cfg = PipelineConfig(
        native_only=True,
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN],
        judge_backend="heuristic",
        table_judge_ladder=False,
        save_figures=False,
        quiet=True,
    )
    res = UnifiedPipeline(cfg).process(pdf, tmp_path / "out")
    assert res.status is DocumentStatus.SUCCESS
    assert "Jiménez and Jordà" in res.markdown
    assert "Jim´enez" not in res.markdown and "Jord`a" not in res.markdown
    assert "i_t is the prescribed value" in res.markdown
    assert "it is the prescribed value" not in res.markdown
    assert "R-zone_{it}" in res.markdown
    assert "mind.5" in res.markdown and "mind._5" not in res.markdown
