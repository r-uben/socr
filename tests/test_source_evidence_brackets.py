"""Symmetric bracketed numeric tokens in source-evidence verification.

Econometrics tables routinely print t-statistics or confidence bounds in square
brackets (``[0.9]``, ``[1.9]**``, ``[−0.2]``). ``collect_table_tokens`` keeps
the ``[...]`` wrapper on candidate cells, so ``plain_text_tokens`` /
``build_born_digital_evidence`` / ``build_scanned_evidence`` must preserve
balanced numeric ``[...]`` wrappers on page evidence while keeping ``[0.9]``
distinct from bare ``0.9``, parenthesized ``(0.9)``, and opposite-sign
``[-0.9]``.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest

from socr.core.audit_log import AuditEvent
from socr.core.result import PageOutput, PageStatus
from socr.pipeline.agentic import AcceptDecision, SourceEvidenceTableJudge
from socr.pipeline.table_settlement import paid_reading_keeps_disputed_table_tokens
from socr.tables.source_evidence import (
    build_born_digital_evidence,
    collect_table_tokens,
    plain_text_tokens,
    verify_scanned_table,
)


def test_loaded_source_is_this_checkout() -> None:
    import socr

    assert Path(socr.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    sep = "| " + " | ".join(["---"] * len(header)) + " |"
    lines = ["| " + " | ".join(header) + " |", sep]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _born_digital_page(lines: list[str]) -> fitz.Page:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    for idx, line in enumerate(lines):
        page.insert_text((72, 100 + idx * 24), line, fontsize=10)
    return page


@pytest.mark.parametrize(
    ("raw_evidence", "expected_key"),
    [
        ("[0.9]", "[0.9]"),
        ("[0.9],", "[0.9]"),
        ("[1.9]**", "[1.9]"),
        ("[1.9]**,", "[1.9]"),
        ("[-0.2]", "[-0.2]"),
        ("[−0.2]", "[-0.2]"),
        ("[.45]", "[0.45]"),
        ("[1,234]", "[1234]"),
    ],
)
def test_plain_text_tokens_preserves_balanced_numeric_brackets(
    raw_evidence: str, expected_key: str
) -> None:
    numeric, _ = plain_text_tokens(raw_evidence)
    assert numeric == Counter({expected_key: 1})


def test_prose_brackets_and_dates_do_not_invent_bracketed_numerics() -> None:
    numeric, content = plain_text_tokens("[See table.] Downloaded [13/12/2026]. Section .[45]")
    assert content >= {"see", "table", "downloaded", "section"}
    # Leading-dot `.[45]` keeps its #1085 behaviour (`45`), and the
    # date `[13/12/2026].` does not enter the numeric multiset.
    assert numeric == Counter({"45": 1})


@pytest.mark.parametrize(
    ("evidence_text", "candidate_cell"),
    [
        ("0.9", "[0.9]"),
        ("(0.9)", "[0.9]"),
        ("[0.9]", "0.9"),
        ("[0.9]", "(0.9)"),
        ("[0.9]", "[-0.9]"),
        ("[-0.2]", "[0.2]"),
        ("[—5]", "[-5]"),
        ("[—5]", "[5]"),
        ("[–5]", "[-5]"),
        ("[\x025]", "[-5]"),
        ("[\x025]", "[5]"),
    ],
)
def test_bracket_and_sign_distinctions_remain_fail_closed(
    evidence_text: str, candidate_cell: str
) -> None:
    doc = fitz.open()
    try:
        page = doc.new_page(width=500, height=700)
        md = _md_table(["Variable", "Col1"], [["Credit", candidate_cell]])
        res = verify_scanned_table(
            page,
            md,
            ocr_image_fn=lambda pix: f"Variable Col1 Credit {evidence_text}",
        )
        assert not res.passed
    finally:
        doc.close()


def test_born_digital_regression_table_with_bracketed_tstats_passes_judge() -> None:
    """SourceEvidenceTableJudge accepts faithful [t-stat] rows and rejects wrong values."""
    page = _born_digital_page(
        [
            "Table VI Crisis Prediction",
            "Variable (1) (2)",
            "R-zone 5.3** 8.1***",
            "[1.9] [3.2]",
            "Global -0.6 [0.9]",
        ]
    )
    bundle = build_born_digital_evidence(page, ocr_image_fn=lambda pix: "")
    assert bundle.numeric["[1.9]"] == 1
    assert bundle.numeric["[3.2]"] == 1
    assert bundle.numeric["[0.9]"] == 1

    faithful_md = _md_table(
        ["Variable", "(1)", "(2)"],
        [
            ["R-zone", "5.3**", "8.1***"],
            ["", "[1.9]", "[3.2]"],
            ["Global", "-0.6", "[0.9]"],
        ],
    )
    corrupted_md = faithful_md.replace("[0.9]", "[0.8]")

    events: list[AuditEvent] = []
    inner = MagicMock()
    inner.assess.return_value = AcceptDecision(accept=True, reason="inner ok")
    judge = SourceEvidenceTableJudge(
        inner=inner,
        get_fitz_page=lambda pn: page,
        native_trusted=lambda pn: False,
        record_event=events.append,
        ocr_image_fn=lambda pix: "",
    )

    ok_out = PageOutput(
        page_num=1, text=faithful_md, status=PageStatus.SUCCESS, engine="qwen", audit_passed=True
    )
    bad_out = PageOutput(
        page_num=1, text=corrupted_md, status=PageStatus.SUCCESS, engine="qwen", audit_passed=True
    )

    assert judge.assess(ok_out, MagicMock()).accept is True
    bad_decision = judge.assess(bad_out, MagicMock())
    assert bad_decision.accept is False
    assert "[0.8]" in bad_decision.reason


def test_paid_table_free_reading_keeps_bracketed_disputed_table_obligations() -> None:
    marked_md = _md_table(["Var", "Est"], [["Credit", "5.3"], ["t-stat", "[1.9]"]])
    tokens = collect_table_tokens(marked_md)
    assert tokens is not None and tokens.numeric["[1.9]"] == 1

    marked = PageOutput(
        page_num=1,
        text=marked_md,
        status=PageStatus.WARNING,
        engine="qwen",
        table_disputed=True,
        table_disputed_values=("[1.9]",),
    )
    paid_faithful = PageOutput(
        page_num=1,
        text="Credit 5.3 with t-stat [1.9]",
        status=PageStatus.SUCCESS,
        engine="gemini",
    )
    paid_unbracketed = PageOutput(
        page_num=1,
        text="Credit 5.3 with t-stat 1.9",
        status=PageStatus.SUCCESS,
        engine="gemini",
    )
    assert paid_reading_keeps_disputed_table_tokens(paid_faithful, marked) is True
    assert paid_reading_keeps_disputed_table_tokens(paid_unbracketed, marked) is False
