"""GH-166: historical incomplete crop-reread events must surface as untrusted.

(Stage-1 inline ``TableCropExtractor`` / ``_reread_page_tables`` / ``crop_repair``
tests were retired in GH-1468 / W5-01; historical ``TABLE_DISTRUST_KINDS`` replay
contracts are preserved here so pre-W5-01 sidecars still surface as untrusted.)
"""

from __future__ import annotations

import pytest

from socr.core.audit_log import AuditEvent
from socr.core.tables_trust import TABLE_DISTRUST_KINDS, build_tables_trust


@pytest.mark.parametrize("kind", ["dualpass_crop_timeout", "dualpass_crop_failed"])
def test_an_incomplete_reread_makes_the_page_untrusted(kind: str) -> None:
    """Both incomplete-verification kinds must reach `tables_trust.json`."""
    trust = build_tables_trust(
        "doc.pdf",
        [AuditEvent(page_num=3, kind=kind, engine="qwen", detail="x")],
    )
    assert trust.untrusted_pages == [3], (
        f"{kind} left the page trusted, so an incomplete verification reads as "
        f"a completed one: {trust.untrusted_pages}"
    )


def test_both_kinds_are_declared_distrusting() -> None:
    """The set itself, so neither can be quietly dropped again."""
    assert "dualpass_crop_timeout" in TABLE_DISTRUST_KINDS
    assert "dualpass_crop_failed" in TABLE_DISTRUST_KINDS


def test_a_resolving_kind_is_still_not_distrusting() -> None:
    """Control: the fix must not turn the whole set into "everything distrusts".

    If membership were the only assertion, adding every kind would satisfy the
    tests above while destroying the distinction the set exists for.
    """
    assert "table_ladder_accepted" not in TABLE_DISTRUST_KINDS
