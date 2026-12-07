"""W1-03: one definition of the Gemini safety regex, owned by ``gemini_quota``.

``cascade_policy`` and ``gemini_quota`` each held an identical ``_GEMINI_SAFETY_RE``.
The quota regexes (``_GEMINI_QUOTA_RE`` vs ``_GEMINI_TRANSIENT_QUOTA_RE``) differ on
purpose and must stay separate; only the safety pattern is shared here.

``re.compile`` caches by pattern text, so an identity check on the compiled object cannot
tell a re-imported pattern from a copied one. The definition count is checked on source.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import socr
from socr.routing import cascade_policy, gemini_quota

_SAFETY_NAMES = {"GEMINI_SAFETY_RE", "_GEMINI_SAFETY_RE"}


def test_safety_regex_is_one_shared_object() -> None:
    assert cascade_policy.GEMINI_SAFETY_RE is gemini_quota.GEMINI_SAFETY_RE


def test_safety_regex_defined_once_in_routing_package() -> None:
    """Pins the property: exactly one assignment of the safety pattern under src/socr/routing."""
    routing = Path(socr.__file__).resolve().parent / "routing"
    definitions: list[str] = []
    for path in sorted(routing.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in _SAFETY_NAMES:
                        definitions.append(f"{path.name}:{target.id}")
    assert definitions == ["gemini_quota.py:GEMINI_SAFETY_RE"]


@pytest.mark.parametrize(
    "stderr",
    [
        "SAFETY",
        "finish_reason=SAFETY",
        "harm_category: HARM_CATEGORY_DANGEROUS",
        "candidate was blocked",
    ],
)
def test_safety_block_alternatives_unchanged(stderr: str) -> None:
    """Characterisation: each alternative of the shared pattern still maps to safety-block."""
    out = cascade_policy.extract_cli_actionable_error(stderr)
    assert out.startswith("safety-block"), out
