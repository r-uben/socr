"""Deterministic equation-tag normalization and native math glyph-inventory audit.

Implements two model-free math integrity helpers motivated by the 14-paper v2 audit:
1. ``normalize_equation_tags``: canonicalizes non-compiling or inconsistent VLM
   equation tags (plain-TeX ``\\eqno(2.19)``, inline ``$... \\tag{n}$``, trailing
   ``\\quad (2.19)`` / ``\\text{(2.19)}`` in display math) into compiling
   ``$$... \\tag{n}$$``.
2. ``audit_page_math_against_native``: compares a born-digital PDF page's native
   text-layer Greek letter & accent inventory (and optional expected equation tags)
   against the VLM transcription so dropped symbols (e.g. ``\\xi``, ``\\varrho``)
   and whole-page accent swaps (e.g. ``\\bar`` -> ``\\tilde``) surface deterministically.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

# Plain-TeX \eqno{(2.19)}, \eqno (2.19), \eqno 2.19 — fails in amsmath/MathJax.
_EQNO_RE = re.compile(
    r"\\eqno\s*(?:\{\s*\(?([A-Za-z0-9][A-Za-z0-9.\-]*)\)?\s*\}|\(([A-Za-z0-9][A-Za-z0-9.\-]*)\)|([A-Za-z0-9][A-Za-z0-9.\-]*))"
)

# Inline $... \tag{n}$ — illegal in amsmath; must be display $$... \tag{n}$$.
_INLINE_TAG_RE = re.compile(r"(?<!\$)\$(?!\$)([^\n$]*?\\tag\{[^}]+\}[^\n$]*?)\$(?!\$)")

# Display $$...$$ block for canonicalizing trailing \quad (n) / \text{(n)} tags.
_DISPLAY_MATH_RE = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)
_TRAILING_TAG_RE = re.compile(
    r"(?:\\(?:quad|qquad)\s*\(([A-Za-z0-9][A-Za-z0-9.\-]{0,11})\)"
    r"|\\text\{\s*\(([A-Za-z0-9][A-Za-z0-9.\-]{0,11})\)\s*\})\s*$"
)
_HAS_TAG_RE = re.compile(r"\\tag\{\s*([^}]+?)\s*\}")

# Explicit Unicode Greek letters mapped to canonical LaTeX family names.
# Look-alike pairs that represent DIFFERENT variables in economics papers
# (phi vs psi, rho vs theta, kappa vs x, xi vs zeta) stay in separate families.
_UNICODE_GREEK_TO_FAMILY: dict[str, str] = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ϵ": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ϑ": "theta",
    "ι": "iota",
    "κ": "kappa",
    "ϰ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "π": "pi",
    "ϖ": "pi",
    "ρ": "rho",
    "ϱ": "rho",
    "σ": "sigma",
    "ς": "sigma",
    "τ": "tau",
    "υ": "upsilon",
    "φ": "phi",
    "ϕ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
    "Γ": "Gamma",
    "Δ": "Delta",
    "Θ": "Theta",
    "Λ": "Lambda",
    "Ξ": "Xi",
    "Π": "Pi",
    "Σ": "Sigma",
    "Φ": "Phi",
    "Ψ": "Psi",
    "Ω": "Omega",
}

_LATEX_GREEK_RE = re.compile(
    r"\\(var(?:epsilon|theta|kappa|pi|rho|sigma|phi)|"
    r"alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|"
    r"mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|"
    r"Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)(?![A-Za-z])"
)

_LATEX_VARIANT_TO_FAMILY: dict[str, str] = {
    "varepsilon": "epsilon",
    "vartheta": "theta",
    "varkappa": "kappa",
    "varpi": "pi",
    "varrho": "rho",
    "varsigma": "sigma",
    "varphi": "phi",
}

_NATIVE_BAR_CHARS = ("\u00af", "\u0304")  # ¯ (macron), combining macron
_NATIVE_TILDE_CHARS = ("\u02dc", "\u0303")  # ˜ (small tilde), combining tilde
_MD_BAR_RE = re.compile(r"\\(?:bar|overline)(?![A-Za-z])|[\u00af\u0304]")
_MD_TILDE_RE = re.compile(r"\\(?:tilde|widetilde)(?![A-Za-z])|[\u02dc\u0303]")


def normalize_equation_tags(markdown: str) -> str:
    """Canonicalize ``\\eqno``, inline ``$...\\tag{}$``, and trailing display tags."""
    if not markdown:
        return markdown

    def _replace_eqno(match: re.Match[str]) -> str:
        tag = match.group(1) or match.group(2) or match.group(3)
        return rf"\tag{{{tag}}}"

    text = _EQNO_RE.sub(_replace_eqno, markdown)

    # Promote inline $... \tag{n}$ to display $$... \tag{n}$$ (amsmath rejects \tag in $...$).
    text = _INLINE_TAG_RE.sub(lambda m: f"$${m.group(1).strip()}$$", text)

    # Inside display math $$...$$, canonicalize trailing \quad (n) / \text{(n)} to \tag{n}.
    def _canon_display(match: re.Match[str]) -> str:
        body = match.group(1)
        if _HAS_TAG_RE.search(body):
            return match.group(0)
        m_tail = _TRAILING_TAG_RE.search(body)
        if not m_tail:
            return match.group(0)
        tag = m_tail.group(1) or m_tail.group(2)
        trimmed = body[: m_tail.start()].rstrip()
        if not trimmed:
            return match.group(0)
        return f"$${trimmed} \\tag{{{tag}}}$$"

    return _DISPLAY_MATH_RE.sub(_canon_display, text)


@dataclass(frozen=True)
class MathGlyphAudit:
    """Result of comparing a VLM page transcription against native math glyphs."""

    missing_tags: tuple[str, ...] = field(default_factory=tuple)
    missing_greek: tuple[str, ...] = field(default_factory=tuple)
    accent_swaps: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_issues(self) -> bool:
        return bool(self.missing_tags or self.missing_greek or self.accent_swaps)

    def summary(self) -> str:
        parts: list[str] = []
        if self.missing_tags:
            parts.append(f"missing equation tags: {', '.join(self.missing_tags)}")
        if self.missing_greek:
            parts.append(f"missing native Greek symbols: {', '.join(self.missing_greek)}")
        if self.accent_swaps:
            parts.append("; ".join(self.accent_swaps))
        return "; ".join(parts)


def _markdown_greek_families(markdown: str) -> set[str]:
    found: set[str] = set()
    for ch in markdown:
        fam = _UNICODE_GREEK_TO_FAMILY.get(ch)
        if fam:
            found.add(fam)
    for m in _LATEX_GREEK_RE.finditer(markdown):
        cmd = m.group(1)
        found.add(_LATEX_VARIANT_TO_FAMILY.get(cmd, cmd))
    return found


def _native_greek_families(native_text: str) -> set[str]:
    found: set[str] = set()
    for ch in native_text:
        fam = _UNICODE_GREEK_TO_FAMILY.get(ch)
        if fam:
            found.add(fam)
    return found


def audit_page_math_against_native(
    markdown: str,
    native_text: str,
    *,
    expected_tags: Sequence[str] = (),
) -> MathGlyphAudit:
    """Compare *markdown* against *native_text*'s Greek/accent inventory and tags.

    Only flags high-precision, zero-ambiguity discrepancies:
    - Expected equation tags absent from ``\\tag{...}`` in *markdown*.
    - Unicode Greek letters present in *native_text* that vanished completely
      (0 occurrences as Unicode or LaTeX) from *markdown*.
    - Overbar / tilde collapse: ``native_text`` has >= 2 overbars (or tildes)
      and *markdown* has 0.
    """
    md = markdown or ""
    nt = native_text or ""

    # 1. Missing expected equation tags
    present_tags = {
        m.group(1).strip().removeprefix("(").removesuffix(")").strip()
        for m in _HAS_TAG_RE.finditer(md)
    }
    missing_tags: list[str] = []
    for raw_tag in expected_tags:
        norm = str(raw_tag).strip().removeprefix("(").removesuffix(")").strip()
        if norm and norm not in present_tags:
            missing_tags.append(norm)

    # 2. Dropped Greek letter families
    native_greek = _native_greek_families(nt)
    md_greek = _markdown_greek_families(md)
    missing_greek = sorted(native_greek - md_greek)

    # 3. Overbar / tilde accent collapse
    accent_swaps: list[str] = []
    native_bars = sum(nt.count(ch) for ch in _NATIVE_BAR_CHARS)
    native_tildes = sum(nt.count(ch) for ch in _NATIVE_TILDE_CHARS)
    md_bars = len(_MD_BAR_RE.findall(md))
    md_tildes = len(_MD_TILDE_RE.findall(md))
    if native_bars >= 2 and md_bars == 0:
        accent_swaps.append(
            f"overbar collapse (native has {native_bars} bar(s), reading has 0; tildes={md_tildes})"
        )
    if native_tildes >= 2 and md_tildes == 0:
        accent_swaps.append(
            f"tilde collapse (native has {native_tildes} tilde(s), reading has 0; bars={md_bars})"
        )

    return MathGlyphAudit(
        missing_tags=tuple(missing_tags),
        missing_greek=tuple(missing_greek),
        accent_swaps=tuple(accent_swaps),
    )
