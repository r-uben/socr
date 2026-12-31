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

import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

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

# Distinct Greek families whose disappearance from a page is high-precision
# (excludes Latin look-alikes such as nu/v, iota/i, kappa/k, chi/x).
HIGH_PRECISION_GREEK_FAMILIES = frozenset(
    {
        "xi",
        "rho",
        "sigma",
        "omega",
        "lambda",
        "phi",
        "psi",
        "theta",
        "gamma",
        "delta",
        "zeta",
        "eta",
        "tau",
        # Capitals no Latin letter resembles. Until 2026-12-22 most of them reached this
        # check as control bytes (``glyph_recovery.DIFFERENCES_GREEK``).
        "Gamma",
        "Delta",
        "Theta",
        "Lambda",
        "Xi",
        "Pi",
        "Sigma",
        "Phi",
        "Psi",
        "Omega",
    }
)

#: The script kappa. ``kappa`` stays out of the set above because a plain κ and a ``k`` are
#: easily confused, but nobody prints ϰ for a ``k``; models read it as ``x`` or ``\chi``
#: (Gertler, Kiyotaki and Prestipino 2020, pp. 14 and 40).
_SCRIPT_KAPPA = "ϰ"

#: How a reading can write a capital Greek letter other than by its name. A summation sign
#: is a Sigma in some symbol fonts, and U+2206 / U+2126 are the same glyphs as Δ / Ω.
_CAPITAL_ALIAS_RE = re.compile(r"\\(sum|prod|triangle)(?![A-Za-z])|[∑∏∆△\u2126]")
_CAPITAL_ALIAS_TO_FAMILY: dict[str, str] = {
    "sum": "Sigma",
    "∑": "Sigma",
    "prod": "Pi",
    "∏": "Pi",
    "triangle": "Delta",
    "∆": "Delta",
    "△": "Delta",
    "\u2126": "Omega",
}

# Right- or left-margin standalone equation labels such as (1), (2.19), (A.99), (2a).
_MARGIN_EQ_LABEL_RE = re.compile(r"^\(([A-Z]?\d+(?:\.\d+)?[a-z]?|[A-Z]\.\d+[a-z]?)\)$")
_MULTI_EQ_ENV_RE = re.compile(r"\\begin\{(?:align|eqnarray|gather)\*?\}", re.IGNORECASE)
_DETACHED_TAG_BEFORE_RE = re.compile(
    r"(?m)^[ \t]*\(([A-Z]?\d+(?:\.\d+)?[a-z]?|[A-Z]\.\d+[a-z]?)\)[ \t]*\n+[ \t]*\$\$(.+?)\$\$",
    re.DOTALL,
)
_DETACHED_TAG_AFTER_RE = re.compile(
    r"(?m)\$\$(.+?)\$\$[ \t]*\n+[ \t]*\(([A-Z]?\d+(?:\.\d+)?[a-z]?|[A-Z]\.\d+[a-z]?)\)[ \t]*$",
    re.DOTALL,
)
_BARE_QUAD_TAG_RE = re.compile(
    r"\\(?:q?quad|hspace\{[^}]+\})\s*\(?([A-Z]?\d+(?:\.\d+)?[a-z]?|[A-Z]\.\d+[a-z]?)\)?\s*$"
)
# Display math block OR standalone single-$ display paragraph (bounded by blank lines / start / end).
_DISPLAY_OR_STANDALONE_MATH_RE = re.compile(
    r"\$\$(.+?)\$\$|(?<![^\n])(?:\n|\A)[ \t]*\$(?!\$)([^$\n]+(?:\n[^$\n]+)*?)\$[ \t]*(?=\n[ \t]*\n|\n?[ \t]*\Z)",
    re.DOTALL,
)


def extract_margin_equation_tags(page) -> list[str]:
    """Extract flush-right or flush-left display-equation labels ``(n)`` from a PyMuPDF *page*.

    Filters out prose cross-references (e.g. ``by (2.10)``) by requiring each
    label to sit near the page's right margin (95th-percentile ``x1``) or left
    margin (5th-percentile ``x0``), be the outermost word on its line, and have
    a clear horizontal gap (>= 18 pt) from any neighbor on the same line.
    """
    try:
        words = page.get_text("words")
    except Exception:
        return []
    if not words:
        return []
    x0s = sorted(w[0] for w in words)
    x1s = sorted(w[2] for w in words)
    text_left = x0s[int(0.05 * (len(x0s) - 1))]
    text_right = x1s[int(0.95 * (len(x1s) - 1))]
    margin_tol = 12.0
    tags: list[tuple[float, str]] = []
    for w in words:
        m = _MARGIN_EQ_LABEL_RE.match(w[4])
        if not m:
            continue
        x0, y0, x1, y1 = w[:4]
        yc = 0.5 * (y0 + y1)
        same_line = [o for o in words if o is not w and abs(0.5 * (o[1] + o[3]) - yc) <= 5.0]
        # Flush-right margin label (e.g. REStud, AER, GKP, BCGM)
        if x1 >= text_right - margin_tol and not any(o[0] > x0 for o in same_line):
            left_neighbors = [o for o in same_line if o[2] <= x0 + 2.0]
            if not left_neighbors or (x0 - max(o[2] for o in left_neighbors)) >= 18.0:
                tags.append((y0, m.group(1)))
                continue
        # Flush-left margin label (e.g. Gertler & Kiyotaki 2015)
        if x0 <= text_left + margin_tol and not any(o[2] < x1 for o in same_line):
            right_neighbors = [o for o in same_line if o[0] >= x1 - 2.0]
            if not right_neighbors or (min(o[0] for o in right_neighbors) - x1) >= 18.0:
                tags.append((y0, m.group(1)))
    tags.sort(key=lambda t: t[0])
    return [t[1] for t in tags]


def restore_missing_equation_tags(markdown: str, margin_tags: Sequence[str]) -> str:
    """Deterministically re-attach dropped ``\\tag{n}`` labels to display math blocks.

    Applies three safe, source-verified passes:
    1. Fold detached standalone ``(n)`` lines immediately before/after ``$$...$$``
       into ``\\tag{n}`` when ``n`` is in *margin_tags*.
    2. Normalize bare trailing ``\\quad n`` inside ``$$...$$`` to ``\\tag{n}``
       when ``n`` is in *margin_tags*.
    3. Strict 1-to-1 bijection fallback across display blocks (including
       standalone single-``$`` display paragraphs, promoted to ``$$...$$``) when
       block count equals ``len(margin_tags)`` and every already-tagged block
       agrees with its corresponding margin label.
    """
    if not markdown or not margin_tags:
        return markdown

    norm_tags = [str(t).strip().removeprefix("(").removesuffix(")").strip() for t in margin_tags]
    if not all(norm_tags):
        return markdown
    norm_set = set(norm_tags)

    def _fold_before(m: re.Match[str]) -> str:
        tag, body = m.group(1), m.group(2)
        if (
            tag in norm_set
            and not _HAS_TAG_RE.search(body)
            and not (_MULTI_EQ_ENV_RE.search(body) and r"\\" in body)
        ):
            stripped = body.rstrip()
            return f"$${stripped} \\tag{{{tag}}}{body[len(stripped) :]}$$"
        return m.group(0)

    def _fold_after(m: re.Match[str]) -> str:
        body, tag = m.group(1), m.group(2)
        if (
            tag in norm_set
            and not _HAS_TAG_RE.search(body)
            and not (_MULTI_EQ_ENV_RE.search(body) and r"\\" in body)
        ):
            stripped = body.rstrip()
            return f"$${stripped} \\tag{{{tag}}}{body[len(stripped) :]}$$"
        return m.group(0)

    def _fold_quad(m: re.Match[str]) -> str:
        body = m.group(1)
        if _HAS_TAG_RE.search(body) or (_MULTI_EQ_ENV_RE.search(body) and r"\\" in body):
            return m.group(0)
        qm = _BARE_QUAD_TAG_RE.search(body)
        if qm and qm.group(1) in norm_set:
            trimmed = body[: qm.start()].rstrip()
            if trimmed:
                return f"$${trimmed} \\tag{{{qm.group(1)}}}$$"
        return m.group(0)

    text = _DETACHED_TAG_BEFORE_RE.sub(_fold_before, markdown)
    text = _DETACHED_TAG_AFTER_RE.sub(_fold_after, text)
    text = _DISPLAY_MATH_RE.sub(_fold_quad, text)

    blocks = list(_DISPLAY_OR_STANDALONE_MATH_RE.finditer(text))
    if len(blocks) != len(norm_tags):
        return text

    existing_per_block: list[bool] = []
    for blk, expected in zip(blocks, norm_tags):
        body = blk.group(1) if blk.group(1) is not None else blk.group(2)
        m_tag = _HAS_TAG_RE.search(body)
        if m_tag:
            got = m_tag.group(1).strip().removeprefix("(").removesuffix(")").strip()
            if got != expected:
                return text
            existing_per_block.append(True)
        else:
            existing_per_block.append(False)

    if all(existing_per_block):
        return text

    out_parts: list[str] = []
    cursor = 0
    for blk, expected, has_tag in zip(blocks, norm_tags, existing_per_block):
        out_parts.append(text[cursor : blk.start()])
        is_double = blk.group(1) is not None
        body = blk.group(1) if is_double else blk.group(2)
        if has_tag or (_MULTI_EQ_ENV_RE.search(body) and r"\\" in body):
            out_parts.append(blk.group(0))
        else:
            prefix = "" if is_double else ("\n" if blk.group(0).startswith("\n") else "")
            stripped = body.rstrip()
            trailing = body[len(stripped) :]
            out_parts.append(f"{prefix}$${stripped} \\tag{{{expected}}}{trailing}$$")
        cursor = blk.end()
    out_parts.append(text[cursor:])
    return "".join(out_parts)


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


def native_greek_family(char: str) -> str | None:
    """The Greek family of one text-layer character, or None."""
    return _UNICODE_GREEK_TO_FAMILY.get(char)


def latex_greek_family(command: str) -> str | None:
    """The Greek family of one LaTeX command name (``varphi`` -> ``phi``), or None."""
    if not _LATEX_GREEK_RE.fullmatch("\\" + command):
        return None
    return _LATEX_VARIANT_TO_FAMILY.get(command, command)


def _markdown_greek_families(markdown: str) -> set[str]:
    found: set[str] = set()
    for ch in markdown:
        fam = _UNICODE_GREEK_TO_FAMILY.get(ch)
        if fam:
            found.add(fam)
    for m in _LATEX_GREEK_RE.finditer(markdown):
        cmd = m.group(1)
        found.add(_LATEX_VARIANT_TO_FAMILY.get(cmd, cmd))
    for m in _CAPITAL_ALIAS_RE.finditer(markdown):
        found.add(_CAPITAL_ALIAS_TO_FAMILY[m.group(1) or m.group(0)])
    return found


def _native_greek_families(native_text: str) -> set[str]:
    found: set[str] = set()
    for ch in native_text:
        fam = _UNICODE_GREEK_TO_FAMILY.get(ch)
        if fam:
            found.add(fam)
    return found


#: Distinct Greek variants (``\varsigma``, ``\varrho``) and Latin-lookalike Greek symbols
#: (``\nu``, ``\chi``, ``\iota``, ``\upsilon``) counted per occurrence outside chart labels.
#: Whole-page family-set checks miss these whenever a base ``\sigma``/``\rho`` or another
#: instance of the symbol appears elsewhere on the page (e.g. Boissay 2026 p. 32/34 ``ς -> \zeta``,
#: GKP 2020 p. 39 ``\nu_t -> v_t``, Christiano 2010 p. 19 ``\chi -> x``).
_COUNTED_GREEK_CHARS: dict[str, str] = {
    "ς": "varsigma",
    "ϱ": "varrho",
    "ν": "nu",
    "χ": "chi",
    "ι": "iota",
    "υ": "upsilon",
}
_COUNTED_GREEK_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(rf"\\{name}(?![A-Za-z])|{re.escape(char)}")
    for char, name in _COUNTED_GREEK_CHARS.items()
}


def native_greek_counts(page) -> Counter[str]:
    """Count printed variant and look-alike Greek glyphs on *page* outside chart labels."""
    import fitz

    from socr.math.figure_greek import chart_label_areas

    try:
        figures, running_text = chart_label_areas(page)
        counts: Counter[str] = Counter()
        flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        for block in page.get_text("rawdict", flags=flags)["blocks"]:
            for line in block.get("lines", ()):
                if line["dir"] != (1.0, 0.0):
                    continue
                for span in line["spans"]:
                    for item in span["chars"]:
                        name = _COUNTED_GREEK_CHARS.get(item["c"])
                        if name is None:
                            continue
                        if figures:
                            pt = fitz.Point(item["origin"])
                            if any(pt in f for f in figures) and not any(
                                pt in r for r in running_text
                            ):
                                continue
                        counts[name] += 1
        return counts
    except Exception as exc:
        logger.warning("Greek count scan failed; counts are not checked on this page: %s", exc)
        return Counter()


def missing_greek_counts(native: Counter[str], markdown: str) -> Counter[str]:
    """Shortfall of each symbol in *native* against *markdown*."""
    if not native:
        return Counter()
    md = markdown or ""
    short: Counter[str] = Counter()
    for name, expected in native.items():
        if expected <= 0:
            continue
        pattern = _COUNTED_GREEK_PATTERNS.get(name)
        if pattern is None:
            continue
        got = len(pattern.findall(md))
        if got < expected:
            short[name] = expected - got
    return short


def rejects_reading(audit: MathGlyphAudit, native_text: str) -> bool:
    """Whether *audit* is strong enough evidence to refuse a reading the judge accepted."""
    return bool(
        audit.accent_swaps
        or len(audit.missing_greek) >= 2
        or any(g in HIGH_PRECISION_GREEK_FAMILIES for g in audit.missing_greek)
        or ("kappa" in audit.missing_greek and _SCRIPT_KAPPA in native_text)
    )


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
    elif native_bars >= 6 and md_bars <= native_bars // 2 and md_tildes >= native_tildes + 4:
        accent_swaps.append(
            f"partial overbar-to-tilde collapse (native has {native_bars} bar(s), "
            f"reading has {md_bars} bar(s) and {md_tildes} tilde(s))"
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
