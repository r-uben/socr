"""What identifies a run: versions, prompt digests, blob keys and inert-config warnings.

W4-02 (T0): moved verbatim out of ``orchestrator.py``, which re-exports every name here.
``_socr_source_digest`` and its ``_SOURCE_DIGEST_CACHE`` handle stay in ``orchestrator.py``:
tests reset the cache by assigning the facade's global, which only the facade's own
function can see.
"""

from __future__ import annotations

from collections.abc import Callable


#: Baseline for the "you set something I ignore" warning (GH-525) -- and ONLY
#: that. These fields gate nothing (GH-142 rejected their CLI flags for it) and
#: are absent from the run fingerprint entirely, so there is nothing here to
#: freeze; `_warn_inert_config` diffs against these values to decide whether a
#: config is worth warning about.
#:
#: An earlier draft of GH-525 DID freeze them into the fingerprint, to avoid
#: changing it for existing runs. That reason turned out not to exist --
#: `_socr_source_digest` already invalidates every fingerprint on any source
#: edit, by design -- so the keys were dropped instead. Do not reintroduce the
#: freeze on the strength of a cost that is paid by every release anyway.
#:
#: Taken from PipelineConfig's own defaults rather than written out, so the two
#: cannot drift: a changed default moves both together.
def _inert_field_defaults() -> dict:
    from socr.core.config import PipelineConfig

    defaults = PipelineConfig()
    return {
        "judge_hard_pages": defaults.judge_hard_pages,
        "fallback_chain": list(defaults.fallback_chain),
    }


_INERT_FIELD_DEFAULTS = _inert_field_defaults()


def _warn_inert_config(cfg) -> list[str]:
    """Names of inert fields this config sets away from their defaults.

    Ignoring a setting silently is the failure this ticket family is about, so
    the run says which ones it ignored rather than leaving the operator to infer
    it from output that did not change.
    """
    differing = []
    if bool(cfg.judge_hard_pages) != bool(_INERT_FIELD_DEFAULTS["judge_hard_pages"]):
        differing.append("judge_hard_pages")
    if list(cfg.fallback_chain) != list(_INERT_FIELD_DEFAULTS["fallback_chain"]):
        differing.append("fallback_chain")
    return differing


def _page_blob_key(page_output_dict: dict) -> str:
    """Content-addressed key for a serialised PageOutput dict.

    Delegates to :func:`socr.core.page_files.page_blob_key` so live runs and
    ``socr.refinalize`` tools share one canonical implementation.
    """
    from socr.core.page_files import page_blob_key

    return page_blob_key(page_output_dict)


def _manifest_versions() -> tuple[str, str]:
    """(NORMALIZER_VERSION, ASSEMBLY_VERSION), read at call time.

    Late attribute access (not a from-import) so the run fingerprint always
    reflects the live values and tests can monkeypatch them.
    """
    from socr.core import manifest

    return manifest.NORMALIZER_VERSION, manifest.ASSEMBLY_VERSION


def _socr_version() -> str:
    """socr's declared package version, read at call time (monkeypatchable in tests)."""
    from socr.core.page_files import socr_version

    return socr_version()


def _hash_prompt_files(label: str, *loaders: Callable[[], str]) -> str:
    """Hash the prompt fragments in order, rereading them for each document."""
    import hashlib
    import uuid

    try:
        blob = "\0".join(load() for load in loaders)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
    except OSError:
        # A run with unreadable prompts must never reuse an earlier terminal page.
        return f"unreadable-{label}-prompt:{uuid.uuid4().hex}"


def _table_judge_prompt_digest() -> str:
    """Include the page-scope note and the grammar and examples spliced into the prompt."""
    from socr.judge.table_prompt import load_table_judge_prompt, load_table_judge_scope_note
    from socr.judge.table_verdict import load_cell_ref_examples, load_cell_ref_grammar

    return _hash_prompt_files(
        "table-judge",
        load_table_judge_prompt,
        lambda: load_table_judge_scope_note("page"),
        load_cell_ref_grammar,
        load_cell_ref_examples,
    )


def _page_judge_prompt_digest() -> str:
    """SHA-256 of the page-judge prompt, read at call time.

    A wording-only edit to ``prompts/judge_page.md`` changes what the page
    judge accepts without moving ``judge_model`` -- the 2026-10-04 tolerance
    edit (page-boundary text, running heads/feet and download stamps, unlabelled
    rows) flips verdicts on real pages. The file is data, outside
    ``_socr_source_digest``'s ``.py`` hash, so without this a resumed run would
    keep pages judged under the old wording. Same non-caching rule as
    ``_table_judge_prompt_digest``.
    """
    from socr.judge.judge import page_judge_prompt_sha256

    return page_judge_prompt_sha256()


def _cell_transcribe_prompt_digest() -> str:
    from socr.judge.cell_transcribe import load_cell_transcribe_prompt

    return _hash_prompt_files("cell-transcribe", load_cell_transcribe_prompt)


def _table_cells_transcribe_prompt_digest() -> str:
    from socr.judge.table_rung_ollama import load_table_cells_transcribe_prompt
    from socr.judge.table_verdict import load_cell_ref_grammar

    return _hash_prompt_files(
        "table-cells-transcribe", load_table_cells_transcribe_prompt, load_cell_ref_grammar
    )
