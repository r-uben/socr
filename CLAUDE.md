# CLAUDE.md — socr

Multi-engine document OCR. Each engine is a standalone CLI subprocess; `socr` routes
pages, audits quality, and falls back. One control loop: the
**agentic** page-major path (the default; `--agentic` is accepted and a no-op).

## Build / test / lint (use these exact tools)

- **Python:** `uv run …` or the direct binaries `~/venvs/socr/bin/{python,pytest,socr}`.
  Never `python script.py`. The editable install in `~/venvs/socr` resolves `import socr`
  to the main checkout's `src/socr`; when working in a separate git worktree, always pass
  `PYTHONPATH=<worktree>/src` (and verify `socr.__file__` points inside the worktree).
- **Tests:** `~/venvs/socr/bin/pytest <paths> -q` (with `PYTHONPATH=<worktree>/src` in a
  worktree). Full suite is ~11,500+ tests.
- **Lint (BLOCKING CI gate):** run it the way CI does — `uvx ruff@0.16.0 format --check .`
  Only the **format** step blocks; `ruff check` runs with `continue-on-error`.
  Ruff is pinned exactly in `pyproject.toml`; bump it in a deliberate commit that fixes
  any new findings.
- **CI has NO ollama / no provider.** Any test that drives `_phase_agentic` / `process()` in
  agentic mode **must patch `_available_engines_for_agentic`** (e.g. return `[PROFILE_QWEN_LOCAL]`
  from `socr.core.providers`) or it passes locally (ollama installed) and **fails in CI** (the
  provider ladder is empty → the loop bails before routing). This trap bit PP-2/PP-7 — always
  confirm hermeticity, and **wait for CI green before merging.**
- **The no-provider trap has a second face, and patching the ladder does NOT close it: never
  pin an absolute outcome you measured locally.** Provider-dependent machinery (the D3 floor,
  `native_fallback`) does not fire in CI, so a page's status, `audit_passed`, failure mode and
  document status can legitimately differ there. A test that asserts the tuple it saw on your
  machine passes locally and fails in CI on a page that is behaving correctly. This reverted
  #253 off `main` (see #257): its scope guard pinned `(SUCCESS, False, AUDIT_FAILED,
  AUDIT_FAILED)`; CI produced the inert `(SUCCESS, True, NONE, SUCCESS)` — which is what the
  issue actually wanted — and the pin failed.
  **Pin a DIFFERENCE, not a value.** Run the pipeline twice in the same process, changing only
  the one thing under test (the flag, or whether the new code path executes), and assert the
  outcomes are identical or differ exactly as intended. Parametrise over both provider states.
  Note also that `_available_engines_for_agentic` is not always the ambient dependency: the
  non-agentic path never consults it, and `_phase_judge_hard_pages` builds an
  `OllamaVisionJudge` and POSTs to it for real regardless of `judge_backend` — patch
  `_resolve_judge_model` to `""` to make such a file hermetic.
  **That list is not complete (#841).** `PipelineConfig.primary_engine` defaults to `AUTO`,
  so `process()` calls `resolve_auto_engine()`, which instantiates engines from the registry
  directly — not through `get_engine`, so patching that does not stop it — and probes them.
  Since #910 (#912) the probe is HTTP (`GET /api/tags` after a spawn-free TCP pre-check), not
  the `ollama` CLI, which on macOS launched Ollama.app and stole the owner's window focus
  whenever the host was unreachable. It is now cheap (~1 ms unreachable, ~15 ms with ollama up,
  measured 2026-09-30), so a leaked probe no longer shows up as slowness. It shows up as a test
  whose outcome depends on which models this machine has pulled. Pin `primary_engine`,
  `local_engine` and `enabled_engines` in any test that drives `process()`. To find leaks at
  suite scale, use the recorder plugin in `docs/log/2026-09-23_841_probe_recorder.py` (138 tests
  in 29 files hit it on 2026-09-23; that count predates #912).
- **A PR that CONFLICTS with its base runs NO CI at all, and the checks tab still looks green.**
  GitHub cannot compute a merge commit for a conflicting PR, so no `pull_request` workflow
  starts; the checks list then shows only the advisory reviewers (CodeRabbit, cubic) with green
  ticks, and `gh pr checks` does not distinguish "all passed" from "nothing ran". Absence of a
  signal reads as a passing signal. (`#256` removed the old `branches: [main]` filter, which had
  silently un-CI'd every *stacked* PR; this is the remaining hole.)
  **Before merging, confirm a run exists for the exact head — do not merely check nothing is red:**
  ```
  gh run list --repo r-uben/socr --branch <branch> --workflow CI \
    --json status,conclusion,headSha --limit 3
  ```
  If the newest run's `headSha` is not the PR's head, CI has not seen what you are about to
  merge. `gh run list --commit <branch-head>` is NOT a substitute: for `pull_request` events the
  run is recorded against the synthesised merge commit, so it returns nothing and looks
  identical to "CI never ran".

## Architecture (the agentic path is page-major)

- **Agentic mode is progressive / page-major** (`_phase_agentic` in `pipeline/orchestrator.py`):
  one loop over `sorted(state.pages)` does route → extract → tables → figures → equations → flush.
  Each finished page is written to `<doc_dir>/pages/NNN.md` + a `NNN.json` sidecar **immediately**.
- **`_phase_assemble` stitches the fragments** into the final `<stem>.md`. `_rewrite_all_fragments`
  (end of assemble) is the **sole authoritative fragment writer**; the in-loop flush is a
  `terminal:false` crash-recovery copy. The final `.md` is **byte-identical** to the whole-doc
  assembly — there are golden/byte-identity tests guarding this; do not break it.
- **Resume:** before processing a page, a per-page ledger gate (`_load_terminal_page`) skips it iff a
  terminal `NNN.json` + `NNN.md` exist with a matching `_run_fingerprint` + input checksum + SUCCESS.
  Conservative — reprocess on ANY doubt; never skip an unfinished page.
- **Cascade-halt:** a wedged local VLM → flush done pages, mark `PARTIAL_SAVE_VLM_TIMEOUT`, stop
  (don't fire the next page into a stuck GPU). The halt latch is checked at the top of the loop.
- **Tables** verified per-page (native geometry / source-evidence / table-judge ladder; Stage-1
  inline crop re-read retired in GH-1468 / W5-01); **figures** embedded inline per page;
  **chart pages** routed to image assets (`has_chart_marks` / `_is_chart_asset_page`); **equations**
  behind `--detect-equations` / `--recover-clean-equations` (default off).
- **Offline re-finalizers (`src/socr/refinalize/`):** standalone CLI tools (`socr-refinalize-*`
  in `pyproject.toml`) that update finished run directories without re-running OCR:
  `own_text.py`, `point_drops.py`, `prior_ocr.py`, `unshipped_figures.py`, `boilerplate.py`,
  `second_reader.py`, and `tables.py`, sharing atomic I/O and table-recount helpers in
  `src/socr/refinalize/__init__.py`. Runtime packages under `src/socr/` must never import
  `socr.refinalize` (enforced by `tests/test_package_layering.py`).
- Non-agentic paths (single-engine / multi-engine / consensus / repair) stay phase-major.

## Conventions / gotchas

- Local OCR model is **`qwen3-vl:30b-a3b-instruct`** (instruct, non-thinking). NEVER `qwen3-vl:30b`
  (thinking; runs away on dense tables) or `:8b` (collapses tables).
- **No magic thresholds** in code or prompts — derive from data or use a named, documented constant.
- **No silent content loss** (citation corpus): a wrong/dropped number is worse than a missing one.
  Failures must surface at *every* level (page status, document status, metadata, CLI) — not just one.
- Branch per change (`feat/NN-…` / `fix/NN-…`); stage by name (never `git add -A`); one commit per
  ticket; **wait for CI green before merging**.
- **A guard that has never been seen to fail has not been shown to guard anything.** Delete the
  fix in a mutant copy; require the guard to fail. **Loaded:** copy `src` AND `tests` outside the
  repo; assert `socr.__file__` points inside. **Applied:** assert uncapped
  `src.count(anchor) == 1` before editing, and abort on failure; asserting a capped replacement
  count is tautological. **Load-bearing:** demonstrate changed behaviour on an input.
  **Right suite:** run the suite owning the mutated function. Instances:
  `docs/log/2026-09-12_735-sep-reader.md`,
  `docs/log/2026-09-13_734b-wired-grid-reconciliation.md`.

## Plan / history

The progressive-pages initiative (the page-by-page rewrite) is recorded in
`docs/plans/progressive-pages/` (tickets PP-0…PP-7, design notes, the `/consilium` decisions).
Per-ticket decision logs are in `docs/log/`.
