# Frozen Refactor Baseline (`BASELINE.md`)

**Ticket:** `W0b-03`
**HEAD SHA:** `026fca3666e09fd8496e25cc85e7c1deb3bf9c85`
**Branch:** `refactor/w0b-03-seams-baseline` (off `refactor/socr-simplification` / `main` at `026fca36`)
**Worktree:** `/Users/rubenffuertes/.herdr/worktrees/socr/refactor-w0b-03-seams-baseline`
**Import Canary (`G0`):** `src/socr/__init__.py` resolved inside worktree (`PYTHONPATH=$WT/src`)

---

## 1. Pytest Collection & Layering Counts

| Check | Exact Command (`PYTHONPATH="$WT/src"`) | Observed Result |
|---|---|---|
| Non-integration collection | `~/venvs/socr/bin/pytest --collect-only -m 'not integration' -q` | **`12016 tests collected`** (`15.13s`) |
| Integration marker check | `~/venvs/socr/bin/pytest --collect-only -m 'integration' -q` | `no tests collected (12016 deselected)` (`13.50s`) |
| Total collection | `~/venvs/socr/bin/pytest --collect-only -q` | **`12016 tests collected`** (`14.13s`) |
| Package layering (`G2`) | `~/venvs/socr/bin/pytest -q tests/test_package_layering.py` | **`36 passed`** (`2.45s`) |
| Replay & golden byte-identity subset | `~/venvs/socr/bin/pytest -q -rs tests/test_replay_binding.py tests/test_p3_judged_bytes_ship.py tests/test_p1_golden_flag_pinned.py tests/test_gh1282_point_repair_golden.py tests/test_pp1_fragment_flush.py tests/test_pp4_inline_figures.py` | **`96 passed, 4 skipped`** (`3.97s`; all 4 skips are in `tests/test_gh1282_point_repair_golden.py` due to absent gitignored `scratch/army` PDFs, so `test_gh1282_point_repair_golden.py` is not part of the frozen evidence on this machine) |

---

## 2. CI Formatter (`G4`)

- **Command:** `HOME=/Users/rubenffuertes uvx ruff@0.16.0 format --check .`
- **Observed Result:** `1188 files already formatted` (exit `0`)

---

## 3. Mypy Baseline (`G5`)

- **Pinned Version & Command:** `mypy 2.4.1` — `HOME=/Users/rubenffuertes PYTHONPATH="$WT/src" uvx mypy==2.4.1 src/socr/ --ignore-missing-imports`
- **CI Note:** GitHub CI produces **no** mypy count: `mypy` is not in `pyproject.toml` or `uv.lock`, so the CI step (`uv run mypy src/socr/ --ignore-missing-imports`) currently fails to spawn `mypy` (`No such file or directory`, exit `2`, masked by `continue-on-error`). Gate **G5** is therefore measured locally against this pinned `mypy 2.4.1` baseline, not against CI.
- **Observed Total:** **`Found 313 errors in 61 files (checked 171 source files)`** (exit `1`)

### Per-File Error Summary (61 files, 313 errors)

| File | Errors |
|---|---:|
| `src/socr/pipeline/orchestrator.py` | 81 |
| `src/socr/refinalize/own_text.py` | 16 |
| `src/socr/pipeline/agentic.py` | 14 |
| `src/socr/core/born_digital.py` | 13 |
| `src/socr/tables/native_first.py` | 13 |
| `src/socr/tables/binding.py` | 12 |
| `src/socr/refinalize/point_drops.py` | 10 |
| `src/socr/refinalize/second_reader.py` | 10 |
| `src/socr/tables/reconstruct.py` | 10 |
| `src/socr/tables/layer_body.py` | 8 |
| `src/socr/core/text_coverage.py` | 7 |
| `src/socr/figures/chart_reader.py` | 7 |
| `src/socr/figures/extractor.py` | 7 |
| `src/socr/judge/table_rung_ollama.py` | 6 |
| `src/socr/tables/row_binding_check.py` | 6 |
| `src/socr/benchmark/replay_binding.py` | 5 |
| `src/socr/math/recover.py` | 5 |
| `src/socr/figures/chart_data.py` | 4 |
| `src/socr/figures/chart_regions.py` | 4 |
| `src/socr/figures/chart_witness.py` | 4 |
| `src/socr/tables/native_cell_check.py` | 4 |
| `src/socr/core/document.py` | 3 |
| `src/socr/core/result.py` | 3 |
| `src/socr/figures/measure_chart_bins.py` | 3 |
| `src/socr/judge/table_rung_gemini.py` | 3 |
| `src/socr/pipeline/hpc_pipeline.py` | 3 |
| `src/socr/routing/cascade_replay.py` | 3 |
| `src/socr/tables/layer_words.py` | 3 |
| `src/socr/core/manifest.py` | 2 |
| `src/socr/core/table_grid.py` | 2 |
| `src/socr/engines/base.py` | 2 |
| `src/socr/figures/figure_crops.py` | 2 |
| `src/socr/figures/unshipped_figures.py` | 2 |
| `src/socr/refinalize/prior_ocr.py` | 2 |
| `src/socr/tables/adjudication.py` | 2 |
| `src/socr/tables/header_attribution.py` | 2 |
| `src/socr/tables/label_canonical.py` | 2 |
| `src/socr/tables/native_contradiction.py` | 2 |
| `src/socr/tables/row_corroboration.py` | 2 |
| `src/socr/tables/ship_gate.py` | 2 |
| `src/socr/tables/source_evidence.py` | 2 |
| `src/socr/benchmark/scoreboard.py` | 1 |
| `src/socr/core/config.py` | 1 |
| `src/socr/core/killable.py` | 1 |
| `src/socr/core/marks.py` | 1 |
| `src/socr/core/native_paragraphs.py` | 1 |
| `src/socr/core/pdf.py` | 1 |
| `src/socr/core/providers.py` | 1 |
| `src/socr/core/table_counts.py` | 1 |
| `src/socr/core/tables_trust.py` | 1 |
| `src/socr/core/verdict.py` | 1 |
| `src/socr/engines/gemma_cloud.py` | 1 |
| `src/socr/figures/sep_ground_truth.py` | 1 |
| `src/socr/judge/table_cell_guard.py` | 1 |
| `src/socr/library.py` | 1 |
| `src/socr/preflight.py` | 1 |
| `src/socr/refinalize/boilerplate.py` | 1 |
| `src/socr/tables/locate.py` | 1 |
| `src/socr/tables/native_rows.py` | 1 |
| `src/socr/tables/structure_check.py` | 1 |
| `src/socr/tables/witness.py` | 1 |

---

## 4. `socr-replay-binding` Baseline Output

Runnable without live GPUs against the in-repo frozen fixture corpus `tests/fixtures/replay_binding/corpus` (`~/Data/socr/` is not present on this machine):

- **Command:** `HOME=/Users/rubenffuertes PYTHONPATH="$WT/src" ~/venvs/socr/bin/socr-replay-binding tests/fixtures/replay_binding/corpus`
- **Exit Code:** `0`

```text
doc    page table_id  recorded  rec# fresh# match         disposition
---------------------------------------------------------------------
doc00  1    p1-t0     held      1    1      YES           UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       row_label 'Treasury yield'|'2Y Treasury yield': addressed — (i,j,b)=(0,0,0) cell=(100.0,122.0,244.0,144.0)
doc00  2    p2-t0     held      1    1      YES           UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: winning_output.text is the D3 fail-closed marker; substituted cache/aa/aa0000000000000000000000000000000000000000000000000000000000001.json by provenance (engine='qwen')
       row_label 'Inflation swap'|'5Y Inflation swap': addressed — (i,j,b)=(0,0,0) cell=(100.0,122.0,244.0,144.0)
doc00  3    p3-t0     held      1    -      UNREPLAYABLE  UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: winning_output.text is the D3 fail-closed marker; 2 distinct cache candidates share provenance engine 'qwen' (cache/aa/aa0000000000000000000000000000000000000000000000000000000000002.json, cache/aa/aa0000000000000000000000000000000000000000000000000000000000003.json); ambiguous, unreplayable
doc00  4    p4-t0     held      1    -      UNREPLAYABLE  UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: winning_output.text is the D3 fail-closed marker and table_binding_adjudicated audit events for 'p4-t0' name conflicting engines ['gemini', 'qwen']; provenance itself is ambiguous; unreplayable
doc00  5    p5-t99    held      1    -      UNREPLAYABLE  UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: table_id 'p5-t99' not found among this tree's witnesses
doc00  6    p6-t0     held      1    -      UNREPLAYABLE  UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: witness status missing (no located box this tree)
doc00  7    p7-t0     held      1    -      UNREPLAYABLE  UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: no native words on this page
doc00  8    p8-t0     held      1    0      UNCHECKED     UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: candidate grid produced no checks (row_labels_checked=0, column_binding_unverifiable=True)
       UNCHECKED: [('row_label', 'Discount rate', '1Y Discount rate')]
doc00  9    p9-t0     held      1    0      UNCHECKED     UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: no candidate row for frozen model_token '2Y Dropped yield'
       UNCHECKED: [('row_label', 'Dropped yield', '2Y Dropped yield')]
doc00  10   p10-t0    held      2    1      NO            UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: no candidate row for frozen model_token '2Y Gone yield'
       UNCHECKED: [('row_label', 'Gone yield', '2Y Gone yield')]
       row_label 'Kept yield'|'2Y Kept yield': addressed — (i,j,b)=(0,0,0) cell=(100.0,122.0,244.0,144.0)
doc00  11   p11-t0    held      2    1      NO            UNVERIFIED (binding held — GH-359 ruling 5 clamp applies)
       note: frozen candidate row 'Dup rate' matches 2 rows
       UNCHECKED: [('row_label', 'Alpha rate', 'Dup rate')]
       row_label 'Beta rate'|'Dup rate': abstained — model index 0 != band 1
```

---

## 5. Orchestrator Seam Census Summary (`seams.json`)

Generated from `src/socr/pipeline/orchestrator.py` (`26,637` lines) and `tests/` at `026fca3666e09fd8496e25cc85e7c1deb3bf9c85`:

- **Module-level names (`258` total):** `72` defined (`71` helpers/constants/classes + `UnifiedPipeline`) + `186` imported
- **Patched names on `socr.pipeline.orchestrator`:** `33` direct module-attribute targets (`31` non-class orchestrator globals + `UnifiedPipeline` + `prepare_table_witnesses` with `create=True`), plus `9` sub-attribute targets (`time.monotonic`, `console.print`, and 7 `UnifiedPipeline.<method>` targets)
- **`UnifiedPipeline` methods (`309` methods, `23,898` lines) + `21` class attrs / nested `_TimeoutJudge`:**
  - `T1_free_static`: `74` methods (`2,136` lines)
  - `T2_free_instance`: `173` methods (`8,166` lines)
  - `T3_console_only`: `29` methods (`2,847` lines)
  - `T3_other_seam`: `22` methods (`4,614` lines)
  - `FROZEN_FACADE`: `11` methods (`6,135` lines)
- **Qualified `UnifiedPipeline.<x>` / `__class__` lookups:** `14` methods
- **Code-level `inspect.getsource` / file-path inspection on `orchestrator.py`:** `34` sites across `22` test files (`46` in earlier plan notes was an unverified estimate; plus `4` files using `inspect.getsource`/`getfile` on non-orchestrator modules)
- **Whole-tree `src/socr` source walkers:** `8` additional test files traverse all `src/**/*.py` files via `rglob("*.py")` without naming `orchestrator.py` (`tests/test_gh139_no_audit_rejected.py`, `tests/test_gh95_tables_trust.py`, `tests/test_p35_cold_review_round7.py`, `tests/test_gh1189_texttrace_abort.py`, `tests/test_resume_source_version_gh214.py`, `tests/test_pdf_open.py`, `tests/test_gh1145_chart_values_clause.py`, `tests/test_gh142_flag_audit.py`), alongside `tests/test_gh304_derotate_before_ocr.py` and `tests/test_package_layering.py` (which are in the `22`-file list).
