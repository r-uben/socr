# Stage-1 Rescue-Lane Census (D0–D7) Across Local Fed Runs

- **Date:** 2026-12-06
- **Ticket:** `W0b-04` (`docs/plans/2026-12-05-socr-simplification`)
- **Method:** Strictly read-only, model-free population census across all 7 run directories under `/Volumes/Main/Library/Databases/socr/runs/` (zero sampling, zero model calls, zero corpus modifications). Every document's `metadata.json`, `audit_log.json`, `manifest.json`, `tables_trust.json`, `refinalized_*.json`, and per-page `pages/NNNNN.json` sidecars were scanned directly (streaming tar members in memory for the 3 November archives).

## 1. Executive Summary

Across **3,146 document-runs / 156,834 page-runs** (**2,434 distinct PDF checksums / 113,384 distinct `(pdf_checksum, page_num)` pages**):

1. **Six lanes (`D0`, `D1`, `D2`, `D3` blind-cell, `D5b`, `D5c`) fired 0 times — counterfactuals are UNKNOWN, not zero.** Every existing Fed run on disk ran on Rorqual H100 compute nodes with local single-rung vLLM `Qwen/Qwen3-VL-30B-A3B-Instruct` (`$0.00` total spend, `0` paid pages, `0` Gemini pages), with `table_judge_ladder` off (`0` ladder reader rungs executed) and `dual_pass_tables` / `auto_patch_tables` / `ocria_table_crops` off. The 3 November runs (`aebc444c`, `51270eb5`, `51270eb5_words`) also predate `#1282` (D6), `#1355` (D5c/D7b), `#1357` (D7a), `#1359` (D5b), `#1361` (D1), and `#1425` (D0 OCRia wiring).
2. **D1 (`#1361`) actual eligibility was `0` in these runs; a `507`-page candidate sample is identifiable.** `_paid_reading_after_table_withhold` (`src/socr/pipeline/orchestrator.py:8768–8786`) requires ALL of `table_ladder_disposition == TABLE_WITHHELD`, `not strict_local`, `table_judge_ladder == True`, an admissible/born-digital layer, and a per-page paid rung in `ladder`. Because `table_judge_ladder` was off and no paid rung was configured, **actual D1 eligibility in these runs was `0`** (enabling Gemini alone still leaves D1 unreachable while `table_judge_ladder` is off). Across the 4 post-`#1361` December runs (`116,526` page-runs), **507 pages** (`0.44%` of all pages, `2.18%` of `23,222` table-active pages; `506` in `fed-p2k`, `1` in `fed-backfill2`) form a **candidate sample** matching the free-reader `row_binding_contradiction` withhold + admissible-layer precondition (`54` of those `507` pages were later recovered by Stage-2 `socr-refinalize-tables`). Any Wave 5 paired test must enable `table_judge_ladder` in both arms and recheck candidate pages for trigger reachability.
3. **Four lanes (`D4`, `D5a`, `D6`, `D7a`) were active and fired heavily:**
   - **D4 (`#634`/`#1155` row corroboration — protected owner ruling):** Fired on **180 pages** in `fed-p2k` (`184` distinct pages across all 7 runs; `0` on `p96`/`p90` where `#1156` abstained on prior-OCR layers). **172 / 180 (`95.6%`)** shipped as the final Stage-1 winner (`model_output / structure_class`); `5` were overwritten by Stage-2 `socr-refinalize-tables`; `3` still fell to `fail_closed_marker`. Also uncovered a sidecar/audit-log duplication defect: `structure_class_row_corroborated` is emitted **5–6 identical times per page** (`1,034` raw events across `180` pages in `fed-p2k`; `1,363` raw events across all 7 runs).
   - **D5a (`#1048`/`#1125` `promote_unchecked_table_attempt` — protected owner ruling):** Fired on **287 pages** across December runs (`302` distinct pages across all 7 runs; 100% `promoted_disputed`, `0` `promoted_unverified`), after refusing promotion on `764` pages. **285 / 287 (`99.3%`)** shipped as the final Stage-1 marked winner (`warning / table_rejected`, `unchecked_table_kind=disputed`, `0` touched by Stage-2).
   - **D6 (`#1282` point/sign repair — protected, imported by `refinalize/point_drops.py`):** Fired on **281 pages** (`6.31%` of `4,450` row-binding-checked pages; 100% Stage-1 inline, `0` `refinalized_point_drops.json` files), repairing **1,423 cells** (`1,384` decimal-point, `39` minus-sign; `0` `point_repair_not_shipped` rollbacks). **267 / 281 (`95.0%`)** shipped with Stage-1 repairs intact (`14` overwritten by Stage-2 `socr-refinalize-tables`).
   - **D7a (`#1357` `widen_scanned_evidence`):** Recorded non-empty extra `[200, 400]` DPI Tesseract reads on **≥7,625 page-runs** (**lower bound** on attempted page-runs across `8,199` witness-fail/widen pages in December runs: `widen_scanned_evidence` in `src/socr/tables/source_evidence.py:1408–1412` omits blank/timed-out/failed reads from `resolutions_read`, and `SourceEvidenceTableJudge` in `src/socr/pipeline/table_judges.py (pre-split agentic.py:1585–1594)` omits `extra_resolutions` when empty, so attempts where every extra read yielded nothing leave no receipt). Conditional on a recorded extra-resolution read (`7,625` pages): **7,159 (`93.9%`)** still failed `source_evidence_table_reject`, **466 (`6.11%`)** cleared (`3,573` numeric tokens resolved), and **153 (`2.01%`)** shipped as Stage-1 `model_output / accepted_output` (`80` out of `tables_trust`, `73` still in `tables_trust`), while `104` were still rejected by the inner VLM judge (`unaccepted_output_kept`), `109` still fell to `fail_closed_marker`, and `100` were overwritten by Stage-2 (`95` `refinalized_tables`, `5` `refinalized_ncfail`).

---

## 2. Corpus Denominators & Operating Regime

### 2.1 By Run Directory

All 7 runs ran local vLLM `Qwen/Qwen3-VL-30B-A3B-Instruct` as OCR + page judge with `tesseract` witness present, `$0.00` total spend, `0` paid/Gemini pages, `0` `table_judge_ladder` reader rungs, and `dual_pass_tables=False`.

| Run Directory | Era / Build Notes | Docs (Distinct PDFs) | Pre-Refin Docs | Docs w/ `refin_tables` / `refin_ncfail` | Pages (Distinct Pages) | Detected-Table Pages | Table-Active Pages | `tables_trust` Untrusted Pages | Stage-2 Pages (`tables` / `ncfail`) | `metadata.tables` (`shipped` / `ver` / `unver` / `withheld`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `2026-11-03_fed_aebc444c` | Nov 3 (`aebc444c`, 2026-10-29; 14 tars) | 322 (315) | 322 | 0 / 0 | 15,482 (15,279) | 1,514 | 2,659 | 2,398 | 0 / 0 | 1,269 / 46 / 0 / 2,390 |
| `2026-11-11_fed-rerun_51270eb5` | Nov 11 (`51270eb5`, 2026-11-09; 4 tars) | 156 (155) | 156 | 0 / 0 | 12,413 (12,282) | 1,304 | 2,236 | 2,187 | 0 / 0 | 792 / 3 / 307 / 1,452 |
| `2026-11-13_fed-rerun_51270eb5_words` | Derived from `51270eb5` via `socr-refinalize-own-text` (`9c6b93c1`) | 156 (155) | 156* | 0 / 0 | 12,413 (12,282) | 1,304 | 2,236 | 2,187 | 0 / 0 | 792 / 3 / 307 / 1,452 |
| `2026-12-01_fed-p2k` | Post-2000 Fed corpus (unpacked) | 1,721 (1,686) | 946 | 683 / 259 | 85,054 (83,916) | 9,086 | 16,260 | 13,263 | 3,430 / 874 | 10,459 / 364 / 1,619 / 7,026 |
| `2026-12-02_fed-backfill2` | Post-2000 backfill (unpacked) | 22 (22) | 4 | 5 / 13 | 1,108 (1,108) | 95 | 107 | 101 | 7 / 64 | 47 / 0 / 15 / 54 |
| `2026-12-02_fed-p96` | 1996–1999 Fed corpus (mostly scans) | 269 (263) | 122 | 128 / 56 | 11,680 (11,401) | 12 | 3,097 | 1,973 | 1,058 / 75 | 1,415 / 2 / 1 / 1,707 |
| `2026-12-03_fed-p90` | 1990–1995 Fed corpus (almost all scans) | 500 (468) | 282 | 198 / 80 | 18,684 (17,235) | 1 | 3,758 | 2,592 | 1,540 / 92 | 2,102 / 0 / 0 / 1,839 |
| **Subtotal — Dec 4 runs (all D0–D7 in code)** | Post-Nov-18 builds | **2,512** | **1,354** | **1,014 / 408** | **116,526** | **9,194** | **23,222** | **17,929** | **6,035 / 1,105** | **14,023 / 366 / 1,635 / 10,626** |
| **Total — All 7 runs (run-record sums)** | **2,434 distinct PDFs / 113,384 distinct pages** | **3,146** | **1,988** | **1,014 / 408** | **156,834** | **13,316** | **30,353** | **24,701** | **6,035 / 1,105** | **16,876 / 418 / 2,249 / 15,920** |

*\*Note: `2026-11-13_fed-rerun_51270eb5_words` was processed by `socr-refinalize-own-text` (346 pages rewritten to digest `8196c47e4721`), which does not write a `refinalized_tables.json` or `refinalized_ncfail.json` file; its Stage-1 rescue-lane counts are identical to `2026-11-11_fed-rerun_51270eb5`.*

**Table-page denominator definitions:**
- `Detected-Table Pages`: sidecars with `detected_table_count > 0` (born-digital table locator; near-zero on scanned `p96`/`p90`).
- `Table-Active Pages`: union of `detected_table_count > 0`, `row_binding`, `native_cell_binding`, `binding_adjudication`, non-null `table_ladder_disposition`, `unchecked_table_kind`, `withheld_table_text`, `scanned_table_evidence_failed`, `native_table_*` flags, `tables_trust.untrusted_pages`, `refinalized_tables.json` pages, or any table/rescue audit event on the page.

### 2.2 Stratification by `(Run, socr_source_digest)`

In December runs, Stage-2 refinalizers (`socr-refinalize-tables`, `socr-refinalize-ncfail`) rewrite touched page sidecars with the Stage-2 build's `socr_source_digest` (`53ce2cf77cd1`, `1ca0f5ceaedd`, `fce89f1d1967`), while untouched pages retain their Stage-1 digest (`a1148ec21ecf` in `p2k`; `2d7dd75781cc` in `backfill2`/`p96`/`p90`).

| Run | `socr_source_digest` | Role / Provenance | Docs (dominant digest) | Pages | Detected-Table Pages | Table-Active Pages | D4 Fired | D5a Fired | D6 Fired | D7a Recorded-Read ≥Attempted (Resolved) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2026-11-03_fed_aebc444c` | `c06afbc527be` | Stage-1 (`aebc444c`, primary tasks) | 298 | 14,292 | 1,318 | 2,359 | 16 | 39 | 0 | 0 (0) |
| `2026-11-03_fed_aebc444c` | `d2ff87d7a9d8` | Stage-1 (`t13` rerun task) | 24 | 1,190 | 196 | 300 | 6 | 3 | 0 | 0 (0) |
| `2026-11-11_fed-rerun_51270eb5` | `0499143642da` | Stage-1 (`51270eb5`) | 156 | 12,413 | 1,304 | 2,236 | 19 | 46 | 0 | 0 (0) |
| `2026-11-13_fed-rerun_51270eb5_words` | `0499143642da` | Untouched pages from `51270eb5` | 156 | 12,067 | 1,118 | 1,941 | 13 | 40 | 0 | 0 (0) |
| `2026-11-13_fed-rerun_51270eb5_words` | `8196c47e4721` | `socr-refinalize-own-text` (`9c6b93c1`) | 0 | 346 | 186 | 295 | 6 | 6 | 0 | 0 (0) |
| `2026-12-01_fed-p2k` | `a1148ec21ecf` | Stage-1 primary build | 1,699 | 80,163 | 6,841 | 12,690 | 175 | 282 | 264 | 1,457 (172) |
| `2026-12-01_fed-p2k` | `53ce2cf77cd1` | Stage-2 refinalized pages (`tables`/`ncfail`) | 9 | 4,604 | 2,241 | 3,559 | 5 | 0 | 14 | 839 (8) |
| `2026-12-01_fed-p2k` | `2d7dd75781cc` | Stage-1 backfill overlap | 13 | 287 | 4 | 11 | 0 | 0 | 0 | 0 (0) |
| `2026-12-02_fed-backfill2` | `2d7dd75781cc` | Stage-1 build | 21 | 999 | 88 | 96 | 0 | 1 | 3 | 1 (0) |
| `2026-12-02_fed-backfill2` | `53ce2cf77cd1` | Stage-2 refinalized pages | 0 | 70 | 5 | 6 | 0 | 0 | 0 | 1 (0) |
| `2026-12-02_fed-backfill2` | `9bd2f0b46bfd` | Stage-1 alt build | 1 | 38 | 2 | 4 | 0 | 0 | 0 | 0 (0) |
| `2026-12-02_fed-backfill2` | `1ca0f5ceaedd` | Stage-2 refinalized page | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 1 (0) |
| `2026-12-02_fed-p96` | `2d7dd75781cc` | Stage-1 build | 268 | 10,547 | 11 | 2,001 | 0 | 4 | 0 | 1,425 (98) |
| `2026-12-02_fed-p96` | `53ce2cf77cd1` | Stage-2 refinalized pages (`tables`/`ncfail`) | 1 | 1,133 | 1 | 1,096 | 0 | 0 | 0 | 968 (37) |
| `2026-12-03_fed-p90` | `2d7dd75781cc` | Stage-1 build | 500 | 17,052 | 1 | 2,166 | 0 | 0 | 0 | 1,577 (101) |
| `2026-12-03_fed-p90` | `1ca0f5ceaedd` | Stage-2 refinalized pages (OCRia+LightOn) | 0 | 1,149 | 0 | 1,109 | 0 | 0 | 0 | 958 (33) |
| `2026-12-03_fed-p90` | `fce89f1d1967` | Stage-2 refinalized pages (PaddleOCR-VL-1.8) | 0 | 483 | 0 | 483 | 0 | 0 | 0 | 398 (17) |

### 2.3 Stratification by Page Class (Native / Born-Digital vs Scanned)

Sidecars do not persist `is_born_digital` directly; pages are classified deterministically from recorded sidecar signals (`prior_ocr_layer_suspect`, `checks.text_layer_numbers`, `checks.prior_ocr_layer`, `engine`, `row_binding`, `native_cell_binding`, `text_layer_words`, `scanned_table_evidence_failed`, and `source_evidence_*` events). Pages lacking explicit born-digital or scanned signals in older schemas remain explicitly `unclassified_model` / `chart_asset_unclassified`.

| Run | `born_digital_native` | `born_digital_model` | `scanned_prior_ocr` | `scanned_raster` | `scanned_with_layer_signal` | `chart_asset_unclassified` | `unclassified_model` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2026-11-03_fed_aebc444c` | 11,619 | 805 | 753 | 100 | 46 | 1,207 | 952 |
| `2026-11-11_fed-rerun_51270eb5` | 9,590 | 674 | 344 | 98 | 37 | 881 | 789 |
| `2026-11-13_fed-rerun_51270eb5_words` | 9,590 | 874 | 344 | 92 | 43 | 881 | 589 |
| `2026-12-01_fed-p2k` | 62,505 | 14,950 | 5,246 | 778 | 239 | 583 | 753 |
| `2026-12-02_fed-backfill2` | 669 | 376 | 57 | 2 | 0 | 2 | 2 |
| `2026-12-02_fed-p96` | 989 | 60 | 10,631 | 0 | 0 | 0 | 0 |
| `2026-12-03_fed-p90` | 191 | 0 | 18,493 | 0 | 0 | 0 | 0 |

---

## 3. Master Stage-1 Rescue-Lane Inventory (D0–D7)

Counts below report the **4 post-Nov-18 December runs (`116,526` pages, `23,222` table-active pages)** where all 8 lanes existed in code, alongside **distinct `(pdf_checksum, page_num)`** counts across all 7 runs (`113,384` distinct pages).

| Lane | Mechanism / Code | Protection / Status | Eligible / Trigger Denominator (Dec 4 Runs) | Attempted / Fired Pages (Dec 4 Runs) | Distinct Fired Pages (All 7 Runs) | Stage-1 Final-Winner Impact (Dec 4 Runs) | Overwritten by Stage-2 (Dec 4 Runs) | Still Unresolved / Marked | Counterfactual Known? |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **D0** | Inline two-reader crop lane (`dual_pass_tables`, `auto_patch_tables`, `ocria_table_crops`) | Default-off (W5 candidate #1) | Not enabled (0 runs w/ flag) | **0** | **0** | 0 | 0 | 0 | **No (flag off; Stage-2 replacement coverage unknown)** |
| **D1** | `#1361` paid-after-withhold + undo (`paid_reading_after_table_withhold`) | W5 paired A/B candidate | **0** actual eligible (`table_judge_ladder` off & no paid rung); **507** free-reader `row_binding` withheld candidate pages (`+76` pre-`#1361` in `51270eb5`) | **0** | **0** | 0 | 54 of 507 candidate pages recovered by `refin_tables` | — | **No (`table_judge_ladder` off & no paid rung)** |
| **D2** | `GH-367` clamped adjudication (`table_binding_adjudicated`) | W5 census-gated | 0 (`table_judge_ladder` off) | **0** | **0** | 0 | 0 | 0 | **No (ladder off)** |
| **D3** | Blind-cell adjudicator on `TWO_LOW_PASS`/`REJECTED` (`verified_by_blind_cell_transcription` / blind `WITHHELD`) | High-risk (changes `WITHHELD` vs `UNVERIFIED`) | 0 ladder reader evaluations (`712` `table_ladder_withheld` events are 100% deterministic `row_binding_contradiction`) | **0** | **0** | 0 | 0 | 0 | **No (ladder off)** |
| **D4** | `#634`/`#1155` row corroboration salvage (`structure_class_row_corroborated`) + `#714` text-table decline | **Protected owner ruling** | **10,281** structure-class pages (`4,380` born-digital; `5,901` scanned) | **180** fired (`10` `#714`-declined; `1,034` raw dup events) | **184** (`+22` Nov-03, `+19` Nov-11) | **172** shipped Stage-1 winner (`3` fell to `fail_closed_marker`) | **5** (`refin_tables`) | 175 of 180 remain `ut=True` (`warning`/`error`) | **Partial** (172 Stage-1 tables would hit floor; Stage-2 recovery on them unmeasured) |
| **D5a** | `#1048`/`#1125` `promote_unchecked_table_attempt` + `_PromotionLayerAbstainJudge` | **Protected owner ruling** | **7,733** `source_evidence_table_reject` pages | **287** promoted (`764` promotion-refused; 100% `disputed`) | **302** (`+42` Nov-03, `+46` Nov-11) | **285** shipped marked `warning / table_rejected` (`1` `fail_closed_marker`, `1` `table_emission_invalid`) | **0** (`0` in `refin_tables` manifest) | **287 / 287** (`100%`, by design) | **Partial** (285 pages would hit scanned floor; Stage-2 not run on them) |
| **D5b** | `#1359` `_table_free_paid_lift` (`paid_reading_lifted_floor`) | **Protected (D5 family)** | 0 (requires paid rung after witness dispute) | **0** | **0** | 0 | 0 | 0 | **No (no paid rung)** |
| **D5c / D7b** | `#1355` second-reading corroboration (`source_evidence_table_corroborated`, `corroborate_unsupported_numeric`) | Shared D5/D7 (cross-referenced once) | 0 (requires paid rung after earlier engine dispute) | **0** | **0** | 0 | 0 | 0 | **No (no paid rung)** |
| **D6** | `#1282` point/sign repair (`table_point_repaired`, `propose_page_point_repairs`) | **Protected (live import in `refinalize/point_drops.py`)** | **4,450** `row_binding`-checked pages | **281** pages / **1,423 cells** (`1,384` point, `39` sign; `0` rollbacks) | **281** (Dec runs only) | **267** shipped Stage-1 repaired table intact | **14** (`refin_tables`) | **281 / 281** (`warning`, `ut=True` by `#1282` rule) | **Partial** (1,423 cell corruptions prevented inline; Stage-2 `point_drops` could re-apply offline) |
| **D7a** | `#1357` `widen_scanned_evidence` (`source_evidence_table_extra_resolution` + `reject.extra_resolutions`) | W5 census-gated | **8,199** witness-fail/widen pages | **≥7,625** attempted (lower bound: pages w/ recorded extra read; `7,159` still rejected; **466** resolved / `3,573` tokens) | **≥7,625** attempted (**466** resolved) | **153** Stage-1 `accepted_output` (`80` `ut=False`, `73` `ut=True`); `104` `unaccepted_output_kept`; `109` `fail_closed_marker` | **100** (`95` `refin_tables`, `5` `refin_ncfail`) | **466 / 466** had `status=warning/error` (`190` still `ut=True`, `276` `ut=False`) | **Partial** (`466/7,625 = 6.11%` & `153/7,625 = 2.01%` conditional on recorded read; missing all-blank/failed attempts uncounted; Stage-2 counterfactual on the 153 unrefinalized pages unknown) |

---

## 4. Per-Lane Detailed Breakdown & Stratification

### 4.1 Inactive / Unobserved Lanes (`D0`, `D1`, `D2`, `D3`, `D5b`, `D5c`)

- **D0 (Inline two-reader crop lane):** `0` `table_reread_rejudged`, `0` `dualpass_*`, `0` `table_crop_repair_unverifiable` events or audit notes across all 156,834 page-runs. Every Fed run left `--dual-pass-tables`, `--auto-patch-tables`, and `--ocria-table-crops` at their default-off values. Offline Stage-2 runs processed two distinct populations separately: `socr-refinalize-tables` (`6,035` pages across `1,014` docs, table-targeted two-reader recovery) and `socr-refinalize-ncfail` (`1,105` pages across `408` docs, full-page native text-coverage recovery under `src/socr/refinalize/ncfail.py`, which handles prose and can accept table-free readings). Neither establishes equivalent replacement coverage for D0 without a matched comparison.
- **D1 (`#1361` paid-after-withhold):** `0` `paid_reading_after_table_withhold` events and `0` `paid_after_table_withhold` sidecar flags across all 7 runs. **Actual D1 eligibility in these runs was `0`** because `_paid_reading_after_table_withhold` (`src/socr/pipeline/orchestrator.py:8768–8786`) requires `table_judge_ladder=True`, `strict_local=False`, AND a per-page paid rung in `ladder`; here `table_judge_ladder` was off and the Rorqual ladder was `qwen($0)` only (enabling Gemini alone still leaves D1 unreachable). Candidate sample matching the free-reader `table_ladder_withheld` (`row_binding_contradiction`) + admissible-layer precondition (must be rechecked for trigger reachability when `table_judge_ladder=True`):
  - `2026-11-11_fed-rerun_51270eb5` (pre-`#1361`): `76` candidate pages (`75` `born_digital_model`, `1` `scanned_with_layer_signal`; `84` `table_ladder_withheld` events, 100% `row_binding_contradiction`).
  - `2026-12-01_fed-p2k`: `506` candidate pages (`506` `born_digital_model`; `543` `row_binding_contradiction` withhold events; `24` pre-refinalize, `428` doc-refinalized-other-page, `54` recovered by `refinalized_tables`).
  - `2026-12-02_fed-backfill2`: `1` candidate page (`1` `scanned_with_layer_signal`).
  - `2026-12-02_fed-p96` / `2026-12-03_fed-p90`: `0` candidate pages (prior-OCR layers are inadmissible under `#1361`).
- **D2 (`GH-367` clamped adjudication) & D3 (Blind-cell adjudicator):** `0` `table_binding_adjudicated` events, `0` `binding_adjudication` sidecar entries, `0` `table_ladder_accepted` / `table_ladder_rejected` / `table_ladder_unverified` events, and `0` blind-mismatch `table_ladder_withheld` events. All `712` `table_ladder_withheld` events across the entire archive (`84` in `51270eb5`, `84` in `51270eb5_words`, `543` in `p2k`, `1` in `backfill2`) carry `reason="row_binding_contradiction"` (`rung_trail=[]`, `witness_scope="none"`) emitted directly by `_run_row_binding_check`, never by the table judge ladder.
- **D5b (`#1359` `_table_free_paid_lift`) & D5c/D7b (`#1355` `corroborate_unsupported_numeric`):** `0` `paid_reading_lifted_floor` and `0` `source_evidence_table_corroborated` events across all 7 runs; both code paths are gated on `is_paid_profile(prof)` after a witness dispute, which cannot execute on a local-only `qwen($0)` ladder.

### 4.2 D4 — Row-Corroboration Salvage (`#634`/`#1155` & `#714`)

- **By run:**
  - `2026-11-03_fed_aebc444c`: `906` structure-class pages → `22` fired (`20` `bbox_union`, `2` `page`; `21` shipped `model_output / structure_class`, `1` fell to `fail_closed_marker / invalid_table_emission`), `4` `#714`-declined (`row_shape_not_reconcilable_text_table`).
  - `2026-11-11_fed-rerun_51270eb5` (and identical `51270eb5_words`): `736` structure-class pages → `19` fired (`18` `bbox_union`, `1` `page`; `19` shipped `model_output / structure_class`), `4` `#714`-declined.
  - `2026-12-01_fed-p2k`: `5,661` structure-class pages (`4,380` born-digital) → `180` fired (`163` `bbox_union`, `18` `page`-widened; `7` events had unbound rows; `6` pages carry inline `<!-- row unverified -->`), `10` `#714`-declined. Final dispositions of the `180` fired pages:
    - `172` (`95.6%`): `model_output | structure_class | warning | header_binding_unverified | rt=False | ut=True`
    - `5` (`2.8%`): `model_output | two_reader_table_verified | warning | model_output_unjudged | rt=True | ut=False` (overwritten by Stage-2)
    - `2` (`1.1%`): `fail_closed_marker | structure_class | error | structure_class_ladder_exhausted | rt=False | ut=True`
    - `1` (`0.6%`): `fail_closed_marker | invalid_table_emission | error | table_emission_invalid | rt=False | ut=True`
  - `2026-12-02_fed-backfill2`, `2026-12-02_fed-p96`, `2026-12-03_fed-p90`: `0` fired across `4,620` structure-class floor pages (`#1156` properly abstains when `prior_ocr_layer_suspect=True`).
- **By page class (Dec 4 runs):** `178` `born_digital_model`, `2` `born_digital_native` (both fell to `fail_closed_marker`), `0` scanned.
- **By refinalization status (Dec 4 runs):** `5` `pre_refinalize` (`5` shipped Stage-1), `170` `doc_refinalized_other_page` (`167` shipped Stage-1, `3` `fail_closed_marker`), `5` `refinalized_tables` (all `5` overwritten by Stage-2).
- **Duplicate event emission defect observed:** Across `180` fired pages in `fed-p2k`, `audit_log.json` and page sidecars record `1,034` identical copies of `structure_class_row_corroborated` (`142` pages × 6 copies, `36` pages × 5 copies, `2` pages × 1 copy; verified `all_same_json=True`), and `1,363` raw events across all 7 runs — caused by `_apply_row_corroboration_disclosure` appending to `state.events` on repeated `finalized_page_record` evaluations.

### 4.3 D5a — `promote_unchecked_table_attempt` (`#1048`/`#1125`)

- **By run:**
  - `2026-11-03_fed_aebc444c`: `318` `source_evidence_table_reject` pages → `105` promotion-refused, `42` promoted (100% `disputed`, all `42` shipped `model_output / accepted_output / warning / table_rejected`).
  - `2026-11-11_fed-rerun_51270eb5` (and `51270eb5_words`): `262` `source_evidence_table_reject` → `90` refused, `46` promoted (`45` shipped `model_output / warning / table_rejected`, `1` fell to `fail_closed_marker / table_withheld`).
  - `2026-12-01_fed-p2k`: `2,380` `source_evidence_table_reject` → `591` refused, `282` promoted (`280` shipped `model_output / warning / table_rejected`, `1` `model_output / error / table_emission_invalid`, `1` `fail_closed_marker / table_withheld`).
  - `2026-12-02_fed-backfill2`: `5` rejected → `3` refused, `1` promoted (shipped `warning / table_rejected`).
  - `2026-12-02_fed-p96`: `2,398` rejected → `62` refused, `4` promoted (all `4` shipped `warning / table_rejected`).
  - `2026-12-03_fed-p90`: `2,950` rejected → `108` refused, `0` promoted (pages on `p90` carry `prior_ocr_layer_suspect=True` and are withheld by `#1203` rather than promoted unmarked).
- **By page class (Dec 4 runs):** `231` `scanned_raster` (`35.0%` of `660` rejects), `48` `scanned_with_layer_signal` (`21.5%` of `223` rejects), `8` `scanned_prior_ocr` (`0.12%` of `6,850` rejects).
- **By refinalization status (Dec 4 runs):** `26` `pre_refinalize`, `261` `doc_refinalized_other_page`, **`0` in `refinalized_tables`**, **`0` in `refinalized_ncfail`** (verified against `manifest.json` journals: `0` pages in `refinalized_tables.json` previously carried a D5a promotion — `socr-refinalize-tables` targeted `withheld` / `unverified` buckets rather than D5a's `table_rejected` marked pages).

### 4.4 D6 — Point/Sign Repair Engine (`#1282`)

- **By run:** `0` in all 3 November runs (predates `2026-11-13` merge `#1304`); `278` pages (`1,417` cells: `1,378` `point` + `39` `sign`) in `2026-12-01_fed-p2k`; `3` pages (`6` `point` cells) in `2026-12-02_fed-backfill2`; `0` in `p96` and `p90`.
- **By page class (Dec 4 runs):** `281 / 281` (`100%`) `born_digital_model` (out of `4,444` eligible `born_digital_model` + `6` `scanned_with_layer_signal` row-binding pages).
- **Final dispositions of the `281` repaired pages:**
  - `236` (`84.0%`): `model_output | accepted_output | warning | table_unverified | rt=False | ut=True`
  - `19` (`6.8%`): `model_output | native_table_distrust | warning | model_output_flagged | rt=False | ut=True`
  - `7` (`2.5%`): `model_output | native_table_unverifiable | warning | model_table_over_failed_floor | rt=False | ut=True`
  - `5` (`1.8%`): `model_output | structure_class | warning | header_binding_unverified | rt=False | ut=True`
  - `14` (`5.0%`): overwritten by Stage-2 `socr-refinalize-tables` (`two_reader_table_verified`, `rt=True`, still `ut=True`: `6` `words_missing_from_page`, `5` `numbers_disagree_with_text_layer`, `3` `none`).
- **Rollbacks:** `0` pages carried `row_binding[tid].error == "point_repair_not_shipped"`.

### 4.5 D7a — `widen_scanned_evidence` (`#1357`)

**Measurement caveat (lower bound on attempts):** In `src/socr/tables/source_evidence.py:1408–1412`, `widen_scanned_evidence` skips appending a DPI rung to `resolutions_read` whenever that extra read yields `not rung.has_content_evidence` (timeout, exec error, or blank), and `SourceEvidenceTableJudge` (`src/socr/pipeline/table_judges.py (pre-split agentic.py:1585–1594)`) omits `extra_resolutions` / `extra_resolution_tokens` from `source_evidence_table_reject.data` when `result.extra_resolutions` is empty. No other receipt records an all-empty/all-failed widening pass. Therefore, all `7,625` counts below are a **lower bound on attempted page-runs** (pages with ≥1 recorded extra-resolution read), and all percentages with `7,625` (or per-run / per-class subtotals) in the denominator are **conditional on a recorded extra-resolution read**.

- **By run (Dec 4 runs; `0` in Nov runs which predate `2026-11-17` merge `#1358`):**
  - `2026-12-01_fed-p2k`: `≥2,296` attempted (recorded extra read; `2,116` still rejected; **`180` resolved** = `7.84%` conditional on recorded read, `1,857` tokens; `82` at `[200]` dpi, `98` at `[200, 400]` dpi).
  - `2026-12-02_fed-backfill2`: `≥3` attempted (`3` still rejected; `0` resolved).
  - `2026-12-02_fed-p96`: `≥2,393` attempted (`2,258` still rejected; **`135` resolved** = `5.64%` conditional on recorded read, `830` tokens; `90` at `[200]` dpi, `45` at `[200, 400]` dpi).
  - `2026-12-03_fed-p90`: `≥2,933` attempted (`2,782` still rejected; **`151` resolved** = `5.15%` conditional on recorded read, `886` tokens; `104` at `[200]` dpi, `47` at `[200, 400]` dpi).
- **By page class (Dec 4 runs, conditional on recorded extra read):**
  - `scanned_prior_ocr`: `≥6,744` attempted → `6,414` still rejected (`95.1%`), `330` resolved (`4.89%`, `2,288` tokens).
  - `scanned_raster`: `≥666` attempted → `546` still rejected (`82.0%`), `120` resolved (`18.02%`, `1,124` tokens).
  - `scanned_with_layer_signal`: `≥215` attempted → `199` still rejected (`92.6%`), `16` resolved (`7.44%`, `161` tokens).
- **Exact final disposition breakdown of all `466` resolved pages:**
  - **`153` (`32.8%` of resolved; `2.01%` conditional on `7,625` recorded-read pages):** Stage-1 `model_output / accepted_output` (`80` cleared from `tables_trust`, `73` still in `tables_trust` — `46` in `p2k`, `38` in `p96`, `69` in `p90`).
  - **`104` (`22.3%` of resolved):** Stage-1 `model_output / unaccepted_output_kept` — inner VLM page judge still rejected the candidate after D7a cleared source evidence (`103` in `p2k`, `1` in `p96`; `83` `ut=False`, `21` `ut=True`).
  - **`109` (`23.4%` of resolved):** Fell to `fail_closed_marker` anyway (`74` `structure_class`, `15` `invisible_scan_unread`, `11` `scanned_table_unverifiable`, `7` `native_table_unverifiable`, `2` `prior_ocr_layer_unread`).
  - **`100` (`21.5%` of resolved):** Overwritten by Stage-2 refinalizers (`95` `socr-refinalize-tables`, `5` `socr-refinalize-ncfail` — including `50` of `151` resolved pages in `p90` and `37` of `135` in `p96`).
  - **Clean `SUCCESS` (`audit_passed=True`):** **`0 / 466`** (all 466 carried `warning` or `error`, predominantly `prior_ocr_layer_unverified`, `audit_failed`, `numbers_unchecked`, or `structure_class_ladder_exhausted`).

---

## 5. Representative Raw Sidecar & Audit-Event Receipts

### 5.1 D4 — Row-Corroboration Salvage (Shipped Stage-1 Winner + `#714` Decline)

**Receipt D4-1 (Stage-1 winner, `2026-12-01_fed-p2k`, digest `a1148ec21ecfa018`):**
- Path: `2026-12-01_fed-p2k/p2k-09/w11/fed-meetings-2008-2008-01-2008-01-30-projections` · `p2` · `sha256:95703604ded0a19fe5eff5fb3b472afef278c27ac4953b16eb0a1f3d7540541c`
- Note: `structure_class_row_corroborated` appeared `5` identical times in `audit_log.json` and `pages/00002.json`.
```json
{
  "event": {
    "page_num": 2,
    "kind": "structure_class_row_corroborated",
    "engine": "qwen",
    "detail": "row corroboration kept this candidate over the structure-class floor: 20/20 rows bound (share 1.000) [corroboration_region=bbox_union]",
    "data": {
      "bound": 20, "total": 20, "unbound_rows": [[], []],
      "header_lines": ["| | Central Tendency | Range |", "| Projection | Real GDP Growth | Total PCE Inflation | Core PCE Inflation |"],
      "corroboration_region": "bbox_union", "region_coverage_share": 1.0
    }
  },
  "sidecar": {
    "status": "warning", "failure_mode": "header_binding_unverified",
    "disposition": {"ending": "model_output", "primary_reason": "structure_class"},
    "has_row_unverified_mark": false
  }
}
```

**Receipt D4-2 (`#714` text-table decline, `2026-11-03_fed_aebc444c`, digest `c06afbc527bedd4b`):**
- Path: `t1_25595291.tar::.../out/w9/fed-meetings-2007-2007-12-2007-12-11-bluebook` · `p34` · `sha256:1b26c4f07f7567b4dbc03bab7a1a6ebe21ab83ac2ce9542b81710617911cab5f`
```json
{
  "event": {
    "page_num": 34,
    "kind": "structure_class_ladder_exhausted_floor",
    "engine": "native",
    "detail": "every usable grid candidate was refused/absent; marker plus page image was selected, and the native geometry grid was withheld (fail-closed floor)",
    "data": {"structure_class_floor": true}
  },
  "sidecar": {
    "status": "error", "failure_mode": "row_shape_not_reconcilable_text_table",
    "disposition": {"ending": "fail_closed_marker", "primary_reason": "structure_class"},
    "attempts_summary": [{"engine": "qwen", "accepted": false, "rejection_reason": "table_structure_failed: grid_shape"}]
  }
}
```

### 5.2 D5a — `promote_unchecked_table_attempt` (Promoted Marked + Promotion Refused)

**Receipt D5a-1 (Promoted marked disputed, `2026-12-01_fed-p2k`, digest `a1148ec21ecfa018`):**
- Path: `2026-12-01_fed-p2k/p2k-09/w11/fed-meetings-2015-2015-10-2015-10-28-tealbook-parta` · `p86` · `sha256:1d5c29d317f98338bd1ea24056d525fc67dd32168075d5c883d2f5e9a1bd3aec`
```json
{
  "event": {
    "page_num": 86,
    "kind": "source_evidence_table_reject",
    "engine": "qwen",
    "detail": "numeric tokens unsupported by page evidence: ['-1.9', '1.0', '5.6', '5.9', '3.7']",
    "data": {"verifiable": true, "passed": false, "cause": "", "extra_resolutions": [200, 400], "extra_resolution_tokens": 0}
  },
  "sidecar": {
    "status": "warning", "failure_mode": "table_rejected",
    "disposition": {"ending": "model_output", "primary_reason": "accepted_output"},
    "unchecked_table_kind": "disputed",
    "winning_output.judge_reason": "ladder exhausted; table shipped marked disputed (#1048); source_evidence_table: numeric tokens unsupported by page evidence: ['-1.9', '1.0', '5.6', '5.9', '3.7']"
  }
}
```

**Receipt D5a-2 (Promotion refused → fail-closed marker, `2026-12-01_fed-p2k`, digest `a1148ec21ecfa018`):**
- Path: `2026-12-01_fed-p2k/p2k-01/w0/fed-meetings-2003-2003-06-2003-06-25-greenbook-part2` · `p6` · `sha256:98a1cfe1cf71cc7c19449bf15e492754348f718e9888305a7fb371cda3640be0`
```json
{
  "event": {
    "page_num": 6,
    "kind": "source_evidence_table_reject",
    "engine": "qwen",
    "detail": "numeric tokens unsupported by page evidence: ['2002', '2003', '-4', '-2']",
    "data": {"verifiable": true, "passed": false, "cause": "", "extra_resolutions": [200, 400], "extra_resolution_tokens": 0}
  },
  "sidecar": {
    "status": "error", "failure_mode": "witness_disagrees",
    "disposition": {"ending": "fail_closed_marker", "primary_reason": "scanned_table_unverifiable"},
    "winning_output.judge_reason": "source_evidence_table: numeric tokens unsupported by page evidence: ['2002', '2003', '-4', '-2']; promotion refused: The table header is incorrectly formatted with a duplicate '2003' column..."
  }
}
```

### 5.3 D6 — Point/Sign Repair Engine (`#1282`)

**Receipt D6-1 (Stage-1 sign + decimal-point repair intact, `2026-12-01_fed-p2k`, digest `a1148ec21ecfa018`):**
- Path: `2026-12-01_fed-p2k/p2k-09/w9/fed-meetings-2016-2016-09-2016-09-21-tealbook-parta` · `p92` · `sha256:ca2e478cad58a12a1fcd077bd8fc4c72825e8c3448275104026c72eabbeb0286`
```json
{
  "event": {
    "page_num": 92,
    "kind": "table_point_repaired",
    "engine": "qwen",
    "detail": "table p92-t0: 2 cell(s) restored from the page's text layer (the model dropped a decimal point or flipped a minus sign): -.7 -> .7, -1. -> -.1",
    "data": {
      "table_id": "p92-t0",
      "rows": [
        {"table_line": 19, "label": "Nonres. structures", "col": 6, "old": "-.7", "new": ".7", "kind": "sign", "agreeing_values": 9, "n_values": 10},
        {"table_line": 30, "label": "State & local", "col": 3, "old": "-1.", "new": "-.1", "kind": "point", "agreeing_values": 9, "n_values": 10}
      ]
    }
  },
  "sidecar": {
    "status": "warning", "failure_mode": "model_output_flagged",
    "disposition": {"ending": "model_output", "primary_reason": "native_table_distrust"}
  }
}
```

**Receipt D6-2 (Stage-1 point repair later overwritten by Stage-2 `socr-refinalize-tables`, `2026-12-01_fed-p2k`, digest `53ce2cf77cd1ab1d`):**
- Path: `2026-12-01_fed-p2k/p2k-01/w0/fed-meetings-2003-2003-06-2003-06-25-greenbook-part2` · `p77` · `sha256:98a1cfe1cf71cc7c19449bf15e492754348f718e9888305a7fb371cda3640be0`
```json
{
  "event": {
    "page_num": 77,
    "kind": "table_point_repaired",
    "engine": "qwen",
    "detail": "table p77-t0: 1 cell(s) restored from the page's text layer (the model dropped the decimal point): -2 -> -.2",
    "data": {"table_id": "p77-t0", "rows": [{"table_line": 8, "label": "New car registrations", "col": 4, "old": "-2", "new": "-.2", "kind": "point", "agreeing_values": 6, "n_values": 7}]}
  },
  "sidecar": {
    "status": "warning", "failure_mode": "words_missing_from_page",
    "disposition": {"ending": "model_output", "primary_reason": "two_reader_table_verified"},
    "table_ladder_disposition": "accepted"
  }
}
```

### 5.4 D7a — `widen_scanned_evidence` (`#1357`)

**Receipt D7a-1 (Resolved → Stage-1 `accepted_output`, `ut=False`, `2026-12-02_fed-p96`, digest `2d7dd75781cc2fda`):**
- Path: `2026-12-02_fed-p96/p96-02/w10/fed-meetings-1999-1999-12-1999-12-21-transcript-presentation-materials-a43afb1d` · `p3` · `sha256:219a17c8a8b0090ae187626f15c0b4c6b3220de69dec76f9146dcd530b6acdf0`
```json
{
  "event": {
    "page_num": 3,
    "kind": "source_evidence_table_extra_resolution",
    "engine": "qwen",
    "detail": "numeric tokens supported by extra resolutions [200] dpi: 1",
    "data": {"resolutions": [200], "tokens_resolved": 1}
  },
  "sidecar": {
    "status": "warning", "failure_mode": "numbers_unchecked",
    "disposition": {"ending": "model_output", "primary_reason": "accepted_output"},
    "winning_output.judge_reason": "faithful"
  }
}
```

**Receipt D7a-2 (Resolved → still rejected by inner VLM judge `unaccepted_output_kept`, `2026-12-01_fed-p2k`, digest `a1148ec21ecfa018`):**
- Path: `2026-12-01_fed-p2k/p2k-09/w3/fed-meetings-2008-2008-04-2008-04-30-greenbook-part2` · `p87` · `sha256:fccfee36b79f336a89990fd3228169716e56c8b1930cc54ab1aaf28af8be2963`
```json
{
  "event": {
    "page_num": 87,
    "kind": "source_evidence_table_extra_resolution",
    "engine": "qwen",
    "detail": "numeric tokens supported by extra resolutions [200] dpi: 2",
    "data": {"resolutions": [200], "tokens_resolved": 2}
  },
  "sidecar": {
    "status": "warning", "failure_mode": "audit_failed",
    "disposition": {"ending": "model_output", "primary_reason": "unaccepted_output_kept"},
    "winning_output.judge_reason": "Missing the actual line graphs for Nominal 10-Year and Inflation-Indexed 10-Year Government Bond Yields..."
  }
}
```

**Receipt D7a-3 (Resolved → later overwritten by Stage-2 `socr-refinalize-tables`, `2026-12-01_fed-p2k`, digest `53ce2cf77cd1ab1d`):**
- Path: `2026-12-01_fed-p2k/p2k-07/w6/fed-meetings-2019-2019-07-2019-07-31-transcript-presentation-materials-accessible-version-42fd397d` · `p38` · `sha256:b986e45c639d5ab9a047b17ad0cef238439da780dae40909cd056116fe9b0671`
```json
{
  "event": {
    "page_num": 38,
    "kind": "source_evidence_table_extra_resolution",
    "engine": "qwen",
    "detail": "numeric tokens supported by extra resolutions [200, 400] dpi: 2",
    "data": {"resolutions": [200, 400], "tokens_resolved": 2}
  },
  "sidecar": {
    "status": "warning", "failure_mode": "prior_ocr_layer_unverified",
    "disposition": {"ending": "model_output", "primary_reason": "two_reader_table_verified"},
    "prior_ocr_layer_suspect": true, "in_tables_trust": false
  }
}
```

*(For D7a attempted-and-still-rejected, see Receipt D5a-2 above: `extra_resolutions: [200, 400], extra_resolution_tokens: 0`.)*

---

## 6. Unknown Counterfactuals & Wave 5 Gating Conclusions

1. **Do NOT treat 0-count lanes (`D0`, `D1`, `D2`, `D3`, `D5b`, `D5c`) as proven dead from this corpus.** Every zero count in those 6 lanes reflects the Rorqual cluster's single-rung local vLLM configuration (`qwen($0)`, no paid Gemini rung, `table_judge_ladder=False`, `dual_pass_tables=False`). Their real-world impact under cloud/paid or table-judge-ladder configs remains **unknown**.
2. **`D0` (default-off inline crop lane) had `0` observed firings, and its Stage-2 replacement coverage is UNKNOWN.** Zero production runs under `/Volumes/Main/Library/Databases/socr/runs/` enabled `--dual-pass-tables`, `--auto-patch-tables`, or `--ocria-table-crops`. Offline Stage-2 activity spans two distinct populations that must be reported separately:
   - `socr-refinalize-tables`: `6,035` pages across `1,014` docs (table-targeted two-reader recovery).
   - `socr-refinalize-ncfail`: `1,105` pages across `408` docs (full-page native text-coverage recovery under `src/socr/refinalize/ncfail.py`, which handles prose and can accept table-free readings — it does **not** establish equivalent coverage of the inline table-crop lane).
   - Consequently, **D0 replacement coverage is unknown pending a matched comparison** on identical inputs, and any Wave 5 removal still requires checking non-default callers/scripts and preserving shared helpers (`normalize_html_table_for_comparison`, `has_unclosed_markup`).
3. **`D1` (`#1361`) had `0` actual eligible pages in these runs; Wave 5 requires a `table_judge_ladder`-enabled paired A/B over rechecked candidates.** `_paid_reading_after_table_withhold` (`src/socr/pipeline/orchestrator.py:8768–8786`) gates on `table_judge_ladder=True`, `strict_local=False`, AND a per-page paid rung in `ladder`; enabling Gemini alone leaves D1 unreachable while `table_judge_ladder` is off. The `507` post-`#1361` free-reader `row_binding_contradiction` withheld pages (`506` in `fed-p2k`, `1` in `fed-backfill2`; `54` later recovered by `socr-refinalize-tables`) provide a **candidate sample**, not measured eligibility. Wave 5 should run a paired comparison with `table_judge_ladder=True` (and `strict_local=False` + per-page paid rung) in **both** arms, varying only paid-after-withhold, and recheck every candidate page for trigger reachability under the active ladder before attributing outcomes.
4. **Protected rulings (`D4`, `D5a`, `D6`) are empirically load-bearing in Stage-1:** `D4` rescued `172` Stage-1 born-digital tables (`184` distinct pages overall), `D5a` shipped `285` marked scanned tables (`302` distinct pages overall; `0` touched by Stage-2), and `D6` repaired `1,423` dropped points/signs across `281` pages (`267` shipped Stage-1 intact). Keep all three untouched unless the owner re-opens those rulings.
5. **`D7a` (`widen_scanned_evidence`) recorded low conditional Stage-1 acceptance yields across a large lower-bound attempt volume:** across **≥7,625** attempted page-runs (lower bound: pages with ≥1 recorded extra-resolution read; all-blank/timed-out/failed passes leave no receipt per `source_evidence.py:1408–1412` and `agentic.py:1585–1594`), conditional on a recorded read the witness clear rate was `466 / 7,625` (`6.11%`) and the Stage-1 `accepted_output` yield was `153 / 7,625` (`2.01%`; `80` out of `tables_trust`, `73` still in `tables_trust`), while `100` of the `466` cleared pages were subsequently overwritten by Stage-2 (`95` `refinalized_tables`, `5` `refinalized_ncfail`). Wall-clock runtime and compute overhead across lanes were not measured in this census, and counterfactual Stage-2 recovery on the `153` non-refinalized pages remains **unknown**; any Wave 5 decision on D7a should weigh those `153` Stage-1 pages against direct timing/ablation measurements rather than census counts alone.
