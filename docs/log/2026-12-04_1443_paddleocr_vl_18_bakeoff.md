# #1443: PaddleOCR-VL-1.8 (2-stage) vs Gemini 4 bake-off on unresolved 1990–1995 FOMC withheld tables

Date: 2026-12-04. Branch `feat/refinalize-paddleocr-reader` (PR #1443).

## Goal

Measure whether adding `PaddlePaddle/PaddleOCR-VL-1.8` (0.9B, Apache 2.0, NaViT vision encoder +
ERNIE-4.5-0.3B decoder) as a third free local vision reader in `socr-refinalize-tables` recovers
withheld FOMC table pages that `OCRia-1` (Qwen 3.5 base) + `LightOnOCR-2-1B` (Pixtral/Mistral3
base) could not agree on, and compare direct vs 2-stage (`PP-DocLayoutV4`) inference and paid
frontier readers (`gemini-4-hydrogen`, `gemini-4-neon`).

## Sample (50 unresolved `p90-01` withheld table pages)

Deterministic 50-page sample drawn from the unresolved withheld-table tail of finished chunk
`2026-12-03_fed-p90/p90-01` (after Stage-2 `OCRia-1` + `LightOnOCR-2` left them unresolved),
spanning 18 1990–1995 FOMC Greenbooks/Bluebooks/Supplements (`bucket="withheld"`):

- 46 pages carry dense historical financial/economic tables.
- 4 pages are pure multi-panel charts that Stage 1 had misrouted as withheld tables (both
  `PP-DocLayoutV4` and `gemini-4-neon` independently emit 0 tables on all 4):
  - `fed-meetings-1994-1994-12-1994-12-20-greenbook-part2` p32
  - `fed-meetings-1992-1992-10-1992-10-06-greenbook-part2` p10, p35
  - `fed-meetings-1992-1992-05-1992-05-19-greenbook-part2` p23

Full 50-page `(doc, page)` list:

1. `fed-meetings-1992-1992-05-1992-05-19-bluebook` p22
2. `fed-meetings-1991-1991-07-1991-07-03-greenbook-part1` p18, p23, p38
3. `fed-meetings-1994-1994-12-1994-12-20-greenbook-part2` p9, p19, p32, p46, p62, p95
4. `fed-meetings-1990-1990-11-1990-11-13-greenbook-supplement` p6
5. `fed-meetings-1990-1990-07-1990-07-03-bluebook` p40
6. `fed-meetings-1992-1992-03-1992-03-31-greenbook-part2` p11, p33, p49, p68, p95
7. `fed-meetings-1992-1992-12-1992-12-22-greenbook-part2` p21, p41, p61, p72, p93
8. `fed-meetings-1994-1994-05-1994-05-17-greenbook-part1` p18, p38
9. `fed-meetings-1992-1992-02-1992-02-05-greenbook-part1` p23, p33
10. `fed-meetings-1992-1992-10-1992-10-06-greenbook-part2` p10, p21, p35, p49, p64, p88
11. `fed-meetings-1993-1993-09-1993-09-21-greenbook-part1` p21, p39
12. `fed-meetings-1992-1992-05-1992-05-19-greenbook-part2` p10, p23, p39, p56, p68, p78
13. `fed-meetings-1993-1993-02-1993-02-03-bluebook` p36
14. `fed-meetings-1995-1995-09-1995-09-26-greenbook-part1` p22, p33, p46
15. `fed-meetings-1990-1990-10-1990-10-02-greenbook-part1` p17
16. `fed-meetings-1992-1992-11-1992-11-17-greenbook-part1` p9, p26, p44
17. `fed-meetings-1993-1993-07-1993-07-07-greenbook-supplement` p15
18. `fed-meetings-1995-1995-05-1995-05-23-greenbook-supplement` p15

## Reader configurations

### Local baselines (`out_ocria/`, `out_lighton/`)
- Existing Stage-2 readings on 300 DPI PNGs: `llamaindex/OCRia-1` (0/50 truncated) and
  `lightonai/LightOnOCR-2-1B` (1/50 truncated, `p00009` of `1992-11-17-greenbook-part1`).

### PaddleOCR-VL-1.8 (HPC 1× H200, `vllm 0.34.0`)
- Model snapshot: `PaddlePaddle/PaddleOCR-VL-1.8` (`ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f`).
- Layout snapshot: `PaddlePaddle/PP-DocLayoutV4_safetensors`
  (`129c3f7aa406953441d56d443ac6883733d69f24`).
- vLLM flags: `--trust-remote-code --enforce-eager --max-num-batched-tokens 16384
  --no-enable-prefix-caching --mm-processor-cache-gb 0`, `temperature=0.0`, `max_tokens=16384`.
- **Direct mode (`out_paddle_direct/`)**: full-page PNG (`max_pixels=1280*28*28`) with prompt
  `Table Recognition:`, converting OTSL (`<fcel>/<ecel>/<lcel>/<ucel>/<xcel>/<nl>`) to HTML.
- **2-stage mode (`out_paddle_2stage/`)**: `PP-DocLayoutV4_safetensors` object detection
  (`threshold=0.35`, `4px` crop pad, skipping `{image, chart, seal, header_image, footer_image,
  figure}`), routing table crops to `Table Recognition:` (OTSL -> HTML), formula crops to
  `Formula Recognition:`, and prose/title/header/footer/footnote crops to `OCR:`, wrapping
  header/footer/page_number blocks in `<page_header>` / `<page_footer>` / `<page_number>` tags.
  Total Pass-2 wall time for all 50 pages on 1× H200: `109.5s` (0/50 truncations).

### Frontier Gemini 4 (`out_gemini_4_hydrogen_low/`, `out_gemini_4_neon_low/`)
- Prompt: `socr.engines.ocria.OCRIA_TABLE_NO_CHART_PROMPT`, `temperature=0.0`,
  `thinkingConfig={"thinkingLevel": "LOW"}`, `maxOutputTokens=24576`.
- Note: default thinking with `maxOutputTokens=16384` truncated 2/50 Hydrogen and 8/50 Neon pages
  (`finishReason=MAX_TOKENS`). Switching to `thinkingLevel=LOW` + `maxOutputTokens=24576` yielded
  0/50 truncations on both models.
- Exact 50-page token totals:
  - `gemini-4-hydrogen`: `67,241` prompt + `113,973` output + `141,657` thought tokens.
  - `gemini-4-neon`: `67,241` prompt + `113,114` output + `197,127` thought tokens.

### Reading JSON schema
Every reader wrote `socr-refinalize-tables`-compatible JSON files (`<doc>__p<NNNNN>.json`) with:
`doc`, `page`, `input_checksum`, `model`, `finish_reason`, `text`.

## Measured recovery through `verify_page_from_readings` (all gates active)

Evaluated through the actual `socr.refinalize.tables.verify_page_from_readings` + `_rebuild_page`
pipeline (strict `_valid_reading`, family independence, bidirectional `compare_readings`,
two-way `_corroborates_non_table_content` prose gate, and dissenting-reader detection):

| Reader bundle | Recovered (of 46 table pp) | Unanimous | With dissenting reader (`warning`) | Tier breakdown |
| --- | ---: | ---: | ---: | --- |
| Local + Paddle direct (`$0`) | **0 / 46** (0%) | 0 | 0 | 8 `<lcel>` truncations; 5 table matches all rejected by prose gate (no non-table prose) |
| Local + Paddle 2-stage (`$0`) | **11 / 46** (24%) | 1 | 10 | `2a`: 8, `2b`: 3 |
| Local + Gemini 4 Hydrogen (no Paddle) | **18 / 46** (39%) | 1 | 17 | `5a`: 14, `5b`: 4 |
| Local + Paddle 2-stage + Gemini 4 Hydrogen | **26 / 46** (57%) | 1 | 25 | `2a`: 8, `2b`: 3, `5a`: 8, `5b`: 3, `5d`: 4 |
| Local + Gemini 4 Neon (no Paddle) | **24 / 46** (52%) | 2 | 22 | `5a`: 19, `5b`: 5 |
| Local + Paddle 2-stage + Gemini 4 Neon | **31 / 46** (67%) | 1 | 30 | `2a`: 8, `2b`: 3, `5a`: 12, `5b`: 4, `5d`: 4 |

Key takeaways:
1. **2-stage layout is mandatory for PaddleOCR-VL-1.8.** Direct full-page `Table Recognition:`
   both looped into `<lcel>` truncation (8/50) and dropped non-table headings/footnotes (failing
   the prose gate on all 5 table agreements). 2-stage `PP-DocLayoutV4` eliminated every
   truncation and recovered `11/46` (`24%`) at `$0`, plus `+4` frontier recoveries via
   `5d_gemini_paddleocr_agree`.
2. **Ship the single-pass full-page partner body, not PaddleOCR's crop assembly.** Overlapping
   `PP-DocLayoutV4` boxes can duplicate adjacent footnote lines; shipping `ocria`, `lighton`,
   `qwen3vl`, or `gemini` avoids duplicated footnotes while using PaddleOCR strictly as the
   independent consensus witness.

## Dissent audit on the 11 Tier-2 (`2a`/`2b`) recoveries

Checking all 11 Tier-2 recoveries against `gemini-4-neon` (and visually inspecting the 300 DPI PNG
on every disagreement):

| Page | Tier | Local dissenters | `gemini-4-neon` agreement |
| --- | --- | --- | --- |
| `1992-11-17-greenbook-part1__p00009` | `2a` | none (`lighton` truncated) | **AGREE (0 diffs)** |
| `1992-03-31-greenbook-part2__p00011` | `2a` | `lighton` (96 diffs) | **AGREE (0 diffs)** |
| `1994-05-17-greenbook-part1__p00018` | `2a` | `lighton` (184 diffs) | **AGREE (0 diffs)** |
| `1994-05-17-greenbook-part1__p00038` | `2a` | `lighton` (14 diffs) | **AGREE (0 diffs)** |
| `1992-02-05-greenbook-part1__p00033` | `2a` | `lighton` (6 diffs) | **AGREE (0 diffs)** |
| `1993-09-21-greenbook-part1__p00039` | `2a` | `lighton` (4 diffs) | **AGREE (0 diffs)** |
| `1992-11-17-greenbook-part1__p00044` | `2a` | `lighton` (4 diffs) | **AGREE (0 diffs)** |
| `1994-12-20-greenbook-part2__p00062` | `2b` | `ocria` (78 diffs) | **AGREE (0 diffs)** |
| `1992-10-06-greenbook-part2__p00064` | `2b` | `ocria` (506 diffs) | **AGREE (0 diffs)** |
| `1995-09-26-greenbook-part1__p00033` | `2b` | `ocria` (4 diffs) | **AGREE (0 diffs)** |
| `1995-05-23-greenbook-supplement__p00015` | `2a` | `lighton` (104 diffs) | **DISAGREE (22 diffs)** |

- **10 / 11 (91%)** matched `gemini-4-neon` with zero numeric differences across every table cell.
- **1 / 11 (`1995-05-23-greenbook-supplement__p00015`)** exposed a genuine correlated small-VLM
  error verified directly on the 300 DPI PNG across all 10 cells of the `Volume (mbd)` row
  (1994 Nov–1995 Mar, 1994 Qtr-1–Qtr-4, 1995 Qtr-1):
  - Printed on PNG and read by `gemini-4-neon`: `9.399, 8.700, 8.310, 8.567, 9.333, 8.918, 9.531, 10.113, 8.939, 8.736`
  - Read by `OCRia-1` and `PaddleOCR-VL-1.8`: `9,399, 8,700, 8,310, 8,567, 9,333, 8,918, 9,531, 10,113, 8,939, 8,736`
  - Read by `LightOnOCR-2-1B`: `9,399, 8,700, 8,310, 8,356, 8,356, 8,918, 9,531, 8,939, 8,736` (missed `10.113` and misread decimal points as thousands commas)

### Design consequence implemented in PR #1443

Because 2-of-3 agreement is valuable (`10/11` exact) yet carries real non-zero correlated-error
risk (`1/11` 1,000× decimal-vs-comma error), `socr-refinalize-tables` NEVER restamps a split
2-of-3 recovery as clean `success`, and fails closed completely on contested 2-vs-2 splits:

1. `_find_dissenting_readers` checks every other valid loaded reader (and an existing vision
   reading when replacing it), plus clean readers that dropped below `min_tables` tables.
2. If the dissenting readers themselves contain an independent bidirectionally agreeing pair
   (a contested 2-vs-2 split), verification fails closed (`unresolved`) so tier order never
   ships and locks one side against an equally independent competing pair.
3. On non-contested dissent (2-vs-1, 2-vs-1-vs-1, or a clean table-shortfall reader), the
   recovered table ships (replacing the withheld marker) as `status="warning"`,
   `audit_passed=False`, `failure_mode="numbers_disagree_with_second_reader"` (or
   `"second_reader_unusable"` when every dissent is `UNKNOWN`), with a canonical
   `> [page N unchecked: second_reader_numbers=...]` mark, the preserved `failed_table_pN.png`
   reference, structured `dissenting_readers` metadata on `table_two_reader_verified` and
   `refinalized_tables.json`, and prior table distrust kept live in `tables_trust.json`
   (`build_tables_trust` skips resolution whenever `data["dissenting_readers"]` is non-empty).
4. On `1995-05-23-greenbook-supplement__p00015`, this surfaces `lighton` as dissenting at `$0`
   (and both `gemini` and `lighton` when Gemini is loaded), preventing silent citation corruption
   at every output layer (page markdown, sidecar, `tables_trust.json`, `metadata.json`, CLI).
