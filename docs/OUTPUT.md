# socr output reference

This page explains what socr writes and how to tell whether a page can be trusted.
Every table names the file that defines it. If the code and this page disagree, the
code is right; fix this page.

## 1. What is on disk

One run writes one folder per input document: `<output>/<stem>/`. If the input sits
in a subfolder, the folder structure is mirrored (`<output>/<sub/dir>/<stem>/`). A
non-PDF input uses `<stem>_<ext>` so it cannot collide with a PDF of the same name
(`doc_dir_for` in the `ocr_output_contract` package).

```
<output>/
├── metadata.json              # root index: one entry per document (status, checksum, fingerprint)
└── <stem>/
    ├── <stem>.md              # final text, stitched from pages/
    ├── metadata.json          # this document: status, model, pages, error note
    ├── pages/
    │   ├── 00001.md           # body text of page 1, no "## Page" header
    │   ├── 00001.json         # page sidecar: status, failure_mode, provenance, resume ledger
    │   ├── 00001.judge-calls   # only when a model judged the page: every judge call, reply included
    │   └── ...
    ├── manifest.json          # per-page fingerprints and blob pointers, used by `socr replay`
    ├── cache/                 # content-addressed blobs the manifest points to
    │   └── ab/abcdef....json
    ├── audit_log.json         # every notable event of the run
    ├── tables_trust.json      # pages whose tables should not be trusted
    ├── figures/               # PNGs the text links to
    └── equations/             # equation crop PNGs
```

| Path | Purpose | Written by |
| --- | --- | --- |
| `<stem>.md` | The document text. Byte-identical to the stitched `pages/` fragments. | `_phase_assemble` |
| `metadata.json` (document) | Document status (`completed` / `partial` / `failed`), model, page count, run fingerprint, an `error` note that names the document-level debts, a `tables` block of readable-table counts (section 2), and `ran_without` (see below). | `_write_metadata` |
| `metadata.json` (root) | Index over all documents in the run. The resume gate reads it. | `RootIndex.record` |
| `pages/NNNNN.md` | One page body, five-digit page number. Written as soon as the page finishes. | `_flush_page_fragment` |
| `pages/NNNNN.json` | Page sidecar. Section 2 says which fields to read. | `_flush_page_sidecar` |
| `pages/NNNNN.judge-calls` | A JSON list of every page-judge call made for the page, in order (#1251): Always: `page`, `outcome` (`verdict`, `timeout`, `error`, `deadline_exceeded`), `judge_model`, `judge_backend`, `prompt_sha256`, `reading_sha256`. Conditional: `reply` and `reply_chars` (the full reply as the backend returned it) on a `verdict`, and on an `error` whose reply was returned but did not parse; `parsed` on a `verdict` only; `error: {type, message}` on a `timeout` or `error` (never on `deadline_exceeded`, which is identified by its outcome alone and records our own deadline: a worker that answers after it is not recorded). A terminal resume keeps the file unchanged; a retry or re-judge seeds the list from the first run's calls and appends to it; a fresh re-run (no resume) removes the stale file and writes the new run's calls. The sidecar keeps `judge_calls: {path, sha256, count}`, plus `unavailable` when the file could not be read back (kept, never deleted) or `prior_unavailable` when new calls followed an unreadable history (its `kept_as` is the moved-aside file, `NNNNN.judge-calls.unrestored`, or the next free `.unrestored.N`; `null` when there was no file to move). It is a record, not a sidecar: readers of `pages/*.json` skip names ending `.judge-calls` (`core/page_files.py`), it is not part of the run fingerprint, and a resume keeps it unchanged. | `_write_page_judge_calls` |
| `manifest.json` | Frozen record of which output won each page, with fingerprint, journal of attempts, disposition and asset hashes. Written when the run is agentic (the default) or `write_manifest` is set, and only if the document produced text. | `_write_manifest`, `Manifest` in `core/manifest.py` |
| `cache/` | Blob store: the winning `PageOutput` of each page, named by the SHA-256 of its content, sharded by the first two hex characters. Replay reads these and never calls an engine. | `BlobStore` in `core/cache.py` |
| `audit_log.json` | `{pdf_filename, event_count, counts, events[]}`. Each event is `{page_num, kind, engine, detail, data}`. Written only when there is at least one event. Page 0 means a document-level event. | `core/audit_log.py` |
| `tables_trust.json` | Small summary derived from the audit events: which pages carry a table flag and why. Absent means no table is flagged. A clean re-run deletes a stale file. | `core/tables_trust.py` |
| `figures/` | Images the text links to: `figure_N_pageP.png` (embedded figures), `chart_page_N.png` (chart pages shipped as an image), `chart_region_pP_I.png` (chart crops on mixed pages), `failed_table_pN.png` and `shredded_rotated_page_pN.png` (full-page renders that replace content socr would not ship), `uncovered_text_pN_rI.png` (text-like ink with no visible text layer, #1050). | `figures/extractor.py`, `figures/chart_regions.py`, orchestrator |
| `equations/` | Equation crop PNGs: `equation_N_pageP.png` (equation detection) and `corrupt_math_pNNNNN_rNNN.png` (corrupt-equation recovery). A crop stays on disk even when its LaTeX is refused. | `math/detect_equations.py`, `math/recover.py` |

README's earlier tree omitted `manifest.json`, `tables_trust.json`, `cache/` and
`equations/`. They are real outputs.

## 2. Can I trust this page?

Open `pages/NNNNN.json` and read three fields, in this order.

1. `failure_mode`. Anything other than `"none"` means socr has a stated reason to
   doubt the page. Look it up in section 4.
2. `status`. `"success"` or `"warning"` or `"error"`. See section 3. `"missing"`
   means no output exists for the page.
3. `audit_passed`. `false` on a `success` page means the audit rejected the page
   text but nothing better replaced it.

A page is clean only when `status` is `success`, `failure_mode` is `none` and
`audit_passed` is `true`. Those three fields are not the whole answer:

- A page can pass all three and still be listed in `tables_trust.json`, which
  exists because table flags in the audit log were invisible to readers of the
  Markdown.
- Some non-table warnings leave all three fields clean. Unrecovered symbol glyphs
  (audit event `native_unrecovered_symbol_glyphs`, raised in `_agentic_native_page`;
  no code demotes the page for it) and math-font damage (event
  `native_math_font_unrecovered` plus an audit note; `_apply_math_font_unrecovered_guard`
  in `core/manifest.py` never touches `status`) are reported only that way. Also
  read the page's `audit_events` and `audit_notes`.

Then read the details:

| Question | Where to look |
| --- | --- |
| What shipped on this page, and why? | `disposition.ending` and `disposition.primary_reason` in the sidecar (also in `manifest.json`). Endings: `native_prose`, `model_output`, `fail_closed_marker`, `demoted_native`. Defined by `PageEnding` and `PagePrimaryReason` in `core/manifest.py`. |
| What happened during the run? | `audit_events` in the sidecar (this page's events from the run state) or `audit_log.json` (whole document). The log also adds events derived at write time: `escalation`, `recitation_escalation` and `structure_floor_overrode_ladder`, which the sidecar does not carry. Kinds are in section 5. |
| Which tables are in doubt? | `tables_trust.json`: `untrusted_pages`, and per page `reasons`, `details`, `patch_eligible`. `resolved_by_escalation` lists pages whose table was replaced by a measured better one. |
| Which engine and what cost? | `engine`, `provider`, `cost_usd` (the winner), `page_cost_usd` (everything the page spent). |
| Which socr produced it? | `socr_version`, `socr_source_digest`, `run_fingerprint`, `input_checksum`. |
| Was it a final result? | `terminal`. `false` is a mid-run crash-recovery copy. |
| What does the document say overall? | `metadata.json`: `status` and `error`. |
| How many tables can a reader use? | `metadata.json` `tables`: `shipped_text`, `verified_text`, `unverified_text`, `withheld` (definitions below). The CLI prints `tables: N as text (V verified, U unverified), W withheld` once per document; `socr library` copies the block into each `manifest.json` entry and prints the corpus total. |

Other sidecar fields (`native_table_*`, `chart_*`, `d3_floor_png_ref`,
`table_ladder_disposition`, `figure_refs`, `winning_output`, `text_coverage`) are the page decision
flags the resume gate restores. They are listed in `_flush_page_sidecar`.
`text_coverage` is `passed` / `flagged` / `unknown` for every page the check
analyses (#1050); empty when the check is off. Only a trusted-native winner
(`native*` / `chart_asset`) is decorated or demoted.

### Tools the run went without (`ran_without` in `metadata.json`)

Before any page, `socr process` and `socr batch` run the preflight (#1080) and stop
when a tool the run's enabled features need is missing. `--allow-missing <check>`
continues anyway. `ran_without` is the list of those allowed misses, e.g.
`["tesseract"]`, written to the per-document `metadata.json`, the document's
root-index entry, `manifest.json`, and named in the end-of-run summary
(`Ran without: ...`); the HPC lane writes it to the `.md` frontmatter. The key is absent, not empty, when nothing was missing, so its
presence means the output was produced without that tool. Check names:
`model-server`, `engine-cli`, `page-judge`, `tesseract`, `maths-readers`, `table-judge`.
Code: `preflight.py`, `_preflight_gate` in `cli.py`, `_write_metadata`.

`maths-readers` (#1063): the corrupt-math recovery and the equation lanes read their
crops through the run's qwen server: Ollama `/api/generate`, or an OpenAI-compatible
`/v1/chat/completions` server (vLLM) at `--qwen-vllm-url` under the served model id
(a pinned `--qwen-model`, else `--qwen-vllm-model`). On such a run the check sends a
1-token generation to that server. `--math-model` / `--clean-equation-model` left at
their default mean "the run's qwen rung"; any other value is refused (check MISSING,
page `model_call_skipped`), never replaced by the served model.

### The unverified-table mark (in the page text)

A table that ships without a check carries one line directly above it, in the page
Markdown, so the doubt is in the text itself: the stitched `<stem>.md`, `pages/NNNNN.md`
and the text `socr library` promotes carry no status.

```
> [table unverified: socr could not check this table against the page; verify it against the page image before citing]
```

- One line per table, then a blank line, then the table. The line is fixed text
  (`UNVERIFIED_TABLE_MARK` in `core/manifest.py`); find it with `^> \[table unverified: `.
  The reason is not in the line; it is in the audit events and `tables_trust.json`.
- Written for every table on a page whose disposition is `table_unverified`: a scanned
  table the evidence gate could not check (#1048) and a table the judge ladder left
  unverified. Not written for a verified table, a page without a table, a contradicted
  table (it is withheld, no table is shipped) or a `table_rejected` table.
- Written once, in `_select_and_finalize_page`, the seam every writer shares, so
  fragments, the final `.md`, the manifest and a resumed run agree. Re-running over text
  that already carries it does not add a second line.
- A scanned table the gate could not check (`verifiable` false: no local evidence, no OCR
  witness, no verifiable tokens in the cells) ships its text, marked, when the ladder ends without a verified reading. The page is `warning`, failure mode `table_unverified`; `audit_passed` on the chosen
  attempt is untouched. A table the evidence contradicts (it was read and the numbers are
  absent) keeps the failed-table marker.

#### The page-level mark (promoted pages)

When the ladder ends with no verified reading and a rejected candidate is shipped (the
unverified and disputed cases above), the whole reading ships, prose included, and no page
judge confirmed it. The page's FIRST line (below the `## Page N` header in the stitched
file) is therefore:

```
> [page unchecked: socr could not confirm this page's table(s) against a second reading; everything below is a model reading of the page image \u2014 check it against the [page image](figures/failed_table_pN.png) before citing]
```

Find it with `^> \[page unchecked: `. The per-table marks stay. They cover every table form
(markdown pipe tables and HTML `<table>`), and they follow the page state
(`unchecked_table_kind`, persisted in the page sidecar), not only the candidate, so a later
replacement of the incumbent cannot ship unmarked. A crop re-judge that passes the
source-evidence check clears the state, the marks and the rejected disposition; a refused
patch keeps them. Pages with only the ladder's `table_unverified` get no page-level line.

#### The unaccepted-output mark (#1129)

When selection keeps non-empty model text with `audit_passed=false` **and** refusal
evidence is present, the page ships a demoted winner (an existing `error` status is
preserved; never plain `success` with `audit_passed` false) and its FIRST line is:

```
> [page unaccepted: socr kept this model reading but the page judge did not accept it (<trimmed reason>); check against the page image before citing]
```

(or the variant that says the judge did not finish, when `judge_outcome` is a typed
timeout, crash, or verifier error).

**Refusal evidence** means `judge_accepted` is `false`, or `judge_accepted` is unset
and `rejection_class` is non-empty. `judge_accepted=true` vetoes a stale
`rejection_class` (for example after a #1048 table promotion). `judge_reason` is
banner text only, not evidence. `audit_passed=false` alone (native demotion, C3
table-unverified on a judge-accepted winner) is not refusal evidence.

**Exclusion:** endings that already ship a fail-closed marker or native-recovery
banner at the top with no model prose above it skip the banner (`NO_TEXT_MARKER`,
`UNVERIFIABLE_TABLE_SCANNED` / native scanned floors, rotated-shred and
invisible-scan stubs, structure-class floors). Every other ending gets the
banner by default when refusal evidence is present.

Find it with `^> \[page unaccepted: `. Written in `_select_and_finalize_page`
(`_apply_unaccepted_output_mark` in `core/manifest.py`), the same seam as the table
marks above. `audit_passed` on the winning output is not flipped.

#### The page-verdict mark (#1145)

**Every page socr did not CHECK carries one visible mark as its first rendered block.**
CHECKED means no check on that page failed or went undecided; a CHECKED page carries
nothing and its bytes are unchanged.

The record is a per-page **verdict** (`core/verdict.py`), written to the page sidecar under
`verdict`:

```json
{"page_num": 11, "clauses": [
  {"check": "equation_fidelity", "result": "FAIL", "scope": "page",
   "reason": "a corrupt equation candidate ships on this page without a verified reading"}
]}
```

`clauses` empty means CHECKED. `check` names what did not pass (`page_judge`,
`source_evidence`, `native_table_verifier`, `native_coverage`, `figure_text`,
`chart_region`, `table_structure`, `native_glyphs`, `equation_fidelity`, `table_label`,
`page_processed`, `reading_dispute`, `unreadable_input`, or `unknown`). `result` is `FAIL` (the check ran and
the page did not pass) or `UNKNOWN` (the check could not decide, or never ran). `scope` is
`page`, `document`, or a region such as `table:2`.

Each clause with no mark already covering it is rendered as one line:

```
> [page 11 unchecked: equation_fidelity=FAIL; scope=page; reason=a corrupt equation candidate ships on this page without a verified reading]
```

Find it with `^> \[page \d+ unchecked: `. Lines are sorted by `(check, scope)`, so the
bytes are stable across runs and across a resume. Written in `_select_and_finalize_page`
(`_apply_verdict_marks` in `core/manifest.py`, step 9f -- after every other guard), so the
page fragments, the final `.md`, the manifest and a resume all see one text.

**Fail-closed.** A WARNING or ERROR page for which no field names a failed check still gets
a clause: `check=unknown; result=UNKNOWN`, whose reason says socr did not confirm the page
and did not record why. So a page cannot reach a reader unmarked merely because socr failed
to name its own reason.

**Coverage.** A mark already at the top suppresses only the clauses it actually states,
about the region it is about:

| mark already at the top | covers |
| --- | --- |
| `> [page unaccepted: …]` (#1129) | `page_judge` |
| `> [page unchecked: …]`, `> [table unverified: …]`, `> [table disputed: …]`, `[page N: flagged table kept — …]`, `[page N: unverified scan — …]` | the four table checks, for that table |
| `[page N failed: …]` where the body IS the marker (plus at most an image) | every check |
| `[page N failed: …]` where the page also ships prose | the four table checks only |

A clause whose `scope` names a REGION is never suppressed: no legacy mark carries a region
ordinal, so a withheld Table 1's marker must not be read as vouching for a rendered,
corrupted Table 2. A line is never put ABOVE a `[page N failed: …]` marker body:
`is_page_failed_marker` reads the FIRST line, so prepending there would stop the page
reading as a marker to the disposition classifier, the scanned-figure guard and the resume
gate.

**Resume.** A terminal page is skipped only if its sidecar carries a `verdict` that parses;
a sidecar written before #1145 has none, so the page is re-OCR'd rather than shipped
unmarked for ever. A verdict is never synthesised for an old sidecar. A page that IS
restored takes the verdict its original run published, never a recomputed one: some clause
inputs (`table_label_unverified`) are not serialized, and recomputing would let a page come
back from a resume looking cleaner than it left.

#### The disputed-table mark

A scanned table that the source-evidence check CHECKED and found unsupported (its numbers
or labels are absent from the Tesseract reading) also ships (owner ruling 2026-10-12), with
a stronger line that names EVERY disputed value (no cap) and links the page image the floor
renders:

```
> [table disputed: a second reading of the page (Tesseract) disagrees with 6 values: 4.52, 72, 4.01, 124, 4.31, 4.76; check them against the page image before citing. [page image](figures/failed_table_p22.png)]
```

Find it with `^> \[table disputed: `. The link is omitted when no image could be rendered.
The page is `warning` with failure mode `table_rejected` (the existing "checked and found
wanting" state, with its own document bucket and CLI line), and the document is not
`success`. Only this check ships disputed tables: ladder rejections and native-verifier
contradictions keep their current handling. Escalation is unchanged: a disputed or unchecked table is rejected at its rung and the router tries the
next rung; a later rung that verifies ships unmarked. Only when the ladder ends with no verified
reading does the page ship the LAST (most escalated) rejected candidate that produced a table, with
its mark, instead of the failed-table marker.

### Readable tables (`tables` in `metadata.json`)

Counts derived from what is already recorded: the shipped text of each page, its
status and failure mode, and the table-distrust index. Nothing is detected anew.
The unit is the markdown pipe-table block (`find_table_blocks`), so a table the
producer fragmented counts once per fragment. Code: `core/table_counts.py`.

| Key | Meaning |
| --- | --- |
| `shipped_text` | Table blocks in the shipped page text, whatever the page status: verified pages, WARNING pages whose text was kept, and ERROR pages that still carry a table block (a regional splice keeps tables beside a withheld one). |
| `verified_text` | The part of `shipped_text` on a `success` page that carries no entry in `tables_trust.json`. |
| `unverified_text` | The part of `shipped_text` on a page whose failure mode is `table_unverified` or that carries a live `table_ladder_unverified` flag. |
| `withheld` | Table regions shipped only as a marker (usually with a page image): one per `[page N failed: unverifiable table ...]` or `[page N failed: invalid table emission ...]` marker. On a prose-recovery page (`[page N: unverified scan ...]`) the markers are per withheld run, not per table, so the page counts as one. |

Not counted: tables flattened to prose (socr does not record them yet, #994) and
chart pages routed to an image asset. `shipped_text - verified_text` includes
rejected and flagged text, not only unverified text. The block is absent when it
could not be derived: absent means not recorded, never zero. Output written before
this block existed has none; `socr library` derives the same counts from the page
sidecars and `tables_trust.json` for such a document.
Derivation from sidecars never returns a confident number from incomplete evidence: an
unreadable page sidecar makes the whole document's counts `null` in `manifest.json`, and an
unreadable `tables_trust.json` makes `verified_text` and `unverified_text` `null`. The
library total sums only documents whose four counts are all known and reports the rest as
`tables_unknown_documents`.

A document can be `partial` or `audit_failed` while most pages are clean. Use the
page sidecars to find which pages carry the debt.

## 3. Statuses

### Page status

Defined by `PageStatus` in `core/result.py`. The sidecar `status` mirrors the
winning output's status.

| Value | What it means for a reader |
| --- | --- |
| `success` | The page produced text. Not proof it is right: check `failure_mode` and `audit_passed`. |
| `warning` | The page shipped with a flag. The text is kept, but it is not clean. Read `failure_mode`. |
| `error` | The page failed. It usually ships a failure marker, but surviving native prose can ship beside the marker (`core/manifest.py`, no-output ending). Read the text, not just the status. |
| `pending` | Default value of a page output that has no outcome yet. |
| `skipped` | Defined but not set anywhere in `src/socr` at the time of writing. |
| `missing` | Sidecar-only value: no winning output exists for the page. |

### Document status

Defined by `DocumentStatus` in `core/result.py`. The orchestrator decides it in
`_phase_assemble`.

| Value | What it means for a reader | `metadata.json` status |
| --- | --- | --- |
| `success` | Text exists and no page or document bucket carries a debt. | `completed` |
| `audit_failed` | Text exists but at least one page or document-level debt remains (disputed table value, unverified label, rejected or unverified table, withheld table, text grid rejected, lost or unplaced chart region, orphaned equation crop, fabricated image link, and others). "Completed with warnings, output written." | `partial` |
| `error` | No usable text. | `failed` |
| `skipped` | The resume gate found the document already processed and did nothing. | n/a |
| `pending` | Initial value; not a final state. | n/a |

The mapping to `metadata.json` is in `_write_metadata`. The `error` string in
`metadata.json` carries the document-level notes, so a reader can see the debt
without opening `audit_log.json`.

## 4. Failure modes

Defined by `FailureMode` in `src/socr/core/result.py` (34 members). The sidecar
carries the value as `failure_mode`. "Ships" below describes what the reader gets
in the Markdown.

### Engine and audit failures

| Value | What happened | What the reader should do |
| --- | --- | --- |
| `none` | No failure recorded. | Nothing from this field. |
| `timeout` | An engine timed out and produced no text. | Re-run the page. If it is the final state, the page has no content. |
| `cli_error` | An engine subprocess failed. | Re-run; read `winning_output.error` in the sidecar. |
| `empty_output` | An engine returned no text. | Treat the page as empty unless another engine's text shipped. |
| `api_error` | A provider API call failed. | Re-run later. |
| `model_unavailable` | The needed model or engine was not reachable. | Start the model or fix the provider, then re-run. |
| `audit_failed` | The text audit rejected the output. | Read `audit_notes` in `winning_output`. |
| `hallucination` | The output had content its evidence did not support: a table whose numbers a witness did not find on the page, or image links with no source. For image links, the links are removed, the cleaned text ships, and the page is marked `error` with this mode. | Do not use the flagged numbers. Check the page against the PDF. |
| `refusal` | The model refused the input. | Another engine should have taken over; if none did, the page is empty. |
| `recitation` | Gemini's recitation filter blocked verbatim output. | Another engine should have taken over. Check `audit_log.json` for a `recitation_escalation`. |
| `garbage` | Output had a high share of non-text characters. | Do not use the text. |
| `low_word_count` | Too few words for the page. | Check whether the page is really sparse. |
| `truncated` | Output stopped early. | The text is incomplete. |
| `unreadable_input` | A page could not be loaded. No engine ran for that page, which ships an `error` marker. If no page loads, the document is recorded failed and the next run retries it. If other pages produced text, the document is `audit_failed` (`partial` in `metadata.json`). | Repair or replace the PDF. |

### Native text and table structure

| Value | What happened | What the reader should do |
| --- | --- | --- |
| `native_table_structure_failed` | The native text layer lost the table's grid. | Treat table numbers as unverified. |
| `table_emission_invalid` | The chosen page text still held table syntax that cannot be valid GFM, or its delimiter row disagreed with the grid. For a malformed-markup defect, final validation replaced the page with a failure marker. For a content defect (such as an empty table), the original text or table is kept and the page is demoted to `error` (`_apply_table_emission_guard` in `core/manifest.py`). | Check the page text. The table may be absent (marker) or present but defective (kept). Use the PDF. |
| `native_text_shredded` | A rotated page whose native text came back as one glyph run per line. The fragments are not a reading of the page. | The page ships a marker and an image of the page. Read the image. |
| `native_minus_as_digit` | A sign or symbol in the native layer is unreliable: a minus sign is encoded as the digit `2` (#913), or an undecoded control character sits directly before a number (#990), or the scan for either could not run. A negative number can read as a different or a positive one. The text is kept and ships `warning`. | Check every signed number on the page against the PDF. Audit kind `minus_extracted_as_digit` (the `2` case) or `control_byte_before_digit` (the control-character case) says how many hits. |
| `control_bytes_replaced` | The shipped page text holds control characters (C0 other than tab, newline, CR), each a glyph the layer could not map (often a minus). They ship as U+FFFD under a `control_bytes` mark, so no clean-looking number stands in for a signed one (#1306). | Check the numbers beside each U+FFFD against the PDF. Audit kind `control_bytes_replaced` gives the count by code point. |
| `native_invisible_text_scan` | The page is a scan whose invisible baked-in OCR text layer (render mode 3 over a page-sized raster) is what ships, or the scan for that failed. The text is kept and ships `warning`. Added in #961. | The text is an old OCR layer that nothing verified. Check the page against the PDF. Audit kind `invisible_text_scan` has `data.error`: true means the scan failed, not that the layer was found. |
| `invisible_scan_unread` | A scan whose native text is an invisible baked-in OCR layer (known unreliable: one letter per line, stray axis ticks) and whose model ladder ran but accepted no reading (#1027). Neither the layer nor the rejected reading ships. The page ships `warning` with a marker, `audit_passed` false. The marker points at an image of the page only when one was written (it needs `--save-figures` and a successful render); otherwise it reads "not transcribed, see PDF page N". The document is never `success`. | Read the image, or the PDF page when no image was written. A re-run re-OCRs the page. Per-rung detail is in the page sidecar `attempts_summary`. |
| `native_garbled_math` | The native text layer garbled the page's mathematics: private-use glyphs, math-alphanumeric codepoints, letters of a script the corpus is not written in (`MISDECODED_MATH_SCRIPTS` in `born_digital.py`: Syriac, Tamil and 21 others), or a span in a math font the region lane does not list (`_MATH_FAMILY_FONT_RE`, matched at the start of the font name after any subset prefix: MathTime (MTMI, MTSY, MTSYN, MTEX, RMTMI and bold forms), MathematicalPi, UniMath, MnSymbol, Universal-GreekwithMath (e.g. Universal-GreekwithMathPi), Libertine/Libertinus ... Math, EuclidMath, XCharterMath, Fourier-Math, MathDesign, "Cambria Math" (with a space), MathTechnical, LucidaMath, AdvMathPack, TeX-math), or the scan for that failed (#960). By default such a page is routed to a whole-page OCR read, and this mode means no read replaced it (no provider, the ladder never ran, or every rung failed). Under `--native-only`, and on the chart-asset lane, the page is not routed: its native text ships with this mode directly. In every case the native text is kept and ships `warning`. Added in #960. | Equations, symbols and sub/superscripts on the page are unreliable. Check them against the PDF. Audit kind `garbled_math_native` lists which signals fired; `data.error` true means the scan failed. |
| `table_not_reconstructed` | A page has a `Table N` caption line and table structure (at least three horizontal rules of one width, recurring numeric columns, or the label-and-value shape), but table detection found no table. Native extraction flattened the grid to prose. The text is kept unchanged and ships `warning`; nothing is re-routed (#994). The document is not `success`. | Treat table numbers as unverified and read the table from the PDF. About one in five fires is a false positive (a figure page or a prose page that starts a line with `Table N`). |
| `figure_words_unread` | A raster figure on a chart-asset page has no native word inside its box, so any words in its pixels are unread (#1053). The page keeps its exact native prose and ships `warning`; the document is not `success`. On a declined overlapping-box plan the page falls back to the whole-page PNG and this flag is kept — it must never become `success` by falling back. When the crop route is accepted, only the crop is a candidate for a later read, never the page. Under-flagging: one native word whose centre lies inside the box (a logo word, one axis label) marks that figure read and clears this flag, even if the rest of the figure's text lives only in pixels. | Read the words in the figure image yourself; the page prose is exact. A photograph with no text also fires. A figure that contains one native word is not flagged. |
| `text_ink_unread` | A trusted-native page has text-like ink with no visible text layer over it (#1050): vector-outlined figure labels, inserts, the class #1053 never sees (`plan_figure_page` was None on the seats' hits). Native prose is kept unchanged and ships `warning`; each uncovered region is saved as `figures/uncovered_text_pN_rI.png` and linked from a short mark `[page N: uncovered text — see image]`. **Step 2 (#1050, 2026-10-14)** then reads each region's crop with the local vision model (`--no-recover-uncovered-text` turns it off, and then the page is byte-identical to step 1). Regions inside one figure are read ONCE, as a single whole-figure crop, so a chart's labels are never cut into one picture each. **Nothing is verified**: every reading ships under the same mark — `> Text in figure (OCR, not verified): …` beneath the figure's picture, or `> Text drawn as shapes (OCR, not verified): …` in the prose at its reading-order position for text that is not in a figure (a framed box, an insert). EVERY recovered region keeps its picture, so the words can always be settled against the image; a region with no reading keeps the step 1 picture and mark alone. The page stays `warning`: a model reading never promotes a page to `success`. Repeated ink is flagged like any other uncovered text, so a logo that repeats across pages ships a warning. Both this check and #1053 can apply on the same page (including inside a figure crop); `figure_words_unread` wins only as the failure mode. | Read the linked region image; the page prose is exact. An `(OCR, not verified)` block is a model reading of the crop, never native text and never checked — verify it against the picture beside it before citing it. |
| `text_coverage_unknown` | The #1050 ink-vs-layer check could not run or decide (render or analysis failed). Target 4 fail-closed: the page does not ship `success`. Step 1 does not call a model; whole-page escalation is step 2. Native prose is kept and ships `warning`. | The page was not checked. Re-run, or read the PDF. |

### Table judging and fail-closed floors

| Value | What happened | What the reader should do |
| --- | --- | --- |
| `reading_uncorroborated` | A model reading the page judge accepted, and no independent check confirmed it (#1251). The judge is a model call on the same page, so its acceptance is not a check. The page stays SUCCESS only when the words check passed at page scope, the numbers check passed (or has no numbers to check) and no check found anything, all on the shipped text. Ships under a `page_judge=UNKNOWN` mark; the text is untouched. A resume restores it instead of re-reading it. | Verify the page against the image before citing. |
| `paid_reading_after_dispute` | The shipped reading came from a paid reader called after the image check disputed an earlier reader's table (#1346). It ships marked even when it passes every check: the checks compare it with a witness that was already wrong about this page, so which reading is right was not independently confirmed. Ships under a `reading_dispute=UNKNOWN` mark added beside the page's other marks (it never replaces one, and the recorded mode is the other mark's when there is one); the text is untouched; the sidecar's `winning_output.paid_after_witness_dispute` is `true`. Never applied to an ERROR page (there the paid reading did not ship). A resume restores it instead of paying the reader again. Also written when the paid reader was called after the TABLE CHECKS withheld a free reading's table (#1361): the same clause and mode, with the reason `an earlier reading of this page's table was withheld by the table checks; ...`, and the sidecar's `winning_output.paid_after_table_withhold` is `true` instead. When the reading omits a table the earlier reading showed (#1359), the mark's reason says so and the sidecar's `winning_output.paid_reading_omits_disputed_table` is `true`. | Verify the page against the image before citing. |
| `model_output_flagged` | A model produced the page, no ladder rung accepted it, and the native table carries a distrust flag. The model output ships, flagged. | Verify table numbers. |
| `model_table_over_failed_floor` | The native table failed its geometry check and a model attempt authored a grid. The model's grid ships instead of the failed-table marker. A stronger warning than `model_output_flagged`. | Verify the whole table against the PDF. |
| `table_rejected` | The table judge ladder ran out of rungs on a corroborated FAIL. The table text ships, demoted under a warning. | Do not quote its numbers without checking. |
| `table_unverified` | The table could not be checked: every ladder rung failed to give a verdict (timeout, transport, missing binary, unparseable), or the scanned-table evidence gate had no usable evidence (#1048). Nothing said the table is wrong, and nothing confirmed it. The bytes are kept, with the unverified-table mark above each table. The audit event `table_ladder_unverified` has `cause` and `latched` in `data`. | Re-run when the judge is available; otherwise verify by hand. |
| `table_withheld` | Readers rejected the table and a blind transcription of the flagged cells read different tokens. The table bytes are not shipped. A fail-closed marker and a page image replace the table region. Prose outside the region survives. | Read the table from the image or the PDF. |
| `header_binding_unverified` | The table shipped because its rows match the native rows. Which header belongs to which column was never checked. | Check column headers. |
| `no_witness_backend` | A scanned table failed the source-evidence gate because the host has no classical OCR backend (for example tesseract). Nothing read the pixels, so there is no evidence about the table either way. The router escalates to the next rung; if no rung verifies the table, it ships marked unverified (#1048), as `table_unverified`. | Install the OCR backend and re-run. Do not read this as a model fabrication. |
| `page_judge_timeout` | The page judge timed out on the page's only grid candidate. Nothing rejected it and nothing confirmed it. The page fails closed. | Re-run when the judge is available. |
| `judge_timeout_ladder_accepted` | The page judge timed out but the table ladder accepted every table, with a stored credential bound to these exact bytes. The page ships demoted. The tables passed; the surrounding prose was not verified. | Tables are supported. Read the prose with normal care. |
| `row_shape_not_reconcilable_text_table` | The only grid candidate is a text table (prose cells, a few numbers). Matching a few numeric rows is not evidence for prose cells. The candidate is withheld. | Read the table from the PDF. A completed page-judge acceptance would clear it. |
| `structure_class_ladder_exhausted` | A table page reached selection with no attempt that authored a usable grid. The native grid is dropped. The page ships a whole-page marker and a page image. Status `error`, `audit_passed` false. | Read the table from the image or the PDF. |
| `structure_class_no_model_attempt` | Deprecated. Only old sidecars carry it. New runs use `structure_class_ladder_exhausted`. | Treat as `structure_class_ladder_exhausted`. |
| `chart_grid_contradicted` | A filled chart grid was compared with counts read from the page's own vector geometry and at least one cell disagreed. Both readings are withheld and the page ships demoted. This does not say which reading is wrong. | Read the chart values from the PDF. |

### Table-gate DEFERs are not failure modes

The native ship gate (`src/socr/tables/ship_gate.py`) checks a native grid that
passed the verifier against the PDF's own words. It only DEFERs and never refuses.
A DEFER sends the page to normal model routing and the judges. The DEFER leaves
two traces and no failure mode of its own:

- the audit event `native_ship_gate_deferred`, with the fault predicate names in
  `data.predicates` and the fault details in `data.faults`;
- a plan reason that starts with `ship_gate`.

The page then ends in one of the modes above, depending on what the model route
produced. Rotated pages that pass the verifier get the sibling event
`rotated_native_table_quarantined`. The list of predicates is in the module
docstring and in the `*_faults` functions of `ship_gate.py`. It is not repeated
here, so it cannot drift.

The newest gate additions (#958) are `header_over_empty_column` and a tightening of
`text_in_numeric_column`, both DEFER-only, so they show up as that event and not
as a new failure mode.

## 5. Audit event kinds

Defined at the emit sites listed per group. Kinds are stable strings in
`audit_log.json` (`events[].kind`, `counts`) and in each sidecar's `audit_events`.
Kinds in `TABLE_DISTRUST_KINDS` (`core/tables_trust.py`) feed `tables_trust.json`.
This list is the kinds present at the time of writing; the code is the authority.

### Routing and run control (`pipeline/orchestrator.py`, `core/audit_log.py`)

- `escalation`: an engine attempt failed and a later one took over.
- `recitation_escalation`: same, for a Gemini recitation block.
- `native_fallback`: OCR did not ship a passing result; flagged native text shipped.
- `native_only_table_distrusted`: `--native-only` and the table region is unverifiable; OCR was never tried.
- `page_failed`: the page shipped a failure marker.
- `page_unloadable`: the page could not be loaded and was not processed.
- `partial_save_vlm_timeout`: the local backend wedged; finished pages were saved and the run stopped.
- `local_rung_excluded_after_rescue`: a local rung timed out, a later rung rescued the page, and the local rung is skipped for the rest.
- `judge_degraded_to_heuristic`: the configured page judge was unusable; the heuristic judge ran.
- `qwen_cloud_pin_unavailable`, `qwen_cloud_pin_refused`: a pinned cloud qwen model was unreachable or refused by policy (page 0).
- `resume_ledger_audit_reject`: a stored SUCCESS page had `audit_passed` false and was reprocessed, not reused.

### Native text layer

- `native_encoding_hygiene_suspect`: cosmetic text-layer damage (fused words); content kept.
- `native_unrecovered_symbol_glyphs`: a symbol font had no ToUnicode map and some glyphs have no verified recovery.
- `minus_extracted_as_digit`: minus signs extracted as the digit 2 (`data.hits` is the count). If `data.error` is true, the scan itself failed and the page is treated as affected; the count is not a finding.
- `control_byte_before_digit`: a control character (C0 other than tab, newline, CR) directly before a digit or `.digit` in the native text, where the PDF prints a minus or another symbol (`data.hits` is the count). The page is routed to OCR; under `--native-only` it is retained and ships `warning`. If `data.error` is true, the scan itself failed and the page is treated as affected.
- `control_bytes_replaced` (#1306): control characters (C0 other than tab, newline, CR) of the page's own text layer shipped as U+FFFD, never deleted, because a deleted minus would turn `-0.47` into a clean `0.47`. `data.count` and `data.codes` (by code point). The page ships a `control_bytes` mark and a `warning` status (failure mode `control_bytes_replaced`); the document is not `success`. Applies to every shipped page text whatever its engine, `--native-only` and the native fallback included; a model page whose text carries a control byte gets the same mark.
- `hidden_footnote_stripped` (#1306): the invisible tagged copy of a footnote in the layer (`[Footnote N. ... End footnote N.]`, also `End of footnote` and the unbracketed form) was removed from a native-text page because the PDF does not paint it (the painted glyphs lack its `Footnote N.` frame, so it is hidden text) and the page carries the printed note as a complete line with the same number and the same full text. The surrounding words stay two tokens (one space joins them). One event per wrapper (`data.note`, `data.chars`, `data.printed_copies`, `data.text`). A lone, continued, multi-line or differing note, a wrapper the PDF paints, a page whose painted glyphs could not be read, and any model page keep their wrapper. Repair only: no mark, no demotion.
- `native_minus_as_digit_retained`: the page shipped `native_minus_as_digit`.
- `invisible_text_scan`: the page is a full-page raster carrying invisible text (an old baked-in OCR layer), or the scan failed (`data.error`). The page is routed to OCR unless `--native-only`.
- `native_invisible_text_retained`: no OCR read replaced the invisible layer, so it shipped `native_invisible_text_scan` (`warning`).
- `invisible_scan_unread`: the invisible layer was not shipped because the ladder ran and accepted nothing; the page shipped the marker (plus the page image when one was written) (`invisible_scan_unread`, `warning`). Emitted once per page, instead of `page_failed`.
- `garbled_math_native`: the native text layer garbled the page's mathematics; `data.signals` holds the non-zero counts (`private_use`, `math_alphanumeric`, `misdecoded_script_letters`, `unlisted_math_font_chars`), `data.error` is true if the scan failed. The page is routed to a whole-page OCR read (also off the corrupt-math region lane) unless `--native-only`; on the chart-asset lane under `--native-only` it ships the chart lane's native text with `native_garbled_math`. Recomputed from the PDF every run.
- `native_garbled_math_retained`: no OCR read replaced that text, so it shipped `native_garbled_math` (`warning`).
- `native_math_unrecovered`: math-glyph damage survived into the shipped page.
- `native_math_font_unrecovered`: math-font typesetting that extracts unreliably, not covered by an equation lane.
- `rotated_text_shredded`: rotated page whose native lines are fragments; native text refused.
- `landscape_page_refused`: native table reconstruction refused on a rotated page; prose kept, page routed to OCR.

### Native table checks (`pipeline/agentic.py`, `tables/`)

- `native_table_verifier_exact_pass`, `native_table_exact_pass`: the grid matched the native words.
- `native_table_verifier_warn`, `native_table_verifier_hard_fail`: the verifier found a mismatch.
- `table_region_geometry_hard_fail`: region geometry check failed at analyze time (detection only).
- `table_region_unverifiable`: the same failure acted on: OCR also failed, so a marker and page image shipped.
- `table_structure_failed`: grid-shape or emission defect found.
- `table_header_unverifiable`, `table_header_repair`: header attribution abstained, or a collapsed header was repaired.
- `table_furniture_removed`: a site menu printed on every page, written by the model as a table, was removed from the shipped text (#988).
- `text_grid_rejected`: a lane boundary split a native numeric token; the page is demoted.
- `orphan_word_dropped`: words the rowizer dropped far from every column lane.
- `native_table_cell_repaired`, `native_table_cell_unresolved`: failing cells were re-read and fixed, or the table was not shipped.
- `native_ship_gate_deferred`, `rotated_native_table_quarantined`: see section 4.
- `table_value_drift_unadjudicated`, `value_guard_row_count_warning`: a numeric mismatch was seen but not adjudicated.
- `table_verifier_error`: the verifier raised; the table is rejected fail-closed.
- `table_not_scorable`, `table_unexplained_lanes`: the native table could not be scored, or has lanes with no column.
- `table_row_repetition_truncated`: consecutive duplicate rows were dropped.
- `table_ditto_unresolved`: a ditto mark was kept verbatim, not expanded.
- `possible_table_structure_not_reconstructed`: a borderless label|value shape was seen and not rebuilt. Report only on its own; with a `Table N` caption it also raises `table_not_reconstructed`.
- `table_not_reconstructed`: a caption plus table structure on a page where detection found no table (#994). The page ships `warning` / `table_not_reconstructed`. Recomputed from the PDF every run.
- `table_not_reconstructed_retained`: the document-level mirror, emitted at assemble when the native text of such a page is what shipped.
- `figure_crops`: a figure-crop plan was built (#1053); `data` carries the figure count, the figures with no native word inside, the word count per owner (prose, caption, `figure:N`), and `accepted`. `accepted` false means overlapping boxes declined the crop route: the page keeps the whole-page PNG and the unread flag.
- `figure_words_unread_retained`: the document-level mirror of `figure_words_unread`, emitted at assemble.
- `text_ink_unread`: a trusted-native page has text-like ink with no visible text layer (#1050). Emitted in the page loop when the page is demoted. Sidecar `text_coverage` is `flagged`.
- `uncovered_text_recovered` / `uncovered_text_unread` / `uncovered_text_mask_failed`: one event per uncovered region from #1050 step 2, carrying `region`, `seconds` and whether the region was in a figure. `mask_failed` means the native-text mask could not be built, so the crop was NOT read (reading it unmasked would duplicate the page's own prose). `uncovered_text_reader_stopped` is emitted once per document when a crop read times out: word recovery is off for the rest of that document and the remaining regions ship as pictures — the document is NOT halted. There is no verdict: nothing is confirmed (owner ruling 2026-10-14, after token-containment confirmation was found passing label/value swaps, dash-led numbers and glued tokens). `uncovered_text_budget_exhausted` means the page's crop-read budget ran out and the remaining regions ship as step 1 left them.
- `uncovered_text_in_chart_picture` (#1407): on a page whose chart ships as a whole-page picture (`![Chart page N](…)`, `figure_text=UNKNOWN`), the uncovered regions that lie wholly inside a detected chart region were not cropped, read or listed again: the picture already shows them and the mark already says they were not transcribed. `data` carries `suppressed` (the count), `regions` (their numbers), `kept` and `picture`. The surviving regions keep their original numbers, so `uncovered_text_pN_rI.png` can skip values. The page's status, failure mode and marks are unchanged, and `text_ink_unread.data.in_chart_picture` repeats the count. Drawn text outside every chart region (a page title, a note under a panel) still gets its crop and its reading.
- `text_coverage_unknown`: the #1050 check could not run or decide. Sidecar `text_coverage` is `unknown`.
- `text_ink_unread_retained`, `text_coverage_unknown_retained`: document-level mirrors, emitted at assemble. `metadata.json` lists `text_coverage_pages` when any shipped.
- `blank_page`: the page has no text layer and no ink (#1100). It ships `[socr: blank page]` (house marker, not a failure marker) at `success`, engine `blank`; no model ran. Resume skips it. `metadata.json` lists `blank_pages` when any shipped.
- `blank_page_retained`: the document-level mirror, emitted at assemble.

### Scanned-table evidence (`pipeline/agentic.py`, `tables/source_evidence.py`)

- `source_evidence_table_reject`: the evidence gate failed the table. Since #1048 a table the gate could not check (`data.verifiable` false) is rejected at its rung like a disputed one (`data.verifiable` true, `data.passed` false). The router escalates; if no rung verifies, the last candidate ships marked (unverified or disputed) instead of the failed-table marker. Either a witness read the page and the model's numbers were not there, or no witness backend existed (then `source_evidence_no_witness_backend` is also emitted). Read `data.cause`.
- `source_evidence_no_witness_backend`: no OCR backend, so no witness.
- `source_evidence_table_label_unverified`: numbers are supported, at least one label is not.
- `source_evidence_table_corroborated` (#1355): a paid reading run after a witness dispute passed the check although the witness did not support some of its numeric tokens itself. The witness (a 150 dpi OCR) lost a minus sign or decimal point (`-4.1` read as `41`), and the earlier disputed reading of the page by a different engine carries the same token. `data.tokens` lists the tokens (one per occurrence), `data.corroborated_by` the engine of the earlier reading, `data.engine` the engine of the reading that ships. The page still ships with the `reading_dispute` mark. The sidecar's `winning_output.table_witness_corroboration` holds the same record. Content-label disputes are never corroborated this way, and a free reading never is.
- `source_evidence_table_extra_resolution`: the table passed only because the scanned witness read further resolutions (#1357). The base 150 dpi reading left numeric tokens unsupported; the pixels were read again at the ladder's resolutions (200, 400 dpi) until ONE reading supported every numeric token by itself; readings are never pooled across resolutions. `data.resolutions` lists the dpi that produced a reading, `data.tokens_resolved` the numeric tokens the clearing reading supported that the base had not. Page status and verdict are unchanged. When the extra readings did not clear the table, `source_evidence_table_reject` carries `data.extra_resolutions` and `data.extra_resolution_tokens` instead.

### Re-reads, escalation and judge ladder (`pipeline/orchestrator.py`, `judge/table_verdict.py`)

- `dualpass_patched`, `dualpass_flagged` *(historical, pre-GH-1468 / W5-01)*: a retired Stage-1 inline dual-pass reread changed cells or flagged a disagreement; `dualpass_flagged` remains replayed for pre-W5-01 outputs, while `dualpass_patched` is retained only as historical sidecar data.
- `dualpass_crop_timeout`, `dualpass_crop_failed`, `table_crop_repair_unverifiable` *(historical, pre-GH-1468 / W5-01)*: a retired Stage-1 crop reread did not complete or could not verify; retained in replay/distrust allowlists for pre-W5-01 outputs.
- `table_reread_rejudged` *(historical, pre-GH-1468 / W5-01)*: a retired Stage-1 reread patch was judged; accepted, or refused and the earlier bytes kept.
- `paid_reading_lifted_floor`: a paid reading taken after the image check disputed an earlier table, which the page judge accepted and which contains no table, lifted the scanned-table floor because it kept every numeric token of that table and every confirmed label (#1359). The page ships WARNING under the `reading_dispute` mark, which says the earlier reading's table is absent. `data.earlier_tables` counts the tokens checked per earlier table.
- `table_escalation_accepted`, `table_escalation_rejected`, `table_escalation_refused`, `table_escalation_timeout`, `table_escalation_withheld`: outcome of the stronger-engine retry for a table.
- `table_escalation_recovered_fail_closed`: an accepted escalation cleared a fail-closed state.
- `table_ladder_accepted`, `table_ladder_rejected`, `table_ladder_unverified`, `table_ladder_withheld`: the four per-table judge ladder terminals.
- `paid_reading_after_table_withhold` (#1361): the table ladder withheld a free reading's table and, with paid budget left and no paid attempt on the page, one paid reading was taken and put through the same page checks (source-evidence witness, page judge) and the table ladder. One event per page the lane considered; `data.outcome` is `accepted` (the paid reading ships, marked; `data.superseded` lists the earlier reading's ladder events, which are removed from the page's record and replaced by the paid reading's own), `rejected_by_page_checks`, `rejected_by_table_checks` (the page ends exactly as it would without the lane, plus this event; the paid spend stays recorded), `unavailable` (the reader answered nothing or its call never went out) or `budget_exhausted` (no call). Not emitted for a page the lane does not cover: a page a paid reader already read, a native-text or native-table page, a chart page, a page whose text layer may not serve as evidence, or any page under `--strict-local`. Replayed on resume.
- `table_binding_adjudicated`, `table_binding_boundary_unresolved`, `table_binding_boundary_resolved`: cell-to-word binding evidence.
- `table_spacer_rows_dropped`, `table_wrapped_label_merged`: layout rows dropped, or a wrapped label merged.
- `page_judge_timeout_credential`, `judge_timeout_ladder_accepted`: the page judge timed out and a ladder credential let the page ship.
- `page_judge_timeout_floor`: the page judge timed out with no credential; the page failed closed.

### What shipped for a table page

- `flagged_model_table_kept`: model table kept, flagged.
- `d3_floor_model_table_kept`: model table shipped over a failed floor.
- `structure_class_model_table_kept`: model table kept for a table page where native may not author the grid.
- `structure_class_row_corroborated`: rows matched native; header binding unchecked.
- `structure_class_ladder_exhausted_floor`: marker and page image shipped; every candidate was refused or absent.
- `row_shape_not_reconcilable_text_table_floor`: text-table candidate withheld.
- `structure_floor_overrode_ladder`: the ladder accepted a table and the floor still shipped the marker.
- `candidate_truncated`: a candidate that ends mid-emission was dropped.

### Charts and figures

- `chart_asset_page`: chart page shipped as an image; data values not transcribed.
- `chart_asset_render_failed`, `chart_asset_detection_failed`: the chart PNG could not be rendered, or chart detection raised.
- `chart_table_arbitration`, `chart_math_arbitration`: a page with both chart and table, or chart and equation, signals.
- `chart_region_preserved`, `chart_region_not_preserved`, `chart_region_inventory_failed`, `chart_region_source_unreadable`, `chart_region_duplicate_suppressed`: chart crops on mixed pages.
- `chart_table_skeleton_suppressed`, `chart_table_skeleton_unbound`: an empty grid derived from a chart was withheld, or could not be proven so.
- `chart_counts_derived`, `chart_counts_not_derived`: counts read from vector geometry and published, or refused.
- `chart_grid_reconciled`, `chart_grid_contradicted`, `chart_grid_not_reconciled`: a filled grid compared with geometry: agreed, disagreed, or not comparable.
- `visual_values_not_transcribed`: a figure's in-image text and values are not in the Markdown.
- `scanned_figure_asset`: a scanned page (invisible OCR layer over a raster) whose layer carries a figure caption line shipped its page image beside the page text (#1030). Per page, not per region: a scan has no vector marks and nothing isolates the figure box. `data.png_saved` false means the image could not be written (the page is `warning`). Sidecar key `scanned_figure_png_ref`. When the text that ships IS the layer, runs of 7 or more one-character lines (an axis title spelled down the page) are fenced IN PLACE as a visible text code block under the note "[unreadable figure text from scan, kept verbatim]" (every line kept; not inside tables, math or lists). `png_saved` is the render; the document note and CLI say whether the finalised page references the image.
- `figure_placeholder_unresolved`, `figure_phase_failed`, `figure_cap_reached`, `figure_recoverable_labels`: figure phase outcomes.
- `fabricated_image_ref`: image links with no source were removed; the document is demoted.

### Equations

- `corrupt_math_region_recovery`, `corrupt_math_hybrid_shipped`: corrupt-equation lane evidence, and the shipped hybrid (WARNING).
- `equation_lane_detection_failed`, `equation_lane_no_region`: no region could be found; native prose ships.
- `equation_region_detected`: a display-equation region was cropped.
- `equation_region_reading_attached`, `_rejected`, `_unaligned`, `_unsafe_markup`, `_unvalidated`, `_unverifiable`: what happened to a region's LaTeX reading (all prefixed `equation_region_reading`).
- `equation_latex_accepted`, `equation_latex_rejected_kept_crop`: the legacy detect/recover path attached LaTeX, or kept only the crop.
- `equation_sidecar_refused`, `equation_sidecar_skipped_no_page_output`: LaTeX refused by a guard, or a crop left without a page output (demotes the document).

## 6. Ship-gate predicates

The full list of ship-gate predicates, with what each one checks, is in the module
docstring of `src/socr/tables/ship_gate.py`. Predicate names are the module
constants there (`SIGN_DETACHED`, `ROW_ORDER`, and so on) and appear in
`native_ship_gate_deferred` events under `data.predicates`.

## 7. The acceptance meter (`socr-acceptance`)

```
uv run socr-acceptance <run_dir> --inputs corpus/manifest.csv --report acceptance.json
```

CPU only. Prints `METER = <violating pages> of <input pages>` (target 0), per-class
counts, a surface-agreement section, and writes the page ids per class to the JSON
report. Exit 1 when the meter, the surface section or a document-level finding (an unlisted
document, a non-canonical file in `pages/`) is non-zero. The meter is the union of violating
page ids; classes overlap, and document-level findings are not page ids.

Every input page must be CHECKED (a named check ran and passed: judged `qwen` page, a
blank page with its event, a native page with a coverage witness, ...) or MARKED. MARKED is
position-fixed: one or more recognised mark lines make up the FIRST rendered block of the
page `.md` (a paragraph, or a quote opening with one), judged by the CommonMark parser, and
the same mark is the first rendered block under that page's `## Page N` heading in the
document `.md`. A mark in a comment, a code fence, a reference definition, or lower on the
page is not a mark, and neither is the blank receipt. The document `.md` must also equal the
assembly of its page fragments, ignoring only trailing whitespace on each line and
surrounding blank lines. The rules per lane and the exact classes are in the docstring of
`src/socr/benchmark/acceptance.py`; the decision log is
`docs/log/2026-10-13_1130-acceptance-meter.md`. Native and chart SUCCESS pages need
witnesses that do not exist yet (#1050), so they all count as violations today.
