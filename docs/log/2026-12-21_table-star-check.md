# Significance stars of model-read tables, checked against the text layer

**Problem.** `binding.bind` compares stars only on cells it can place on a native lane, and by
design ignores a star the reading dropped. On rotated Greenwood et al. (2022) p. 10 it places no
cell, so `5.3***` for a printed `5.3**` shipped with no star-specific warning.

**Change.** `tables/star_check.py` compares, per numeric value, how many copies carry each star
count, in the reading frame and inside the table box. It runs in the row-binding step (#1267), so
the sidecar, audit event, pass trace, page mark and resume come with it. A bound table with wrong
stars becomes UNVERIFIABLE: marked, never withheld. The table ladder's acceptance does not lift it.
On a layer the classifier refuses, the star comparison runs alone and can only add a mark.

**Correction.** Greenwood p. 33 was first reported as dropping stars from `6.4**`. It did not: the
reading holds `6.4 **`, and the first script split the cell at the space. The real errors there are
stars read as digits: `91.2***` as `91.24**`, `14.3***` as `14.34**`, `11.4***` as `11.44**`. The
check covers that pattern.

**Measured.**

- 14-paper run (`out-v4`, Greenwood still running): Greenwood p. 10 (1 value) and p. 33 (3 values),
  then p. 39 (`-1.3`, 1 value) as the run went on; no other table. An older run adds p. 17 (`9.5`).
- Papers library (saved Markdown of other OCR runs, not socr v4): 131 papers, 14,447 table numbers,
  4,319 with stars, 89 tables flagged. 85 crops of an earlier pass (87 flags) were looked at, one
  value per table. This found three causes of false alarms, now fixed: stars in their own column,
  stars cut off by the box edge, and cells where `**` may be emphasis. Known leftovers come from
  that script and its inputs: tables spanning two pages, and scans with an OCR layer, which the
  pipeline does not admit as evidence.

**Limits.** Silent when the layer prints no star in the table (Greenwood pp. 23 and 24 are pictures),
when the reading holds more copies of a value than the page, and when an unstarred copy of the same
value is printed in the same box. It marks; it does not correct the cell.

**Review fixes.** The row-binding policy no longer replaces a page's "disputed" state with
"unverified". Faux-bold words painted twice count once. Detached stars set above the number's own
box do not attach: 1 of 2,621 detached star words in the library, so nothing was added for it.
