# A minus inside brackets, checked against the text layer

**Problem.** The row-binding check reads brackets as a minus, as accounts do: `(1.5)` is `-1.5`.
A t-statistic printed `(0.84)` and read as `(-0.84)` was therefore equal, and its row was BOUND.

**Change.** When the page and the reading both put brackets around a value, the minus inside them
must agree. If not, the row, and so the table, is UNVERIFIABLE: marked, never withheld, no number
changed. The table ladder's acceptance does not lift that mark, as for significance stars (#1648).

**Measured.**

- Nine table pages with values like `(-2.3)`, read by qwen3-vl:30b-a3b-instruct (a tenth failed in
  a repetition loop): of 533 bracketed values matched to the page, 1 had the wrong sign. Carhart
  (1997) p. 8 prints `(0.84)`, read `(-0.84)`; checked on the page image. No minus was lost.
- The change marks that row and no other on those nine pages.
- 779 tables of saved runs: no table newly flagged. None of them had a bound row with a bracketed
  minus, so this shows no false alarms, not a detection rate.
- 72 of 463 PDFs in the papers library print such values.

**Limits.**

- Brackets on one side only are still read as notation, so `(0.014)` read as `-0.014` binds.
- `tables/native_cell_check.py` compares cells with the same bracket rule and is unchanged.
- A row with this mismatch gets no decimal-point repair: the repaired row must bind.
