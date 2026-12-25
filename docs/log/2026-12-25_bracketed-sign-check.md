# A minus inside brackets, checked against the text layer

**Problem.** The row-binding check reads brackets as a minus, as accounts do: `(1.5)` is `-1.5`.
A t-statistic printed `(0.84)` and read as `(-0.84)` was therefore equal, and its row was BOUND.

**Change.** When the page and the reading both put brackets around a value, the minus inside them
must agree. If not, the row, and so the table, is UNVERIFIABLE: marked, never withheld, no number
changed. The table ladder's acceptance does not lift that mark, as for significance stars (#1648),
also when the row was already in doubt for another reason (a starred or wrapped label). If the row
matches several lines and only some print another sign, it is ambiguous, not contradicted. The
brackets of a markdown link or of `\(...\)` math are not the value's.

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
- Such a row no longer vouches that the layer prints minus signs, so if it was the only evidence, a
  sign repair elsewhere in the table is refused. It stays marked.
- A row that did not bind and holds a single value is not called a sign contradiction: one value
  does not identify its line.

**Review (Gemini Neon).** The first version checked only rows that had bound. A starred label was
enough to skip it, and the ladder's accept then hid the wrong sign. It also read a link's or math
delimiter's brackets as the value's. Both were reproduced and are fixed above, with tests that run
the real check after a judge's accept.
