# Symbols on the wrong side of a fraction line (2026-12-24)

## Problem

Two shipped readings contain every symbol of an equation and still change its meaning.

| Paper | PDF page | Printed | Read as |
| --- | --- | --- | --- |
| Boissay et al. (2026), eq. (18) | 15 | (1-α) / (M_t · W_t/P_t) | (1-α)/M_t · W_t/P_t |
| Boissay et al., REStud version, eq. (10) | 9 | M / M_t | M_t / M |

Both were viewed on the printed page. The vision model accepted both. The Greek-letter and
overbar checks count symbols, so neither can see an error of position.

## The check

`math/fraction_lines.py` reads each ruled line of the page and lists the letters and digits above
and below it. A fraction inside a denominator belongs to the outer fraction as well.

About a quarter of the printed fractions (224 of 866) have no exact counterpart in the reading.
Most of those looked at were page-side misreadings, such as a subscript taken for part of an
exponent. No match is therefore no finding. A reading is refused only when it shows the error:

- it writes the same fraction upside down, or
- its numerator agrees, its denominator lacks some symbols, and exactly those symbols follow the
  fraction before the product ends.

A refused reading takes the route built in #1646 and #1650: the next reader tries, and if every
reader errs the reading ships as WARNING with the fraction named. As with overbars, the check runs
only on born-digital pages with a garbled text layer and no table defect.

## Measured on the 14 papers (691 pages)

- 866 printed fractions. 642 match the shipped reading exactly.
- 2,910 distinct stored readings from four runs were replayed. On readings that were accepted or
  shipped there are two findings, the two above, both real.
- Two more findings are on readings already refused (Christiano et al. 2010, pp. 39 and 40). They
  put the "- 1" of 1/(λ_f - 1) outside the denominator, also a real error.
- Seven limits were each varied by -20%, +25% and +50% (the size ratio from 1.05 to 1.5). No
  accepted reading was falsely flagged. The REStud finding is lost when the ascent is cut by 20%.

## Tried and dropped

- Symbols pulled into a denominator from beside it. On accepted readings this gave only false
  alarms, from subscripts that stick out past their line.
- Symbols moved out of a numerator. `\frac{a}{b} c` equals `\frac{ac}{b}`, so most such moves are
  harmless.

## Limits

- An error that involves any other difference in the same fraction is not seen.
- Signs are not compared: 1 + α and 1 - α look alike.
- A denominator symbol written before the fraction is not seen.
- Fractions printed with a slash are not checked.
- The check lives in the page judge, so `--judge-backend heuristic` switches it off.
- Each refusal costs another reading, possibly from a paid model.
