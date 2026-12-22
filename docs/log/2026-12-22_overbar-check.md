# Overbars checked letter by letter (2026-12-22)

## Problem

On p. 26 of Gertler and Kiyotaki (2015), equation (40) divides by phi-bar minus one. The shipped
reading divides by phi minus one. The existing check counts macron characters over a whole page
and only sees a page that lost all of them. It also cannot see a bar stored in another form.

## How a bar is stored

| Form | Example |
| --- | --- |
| Macron character | Boissay et al., Grimm et al. |
| Underscore raised above the letter | Gertler and Kiyotaki (2015) |
| Drawn line | Gertler, Kiyotaki and Prestipino (2020), `stance` in Grimm et al. |

Fractions are ruled with the last two as well. Rules used in `math/overbars.py`:

- A bar is 0.57 to 0.92 of the font size above the baseline of its letter. The lowest fraction
  rule over a full-size denominator is at 0.94.
- A line with text resting on it, no wider than the line, is a fraction rule.
- Underscores set end to end are one line.
- A line that sticks out past its letters is a rule or a dashed chart line.
- Labels inside a chart do not count, because a transcription omits them.

## What happens to a reading that drops a bar

The page judge refuses it, so the next reader tries. If every reader drops one, the best reading
ships as WARNING and names what is missing (the ending added in #1646). The check runs only on
pages where that ending is open: born-digital, garbled text layer, no table defect. Elsewhere a
refusal would replace the reading with the native layer or with nothing.

## Measured on the 14 papers (691 pages)

- 525 bars on 130 pages. 119 bars, up to four per letter and paper, were viewed and are bars.
- All cached readings were replayed. Eleven pages have a judge-accepted reading that is short of
  a bar. Each was compared with the printed page and each is a real loss.
- Ten of the eleven have a garbled text layer and are checked. Christiano et al. (2010) p. 52 has
  a clean one and is not.

| Paper | Page | Lost |
| --- | --- | --- |
| Boissay et al., REStud | 48 | one K |
| Christiano et al. (2010) | 24 | one w (printed with a bar and a hat) |
| Christiano et al. (2010) | 52 | two w (same); not checked |
| Gertler and Kiyotaki (2015) | 17 | R |
| Gertler and Kiyotaki (2015) | 26 | one phi |
| Grimm et al. (2023) | 12 | `ts` read as `f`, twice |
| Grimm et al. (2023) | 52 | one `stance` |
| Grimm et al. (2026) | 8 | two y (one read as a tilde) |
| Grimm et al. (2026) | 16 | six `stance`, read as underlined |
| Grimm et al. (2026) | 22 | six `stance` |
| Grimm et al. (2026) | 24 | one `stance` |

One false alarm appeared during the work. Grimm et al. (2026) p. 9 centres a short bar on `ts`;
the text layer puts it on the s and the reading writes `\bar{ts}`. A bar over a word now answers
for any one of its letters.

## Limits

- Only the count per letter is compared. A bar moved from one phi to another phi is not seen.
- Aoki et al. store some bars in a form this module does not find. They are not checked.
- A reading that draws a table is not checked.
- Each refusal costs another reading, possibly from a paid model.
- `figure_regions` was split so both checks share its scan. Its output is identical to `main` on
  all 691 pages.
