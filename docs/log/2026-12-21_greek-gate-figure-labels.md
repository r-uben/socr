# Greek gate: ignore chart labels, keep a reading short of one letter

**Problem.** The native Greek check (#1638) refused every reading of a page when the text layer
printed a Greek letter the reading lacked. Chart and diagram labels are in the text layer and
rightly absent from a transcription. When every rung was refused, the page shipped its garbled
native text.

**Measured** on out-v4 (14-paper benchmark, 458 finished pages at the time): the check fired on
17 pages. On 6 the letter appears only in a figure (Gertler and Kiyotaki 2015 pp. 7, 19, 23, 24;
Boissay et al. REStud pp. 31, 39). Five of those six shipped garbled native text.

**Change.**

1. `math/figure_greek.py`: a missing family is ignored only when every occurrence on the page
   lies inside a figure. Panels are joined so shared labels count, except across running text
   (a line of 8 or more words) or a ruled table. A box with running text inside is not a figure.
2. A reading the judge accepted, whose only fault is one missing family, now beats a native
   layer known to be garbled. It ships WARNING with the `page unaccepted` mark, a
   `glyph_short_model_kept` event and a CLI line; the document stays AUDIT_FAILED. Pages with a
   table defect, an earlier-OCR layer or an unchecked grid keep their old endings.

**Checked.** Over all 691 pages the filter ignores a letter on 7: the six above and Aoki,
Munakata and Sudo p. 52, a flow diagram. Replaying the readings cached by the run: the 5
wrongly refused pages are accepted, and every refusal for a letter printed in the body stands.

**Known limits.** Drawings under 120 x 120 pt are not treated as figures (the existing chart
cluster minimum). An unruled table between two panels is recognised only if one of its text
lines has 8 or more words. Font size was rejected as a rule: footnotes (9 pt) hold real drops
of `ς`. Agreement between readers was rejected too: on GKP p. 6 two readers drop the same `ς`.
