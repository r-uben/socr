# Greek letters named only in `/Differences`

**Problem.** MathTime fonts name upright capitals `Delta1`, `Lambda1`, and the script kappa
`kappa1`. The publisher's own `/ToUnicode` map leaves those codes out and MuPDF does not know
the names, so the text layer returns the raw byte: a control character for Δ, `!` for Ξ, `#`
for Ψ. The math check (#1638) therefore never knew the letter was printed. Gertler, Kiyotaki
and Prestipino (2020) p. 14 shipped `ω · x` for `ω · ϰ`.

**Measured.** In 14 benchmark papers (691 pages): 257 letters on 44 pages, in Gertler,
Kiyotaki and Prestipino (29 pages) and Greenwood et al. (15). In the papers library: 2,972
letters in 44 papers (Greenwood et al. is in both sets). None was decoded correctly anywhere.

**Change.**

1. `core/glyph_recovery.py`: the letters in `DIFFERENCES_GREEK` are added to the font's map.
   A code the publisher maps keeps the publisher's text.
2. `math/verify_math.py`: a lone missing capital, or a lone missing kappa when the page prints
   ϰ, now refuses a reading. `\sum`, `\prod`, `∆` and `\triangle` count as Σ, Π and Δ.

**Checked.**

- Each name was rendered in every font variant that uses it, and matches its letter.
- All 691 pages before and after: 257 one-for-one swaps, no other character moves. A second
  open of the file gives the same text.
- 298 affected pages (44 benchmark, 254 sampled from the library): none switches between
  trusting the text layer and reading with a model.
- 1,399 readings cached by the v4 run: 4 accepted readings are newly refused, two each for
  pp. 14 (ϰ read as `x`) and 40 (ϰ read as `\chi`). No false alarm.
- Greenwood et al. p. 7: rows such as `Δ3 Business Debt/GDP (%)` are whole in the native table;
  they were split across three rows.
- 20 mutants of the change: all caught. One (dropping the declared code range) first survived
  because MuPDF ignores it; the range is now asserted directly.

**Left alone on purpose.** Big brackets, sums and integrals (`parenleftbig`,
`summationdisplay`) fail the same way. Their garble is the signal that sends a page with
displayed equations to a model (#1517), and repairing characters would not repair the
flattened layout.

**Known limits.**

- 40 of the 298 pages lose `has_equations`, whose only evidence there was the garbled Greek.
  These pages still go to a model.
- Wide accents (`tildewide`, `hatwide`) still extract as a letter or a control byte.
- Five library papers name Monotype glyphs (`H11002`, a minus) in `/Differences`; #217 reads
  them only from the font program. None is in the benchmark.
- TrueType fonts with no encoding at all (Aoki, Munakata and Sudo 2019) are not covered.
- `Page.get_texttrace()` crashes in this PyMuPDF version (reference count error) and is not used.
