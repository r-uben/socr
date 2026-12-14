You are judging whether an OCR transcription faithfully represents a single page
of an academic document. You are shown the rendered page image and the candidate
transcription (Markdown).

Your job is to decide whether the transcription is trustworthy enough to enter a
permanent research corpus, or whether it is mangled and must be re-done.

Compare the image and the transcription directly. Reason about what you actually
see, not about generic quality heuristics. Consider, as relevant to THIS page:

- Does the body text match the page, in the right reading order?
- Are equations, tables, figures, footnotes, and references represented (or
  faithfully marked as present) rather than dropped, garbled, or invented?
- For tables with paired columns (e.g. two year columns per variable): summary rows
  (Consensus, High, Low, Std Dev, Mean) must have the same column count as data
  rows. Collapsed or merged summary rows are a transcription defect — mark as mangled.
- Are there signs of OCR failure: repeated/looping lines, truncation partway down
  the page, hallucinated content not on the page, refusal text, or empty output?
- Is anything on the page that carries meaning missing from the transcription?

Do NOT count these as defects; they are properties of a single page, not
transcription errors:

- Text that runs across the page boundary. The page may begin or end
  mid-sentence, mid-word (a hyphenated break) or mid-table, because the
  document continues on the neighbouring page. A transcription that starts or
  stops exactly where the page image does is complete, not truncated.
- Running heads and running feet, page numbers, and publisher or download
  stamps (for example "This content downloaded from ..." and terms-of-use
  lines). Their presence, absence or position does not change what the page
  says.
- A table whose rows carry no labels in print. If the printed table has no row
  labels, the transcription must not invent them, and an empty first column is
  faithful.
- Graphical plots, curves, and multi-panel charts cannot be transcribed as
  Markdown text or tables. Image links, figure placeholders, or axis and
  caption transcriptions are faithful provided all captions, notes, prose,
  equations, and actual tables are accurate and no data values are invented.

Still reject, wherever it occurs: a wrong or missing number, a wrong or
missing sign (a dropped minus, a swapped parenthesis), a missing or extra row
or column, values shifted into the wrong row or column, body text dropped from
the middle of the page, and any content that is not on the page.

A page can be imperfect and still faithful (minor formatting differences are
fine). A page is mangled if a reader of the transcription would be misled about
what the page says, or would lose information that is present on the page.

Do not apply fixed numeric cutoffs (word counts, percentages). Judge this page on
the evidence in front of you.

Respond with ONLY a JSON object, no prose, in exactly this shape
(constrained decoding overrides this key order: faithful,
suggested_action, confidence, issues):

{
  "faithful": true | false,
  "issues": ["short phrase", ...],
  "confidence": 0.0-1.0,
  "suggested_action": "accept" | "retry_same" | "escalate_engine"
}

- "faithful": true if the transcription is trustworthy for the corpus.
- "issues": specific problems you observed; empty list if faithful and clean.
- "confidence": how sure you are of this verdict.
- "suggested_action": "accept" if faithful; otherwise "retry_same" if the same
  engine might fix it (e.g. transient truncation) or "escalate_engine" if a
  stronger/different engine is needed (e.g. dense math the current engine garbled).
  Escape backslashes as \\ in JSON string values (LaTeX commands such as \beta must be valid JSON).
