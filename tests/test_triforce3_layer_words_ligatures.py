"""Triforce #3: ``text_layer_words`` false-fires on TeX ligature splits and split
accented names.

Across the 14-paper David Murakami batch, 89 pages failed ``words_missing_from_page``
(114 ``text_layer_words`` FAILs) on clean OCR outputs, because the PDF text layer
prints TeX artefacts the shipped reading never repeats:

* Spacing diacritics split accented names inside one layer token -- ``Jord`a``
  for Jordà, ``Jim´enez`` for Jiménez, ``Gonc¸alves`` for Gonçalves,
  ``Zakrajˇsek`` for Zakrajšek, ``Jaroci˛nski`` for Jarociński. A plain
  letter-run scan saw the fragments (``jord``, ``enez`` ...) and flagged them.
* TeX Type-1 ligature glyphs (``¤``, ``‡``, ``…``, C0 control bytes) split words
  the same way -- ``e¤ective`` for effective, ``…gure`` for figure, ``\x0cnancial``
  for financial.

These tests pin both halves of the fix: the folding and rescue that stop the
false-fires, and the fail-closed behaviour that keeps genuine omissions failing.
Every layer string here is the byte-exact token measured off the batch's PDFs
(Grimm 2026 p. 2, 13; Aoki 2019 wp p. 11).
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from socr.tables.layer_words import (
    WordReference,
    missing_words,
    reference_from_words,
    word_tokens_in_order,
)


def _w(x0, y0, text, block=0, line=0, wno=0, width=40.0, height=10.0):
    return (x0, y0, x0 + width, y0 + height, text, block, line, wno)


def _never(_word) -> bool:
    return False


# --- 1. accented names split by spacing diacritics ---------------------------


class TestSplitAccentedNames:
    @pytest.mark.parametrize(
        ("layer", "shipped"),
        [
            ("Jord\u0060a", "Jordà"),  # grave accent as its own glyph
            ("Jim\u00b4enez", "Jiménez"),  # acute accent
            ("Gonc\u00b8alves", "Gonçalves"),  # cedilla
            ("Zakraj\u02c7sek", "Zakrajšek"),  # caron
            ("Jaroci\u02dbnski", "Jarociński"),  # spacing ogonek
            ("tat\u02c6onnement", "tâtonnement"),  # circumflex over a
        ],
    )
    def test_the_split_name_matches_the_models_accented_name(self, layer, shipped) -> None:
        ref = reference_from_words([_w(72, 100, layer, block=1)], _never)
        assert missing_words(ref, shipped, figure_shipped=False) == []

    def test_the_fold_meets_in_the_middle(self) -> None:
        names = "Jord\u0060a Jim\u00b4enez Gonc\u00b8alves Zakraj\u02c7sek Jaroci\u02dbnski"
        assert word_tokens_in_order(names) == [
            "jorda",
            "jimenez",
            "goncalves",
            "zakrajsek",
            "jarocinski",
        ]

    def test_a_name_the_page_actually_dropped_still_fails(self) -> None:
        ref = reference_from_words([_w(72, 100, "Jord\u0060a", block=1)], _never)
        assert missing_words(ref, "Jord", figure_shipped=False) == ["jorda"]
        assert missing_words(ref, "someone else", figure_shipped=False) == ["jorda"]


# --- 2. TeX control-byte / glyph ligature splits -----------------------------


class TestLigatureSplits:
    @pytest.mark.parametrize(
        ("layer", "shipped"),
        [
            ("e\u00a4ective", "effective"),  # ¤ = ff (Aoki p. 11, measured)
            ("e\u00a4ectiveness", "effectiveness"),
            ("re\u2021ects", "reflects"),  # ‡ = fl
            ("\u2026gure", "figure"),  # … = fi, split at word start
            ("in\u2026nitely", "infinitely"),
            ("\x0cnancial", "financial"),  # C0 control byte
            ("\x0cgure", "figure"),
            ("\x0bects", "effects"),
            ("\x0bective", "effective"),
            ("\x0cnitely", "finitely"),
            ("di\u00a4erence", "difference"),
        ],
    )
    def test_the_fragment_matches_the_shipped_whole_word(self, layer, shipped) -> None:
        ref = reference_from_words([_w(72, 100, layer, block=1)], _never)
        assert ref.split_fragments, "fixture premise: the split was recorded"
        assert missing_words(ref, shipped, figure_shipped=False) == []

    def test_the_prefix_is_recorded(self) -> None:
        ref = reference_from_words([_w(72, 100, "e\u00a4ective", block=1)], _never)
        assert ref.split_fragments == "e:ective"
        ref = reference_from_words([_w(72, 100, "\u2026gure", block=1)], _never)
        assert ref.split_fragments == ":gure"

    def test_a_fragment_the_page_actually_dropped_still_fails(self) -> None:
        ref = reference_from_words([_w(72, 100, "e\u00a4ective", block=1)], _never)
        # The shipped page lost the whole word -- the fragment stays owed.
        assert missing_words(ref, "the outlook", figure_shipped=False) == ["ective"]
        assert missing_words(ref, "effective", figure_shipped=False) == []

    def test_a_shipped_word_needing_a_different_prefix_still_fails(self) -> None:
        # The page ships a word ending in the fragment, but the ligature sits
        # under a different prefix than the layer printed ("re" + fl, not "e").
        ref = reference_from_words([_w(72, 100, "e\u00a4ective", block=1)], _never)
        assert missing_words(ref, "rejective", figure_shipped=False) == ["ective"]

    def test_an_unrecorded_fragment_is_not_rescued(self) -> None:
        # A hand-built reference carries no split evidence: the same fragment
        # fails (only the layer's own split opens the rescue).
        ref = WordReference("ective")
        assert missing_words(ref, "effective", figure_shipped=False) == ["ective"]

    def test_a_split_on_a_token_boundary_matches_the_shipped_word(self) -> None:
        # Aoki p. 31, measured: the previous token ends in the ligature glyph
        # (``su¢``) and the fragment is the next token (``ciently``).
        words = [_w(72, 100, "su\u00a2", block=1), _w(120, 100, "ciently", block=1, wno=1)]
        ref = reference_from_words(words, _never)
        assert "su:ciently" in ref.split_fragments.split()
        assert missing_words(ref, "sufficiently high", figure_shipped=False) == []
        assert missing_words(ref, "high", figure_shipped=False) == ["ciently"]

    def test_a_trailing_apostrophe_does_not_open_a_split(self) -> None:
        # An ordinary possessive (``households' demand``) is two words.
        words = [_w(72, 100, "households\u2019", block=1), _w(120, 100, "demand", block=1, wno=1)]
        ref = reference_from_words(words, _never)
        assert ref.split_fragments == ""
        assert missing_words(ref, "households demand", figure_shipped=False) == []


# --- 2b. #1565: the rescue must not excuse a genuinely dropped word ---------


class TestLigatureRescueStrict:
    def test_a_lost_repeat_still_fails(self) -> None:
        # Two layer occurrences of the split fragment, one shipped whole
        # word: the second fragment stays owed.
        words = [
            _w(72, 100, "e\x0bective", block=1),
            _w(120, 100, "e\x0bective", block=1, wno=1),
        ]
        ref = reference_from_words(words, _never)
        assert ref.split_fragments.split() == ["e:ective", "e:ective"]
        assert missing_words(ref, "effective", figure_shipped=False) == ["ective"]
        assert missing_words(ref, "effective effective", figure_shipped=False) == []

    def test_an_empty_prefix_is_not_rescued_by_a_longer_shipped_word(self) -> None:
        ref = reference_from_words([_w(72, 100, "\x0cnitely", block=1)], _never)
        assert ref.split_fragments == ":nitely"
        assert missing_words(ref, "definitely", figure_shipped=False) == ["nitely"]
        assert missing_words(ref, "finitely", figure_shipped=False) == []

    def test_a_glyph_after_a_digit_is_not_a_split(self) -> None:
        ref = reference_from_words([_w(72, 100, "1\x0cgure", block=1)], _never)
        assert ref.split_fragments == ""
        assert missing_words(ref, "figure", figure_shipped=False) == ["gure"]
        assert missing_words(ref, "configure", figure_shipped=False) == ["gure"]
        assert missing_words(ref, "the outlook", figure_shipped=False) == ["gure"]


# --- 3. genuine omissions still fail (fail-closed) ---------------------------


class TestGenuineOmissionsStillFail:
    @pytest.mark.parametrize("dropped", ["core", "inflation"])
    def test_the_tickets_own_examples_still_fail(self, dropped) -> None:
        ref = WordReference("core inflation")
        assert missing_words(ref, "PCE inflation. Staff risks.", figure_shipped=False) == ["core"]
        assert missing_words(ref, "core inflation is high", figure_shipped=False) == []
        assert missing_words(
            WordReference(dropped), "consumer prices rose", figure_shipped=False
        ) == [dropped]

    def test_a_dropped_short_figure_label_still_fails(self) -> None:
        # CPI is below MIN_WORD_LETTERS: owed through the figure short tokens.
        ref = WordReference("", "", "cpi")
        assert missing_words(ref, "consumer prices rose", figure_shipped=False) == ["cpi"]

    def test_a_longer_shipped_word_with_no_ligature_does_not_rescue(self) -> None:
        # "underscore" contains "core", but not as prefix + ligature + core.
        ref = WordReference("core")
        assert missing_words(ref, "staff underscore risks", figure_shipped=False) == ["core"]


# --- a real PDF, end to end ---------------------------------------------------
# The layer strings are inserted as printed; get_text("words") reads them back,
# the reference folds them, and the model's composed spelling matches.


def test_accented_names_on_a_real_page_do_not_false_fire(tmp_path: Path) -> None:
    path = tmp_path / "doc.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "A note by Jord\u0060a and Jim\u00b4enez")
    page.insert_text((72, 200), "Gonc\u00b8alves attended")
    pdf.save(path)
    with pymupdf.open(path) as doc:
        from socr.tables.layer_words import word_reference_from_page

        ref = word_reference_from_page(doc[0], repeated_slots=frozenset(), folio_slots=frozenset())
    assert ref.text.split() == [
        "note",
        "jorda",
        "jimenez",
        "goncalves",
        "attended",
    ]
    shipped = "A note by Jordà and Jiménez. Gonçalves attended."
    assert missing_words(ref, shipped, figure_shipped=False) == []
    assert missing_words(ref, "A note arrived on time.", figure_shipped=False) != []
