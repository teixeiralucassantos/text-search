"""Snippets and highlighting: showing why a document matched."""

import pytest

from text_search import Analyzer, highlight, snippet

TEXT = (
    "Python is a high-level language. " * 3
    + "The python snake of Brazil is large, and a python snake is not a "
    "programming language at all. "
    + "Filler text. " * 10
)


class TestHighlight:
    def test_every_occurrence_is_found(self):
        spans = highlight("python and python", ["python"])
        assert [(span.start, span.end) for span in spans] == [(0, 6), (11, 17)]

    def test_the_term_is_analysed_like_the_text(self):
        spans = highlight("a CAFÉ here", ["cafe"])
        assert len(spans) == 1

    def test_offsets_point_at_the_original_spelling(self):
        text = "a CAFÉ here"
        span = highlight(text, ["cafe"])[0]
        assert text[span.start : span.end] == "CAFÉ"

    def test_a_stemming_analyser_highlights_the_inflection(self):
        """A stemmed index must highlight the form actually on the page."""
        analyzer = Analyzer(stem_words=True)
        text = "the dog was running"
        span = highlight(text, ["runs"], analyzer=analyzer)[0]
        assert text[span.start : span.end] == "running"

    def test_no_terms_means_no_spans(self):
        assert highlight("anything", []) == ()
        assert highlight("anything", [""]) == ()

    def test_an_absent_term_finds_nothing(self):
        assert highlight("anything", ["absent"]) == ()

    def test_only_whole_terms_match(self):
        """A substring match would highlight 'cat' inside 'category'."""
        assert highlight("category", ["cat"]) == ()


class TestSnippet:
    def test_the_window_holds_the_matches(self):
        result = snippet(TEXT, ["python", "snake"], width=120)
        assert "python" in result.text.lower()
        assert result.matches > 1

    def test_spans_are_relative_to_the_snippet(self):
        result = snippet(TEXT, ["python"], width=120)
        for span in result.spans:
            assert result.text[span.start : span.end].lower().startswith("python")

    def test_marking_wraps_every_span(self):
        result = snippet("python here", ["python"], width=50)
        assert result.marked("<b>", "</b>") == "<b>python</b> here"

    def test_marking_is_applied_right_to_left(self):
        """Left to right would shift every later offset by the markup."""
        result = snippet("python and python", ["python"], width=50)
        assert result.marked() == "[python] and [python]"

    def test_the_densest_window_wins(self):
        """The first mention of a term is often an aside; the passage that
        answers the query has several terms close together."""
        text = "python. " + "filler " * 60 + "python snake python snake python."
        result = snippet(text, ["python", "snake"], width=60)
        assert result.text.count("snake") >= 2

    def test_a_tie_goes_to_the_earliest_window(self):
        text = "python here. " + "filler " * 40 + "python there."
        result = snippet(text, ["python"], width=40)
        assert "here" in result.text

    def test_truncation_is_reported_not_decorated(self):
        """So the caller adds ellipses in its own idiom."""
        result = snippet(TEXT, ["snake"], width=60)
        assert result.truncated_start and result.truncated_end
        assert "..." not in result.text
        assert result.with_ellipses().startswith("...")

    def test_a_short_text_is_not_truncated(self):
        result = snippet("python", ["python"], width=200)
        assert not result.truncated_start and not result.truncated_end
        assert result.with_ellipses() == "python"

    def test_no_match_falls_back_to_the_opening(self):
        """Any other window would suggest a match that is not there."""
        result = snippet("the beginning of the text here", ["absent"], width=15)
        assert result.text.startswith("the")
        assert result.spans == ()
        assert result.matches == 0

    def test_the_window_does_not_begin_mid_word(self):
        result = snippet(TEXT, ["snake"], width=60)
        assert not result.text.startswith(" ")
        first = result.text.split()[0]
        assert first in TEXT.split()

    def test_whole_words_can_be_turned_off(self):
        result = snippet(TEXT, ["snake"], width=60, whole_words=False)
        assert len(result.text) == 60

    def test_a_zero_width_is_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            snippet("x", ["x"], width=0)

    def test_an_empty_text_gives_an_empty_snippet(self):
        result = snippet("", ["python"])
        assert result.text == "" and result.matches == 0

    def test_every_span_lies_inside_the_snippet(self):
        """A span pointing past the window would crash whoever renders it."""
        for width in (20, 50, 120, 400):
            result = snippet(TEXT, ["python", "snake", "language"], width=width)
            for span in result.spans:
                assert 0 <= span.start < span.end <= len(result.text)

    def test_marking_never_loses_text(self):
        for width in (20, 50, 120):
            result = snippet(TEXT, ["python", "snake"], width=width)
            marked = result.marked("", "")
            assert marked == result.text
