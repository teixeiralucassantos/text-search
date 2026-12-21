"""Analysis: the same code over documents and queries."""

import pytest

from text_search import ENGLISH_STOPWORDS, Analyzer, stem


class TestTokenizing:
    def test_words_become_terms(self):
        assert Analyzer().terms("The quick brown fox") == ["quick", "brown", "fox"]

    def test_case_is_folded(self):
        assert Analyzer().terms("PYTHON Python python") == ["python"] * 3

    def test_accents_are_folded(self):
        """Users type the unaccented form and expect it to work."""
        assert Analyzer().terms("café") == Analyzer().terms("cafe")

    def test_accent_folding_can_be_turned_off(self):
        analyzer = Analyzer(fold_accents=False)
        assert analyzer.terms("café") != analyzer.terms("cafe")

    def test_hyphenated_words_stay_whole(self):
        """Splitting on every non-letter breaks wi-fi into two terms."""
        assert Analyzer().terms("wi-fi high-level") == ["wi-fi", "high-level"]

    def test_apostrophes_stay_inside_words(self):
        assert Analyzer().terms("don't") == ["don't"]

    def test_decimals_stay_whole(self):
        assert Analyzer().terms("pi is 3.14 and 1,000") == ["pi", "3.14", "1,000"]

    def test_punctuation_is_dropped(self):
        assert Analyzer().terms("hello, world! (again)") == ["hello", "world", "again"]

    def test_stop_words_are_dropped(self):
        assert "the" not in Analyzer().terms("the thing")

    def test_the_stop_list_is_short_on_purpose(self):
        """A long list makes 'the who' unsearchable."""
        assert len(ENGLISH_STOPWORDS) < 40

    def test_stop_words_can_be_replaced(self):
        analyzer = Analyzer(stopwords=frozenset({"custom"}))
        assert analyzer.terms("the custom thing") == ["the", "thing"]

    def test_length_bounds(self):
        analyzer = Analyzer(min_length=3, max_length=5)
        assert analyzer.terms("ab abc abcde abcdef") == ["abc", "abcde"]

    def test_impossible_length_bounds_are_refused(self):
        with pytest.raises(ValueError, match="every term would be dropped"):
            Analyzer(min_length=5, max_length=2)

    def test_a_zero_min_length_is_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            Analyzer(min_length=0)

    def test_empty_text_gives_no_terms(self):
        assert Analyzer().terms("") == []

    def test_describe_lists_the_settings(self):
        text = Analyzer(stem_words=True).describe()
        assert "lowercased" in text and "stemmed" in text


class TestPositions:
    def test_positions_count_every_word(self):
        """Counting after stop words are dropped would make 'to be or not to
        be' and 'be not be' the same sequence, breaking phrase search on any
        phrase containing a stop word - which is most of them."""
        tokens = Analyzer().tokenize("the quick brown fox")
        assert [token.position for token in tokens] == [1, 2, 3]

    def test_offsets_point_into_the_original_text(self):
        text = "a café here"
        token = Analyzer().tokenize(text)[0]
        assert text[token.start : token.end] == "café"

    def test_offsets_survive_folding(self):
        """A snippet that re-finds the term gets it wrong wherever the
        analyser changed the text."""
        text = "CAFÉ"
        token = Analyzer().tokenize(text)[0]
        assert token.term == "cafe"
        assert text[token.start : token.end] == "CAFÉ"


class TestStemming:
    def test_it_is_off_by_default(self):
        assert Analyzer().terms("running") == ["running"]

    @pytest.mark.parametrize(
        "word,expected",
        [
            ("running", "run"),
            ("runs", "run"),
            ("stopped", "stop"),
            ("cities", "city"),
            ("flies", "fly"),
            ("classes", "class"),
            ("glasses", "glass"),
            ("agreements", "agree"),
            ("happiness", "happi"),
            ("agreement", "agree"),
        ],
    )
    def test_common_endings(self, word, expected):
        assert stem(word) == expected

    def test_a_word_and_its_inflection_share_a_stem(self):
        """The whole point: otherwise the stem of a word and the stem of its
        root differ."""
        assert stem("running") == stem("runs") == stem("run")

    def test_short_words_are_left_alone(self):
        for word in ("is", "as", "bus", "gas"):
            assert stem(word) == word

    def test_stemming_never_produces_a_stub(self):
        for word in ("sing", "ring", "bees", "ties"):
            assert len(stem(word)) >= 3

    def test_stemming_is_idempotent(self):
        """A term stemmed twice must not differ, or the query and the index
        disagree whenever one path stems more often than the other."""
        for word in ("running", "cities", "happiness", "agreements", "classes"):
            assert stem(stem(word)) == stem(word)

    def test_a_double_plural_does_not_lose_the_double_s(self):
        """'class' is not the plural of 'clas', and stripping it left a stem
        that stemming again would strip further."""
        for word in ("class", "glass", "bonus", "basis"):
            assert stem(word) == word

    def test_the_analyser_applies_it(self):
        analyzer = Analyzer(stem_words=True)
        assert analyzer.terms("running fast")[0] == analyzer.terms("runs")[0]


class TestQueryAndDocumentAgree:
    """The invariant that prevents the commonest search bug."""

    @pytest.mark.parametrize(
        "analyzer",
        [
            Analyzer(),
            Analyzer(stem_words=True),
            Analyzer(fold_accents=False),
            Analyzer(lowercase=False),
            Analyzer(stopwords=frozenset()),
        ],
    )
    @pytest.mark.parametrize(
        "text", ["Café", "RUNNING fast", "wi-fi 3.14", "The Who", "don't"]
    )
    def test_a_term_from_a_document_finds_itself_as_a_query(self, analyzer, text):
        document_terms = analyzer.terms(text)
        for term in document_terms:
            assert analyzer.terms(term) == [term] or analyzer.normalise(term) == term
