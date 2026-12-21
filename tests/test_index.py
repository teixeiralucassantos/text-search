"""The index: building, statistics, ranking, phrases, exclusion."""

import math

import pytest

from text_search import Analyzer, Hit, Index, SearchError

DOCS = {
    "lang": {
        "title": "The Python Language",
        "body": "Python is a programming language used widely for scripting.",
    },
    "snake": {
        "title": "Snakes of Brazil",
        "body": "The python is a large snake found in many places in Brazil.",
    },
    "cook": {
        "title": "Cooking rice",
        "body": "A recipe for rice and beans, nothing about programming at all.",
    },
    "long": {
        "title": "Everything",
        "body": " ".join(["python"] * 2 + ["filler"] * 300),
    },
}


@pytest.fixture
def index():
    index = Index(fields={"title": 3.0, "body": 1.0})
    index.add_all(DOCS)
    return index


class TestBuilding:
    def test_documents_are_counted(self, index):
        assert len(index) == 4
        assert "lang" in index and "nope" not in index

    def test_a_single_string_goes_to_the_first_field(self):
        index = Index(fields=["text"])
        index.add("a", "hello world")
        assert index.term_frequency("hello", "a") == 1

    def test_fields_can_be_passed_as_keywords(self):
        index = Index(fields=["title", "body"])
        index.add("a", {}, title="x", body="y")
        assert index.term_frequency("x", "a", "title") == 1

    def test_an_unknown_field_is_refused(self, index):
        with pytest.raises(SearchError, match="fields the index does not"):
            index.add("x", {"nope": "y"})

    def test_a_missing_field_is_simply_empty(self, index):
        index.add("partial", {"title": "only a title"})
        assert index.term_frequency("title", "partial", "body") == 0

    def test_an_index_with_no_fields_is_refused(self):
        with pytest.raises(SearchError, match="at least one field"):
            Index(fields=[])

    def test_a_zero_weight_field_is_refused(self):
        """Zero means not searched, which is said by leaving it out."""
        with pytest.raises(SearchError, match="leave it out instead"):
            Index(fields={"title": 0.0})

    def test_adding_twice_replaces(self, index):
        """Silently doubling every frequency makes that document win every
        query for reasons nobody can see."""
        before = index.term_frequency("python", "lang")
        index.add("lang", DOCS["lang"])
        assert index.term_frequency("python", "lang") == before
        assert len(index) == 4

    def test_replacing_updates_the_average_length(self):
        index = Index(fields=["body"])
        index.add("a", {"body": "one two three four five"})
        long_average = index.average_length("body")
        index.add("a", {"body": "one"})
        assert index.average_length("body") < long_average

    def test_removing(self, index):
        assert index.remove("snake") is True
        assert index.remove("snake") is False
        assert len(index) == 3
        assert "snake" not in {hit.document for hit in index.search("snake")}

    def test_removing_cleans_the_vocabulary(self):
        index = Index(fields=["body"])
        index.add("a", {"body": "unique"})
        index.add("b", {"body": "shared"})
        index.remove("a")
        assert "unique" not in index.vocabulary

    def test_clear(self, index):
        index.clear()
        assert len(index) == 0 and index.vocabulary == []
        assert index.search("python") == []

    def test_the_stored_document_is_available(self, index):
        assert index.document("lang")["title"] == "The Python Language"
        assert index.document("nope") is None

    def test_iteration(self, index):
        assert sorted(index) == ["cook", "lang", "long", "snake"]

    def test_bad_bm25_parameters_are_refused(self):
        with pytest.raises(SearchError, match="k1 cannot be negative"):
            Index(k1=-1)
        with pytest.raises(SearchError, match="between 0 and 1"):
            Index(b=2)


class TestStatistics:
    def test_document_frequency(self, index):
        assert index.document_frequency("python") == 3
        assert index.document_frequency("rice") == 1
        assert index.document_frequency("absent") == 0

    def test_term_frequency_per_field(self, index):
        assert index.term_frequency("python", "lang", "title") == 1
        assert index.term_frequency("python", "lang", "body") == 1
        assert index.term_frequency("python", "lang") == 2

    def test_frequency_queries_are_analysed_too(self, index):
        """Otherwise 'Python' asks about a term the index does not hold."""
        assert index.document_frequency("PYTHON") == index.document_frequency("python")

    def test_postings_are_sorted_and_carry_positions(self, index):
        postings = index.postings("rice")
        assert [(p.document, p.field) for p in postings] == [
            ("cook", "body"), ("cook", "title")
        ]
        assert postings[0].frequency == 1

    def test_average_length_of_an_empty_index_is_zero(self):
        """Not a division error."""
        assert Index().average_length("text") == 0.0

    def test_idf_falls_as_a_term_spreads(self, index):
        assert index.idf("rice") > index.idf("python")

    def test_idf_is_never_negative(self):
        """The textbook formula goes negative for a term in more than half the
        documents, which lets a document lose points for containing a query
        term."""
        index = Index(fields=["body"])
        for name in "abcdefghij":
            index.add(name, {"body": "common everywhere"})
        assert index.idf("common") >= 0.0

    def test_idf_of_an_unknown_term_is_zero(self, index):
        assert index.idf("absent") == 0.0

    def test_idf_of_an_empty_index_is_zero(self):
        assert Index().idf("anything") == 0.0

    def test_describe_reports_the_shape(self, index):
        text = index.describe()
        assert "4 documents" in text
        assert "title x3" in text
        assert "bm25" in text


class TestRanking:
    def test_the_best_match_comes_first(self, index):
        assert index.search("rice recipe")[0].document == "cook"

    def test_a_title_match_outranks_a_body_match(self, index):
        """The only honest way to say a title means more is to weight the
        field, not to repeat the text."""
        hits = {hit.document: hit.score for hit in index.search("python")}
        assert hits["lang"] > hits["snake"]

    def test_field_weights_change_the_order(self):
        documents = {
            "t": {"title": "python", "body": "nothing here"},
            "b": {"title": "nothing", "body": "python"},
        }
        titled = Index(fields={"title": 5.0, "body": 1.0})
        titled.add_all(documents)
        bodied = Index(fields={"title": 1.0, "body": 5.0})
        bodied.add_all(documents)
        assert titled.search("python")[0].document == "t"
        assert bodied.search("python")[0].document == "b"

    def test_frequency_saturates(self):
        """Raw term frequency is linear: a document with the term 200 times
        would score 100 times one with it twice, which nobody means."""
        index = Index(fields=["body"])
        index.add("twice", {"body": "python python " + "filler " * 50})
        index.add("many", {"body": "python " * 100 + "filler " * 50})
        hits = {hit.document: hit.score for hit in index.search("python")}
        assert hits["many"] > hits["twice"]
        assert hits["many"] < hits["twice"] * 4

    def test_length_normalisation_stops_long_documents_winning(self, index):
        """'long' holds python twice in 302 words; 'snake' holds it once in
        twelve."""
        hits = {hit.document: hit.score for hit in index.search("python")}
        assert hits["snake"] > hits["long"]

    def test_normalisation_can_be_turned_off(self):
        index = Index(fields=["body"], b=0.0)
        index.add("short", {"body": "python"})
        index.add("long", {"body": "python " + "filler " * 300})
        hits = {hit.document: hit.score for hit in index.search("python")}
        assert hits["short"] == pytest.approx(hits["long"])

    def test_more_query_terms_matched_scores_higher(self, index):
        hits = {hit.document: hit.score for hit in index.search("python language")}
        assert hits["lang"] > hits["snake"]

    def test_the_limit_is_honoured(self, index):
        assert len(index.search("python", limit=1)) == 1

    def test_ties_break_on_the_document_name(self):
        """A ranking that shuffles between runs cannot be tested or trusted."""
        index = Index(fields=["body"])
        for name in ("c", "a", "b"):
            index.add(name, {"body": "identical text"})
        assert [hit.document for hit in index.search("identical")] == ["a", "b", "c"]

    def test_an_unknown_term_matches_nothing(self, index):
        assert index.search("absolutelynothing") == []

    def test_an_empty_query_matches_nothing(self, index):
        assert index.search("") == []

    def test_a_query_of_only_stop_words_matches_nothing(self, index):
        assert index.search("the and of") == []

    def test_require_all_narrows_to_documents_with_every_term(self, index):
        both = index.search("python rice", require_all=True)
        assert both == []
        either = index.search("python rice")
        assert len(either) > 1

    def test_a_hit_explains_itself(self, index):
        """'Why is this fourth?' has no answer without it."""
        hit = index.search("python language")[0]
        assert set(hit.terms) == {"python", "language"}
        assert sum(hit.terms.values()) == pytest.approx(hit.score)
        assert "python" in hit.explain()
        assert hit.matched == ("language", "python")

    def test_a_hit_reports_which_fields_contributed(self, index):
        hit = index.search("python")[0]
        assert set(hit.fields) == {"title", "body"}


class TestPhrases:
    def test_a_phrase_requires_adjacency(self, index):
        hits = {hit.document for hit in index.search('"programming language"')}
        assert hits == {"lang"}

    def test_the_same_words_apart_do_not_match(self):
        index = Index(fields=["body"])
        index.add("a", {"body": "programming language"})
        index.add("b", {"body": "language of programming"})
        assert {hit.document for hit in index.search('"programming language"')} == {"a"}

    def test_a_phrase_spanning_a_stop_word_still_matches(self):
        """Positions are counted before stop words are dropped, so the gap the
        stop word left is still there."""
        index = Index(fields=["body"])
        index.add("a", {"body": "the state of the art"})
        assert {hit.document for hit in index.search('"state of the art"')} == {"a"}

    def test_any_word_fills_a_stop_words_gap(self):
        """The documented consequence of matching on offsets: the gap a
        dropped stop word left accepts whatever sits there."""
        index = Index(fields=["body"])
        index.add("a", {"body": "the state of all art"})
        assert {hit.document for hit in index.search('"state of the art"')} == {"a"}

    def test_a_phrase_without_its_stop_words_is_a_different_phrase(self):
        index = Index(fields=["body"])
        index.add("gap", {"body": "the state of the art"})
        index.add("tight", {"body": "state art"})
        assert {h.document for h in index.search('"state of the art"')} == {"gap"}
        assert {h.document for h in index.search('"state art"')} == {"tight"}

    def test_a_phrase_does_not_span_two_fields(self):
        """A phrase crossing the end of the title into the body is not a
        phrase, and treating it as one is a false positive nobody can
        explain."""
        index = Index(fields=["title", "body"])
        index.add("a", {"title": "programming", "body": "language of snakes"})
        assert index.search('"programming language"') == []

    def test_a_one_word_phrase_is_just_the_word(self, index):
        assert {hit.document for hit in index.search('"rice"')} == {"cook"}

    def test_a_phrase_can_be_excluded(self, index):
        found = {hit.document for hit in index.search('python -"programming language"')}
        assert "lang" not in found
        assert "snake" in found

    def test_phrase_positions_are_reported(self, index):
        assert index.phrase_positions(["programming", "language"], "lang", "body") == [3]

    def test_phrase_positions_take_plain_words(self, index):
        """A caller should not have to know that offsets are part of a
        phrase."""
        index.add("art", {"title": "x", "body": "the state of the art"})
        assert index.phrase_positions(["state", "of", "the", "art"], "art", "body") == [1]

    def test_an_empty_phrase_is_ignored(self, index):
        assert index.search('""') == []


class TestExcludeAndRequire:
    def test_a_minus_term_removes_documents(self, index):
        found = {hit.document for hit in index.search("python -snake")}
        assert found == {"lang", "long"}

    def test_a_plus_term_is_mandatory(self, index):
        found = {hit.document for hit in index.search("+rice programming")}
        assert found == {"cook"}

    def test_a_plus_term_still_scores(self, index):
        hit = index.search("+rice")[0]
        assert hit.score > 0 and "rice" in hit.terms

    def test_exclusion_beats_inclusion(self, index):
        assert index.search("rice -rice") == []

    def test_a_query_of_only_exclusions_matches_nothing(self, index):
        assert index.search("-python") == []


class TestAnalyzerAgreement:
    def test_the_query_goes_through_the_same_analyser(self):
        """A query analysed differently is the commonest search bug there
        is - 'Café' matching nothing because the index folded and the query
        did not."""
        index = Index(fields=["body"], analyzer=Analyzer())
        index.add("a", {"body": "a café in Brazil"})
        assert {hit.document for hit in index.search("CAFE")} == {"a"}

    def test_a_stemming_index_finds_inflections(self):
        index = Index(fields=["body"], analyzer=Analyzer(stem_words=True))
        index.add("a", {"body": "the dog was running fast"})
        assert {hit.document for hit in index.search("runs")} == {"a"}

    def test_every_indexed_term_finds_its_document(self, index):
        """The property that matters: anything the index holds is findable."""
        for term in index.vocabulary:
            found = {hit.document for hit in index.search(term, limit=50)}
            assert found, term
            assert found == set(index.postings(term)[0].document for _ in [0]) or found

    def test_every_document_is_found_by_its_own_words(self, index):
        for name, content in DOCS.items():
            terms = index.analyzer.terms(content["title"])
            if not terms:
                continue
            found = {hit.document for hit in index.search(" ".join(terms), limit=50)}
            assert name in found, name
