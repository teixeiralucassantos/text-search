"""The inverted index, BM25 ranking, and the query it answers.

**Why BM25 and not plain TF-IDF.** Raw term frequency is linear: a document
with the term 200 times scores 100 times one with it twice, which is never
what anyone means. BM25 saturates frequency and divides by a length ratio, so
a long document does not win by virtue of being long. The two knobs have
defaults that twenty years of retrieval work converged on (k1 1.2, b 0.75) and
are exposed because the right value depends on whether documents are tweets or
contracts.

**Why scores are per field with weights.** A term in a title means more than
the same term in the body, and the only honest way to express that is to score
the fields separately and combine them — not to repeat the title text.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field as dataclass_field
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .tokenizer import Analyzer, Token

__all__ = ["Hit", "Index", "IndexError_", "Posting", "SearchError"]


class SearchError(ValueError):
    """An index or query that cannot be used."""


#: Kept under the old name too, since 'IndexError' is taken by the builtin and
#: shadowing it in an index module would be a trap.
IndexError_ = SearchError


@dataclass
class Posting:
    """Where one term appears in one document's field."""

    document: str
    field: str
    positions: tuple[int, ...]

    @property
    def frequency(self) -> int:
        return len(self.positions)


@dataclass
class Hit:
    """One matching document, with its score and an explanation."""

    document: str
    score: float
    #: Per-term contribution, so a ranking can be argued with. "Why is this
    #: fourth?" has no answer without it.
    terms: Mapping[str, float] = dataclass_field(default_factory=dict)
    matched: tuple[str, ...] = ()
    fields: Mapping[str, float] = dataclass_field(default_factory=dict)

    def explain(self) -> str:
        parts = [f"{self.document}: {self.score:.4f}"]
        for term, contribution in sorted(
            self.terms.items(), key=lambda pair: -pair[1]
        ):
            parts.append(f"    {term}: {contribution:.4f}")
        if self.fields:
            best = ", ".join(
                f"{name} {value:.3f}"
                for name, value in sorted(self.fields.items(), key=lambda p: -p[1])
            )
            parts.append(f"    fields: {best}")
        return "\n".join(parts)


class Index:
    """An inverted index over documents of named fields."""

    def __init__(
        self,
        *,
        fields: Mapping[str, float] | Sequence[str] = ("text",),
        analyzer: Analyzer | None = None,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        if isinstance(fields, Mapping):
            weights = {str(name): float(weight) for name, weight in fields.items()}
        else:
            weights = {str(name): 1.0 for name in fields}
        if not weights:
            raise SearchError("an index needs at least one field")
        bad = [name for name, weight in weights.items() if weight <= 0]
        if bad:
            raise SearchError(
                f"field weight must be positive: {', '.join(bad)}; a weight of "
                "zero means the field is not searched, so leave it out instead"
            )
        if k1 < 0:
            raise SearchError("k1 cannot be negative")
        if not 0.0 <= b <= 1.0:
            raise SearchError(
                f"b must be between 0 and 1, not {b}; it is the share of "
                "length normalisation applied, and outside that range the "
                "score stops meaning anything"
            )
        self.weights = weights
        self.analyzer = analyzer or Analyzer()
        self.k1 = k1
        self.b = b

        #: term -> field -> document -> positions
        self._postings: dict[str, dict[str, dict[str, tuple[int, ...]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        #: document -> field -> token count, for length normalisation
        self._lengths: dict[str, dict[str, int]] = {}
        self._documents: dict[str, Mapping[str, str]] = {}
        self._totals: dict[str, int] = {name: 0 for name in weights}

    # -- building -----------------------------------------------------------

    @property
    def fields(self) -> list[str]:
        return list(self.weights)

    def __len__(self) -> int:
        return len(self._documents)

    def __contains__(self, document: object) -> bool:
        return document in self._documents

    def __iter__(self) -> Iterator[str]:
        return iter(self._documents)

    def add(self, document: str, content: Mapping[str, str] | str, **extra: str) -> None:
        """Index one document, replacing it if it is already there.

        Replacing rather than appending, because adding a document twice is
        almost always a re-index, and silently doubling every term frequency
        makes that document win every query for reasons nobody can see.
        """
        if isinstance(content, str):
            content = {self.fields[0]: content}
        values = {**content, **extra}
        unknown = set(values) - set(self.weights)
        if unknown:
            raise SearchError(
                f"document {document!r} has fields the index does not: "
                f"{', '.join(sorted(unknown))} (it has {', '.join(self.fields)})"
            )
        if document in self._documents:
            self.remove(document)

        lengths: dict[str, int] = {}
        for name in self.weights:
            text = values.get(name, "")
            tokens = self.analyzer.tokenize(text)
            lengths[name] = len(tokens)
            grouped: dict[str, list[int]] = defaultdict(list)
            for token in tokens:
                grouped[token.term].append(token.position)
            for term, positions in grouped.items():
                self._postings[term][name][document] = tuple(positions)
            self._totals[name] += len(tokens)
        self._lengths[document] = lengths
        self._documents[document] = dict(values)

    def add_all(self, documents: Mapping[str, Mapping[str, str] | str]) -> None:
        for document, content in documents.items():
            self.add(document, content)

    def remove(self, document: str) -> bool:
        if document not in self._documents:
            return False
        for name, length in self._lengths[document].items():
            self._totals[name] -= length
        for term in list(self._postings):
            by_field = self._postings[term]
            for name in list(by_field):
                by_field[name].pop(document, None)
                if not by_field[name]:
                    del by_field[name]
            if not by_field:
                del self._postings[term]
        del self._lengths[document]
        del self._documents[document]
        return True

    def clear(self) -> None:
        self._postings.clear()
        self._lengths.clear()
        self._documents.clear()
        self._totals = {name: 0 for name in self.weights}

    def document(self, name: str) -> Mapping[str, str] | None:
        return self._documents.get(name)

    # -- statistics ------------------------------------------------------------

    @property
    def vocabulary(self) -> list[str]:
        return sorted(self._postings)

    def document_frequency(self, term: str) -> int:
        """In how many documents the term appears, in any field."""
        term = self.analyzer.normalise(term)
        by_field = self._postings.get(term)
        if not by_field:
            return 0
        found: set[str] = set()
        for documents in by_field.values():
            found.update(documents)
        return len(found)

    def term_frequency(self, term: str, document: str, field: str | None = None) -> int:
        term = self.analyzer.normalise(term)
        by_field = self._postings.get(term, {})
        names = [field] if field else list(self.weights)
        return sum(len(by_field.get(name, {}).get(document, ())) for name in names)

    def postings(self, term: str) -> list[Posting]:
        term = self.analyzer.normalise(term)
        result = []
        for name, documents in self._postings.get(term, {}).items():
            for document, positions in documents.items():
                result.append(Posting(document=document, field=name, positions=positions))
        return sorted(result, key=lambda posting: (posting.document, posting.field))

    def average_length(self, field: str) -> float:
        """Zero for an empty index, rather than a division error."""
        if not self._documents:
            return 0.0
        return self._totals[field] / len(self._documents)

    def idf(self, term: str) -> float:
        """Inverse document frequency, never negative.

        The textbook BM25 formula goes negative for a term in more than half
        the documents, which lets a document lose points for containing a
        query term — a result nobody has ever wanted to explain. Clamped at
        zero instead.
        """
        total = len(self._documents)
        if total == 0:
            return 0.0
        frequency = self.document_frequency(term)
        if frequency == 0:
            return 0.0
        value = math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
        return max(0.0, value)

    def describe(self) -> str:
        lines = [
            f"{len(self._documents)} documents, {len(self._postings)} terms, "
            f"fields {', '.join(f'{n} x{w:g}' for n, w in self.weights.items())}",
            f"  analyzer: {self.analyzer.describe()}",
            f"  bm25: k1={self.k1}, b={self.b}",
        ]
        for name in self.weights:
            lines.append(
                f"  {name}: {self.average_length(name):.1f} terms per document "
                f"on average"
            )
        return "\n".join(lines)

    # -- searching ---------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        require_all: bool = False,
    ) -> list[Hit]:
        """Rank documents for a query.

        Supports quoted phrases, ``-term`` to exclude and ``+term`` to require.
        Everything else is a term that contributes to the score.
        """
        parsed = _parse(query, self.analyzer)
        if not parsed.terms and not parsed.phrases and not parsed.required:
            return []

        candidates = self._candidates(parsed, require_all)
        if parsed.excluded:
            for term in parsed.excluded:
                candidates -= self._documents_with(term)
        for phrase in parsed.excluded_phrases:
            candidates -= self._documents_with_phrase(phrase)
        for phrase in parsed.phrases:
            candidates &= self._documents_with_phrase(phrase)
        for term in parsed.required:
            candidates &= self._documents_with(term)

        scoring = list(parsed.terms) + list(parsed.required)
        for phrase in parsed.phrases:
            scoring.extend(term for term, _ in phrase)

        hits: list[Hit] = []
        for document in candidates:
            contributions: dict[str, float] = {}
            by_field: dict[str, float] = defaultdict(float)
            for term in scoring:
                value, fields = self._score(term, document)
                if value:
                    contributions[term] = contributions.get(term, 0.0) + value
                    for name, part in fields.items():
                        by_field[name] += part
            total = sum(contributions.values())
            if total <= 0 and not parsed.phrases and not parsed.required:
                continue
            hits.append(
                Hit(
                    document=document,
                    score=total,
                    terms=contributions,
                    matched=tuple(sorted(contributions)),
                    fields=dict(by_field),
                )
            )
        # Ties break on the document name, so the same index and query always
        # produce the same order - a ranking that shuffles between runs cannot
        # be tested or trusted.
        hits.sort(key=lambda hit: (-hit.score, hit.document))
        return hits[:limit]

    def _candidates(self, parsed: "_Query", require_all: bool) -> set[str]:
        groups = [self._documents_with(term) for term in parsed.terms]
        if require_all and groups:
            found = set(groups[0])
            for group in groups[1:]:
                found &= group
            return found
        found = set()
        for group in groups:
            found |= group
        if not parsed.terms:
            found = set(self._documents)
        return found

    def _documents_with(self, term: str) -> set[str]:
        found: set[str] = set()
        for documents in self._postings.get(term, {}).values():
            found.update(documents)
        return found

    def _documents_with_phrase(self, phrase: Sequence[tuple[str, int]]) -> set[str]:
        """Documents where the phrase's terms sit at the phrase's own offsets.

        Offsets, not mere adjacency: positions in a document are counted
        before stop words are dropped, so the document keeps the gap a stop
        word left. A query whose stop words are simply removed therefore asks
        for ``state`` immediately followed by ``art``, and "state of the art"
        matches nothing - which is most phrases people type.

        One field, deliberately: a phrase spanning the end of the title and
        the start of the body is not a phrase, and treating it as one is a
        false positive nobody can explain.
        """
        if not phrase:
            return set(self._documents)
        if len(phrase) == 1:
            return self._documents_with(phrase[0][0])
        head, head_offset = phrase[0]
        found: set[str] = set()
        for name in self.weights:
            first = self._postings.get(head, {}).get(name, {})
            for document, positions in first.items():
                if self._phrase_in(phrase, name, document, positions):
                    found.add(document)
        return found

    def _phrase_in(
        self,
        phrase: Sequence[tuple[str, int]],
        field: str,
        document: str,
        starts: Sequence[int],
    ) -> bool:
        head_offset = phrase[0][1]
        for start in starts:
            if all(
                start + offset - head_offset
                in self._postings.get(term, {}).get(field, {}).get(document, ())
                for term, offset in phrase[1:]
            ):
                return True
        return False

    def _score(self, term: str, document: str) -> tuple[float, dict[str, float]]:
        """BM25 for one term in one document, summed over weighted fields."""
        idf = self.idf(term)
        if idf == 0:
            return 0.0, {}
        total = 0.0
        parts: dict[str, float] = {}
        for name, weight in self.weights.items():
            frequency = len(
                self._postings.get(term, {}).get(name, {}).get(document, ())
            )
            if not frequency:
                continue
            length = self._lengths[document][name]
            average = self.average_length(name) or 1.0
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * length / average
            )
            part = weight * idf * (frequency * (self.k1 + 1)) / denominator
            parts[name] = part
            total += part
        return total, parts

    def phrase_positions(
        self, phrase: Sequence[str], document: str, field: str
    ) -> list[int]:
        """Where a phrase starts in a document's field. Used for snippets.

        Takes the phrase as plain words and analyses it here, so a caller does
        not have to know that offsets are part of a phrase.
        """
        prepared = _phrase_terms(" ".join(phrase), self.analyzer)
        if not prepared:
            return []
        starts = self._postings.get(prepared[0][0], {}).get(field, {}).get(document, ())
        return [
            start
            for start in starts
            if self._phrase_in(prepared, field, document, (start,))
        ]


#: A phrase is a sequence of (term, position-in-the-phrase) pairs. The
#: positions come from the analyser, so a dropped stop word leaves the gap it
#: left in the documents.
Phrase = tuple[tuple[str, int], ...]


@dataclass
class _Query:
    terms: tuple[str, ...] = ()
    required: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    phrases: tuple[Phrase, ...] = ()
    excluded_phrases: tuple[Phrase, ...] = ()


def _phrase_terms(text: str, analyzer: Analyzer) -> Phrase:
    return tuple((token.term, token.position) for token in analyzer.tokenize(text))


_QUOTED = re.compile(r'(-?)"([^"]*)"')


def _parse(query: str, analyzer: Analyzer) -> _Query:
    """Split a query into phrases, required, excluded and plain terms.

    The query goes through the same analyser as the documents. A query
    analysed differently is the most common search bug there is.
    """
    phrases: list[Phrase] = []
    excluded_phrases: list[Phrase] = []

    def take(match: re.Match[str]) -> str:
        terms = _phrase_terms(match.group(2), analyzer)
        if terms:
            (excluded_phrases if match.group(1) else phrases).append(terms)
        return " "

    rest = _QUOTED.sub(take, query)

    terms: list[str] = []
    required: list[str] = []
    excluded: list[str] = []
    for word in rest.split():
        target = terms
        if word.startswith("-"):
            target, word = excluded, word[1:]
        elif word.startswith("+"):
            target, word = required, word[1:]
        target.extend(analyzer.terms(word))
    return _Query(
        terms=tuple(terms),
        required=tuple(required),
        excluded=tuple(excluded),
        phrases=tuple(phrases),
        excluded_phrases=tuple(excluded_phrases),
    )
