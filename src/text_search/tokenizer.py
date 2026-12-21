"""Turning text into terms, with the positions they came from.

Positions are kept for every term, not just a count, because phrase search is
the first thing anyone asks for after "it works" and retrofitting positions
means rebuilding the whole index.

The analyser's one rule: **the same code runs over a document and over a
query**. A query analysed differently from the documents is the single most
common search bug there is — "Café" matching nothing because the index folded
accents and the query did not.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

__all__ = ["Analyzer", "ENGLISH_STOPWORDS", "Token", "stem"]


#: A short, deliberate stop list. Long ones break phrase search: dropping
#: "the" makes "the who" unsearchable, and the recall they buy is small once
#: ranking discounts common terms anyway.
ENGLISH_STOPWORDS = frozenset(
    {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
     "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "with"}
)

#: Words, numbers and the inner punctuation that belongs to them. Splitting on
#: every non-letter breaks "wi-fi" into two terms and "3.14" into two numbers.
_WORD = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[^\W\d_]+(?:['\u2019-][^\W\d_]+)*", re.UNICODE)


@dataclass(frozen=True)
class Token:
    """One term, and where in the text it came from."""

    term: str
    #: Index among the document's tokens, for phrase matching.
    position: int
    #: Character offsets in the original text, for highlighting. Without them
    #: a snippet has to re-find the term, which gets it wrong wherever the
    #: analyser changed the text.
    start: int
    end: int


@dataclass
class Analyzer:
    """Text to tokens. The same instance must analyse queries and documents."""

    lowercase: bool = True
    #: Strip accents, so "café" and "cafe" are one term. On by default because
    #: users type the unaccented form and expect it to work.
    fold_accents: bool = True
    stopwords: frozenset[str] = ENGLISH_STOPWORDS
    #: Suffix stripping, so "running" finds "run". Off by default: it is lossy,
    #: and a caller should know it is on before wondering why "ironing" and
    #: "iron" are the same thing.
    stem_words: bool = False
    min_length: int = 1
    max_length: int = 64

    def __post_init__(self) -> None:
        if self.min_length < 1:
            raise ValueError("min_length must be at least 1")
        if self.max_length < self.min_length:
            raise ValueError(
                f"max_length {self.max_length} is below min_length "
                f"{self.min_length}, so every term would be dropped"
            )
        self.stopwords = frozenset(
            self.normalise(word) for word in self.stopwords
        )

    def normalise(self, text: str) -> str:
        """The per-term transformation, applied identically everywhere."""
        if self.lowercase:
            text = text.lower()
        if self.fold_accents:
            text = "".join(
                character
                for character in unicodedata.normalize("NFKD", text)
                if not unicodedata.combining(character)
            )
        if self.stem_words:
            text = stem(text)
        return text

    def tokenize(self, text: str) -> list[Token]:
        """Tokens, with positions counted *before* stop words are dropped.

        Counting after would make "to be or not to be" and "be not be" the
        same sequence, which breaks phrase search on any phrase containing a
        stop word — which is most of them.
        """
        tokens: list[Token] = []
        for position, match in enumerate(_WORD.finditer(text)):
            raw = match.group()
            term = self.normalise(raw)
            if not self._keep(term):
                continue
            tokens.append(
                Token(term=term, position=position, start=match.start(), end=match.end())
            )
        return tokens

    def terms(self, text: str) -> list[str]:
        return [token.term for token in self.tokenize(text)]

    def _keep(self, term: str) -> bool:
        if not term:
            return False
        if len(term) < self.min_length or len(term) > self.max_length:
            return False
        return term not in self.stopwords

    def describe(self) -> str:
        parts = []
        if self.lowercase:
            parts.append("lowercased")
        if self.fold_accents:
            parts.append("accent-folded")
        if self.stem_words:
            parts.append("stemmed")
        parts.append(f"{len(self.stopwords)} stop words")
        parts.append(f"length {self.min_length}..{self.max_length}")
        return ", ".join(parts)


def stem(word: str) -> str:
    """A small, honest suffix stripper.

    Not Porter: Porter is sixty rules over five phases, and most of what a
    search index gains from stemming comes from the plural and the common verb
    endings. Named as what it is, so nobody expects linguistic correctness.

    Applied to a fixed point, which makes it **idempotent**: stemming a term
    twice must not change it, or the query path and the index path disagree
    whenever one of them stems more often than the other. Found the hard way -
    ``agreements`` went to ``agreement`` and then to ``agree``, so a document
    stemmed once and a query stemmed once from a different starting form
    produced two different terms.
    """
    previous = word
    for _ in range(4):
        current = _strip_once(previous)
        if current == previous:
            return current
        previous = current
    return previous


def _strip_once(word: str) -> str:
    if len(word) <= 3:
        return word
    for suffix, keep in _SUFFIXES:
        if not word.endswith(suffix):
            continue
        if len(word) - len(suffix) + len(keep) < 3:
            continue
        if suffix == "s" and word.endswith(("ss", "us", "is")):
            # 'class' is not a plural of 'clas', and stripping it left a stem
            # that stemming again would strip further.
            continue
        stripped = word[: -len(suffix)] + keep
        # Undo a doubled consonant left behind by -ing/-ed: "running" to
        # "runn" to "run". Without it the stem of a word and the stem of its
        # root differ, which is the whole point of stemming.
        if (
            len(stripped) > 3
            and stripped[-1] == stripped[-2]
            and stripped[-1] not in "aeiouls"
        ):
            stripped = stripped[:-1]
        return stripped
    return word


#: Longest first, so 'ities' is not read as 'es'.
_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ities", "ity"),
    ("ively", "ive"),
    ("ingly", ""),
    ("edly", ""),
    ("ies", "y"),
    ("ied", "y"),
    ("sses", "ss"),
    ("ness", ""),
    ("ment", ""),
    ("ing", ""),
    ("ers", "er"),
    ("ed", ""),
    ("es", ""),
    ("s", ""),
)
