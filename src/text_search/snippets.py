"""Snippets: the part of a document that shows why it matched.

A result list without snippets makes the user open every result to find out
which one they wanted, so this is not a nicety.

Two decisions: the window is chosen by **term density**, not by taking the
first match, because the first mention of a term is often an aside while the
passage that answers the query has several query terms close together. And
offsets come from the analyser's tokens rather than from re-finding the term
in the text, because re-finding gets it wrong everywhere the analyser changed
anything — an accent folded, a case lowered, a word stemmed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .tokenizer import Analyzer, Token

__all__ = ["Snippet", "Span", "highlight", "snippet"]


@dataclass(frozen=True)
class Span:
    """A character range in the original text that matched."""

    start: int
    end: int
    term: str


@dataclass(frozen=True)
class Snippet:
    """A window of text, with the matched spans inside it."""

    text: str
    spans: tuple[Span, ...]
    #: Whether text was cut from the start or the end, so the caller can add
    #: ellipses in its own idiom rather than having them baked in.
    truncated_start: bool = False
    truncated_end: bool = False
    matches: int = 0

    def marked(self, before: str = "[", after: str = "]") -> str:
        """The snippet with the matches wrapped, offsets applied right to left."""
        text = self.text
        for span in sorted(self.spans, key=lambda s: -s.start):
            text = text[: span.start] + before + text[span.start : span.end] + after + text[span.end :]
        return text

    def with_ellipses(self, mark: str = "...") -> str:
        return (
            (mark if self.truncated_start else "")
            + self.text
            + (mark if self.truncated_end else "")
        )


def highlight(
    text: str,
    terms: Iterable[str],
    *,
    analyzer: Analyzer | None = None,
) -> tuple[Span, ...]:
    """Every place in ``text`` where one of ``terms`` occurs.

    The terms are analysed with the same analyser as the text, so a stemmed
    index highlights the inflected form that is actually on the page.
    """
    analyzer = analyzer or Analyzer()
    wanted = {analyzer.normalise(term) for term in terms if term}
    wanted.discard("")
    if not wanted:
        return ()
    return tuple(
        Span(start=token.start, end=token.end, term=token.term)
        for token in analyzer.tokenize(text)
        if token.term in wanted
    )


def snippet(
    text: str,
    terms: Iterable[str],
    *,
    analyzer: Analyzer | None = None,
    width: int = 200,
    whole_words: bool = True,
) -> Snippet:
    """The densest window of ``text`` around the query terms."""
    if width < 1:
        raise ValueError("width must be at least 1")
    analyzer = analyzer or Analyzer()
    spans = highlight(text, terms, analyzer=analyzer)

    if not spans:
        # No match: the opening of the text is the honest fallback, since any
        # other window would suggest a match that is not there.
        window = text[:width]
        truncated = len(text) > width
        if truncated and whole_words:
            window = _trim_to_words(window, text, 0)
        return Snippet(
            text=window,
            spans=(),
            truncated_start=False,
            truncated_end=truncated,
            matches=0,
        )

    start = _densest(spans, width, len(text))
    end = min(len(text), start + width)
    if whole_words:
        start, end = _widen_to_words(text, start, end)

    inside = tuple(
        Span(start=span.start - start, end=span.end - start, term=span.term)
        for span in spans
        if span.start >= start and span.end <= end
    )
    return Snippet(
        text=text[start:end],
        spans=inside,
        truncated_start=start > 0,
        truncated_end=end < len(text),
        matches=len(spans),
    )


def _densest(spans: Sequence[Span], width: int, length: int) -> int:
    """The window start containing the most matched spans.

    Ties go to the earliest window: with two equally good passages, the one
    nearer the top of the document is the one the author put first.
    """
    best_start = max(0, spans[0].start - width // 4)
    best_count = -1
    for span in spans:
        start = max(0, min(span.start - width // 4, length - width))
        start = max(0, start)
        end = start + width
        count = sum(1 for other in spans if start <= other.start and other.end <= end)
        if count > best_count:
            best_count = count
            best_start = start
    return best_start


def _widen_to_words(text: str, start: int, end: int) -> tuple[int, int]:
    """Move the edges to word boundaries, so no snippet begins mid-word."""
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return start, end


def _trim_to_words(window: str, text: str, start: int) -> str:
    if start + len(window) >= len(text):
        return window
    cut = window.rfind(" ")
    return window[:cut] if cut > 0 else window
