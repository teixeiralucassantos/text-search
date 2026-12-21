"""Full-text search over an inverted index: BM25 ranking, phrases and snippets."""

from .index import Hit, Index, Posting, SearchError
from .snippets import Snippet, Span, highlight, snippet
from .tokenizer import ENGLISH_STOPWORDS, Analyzer, Token, stem

__version__ = "0.1.0"

__all__ = [
    "Analyzer",
    "ENGLISH_STOPWORDS",
    "Hit",
    "Index",
    "Posting",
    "SearchError",
    "Snippet",
    "Span",
    "Token",
    "highlight",
    "snippet",
    "stem",
]
