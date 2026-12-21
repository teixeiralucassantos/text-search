# text-search

Full-text search over an inverted index: BM25 ranking across weighted fields,
phrase queries that survive stop words, and snippets that show why a document
matched.

## Problem

`"term" in text` over a list of documents is a linear scan with no ranking, so
the result is "these 400 documents contain the word" in arbitrary order. Adding
a naive score makes it worse in specific ways:

- Raw term frequency is linear, so a document with the term 200 times scores
  100 times one with it twice. Nobody means that.
- Without length normalisation the longest document wins every query by virtue
  of being long.
- A title match and a body match count the same, so the only way to weight a
  title is to repeat its text in the body — which then corrupts the length
  statistics.
- The query is analysed differently from the documents, so `Café` matches
  nothing. This is the single most common search bug there is.
- Phrase search needs positions, and retrofitting them means rebuilding the
  index.
- With no snippet, the user opens every result to find out which one they
  wanted.

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.10+. No runtime dependencies.

## Usage

```python
from text_search import Index, snippet

index = Index(fields={"title": 3.0, "body": 1.0})
index.add("tutorial", {
    "title": "A Python tutorial for beginners",
    "body": "Python is a high-level programming language...",
})

for hit in index.search("python programming"):
    document = index.document(hit.document)
    piece = snippet(document["body"], hit.matched, width=90)
    print(f"{hit.score:6.3f}  {document['title']}")
    print(f"        {piece.marked('[', ']')}")
```

```
 2.010  A Python tutorial for beginners
        [Python] is a high-level [programming] language. This tutorial covers variables
```

### Query syntax

| Query                    | Means                                        |
| ------------------------ | -------------------------------------------- |
| `python language`        | either term; more matched ranks higher        |
| `"programming language"` | the words in place, within one field          |
| `python -snake`          | exclude documents containing `snake`          |
| `+rice programming`      | `rice` is mandatory, `programming` scores     |
| `-"state of the art"`     | exclude the phrase                            |

### Explaining a ranking

```python
print(index.search("python programming")[0].explain())
```

```
tutorial: 2.0095
    python: 1.1891
    programming: 0.8203
    fields: body 1.258, title 0.751
```

### Analysis

```python
from text_search import Analyzer

Index(analyzer=Analyzer(stem_words=True))   # 'runs' finds 'running'
Index(analyzer=Analyzer(fold_accents=False))
Index(analyzer=Analyzer(stopwords=frozenset()))
```

## Decisions worth knowing

**One analyser does documents and queries.** A query analysed differently is
the commonest search bug there is, so the analyser is one object and `search`
runs it over the query. The test suite asserts that every term the index holds
finds its own document.

**Positions are recorded for every term, not just counts.** Phrase search is
the first thing anyone asks for after "it works", and retrofitting positions
means rebuilding the index.

**Positions are counted before stop words are dropped**, so the document keeps
the gap a stop word left — otherwise "to be or not to be" and "be not be" are
the same sequence.

**A phrase carries each term's offset, not merely its order.** Because
documents keep stop-word gaps, a query with its stop words simply removed asks
for `state` immediately followed by `art`, and `"state of the art"` matches
nothing — which is most phrases people type. The phrase therefore keeps the
positions the analyser gave it. The honest consequence: any single word fills
that gap, so `"state of the art"` also matches "state of all art". Lucene
behaves the same way for the same reason.

**A phrase never spans two fields.** A match crossing the end of the title
into the body is not a phrase, and treating it as one is a false positive
nobody can explain.

**BM25, with `k1` and `b` exposed.** Frequency saturates, so 200 occurrences
are worth more than two but not 100 times more; length is normalised, so a
long document does not win by being long. The defaults (1.2, 0.75) are what
twenty years of retrieval work converged on; the right values depend on
whether the documents are tweets or contracts.

**`idf` is clamped at zero.** The textbook formula goes negative for a term in
more than half the documents, which lets a document *lose* points for
containing a query term — a result nobody has ever wanted to explain.

**Fields are scored separately and combined by weight.** The only honest way
to say a title means more; repeating the title text in the body corrupts the
length statistics it depends on.

**Adding a document twice replaces it.** Appending would silently double every
term frequency, and that document would then win every query for reasons
nobody can see.

**Ties break on the document name.** A ranking that shuffles between runs
cannot be tested or trusted.

**Every hit carries its per-term and per-field contributions.** "Why is this
fourth?" has no answer without them.

**The stop list is short on purpose.** Long lists break phrase search —
dropping `the` makes "the who" unsearchable — and the recall they buy is small
once ranking discounts common terms anyway.

**Stemming is off by default and is a fixed-point transform.** It is lossy, so
a caller should know it is on before wondering why "ironing" and "iron" are
one term. Applying it to a fixed point makes it idempotent, which it must be:
otherwise the query path and the index path disagree whenever one stems more
often than the other.

**Snippet offsets come from the analyser's tokens**, not from re-finding the
term in the text. Re-finding is wrong everywhere the analyser changed
something — an accent folded, a case lowered, a word stemmed — and a stemmed
index must still highlight the inflected form on the page.

**The snippet window is chosen by term density**, not by taking the first
match: the first mention of a term is often an aside, while the passage that
answers the query has several query terms close together. Ties go to the
earlier window.

**Truncation is reported, not decorated.** `truncated_start` and
`truncated_end` are flags, so the caller adds ellipses in its own idiom rather
than finding `...` baked into the text.

**With no match, the snippet is the opening of the text.** Any other window
would suggest a match that is not there.

**Marks are applied right to left.** Left to right shifts every later offset
by the length of the markup.

## Architecture

| Module         | Responsibility                                          |
| -------------- | ------------------------------------------------------- |
| `tokenizer.py` | Text to terms, with positions and character offsets.      |
| `index.py`     | Postings, statistics, BM25, query parsing, phrases.       |
| `snippets.py`  | Highlighting and the densest window around the matches.   |

```
src/text_search/
    __init__.py  tokenizer.py  index.py  snippets.py
tests/
    test_tokenizer.py  test_index.py  test_snippets.py
```

## Tests

```bash
pytest
```

143 tests. Bugs they caught:

- **Phrases containing stop words matched nothing.** Documents kept the gap a
  dropped stop word left; queries did not. `"state of the art"` — the example
  in the tests — found nothing at all.
- **The stemmer was not idempotent.** `agreements` → `agreement` → `agree`,
  and `classes` → `class` → `clas`, so a term stemmed on one path and twice on
  another produced two different terms.
- **`class`, `glass` and `bonus` lost their final `s`**, which the plural rule
  had no business touching.

## Known limitations

- **In memory, single process.** No persistence, no incremental flush to disk,
  no concurrent writers; a restart re-indexes everything.
- **No fuzzy matching, no prefix or wildcard queries**, and no "did you mean".
- **No boolean grouping.** There is no `(a OR b) AND c`: terms are OR by
  default, `+` requires and `-` excludes, and that is all.
- **No proximity search** beyond exact phrases — no "these words within five
  of each other".
- **`remove` scans the whole vocabulary**, so deleting many documents from a
  large index is slow.
- **No field-scoped queries** such as `title:python`.
- **The stemmer is a short suffix stripper**, not Porter or Snowball, and it
  is English-shaped. `-ly` is not stripped at all, since doing it safely needs
  the syllable measure Porter uses.
- **Stop words are English.** Another language needs its own list passed in.
- **No numeric or date fields, no filters, no facets, no sorting by anything
  but score.**

## License

MIT — see [LICENSE](LICENSE).
