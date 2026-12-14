##Similarity search

"""Stage: Retrieval. A small TF-IDF similarity search over retailer listings.

This is the "near peer / similarity search" piece from the instructor feedback:
given a query built from the Amazon product, rank a retailer's listings by how
similar they are, so the agent sees the same product *and* comparable ones.

Pure Python on purpose: no extra model to load next to the 9B LLM on a 16 GB
Mac. It can later be swapped for an embedding model behind the same function.
"""
from __future__ import annotations
import math
import re
from collections import Counter

STOPWORDS = {
    "a", "an", "and", "the", "with", "for", "of", "to", "in", "on", "by", "or", "&", "-",
    "set", "new", "pack", "inch", "piece", "pieces",
}
TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")

##splitting text into words
def tokens(text: str) -> list[str]:
    """'Stanley 40oz H2.0' -> ['stanley', '40', 'oz', 'h', '2.0']"""
    return [t for t in TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS]

##scores how important each one is
def _tfidf_vectors(docs_tokens: list[list[str]], query_tokens: list[str]):
    n = len(docs_tokens)
    df = Counter()
    for toks in docs_tokens:
        df.update(set(toks))
    idf = {t: math.log((1 + n) / (1 + df[t])) + 1.0 for t in df}

    def vec(toks):
        tf = Counter(toks)
        v = {t: (1 + math.log(c)) * idf.get(t, 0.0) for t, c in tf.items() if t in idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    return [vec(d) for d in docs_tokens], vec(query_tokens)

##ranks how similar they are
def rank(query: str, documents: list[str]) -> list[float]:
    """Cosine similarity (0-1) between the query and each document."""
    if not documents:
        return []
    doc_toks = [tokens(d) for d in documents]
    doc_vecs, q = _tfidf_vectors(doc_toks, tokens(query))
    return [min(1.0, sum(q.get(t, 0.0) * w for t, w in dv.items())) for dv in doc_vecs]
