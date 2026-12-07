"""A dependency-free vector retriever for demonstration purposes.

Real deployments swap this for an embedding model + vector database, but the
interface (add documents -> query -> ranked chunks) stays the same. Hashing is
done with zlib.crc32 so results are stable across runs.
"""

import math
import re
import zlib
from collections import Counter

_WORD = re.compile(r"\w+")
_BUCKETS = 2**20


def _hash_token(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) % _BUCKETS


def _vectorize(text: str) -> dict[int, float]:
    """Bag-of-hashed-ngrams -> L2-normalized sparse vector."""
    tokens = _WORD.findall(text.lower())
    bigrams = [a + "_" + b for a, b in zip(tokens, tokens[1:])]
    counts = Counter(tokens + bigrams)
    norm = math.sqrt(sum(c * c for c in counts.values())) or 1.0
    return {_hash_token(tok): c / norm for tok, c in counts.items()}


def _cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if not a or not b:
        return 0.0
    return sum(a[k] * b[k] for k in a.keys() & b.keys())


class Retriever:
    def __init__(self, documents: list[str]):
        self._docs = documents
        self._vecs = [_vectorize(d) for d in documents]

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        q = _vectorize(query)
        scored = [
            (self._docs[i], _cosine(q, self._vecs[i]))
            for i in range(len(self._docs))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(text, score) for text, score in scored[:top_k] if score > 0]
