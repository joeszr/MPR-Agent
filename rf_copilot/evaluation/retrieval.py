"""Deterministic retrieval baselines for the four ablation modes.

Phase three's Qdrant + BGE-M3 stack is not installed in this environment, so the
evaluation uses reproducible stand-ins: BM25, a hashed bag-of-words "dense"
vector, RRF fusion, and a lexical reranker.  The report labels them as baselines;
the production ``Retriever`` interface can be swapped in unchanged.
"""

import hashlib
import math
from collections import Counter
from typing import Any

from rf_copilot.rag.retrieve import Retriever, tokenize
from rf_copilot.rag.schemas import Chunk, RetrievalFilter

MODES = ('dense', 'bm25', 'hybrid', 'rerank')
_FILTER_FIELDS = ('document_id', 'version', 'band', 'power_class')


class BaselineRetriever:
    def __init__(self, chunks: list[Chunk], mode: str, dimension: int = 512):
        if mode not in MODES:
            raise ValueError(f'unknown retrieval mode {mode!r}; expected one of {MODES}')
        self._chunks = list(chunks)
        self._by_id = {chunk.id: chunk for chunk in chunks}
        self._mode = mode
        self._bm25 = Retriever(chunks)
        self._dimension = dimension
        self._vectors = {chunk.id: _embed(_searchable(chunk), dimension)
                         for chunk in self._chunks}
        self._tokens = {chunk.id: tokenize(_searchable(chunk)) for chunk in self._chunks}

    def search(self, query: str, filters: RetrievalFilter | None = None,
               limit: int = 5) -> list[str]:
        return [chunk_id for chunk_id, _ in self.ranked(query, filters, limit)]

    def ranked(self, query: str, filters: RetrievalFilter | None = None,
               limit: int = 5) -> list[tuple[str, float]]:
        if self._mode == 'bm25':
            return self._bm25_ranked(query, filters, limit)
        if self._mode == 'dense':
            return self._dense_ranked(query, filters, limit)
        hybrid = self._rrf([self._ids(self._bm25_ranked(query, filters, 20)),
                            self._ids(self._dense_ranked(query, filters, 20))])
        if self._mode == 'hybrid':
            return hybrid[:limit]
        return self._rerank(query, filters, hybrid[:20])[:limit]

    def _bm25_ranked(self, query: str, filters: RetrievalFilter | None,
                     limit: int) -> list[tuple[str, float]]:
        result = self._bm25.search(query, filters, limit=limit)
        return [(hit.chunk.id, hit.score) for hit in result.hits]

    def _dense_ranked(self, query: str, filters: RetrievalFilter | None,
                      limit: int) -> list[tuple[str, float]]:
        vector = _embed(tokenize(query), self._dimension)
        scored = []
        for chunk in self._chunks:
            if not _matches(chunk, filters):
                continue
            score = sum(left * right for left, right
                        in zip(vector, self._vectors[chunk.id]))
            if score > 0:
                scored.append((chunk.id, round(score, 6)))
        return sorted(scored, key=lambda item: (-item[1], item[0]))[:limit]

    def _rrf(self, rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, chunk_id in enumerate(ranking, 1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))

    def _rerank(self, query: str, filters: RetrievalFilter | None,
                candidates: list[tuple[str, float]]) -> list[tuple[str, float]]:
        query_tokens = set(tokenize(query))
        if not query_tokens or not candidates:
            return candidates
        maximum = max(score for _, score in candidates) or 1.0
        rescored = []
        for chunk_id, score in candidates:
            chunk = self._by_id[chunk_id]
            tokens = set(self._tokens[chunk_id])
            coverage = len(query_tokens & tokens) / len(query_tokens)
            phrase = 1.0 if any(len(token) > 4 and token in chunk.text.lower()
                                for token in query_tokens) else 0.0
            rescored.append((chunk_id, round(0.6 * score / maximum + 0.3 * coverage
                                             + 0.1 * phrase, 6)))
        return sorted(rescored, key=lambda item: (-item[1], item[0]))

    @staticmethod
    def _ids(items: list[tuple[str, float]]) -> list[str]:
        return [chunk_id for chunk_id, _ in items]


def _embed(tokens: list[str], dimension: int) -> list[float]:
    vector = [0.0] * dimension
    for token in tokens:
        digest = hashlib.sha1(token.encode('utf-8')).hexdigest()
        vector[int(digest[:8], 16) % dimension] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def _searchable(chunk: Chunk) -> str:
    parts = [chunk.text, chunk.clause or '', chunk.section or '']
    return ' '.join(part for part in parts if part)


def _matches(chunk: Chunk, filters: RetrievalFilter | None) -> bool:
    if filters is None:
        return True
    for field in _FILTER_FIELDS:
        wanted = getattr(filters, field)
        if wanted is not None and getattr(chunk, field) != wanted:
            return False
    return True


def frequency_summary(chunks: list[Chunk]) -> dict[str, Any]:
    return {'chunks': len(chunks), 'documents': len({chunk.document_id for chunk in chunks}),
            'versions': sorted({chunk.version for chunk in chunks}),
            'kinds': dict(Counter(chunk.kind for chunk in chunks))}
