"""Deterministic lexical retrieval over the local knowledge chunks.

This is the phase-four delivery of the ``Retriever`` seam: the agent only needs
``search(query, filters)`` and provenance-bearing hits.  The phase-three hybrid
index (dense vectors, BM25, reranking) replaces this implementation behind the
same contract.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

from .schemas import Chunk, Hit, RetrievalFilter, RetrievalResult

_TOKEN = re.compile(r'[a-z0-9]+(?:[.\-_/][a-z0-9]+)*')
_CJK = re.compile(r'[\u4e00-\u9fff]+')


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = _TOKEN.findall(lowered)
    for block in _CJK.findall(lowered):
        tokens.extend(block)
        tokens.extend(block[index:index + 2] for index in range(len(block) - 1))
    return tokens


def load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        try:
            chunk = Chunk.model_validate(json.loads(line))
        except ValueError as exc:
            raise ValueError(f'{path}:{line_number}: invalid chunk: {exc}') from exc
        if chunk.id in seen:
            raise ValueError(f'{path}:{line_number}: duplicate chunk id {chunk.id!r}')
        seen.add(chunk.id)
        chunks.append(chunk)
    return chunks


class Retriever:
    """BM25 ranking with strict metadata filtering and no score threshold."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self._chunks = list(chunks)
        self._k1 = k1
        self._b = b
        self._tokens = [tokenize(self._searchable(chunk)) for chunk in self._chunks]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._average_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0) or 1.0
        document_frequency = Counter(token for tokens in self._tokens for token in set(tokens))
        total = len(self._chunks)
        self._idf = {token: math.log(1 + (total - count + 0.5) / (count + 0.5))
                     for token, count in document_frequency.items()}

    def search(self, query: str, filters: RetrievalFilter | None = None,
               limit: int = 5) -> RetrievalResult:
        candidates = [(chunk, tokens, length)
                      for chunk, tokens, length in zip(self._chunks, self._tokens, self._lengths)
                      if self._matches(chunk, filters)]
        if not candidates:
            return RetrievalResult(status='no_evidence', reason='no_candidates',
                                   expanded_query=query)
        query_tokens = set(tokenize(query))
        scored = []
        for chunk, tokens, length in candidates:
            frequency = Counter(tokens)
            score = sum(
                self._idf.get(token, 0.0) * frequency[token] * (self._k1 + 1) / (
                    frequency[token] + self._k1 * (1 - self._b + self._b * length
                                                   / self._average_length))
                for token in query_tokens
            )
            if score > 0:
                scored.append(Hit(chunk=chunk, score=round(score, 6)))
        scored.sort(key=lambda hit: (-hit.score, hit.chunk.id))
        if not scored:
            return RetrievalResult(status='no_evidence', reason='no_match', expanded_query=query)
        return RetrievalResult(status='ok', hits=scored[:limit], expanded_query=query)

    @staticmethod
    def _searchable(chunk: Chunk) -> str:
        parts = [chunk.text, chunk.clause or '', chunk.section or '']
        return ' '.join(part for part in parts if part)

    @staticmethod
    def _matches(chunk: Chunk, filters: RetrievalFilter | None) -> bool:
        if filters is None:
            return True
        for field in ('document_id', 'version', 'band', 'power_class'):
            wanted = getattr(filters, field)
            if wanted is not None and getattr(chunk, field) != wanted:
                return False
        return True
