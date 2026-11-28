"""Hybrid retrieval over the knowledge chunks.

One request runs:

1. strict metadata filtering → the candidate set (a filtered field that a chunk leaves
   empty excludes that chunk);
2. glossary expansion for the lexical leg (Chinese aliases → ``ACLR Adjacent Channel ...``);
3. BM25 and dense recall, **both restricted to the same candidate set**, ``recall_k`` each;
4. reciprocal-rank fusion (``k = 60``), the top ``rerank_k`` reranked by a cross-encoder;
5. ``clarify`` when the caller gave no version and one document answers in several
   versions on a threshold-like question; ``no_evidence`` when nothing matches or the top
   score is below the threshold calibrated for *this* index.

Any missing or failing component degrades the request instead of failing it: the result
says which mode actually ran and why (``warnings``).  Degraded results are not cached.
"""

import hashlib
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from .corpus import corpus_sha256, load_chunks  # noqa: F401  (load_chunks re-exported)
from .glossary import Glossary
from .schemas import Chunk, Contract, Hit, IndexVersion, RetrievalFilter, RetrievalResult

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r'[a-z0-9]+(?:[.\-_/][a-z0-9]+)*')
_CJK = re.compile(r'[一-鿿]+')
_THRESHOLD_WORDS = re.compile(r'\blimits?\b|限值|\bdBm?\b|%', re.I)

MODES = ('dense', 'bm25', 'hybrid', 'rerank')
Mode = Literal['dense', 'bm25', 'hybrid', 'rerank']
CACHE_PREFIX = 'rf:retrieval:'
CACHE_TTL_S = 3600
_FILTER_FIELDS = ('document_id', 'version', 'band', 'power_class')
_TRANSIENT = frozenset({'dense_unavailable', 'rerank_unavailable'})


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = _TOKEN.findall(lowered)
    for block in _CJK.findall(lowered):
        tokens.extend(block)
        tokens.extend(block[index:index + 2] for index in range(len(block) - 1))
    return tokens


class RetrievalConfig(Contract):
    recall_k: int = Field(default=20, gt=0)
    rerank_k: int = Field(default=20, gt=0)
    final_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    # Chunk length the index was built with; part of IndexVersion.
    chunk_tokens: int = Field(default=250, gt=0)
    mode: Mode = 'rerank'
    score_threshold: float | None = None
    # The threshold is only meaningful for the index (corpus + models) and the mode whose
    # score scale it was calibrated on (RRF ~0.03, cross-encoder 0-1, BM25 unbounded).
    threshold_index_suffix: str | None = None
    threshold_mode: Mode | None = None

    @model_validator(mode='after')
    def threshold_names_its_mode(self) -> 'RetrievalConfig':
        if self.score_threshold is not None and self.threshold_mode is None:
            raise ValueError('score_threshold requires threshold_mode')
        return self


def load_retrieval_config(path: Path) -> RetrievalConfig:
    return RetrievalConfig.model_validate_json(path.read_text(encoding='utf-8'))


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Σ 1/(k + rank), rank starting at 1; ties broken by id."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _searchable(chunk: Chunk) -> str:
    parts = [chunk.text, chunk.clause or '', chunk.section or '']
    return ' '.join(part for part in parts if part)


def _matches(chunk: Chunk, filters: RetrievalFilter | None) -> bool:
    if filters is None:
        return True
    for name in _FILTER_FIELDS:
        wanted = getattr(filters, name)
        if wanted is not None and getattr(chunk, name) != wanted:
            return False
    return True


class _BM25:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self._k1, self._b = k1, b
        self._tokens = {c.id: Counter(tokenize(_searchable(c))) for c in chunks}
        self._lengths = {cid: sum(tf.values()) for cid, tf in self._tokens.items()}
        self._average = (sum(self._lengths.values()) / len(self._lengths)
                         if self._lengths else 0.0) or 1.0
        frequency = Counter(token for tf in self._tokens.values() for token in tf)
        total = len(self._tokens)
        self._idf = {token: math.log(1 + (total - count + 0.5) / (count + 0.5))
                     for token, count in frequency.items()}

    def rank(self, query: str, candidate_ids: Sequence[str], limit: int) -> list[tuple[str, float]]:
        query_tokens = set(tokenize(query))
        scored = []
        for cid in candidate_ids:
            tf, length = self._tokens[cid], self._lengths[cid]
            score = sum(self._idf.get(t, 0.0) * tf[t] * (self._k1 + 1) / (
                tf[t] + self._k1 * (1 - self._b + self._b * length / self._average))
                for t in query_tokens)
            if score > 0:
                scored.append((cid, round(score, 6)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]


class Retriever:
    """``search(query, filters)`` is the seam the agent and the evaluation share."""

    def __init__(self, chunks: Sequence[Chunk], glossary: Glossary | None = None,
                 config: RetrievalConfig | None = None, *, embedder=None, store=None,
                 reranker=None, index_version: IndexVersion | None = None, cache=None,
                 startup_warnings: Sequence[str] = ()):
        self._chunks = {c.id: c for c in chunks}
        self._order = [c.id for c in chunks]
        self._glossary = glossary or Glossary([])
        # Without an explicit config the retriever is plain BM25 (tests, scripted demos).
        self.config = config or RetrievalConfig(mode='bm25')
        self._embedder, self._store, self._reranker = embedder, store, reranker
        self.index_version = index_version
        self._cache = cache
        self.startup_warnings = list(startup_warnings)
        self.cache_hits = 0
        self._bm25 = _BM25(chunks)
        self._corpus_sha256 = corpus_sha256(chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return [self._chunks[cid] for cid in self._order]

    @property
    def index_suffix(self) -> str | None:
        return self.index_version.suffix() if self.index_version else None

    def search(self, query: str, filters: RetrievalFilter | None = None, limit: int = 5,
               mode: str | None = None) -> RetrievalResult:
        requested = mode or self.config.mode
        if requested not in MODES:
            raise ValueError(f'unknown retrieval mode {requested!r}; expected one of {MODES}')
        key = self._cache_key(query, filters, limit, requested)
        cached = self._cache_get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        result = self._search(query, filters, limit, requested)
        if not _TRANSIENT.intersection(result.warnings):
            self._cache_set(key, result)
        return result

    # --- pipeline ------------------------------------------------------------------------

    def _search(self, query: str, filters: RetrievalFilter | None, limit: int,
                requested: str) -> RetrievalResult:
        warnings = list(self.startup_warnings)
        expanded = self._glossary.expand(query)
        candidates = [cid for cid in self._order if _matches(self._chunks[cid], filters)]
        if not candidates:
            return RetrievalResult(status='no_evidence', reason='no_candidates',
                                   expanded_query=expanded.text, mode=requested,
                                   warnings=warnings)
        mode = requested
        recall_k = self.config.recall_k
        lexical = (self._bm25.rank(expanded.text, candidates, recall_k)
                   if mode != 'dense' else [])
        dense: list[tuple[str, float]] = []
        if mode != 'bm25':
            try:
                dense = self._dense(query, candidates, recall_k)
            except Exception as exc:  # noqa: BLE001 - any failure degrades to BM25
                logger.warning('dense recall unavailable: %s', exc)
                warnings.append('dense_unavailable')
                mode = 'bm25'
                lexical = self._bm25.rank(expanded.text, candidates, recall_k)

        if mode == 'bm25':
            ranked = lexical
        elif mode == 'dense':
            ranked = dense
        else:
            ranked = rrf([[cid for cid, _ in lexical], [cid for cid, _ in dense]],
                         self.config.rrf_k)[:self.config.rerank_k]
            if mode == 'rerank':
                reranked = self._rerank(query, ranked, warnings)
                if reranked is None:
                    mode = 'hybrid'
                else:
                    ranked = reranked

        if not ranked:
            return RetrievalResult(status='no_evidence', reason='no_match',
                                   expanded_query=expanded.text, mode=mode, warnings=warnings)
        hits = [Hit(chunk=self._chunks[cid], score=round(score, 6))
                for cid, score in ranked[:limit]]
        common = dict(hits=hits, expanded_query=expanded.text, mode=mode, warnings=warnings)

        threshold = self.config.score_threshold
        if threshold is not None:
            calibrated = (self.config.threshold_index_suffix == self.index_suffix
                          and mode == self.config.threshold_mode)
            if not calibrated:
                warnings.append('threshold_uncalibrated')
            elif hits[0].score < threshold:
                return RetrievalResult(status='no_evidence', reason='below_threshold', **common)

        conflicts = self._version_conflicts(hits)
        if conflicts and (filters is None or filters.version is None) and (
                _THRESHOLD_WORDS.search(query) or any(
                    h.chunk.is_table or _THRESHOLD_WORDS.search(h.chunk.text) for h in hits)):
            reason = '; '.join(f'{doc}: {", ".join(versions)}'
                               for doc, versions in conflicts.items())
            return RetrievalResult(status='clarify', reason=f'multiple versions — {reason}',
                                   **common)
        return RetrievalResult(status='ok', **common)

    def _dense(self, query: str, candidates: list[str], limit: int) -> list[tuple[str, float]]:
        if self._embedder is None or self._store is None or self.index_version is None:
            raise LookupError('no embedder or vector index configured')
        vector = self._embedder.encode([query])[0]
        hits = self._store.search(self.index_version, vector, set(candidates), limit)
        allowed = set(candidates)
        if any(cid not in allowed for cid, _ in hits):
            raise ValueError('vector store returned a chunk outside the candidate set')
        return hits

    def _rerank(self, query: str, ranked: list[tuple[str, float]],
                warnings: list[str]) -> list[tuple[str, float]] | None:
        if self._reranker is None:
            warnings.append('rerank_unavailable')
            return None
        texts = [self._chunks[cid].text for cid, _ in ranked]
        try:
            scores = self._reranker.score(query, texts)
        except Exception as exc:  # noqa: BLE001 - keep the fused order
            logger.warning('rerank unavailable: %s', exc)
            warnings.append('rerank_unavailable')
            return None
        if len(scores) != len(ranked):
            raise ValueError(f'reranker returned {len(scores)} scores for {len(ranked)} '
                             'candidates; it may only reorder existing candidates')
        rescored = [(cid, float(score)) for (cid, _), score in zip(ranked, scores)]
        rescored.sort(key=lambda item: (-item[1], item[0]))
        return rescored

    @staticmethod
    def _version_conflicts(hits: list[Hit]) -> dict[str, list[str]]:
        versions: dict[str, set[str]] = {}
        for hit in hits:
            versions.setdefault(hit.chunk.document_id, set()).add(hit.chunk.version)
        return {doc: sorted(v) for doc, v in versions.items() if len(v) > 1}

    # --- cache ---------------------------------------------------------------------------

    def _cache_key(self, query: str, filters: RetrievalFilter | None, limit: int,
                   mode: str) -> str:
        payload: dict[str, Any] = {
            'query': query, 'filters': filters.model_dump() if filters else None,
            'limit': limit, 'mode': mode, 'glossary': self._glossary.sha256,
            'index': self.index_suffix, 'corpus': self._corpus_sha256,
            'config': self.config.model_dump(),
            'startup': self.startup_warnings,
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return CACHE_PREFIX + hashlib.sha256(canonical.encode('utf-8')).hexdigest()

    def _cache_get(self, key: str) -> RetrievalResult | None:
        if self._cache is None:
            return None
        try:
            raw = self._cache.get(key)
            return RetrievalResult.model_validate_json(raw) if raw else None
        except Exception as exc:  # noqa: BLE001 - the cache is an optimisation
            logger.warning('retrieval cache read failed: %s', exc)
            return None

    def _cache_set(self, key: str, result: RetrievalResult) -> None:
        if self._cache is None:
            return
        try:
            self._cache.setex(key, CACHE_TTL_S, result.model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.warning('retrieval cache write failed: %s', exc)
