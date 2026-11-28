"""Versioned vector index: idempotent ingest, dimension checks, filtered search."""

import numpy as np
import pytest

from rf_copilot.rag.embedding import HashEmbedder
from rf_copilot.rag.ingest import build_index, index_version_for
from rf_copilot.rag.rerank import KeywordReranker
from rf_copilot.rag.store import InMemoryVectorStore


def test_hash_embedder_is_deterministic_and_normalised():
    emb = HashEmbedder(32)
    a, b = emb.encode(['ACLR limit']), emb.encode(['ACLR limit'])
    assert a.dtype == np.float32 and a.shape == (1, 32)
    assert np.allclose(a, b) and np.isclose(np.linalg.norm(a[0]), 1.0)


def test_reingest_is_idempotent(chunks4, version):
    store = InMemoryVectorStore()
    emb = HashEmbedder(version.dimension)
    assert build_index(chunks4, version, emb, store) == 4
    assert build_index(chunks4, version, emb, store) == 4 and store.count(version) == 4


def test_dimension_mismatch_rejected(chunks4, version):
    with pytest.raises(ValueError, match='dimension'):
        build_index(chunks4, version, HashEmbedder(version.dimension + 1), InMemoryVectorStore())


def test_search_respects_allowed_ids(chunks4, version):
    store = InMemoryVectorStore()
    emb = HashEmbedder(version.dimension)
    build_index(chunks4, version, emb, store)
    hits = store.search(version, emb.encode(['ACLR'])[0], {'a1'}, limit=5)
    assert [cid for cid, _ in hits] == ['a1']


def test_empty_allowed_ids_returns_nothing(chunks4, version):
    store = InMemoryVectorStore()
    emb = HashEmbedder(version.dimension)
    build_index(chunks4, version, emb, store)
    assert store.search(version, emb.encode(['ACLR'])[0], set(), limit=5) == []


def test_new_version_does_not_see_old_index(chunks4, version):
    store = InMemoryVectorStore()
    build_index(chunks4, version, HashEmbedder(version.dimension), store)
    assert store.exists(version)
    assert not store.exists(version.model_copy(update={'chunk_tokens': 125}))


def test_index_version_reflects_corpus_and_models(chunks4):
    emb = HashEmbedder(64)
    v1 = index_version_for(chunks4, emb, KeywordReranker(), chunk_tokens=250)
    v2 = index_version_for(chunks4[:3], emb, KeywordReranker(), chunk_tokens=250)
    assert v1.dimension == 64 and v1.embedding_model == emb.model_id
    assert v1.suffix() != v2.suffix()


def test_keyword_reranker_scores_overlap():
    scores = KeywordReranker().score('ACLR limit', ['ACLR limit is 30 dB', 'EVM 3.5 %'])
    assert scores[0] > scores[1]
