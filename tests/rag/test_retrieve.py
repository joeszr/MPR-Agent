"""Production retriever: strict filters, one candidate set for every leg, RRF, rerank,
clarify, calibrated threshold, cache and explicit degradation."""

import json

import numpy as np
import pytest

from rf_copilot.rag.embedding import HashEmbedder
from rf_copilot.rag.glossary import Glossary, GlossaryEntry
from rf_copilot.rag.ingest import build_index, index_version_for
from rf_copilot.rag.rerank import KeywordReranker
from rf_copilot.rag.retrieve import (RetrievalConfig, Retriever, load_retrieval_config, rrf,
                                     tokenize)
from rf_copilot.rag.schemas import Chunk, RetrievalFilter
from rf_copilot.rag.store import InMemoryVectorStore

from .conftest import make_chunk

# --- the original BM25 behaviour (no models, default config) ------------------------------


def _note(chunk_id: str, text: str, version: str = 'A') -> Chunk:
    return Chunk(id=chunk_id, text=text, document_id='doc', version=version, kind='project_note')


NOTES = [
    _note('aclr-a', 'ACLR limit for the CP waveform is 31 dB', version='A'),
    _note('aclr-b', 'ACLR limit for the CP waveform is 30 dB', version='B'),
    _note('evm-a', 'EVM limit for 256QAM is 3.5 %', version='A'),
]


def test_best_lexical_match_ranks_first():
    result = Retriever(NOTES).search('256QAM EVM')
    assert result.status == 'ok' and result.mode == 'bm25' and result.warnings == []
    assert result.hits[0].chunk.id == 'evm-a'


def test_filters_are_strict():
    result = Retriever(NOTES).search('ACLR limit', RetrievalFilter(version='B'))
    assert [hit.chunk.id for hit in result.hits] == ['aclr-b']


def test_filter_without_candidates_is_no_evidence():
    result = Retriever(NOTES).search('ACLR', RetrievalFilter(version='Z'))
    assert result.status == 'no_evidence' and result.reason == 'no_candidates'


def test_query_without_shared_terms_is_no_evidence():
    result = Retriever(NOTES).search('weather forecast tomorrow')
    assert result.status == 'no_evidence' and result.reason == 'no_match' and not result.hits


def test_cjk_is_split_into_characters_and_bigrams():
    assert tokenize('邻道') == ['邻', '道', '邻道']


# --- fixtures for the hybrid stack --------------------------------------------------------

GLOSSARY = Glossary([
    GlossaryEntry(term='ACLR', expansion='Adjacent Channel Leakage Ratio',
                  zh_aliases=['邻道泄漏比'], source='test'),
    GlossaryEntry(term='MPR', expansion='Maximum Power Reduction',
                  zh_aliases=['最大功率回退'], source='test'),
])

AB = [
    make_chunk('a-aclr', 'Table 6.5.2.4.1-1 NR ACLR limit PC3 100 MHz 30 dB', 'A', is_table=True),
    make_chunk('a-mpr', 'Maximum power reduction for PC3 with 256QAM is 3.5 dB', 'A'),
    make_chunk('a-evm', 'EVM requirement for 256QAM', 'A'),
    make_chunk('b-aclr', 'Table 6.5.2.4.1-1 NR ACLR limit PC3 100 MHz 31 dB', 'B', is_table=True),
    make_chunk('b-mpr', 'Maximum power reduction for PC3 with 256QAM is 3 dB', 'B'),
]


class DictCache:
    """The two Redis calls the retriever uses."""

    def __init__(self):
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    def get(self, key):
        return self.data.get(key)

    def setex(self, key, ttl, value):
        self.data[key], self.ttls[key] = value, ttl


class BrokenStore(InMemoryVectorStore):
    def search(self, *args, **kwargs):
        raise ConnectionError('qdrant down')


class RogueReranker(KeywordReranker):
    def score(self, query, texts):
        return super().score(query, texts) + [99.0]


class SemanticEmbedder(HashEmbedder):
    """Texts about power reduction (in either language) share one direction."""

    def encode(self, texts):
        base = super().encode(texts)
        for row, text in enumerate(texts):
            if '功率回退' in text or 'power reduction' in text.lower():
                base[row] = 0.0
                base[row, 0] = 1.0
        return base


def _hybrid(chunks=AB, *, embedder=None, store=None, reranker=None, config=None, cache=None,
            glossary=GLOSSARY, index_store=None):
    embedder = embedder or HashEmbedder(64)
    reranker = reranker if reranker is not None else KeywordReranker()
    version = index_version_for(chunks, embedder, reranker, chunk_tokens=250)
    store = store if store is not None else InMemoryVectorStore()
    build_index(chunks, version, embedder, index_store or store)
    if index_store is not None:
        store._collections = index_store._collections
    return Retriever(chunks, glossary, config or RetrievalConfig(), embedder=embedder,
                     store=store, reranker=reranker, index_version=version, cache=cache)


@pytest.fixture
def retriever_ab():
    return _hybrid()


@pytest.fixture
def retriever_ab_cached():
    return _hybrid(cache=DictCache())


@pytest.fixture
def retriever_ab_semantic():
    return _hybrid(embedder=SemanticEmbedder(64))


@pytest.fixture
def retriever_unknown_band():
    chunks = [make_chunk('n78', 'ACLR limit for n78 is 30 dB', 'A', band='n78'),
              make_chunk('any', 'ACLR limit for any band is 30 dB', 'A')]
    return _hybrid(chunks)


@pytest.fixture
def retriever_rogue_reranker():
    return _hybrid(reranker=RogueReranker())


@pytest.fixture
def retriever_broken_store():
    return _hybrid(store=BrokenStore(), index_store=InMemoryVectorStore())


def _threshold(suffix_of):
    embedder, reranker = HashEmbedder(64), KeywordReranker()
    suffix = index_version_for(AB, embedder, reranker, chunk_tokens=250).suffix()
    return _hybrid(config=RetrievalConfig(score_threshold=0.5, threshold_mode='rerank',
                                          threshold_index_suffix=suffix_of(suffix)))


@pytest.fixture
def retriever_with_threshold():
    return _threshold(lambda suffix: suffix)


@pytest.fixture
def retriever_threshold_other_suffix():
    return _threshold(lambda suffix: 'other-index')


# --- behaviour ----------------------------------------------------------------------------


def test_rrf_uses_both_rankings():
    fused = rrf([['a', 'b'], ['b']])
    assert fused[0] == ('b', pytest.approx(1 / 62 + 1 / 61))
    assert [cid for cid, _ in fused] == ['b', 'a']


def test_rrf_ties_break_by_id():
    assert [cid for cid, _ in rrf([['z'], ['a']])] == ['a', 'z']


def test_version_filter_holds_across_all_modes(retriever_ab):
    for mode in ('dense', 'bm25', 'hybrid', 'rerank'):
        r = retriever_ab.search('ACLR limit', RetrievalFilter(version='A'), mode=mode)
        assert r.hits and all(h.chunk.version == 'A' for h in r.hits), mode
        assert r.mode == mode and r.warnings == [], mode


def test_version_filter_holds_through_cache(retriever_ab_cached):
    retriever_ab_cached.search('ACLR limit', RetrievalFilter(version='B'))
    r = retriever_ab_cached.search('ACLR limit', RetrievalFilter(version='A'))
    assert all(h.chunk.version == 'A' for h in r.hits)
    assert retriever_ab_cached.cache_hits == 0


def test_repeated_query_is_served_from_cache(retriever_ab_cached):
    first = retriever_ab_cached.search('ACLR limit', RetrievalFilter(version='A'))
    second = retriever_ab_cached.search('ACLR limit', RetrievalFilter(version='A'))
    assert retriever_ab_cached.cache_hits == 1 and second == first
    cache = retriever_ab_cached._cache
    assert all(key.startswith('rf:retrieval:') for key in cache.data)
    assert set(cache.ttls.values()) == {3600}


def test_cache_failure_does_not_fail_search():
    class Exploding(DictCache):
        def get(self, key):
            raise ConnectionError('redis down')

        def setex(self, key, ttl, value):
            raise ConnectionError('redis down')

    assert _hybrid(cache=Exploding()).search('ACLR', RetrievalFilter(version='A')).hits


def test_missing_version_with_conflicting_thresholds_clarifies(retriever_ab):
    r = retriever_ab.search('ACLR limit for PC3', RetrievalFilter())
    assert r.status == 'clarify' and 'A' in r.reason and 'B' in r.reason


def test_versions_of_different_documents_do_not_clarify():
    chunks = [make_chunk('spec', 'ACLR limit is 30 dB', '17.10.0'),
              Chunk(id='note', text='ACLR limit is 31 dB', document_id='notes',
                    version='project-v1', kind='project_note')]
    assert _hybrid(chunks).search('ACLR limit').status == 'ok'


def test_unknown_field_excluded_when_filtered(retriever_unknown_band):
    r = retriever_unknown_band.search('ACLR', RetrievalFilter(version='A', band='n78'))
    assert r.hits and all(h.chunk.band == 'n78' for h in r.hits)


def test_reranker_cannot_inject(retriever_rogue_reranker):
    with pytest.raises(ValueError):
        retriever_rogue_reranker.search('ACLR', RetrievalFilter(version='A'))


def test_zh_query_expands_for_bm25(retriever_ab):
    r = retriever_ab.search('邻道泄漏比的限值', RetrievalFilter(version='A'), mode='bm25')
    assert r.hits and 'ACLR' in r.expanded_query
    assert r.hits[0].chunk.id == 'a-aclr'


def test_unexpanded_zh_query_still_recalls_via_dense(retriever_ab_semantic):
    r = retriever_ab_semantic.search('功率回退的要求', RetrievalFilter(version='A'), mode='dense')
    assert r.hits and r.hits[0].chunk.id == 'a-mpr'


def test_dense_failure_degrades_to_bm25(retriever_broken_store):
    r = retriever_broken_store.search('ACLR', RetrievalFilter(version='A'))
    assert r.mode == 'bm25' and 'dense_unavailable' in r.warnings and r.hits


def test_missing_models_degrade_without_error():
    r = Retriever(AB, GLOSSARY, RetrievalConfig(mode='rerank')).search(
        'ACLR', RetrievalFilter(version='A'))
    assert r.mode == 'bm25' and 'dense_unavailable' in r.warnings and r.hits


def test_reranker_failure_keeps_hybrid_order():
    class Failing(KeywordReranker):
        def score(self, query, texts):
            raise RuntimeError('oom')

    r = _hybrid(reranker=Failing()).search('ACLR', RetrievalFilter(version='A'))
    assert r.mode == 'hybrid' and 'rerank_unavailable' in r.warnings and r.hits


def test_degraded_results_are_not_cached():
    cache = DictCache()
    retriever = _hybrid(store=BrokenStore(), index_store=InMemoryVectorStore(), cache=cache)
    retriever.search('ACLR', RetrievalFilter(version='A'))
    assert cache.data == {}


def test_startup_warnings_are_reported_on_every_result():
    retriever = Retriever(NOTES, startup_warnings=['models_missing'])
    assert retriever.startup_warnings == ['models_missing']
    assert 'models_missing' in retriever.search('ACLR').warnings


def test_below_threshold_is_no_evidence(retriever_with_threshold):
    r = retriever_with_threshold.search('weather tomorrow', RetrievalFilter(version='A'))
    assert r.status == 'no_evidence' and r.reason == 'below_threshold'


def test_above_threshold_is_ok(retriever_with_threshold):
    assert retriever_with_threshold.search('ACLR limit PC3',
                                           RetrievalFilter(version='A')).status == 'ok'


def test_threshold_ignored_for_other_index(retriever_threshold_other_suffix):
    r = retriever_threshold_other_suffix.search('weather tomorrow', RetrievalFilter(version='A'))
    assert 'threshold_uncalibrated' in r.warnings and r.status != 'no_evidence'


def test_unknown_mode_rejected(retriever_ab):
    with pytest.raises(ValueError, match='mode'):
        retriever_ab.search('ACLR', mode='sparse')


def test_config_file_round_trip(tmp_path):
    path = tmp_path / 'retrieval_config.json'
    path.write_text(json.dumps({'mode': 'hybrid', 'score_threshold': 0.4, 'threshold_mode': 'hybrid',
                                'threshold_index_suffix': 'abc'}), encoding='utf-8')
    config = load_retrieval_config(path)
    assert (config.mode, config.recall_k, config.rrf_k, config.final_k) == ('hybrid', 20, 60, 5)
    assert config.score_threshold == 0.4


def test_shipped_config_is_uncalibrated_defaults():
    from rf_copilot.rag.corpus import ROOT
    config = load_retrieval_config(ROOT / 'data/knowledge/retrieval_config.json')
    assert config.recall_k == 20 and config.rerank_k == 20 and config.rrf_k == 60
    assert config.score_threshold is None


def test_dense_recall_only_sees_filtered_candidates(retriever_ab):
    seen = {}
    store = retriever_ab._store
    original = store.search

    def spy(version, vector, allowed_ids, limit):
        seen['ids'] = set(allowed_ids)
        return original(version, vector, allowed_ids, limit)

    store.search = spy
    retriever_ab.search('ACLR', RetrievalFilter(version='B'), mode='dense')
    assert seen['ids'] == {'b-aclr', 'b-mpr'}
    assert np.isfinite(retriever_ab.search('ACLR', mode='dense').hits[0].score)


def test_threshold_without_its_mode_is_rejected():
    with pytest.raises(ValueError, match='threshold_mode'):
        RetrievalConfig(score_threshold=0.4)
