"""Runtime assembly: every missing piece degrades to BM25 and says why."""

import pytest
from fastapi.testclient import TestClient

from rf_copilot.api.app import create_app
from rf_copilot.config.settings import Settings
from rf_copilot.rag.corpus import NOTES_PATH, load_corpus
from rf_copilot.rag.embedding import HashEmbedder
from rf_copilot.rag.ingest import build_index, index_version_for
from rf_copilot.rag.rerank import KeywordReranker
from rf_copilot.rag.runtime import build_retriever, retrieval_state
from rf_copilot.rag.store import InMemoryVectorStore

DB = 'postgresql+psycopg://u:p@127.0.0.1:5432/db'


@pytest.fixture
def settings_no_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'models').mkdir()
    return Settings(database_url=DB, models_dir=tmp_path / 'models',
                    qdrant_url='http://127.0.0.1:9')


@pytest.fixture
def tmp_corpus_notes_only(tmp_path):
    """A clean clone: committed notes, no local spec chunks."""
    return (NOTES_PATH, tmp_path / 'absent' / 'standard_chunks.jsonl')


def _fake_models(settings):
    return HashEmbedder(64), KeywordReranker()


@pytest.fixture
def settings_with_fake_models(settings_no_models):
    return settings_no_models


@pytest.fixture
def store_with_other_suffix():
    store = InMemoryVectorStore()
    chunks = load_corpus([NOTES_PATH])
    stale = index_version_for(chunks, HashEmbedder(64), KeywordReranker(), chunk_tokens=125)
    build_index(chunks, stale, HashEmbedder(64), store)
    return store


def test_clean_clone_degrades_to_bm25(settings_no_models, tmp_corpus_notes_only):
    r = build_retriever(settings_no_models, corpus_paths=tmp_corpus_notes_only)
    assert {'models_missing'} <= set(r.startup_warnings)
    result = r.search('ACLR')
    assert result.mode == 'bm25' and result.hits and 'models_missing' in result.warnings


def test_stale_index_is_not_used(settings_with_fake_models, store_with_other_suffix,
                                 tmp_corpus_notes_only):
    r = build_retriever(settings_with_fake_models, corpus_paths=tmp_corpus_notes_only,
                        load_models=_fake_models, make_store=lambda s: store_with_other_suffix)
    assert 'index_missing' in r.startup_warnings and r.search('ACLR').mode == 'bm25'


def test_unreachable_qdrant_degrades(settings_with_fake_models, tmp_corpus_notes_only):
    def unreachable(settings):
        raise ConnectionError('refused')

    r = build_retriever(settings_with_fake_models, corpus_paths=tmp_corpus_notes_only,
                        load_models=_fake_models, make_store=unreachable)
    assert 'qdrant_unreachable' in r.startup_warnings and r.search('ACLR').mode == 'bm25'


def test_matching_index_runs_configured_mode(settings_with_fake_models, tmp_corpus_notes_only):
    store = InMemoryVectorStore()
    chunks = load_corpus(tmp_corpus_notes_only)
    build_index(chunks, index_version_for(chunks, HashEmbedder(64), KeywordReranker(), 250),
                HashEmbedder(64), store)
    settings = settings_with_fake_models.model_copy(update={'retrieval_mode': 'rerank'})
    r = build_retriever(settings, corpus_paths=tmp_corpus_notes_only,
                        load_models=_fake_models, make_store=lambda s: store)
    assert r.startup_warnings == [] and r.search('ACLR').mode == 'rerank'
    assert retrieval_state(r)['mode'] == 'rerank'


def test_retrieval_mode_setting_overrides_config(settings_with_fake_models,
                                                 tmp_corpus_notes_only):
    settings = settings_with_fake_models.model_copy(update={'retrieval_mode': 'bm25'})
    r = build_retriever(settings, corpus_paths=tmp_corpus_notes_only)
    assert r.config.mode == 'bm25' and 'dense_unavailable' not in r.search('ACLR').warnings


def test_meta_reports_retrieval_state(settings_no_models, tmp_corpus_notes_only):
    retriever = build_retriever(settings_no_models, corpus_paths=tmp_corpus_notes_only)
    with TestClient(create_app(None, settings=settings_no_models,
                               retriever=retriever)) as client_degraded:
        body = client_degraded.get('/v1/meta').json()['retrieval']
    assert body['mode'] == 'bm25' and 'models_missing' in body['warnings']
    assert body['chunks'] == 7 and body['standard_chunks'] == 0 and body['index_suffix'] is None


def test_hybrid_mode_skips_reranker_but_finds_rerank_built_index(settings_with_fake_models,
                                                                 tmp_corpus_notes_only):
    from rf_copilot.rag.ingest import ModelId

    store = InMemoryVectorStore()
    chunks = load_corpus(tmp_corpus_notes_only)
    identity = ModelId('BAAI/bge-reranker-v2-m3', 'pinned-sha')
    build_index(chunks, index_version_for(chunks, HashEmbedder(64), identity, 250),
                HashEmbedder(64), store)
    loaded = {}

    def models(settings):
        loaded['rerank'] = settings.retrieval_mode == 'rerank'
        return HashEmbedder(64), None

    settings = settings_with_fake_models.model_copy(update={'retrieval_mode': 'hybrid'})
    r = build_retriever(settings, corpus_paths=tmp_corpus_notes_only, load_models=models,
                        make_store=lambda s: store, reranker_identity=identity)
    assert loaded == {'rerank': False} and r.startup_warnings == []
    assert r.search('ACLR').mode == 'hybrid' and retrieval_state(r)['mode'] == 'hybrid'


def test_default_retrieval_mode_is_hybrid(settings_no_models):
    assert settings_no_models.retrieval_mode == 'hybrid'
