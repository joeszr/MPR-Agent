"""Runtime assembly fails fast: a configured mode runs as configured or the API does not start."""

import pytest
from fastapi.testclient import TestClient

from rf_copilot.api.app import create_app
from rf_copilot.config.settings import Settings
from rf_copilot.rag.corpus import NOTES_PATH, load_corpus
from rf_copilot.rag.embedding import HashEmbedder
from rf_copilot.rag.ingest import ModelId, build_index, index_version_for
from rf_copilot.rag.rerank import KeywordReranker
from rf_copilot.rag.runtime import IndexUnavailable, build_retriever, retrieval_state
from rf_copilot.rag.store import InMemoryVectorStore

DB = 'postgresql+psycopg://u:p@127.0.0.1:5432/db'


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('RETRIEVAL_MODE', raising=False)
    (tmp_path / 'models').mkdir()
    return Settings(database_url=DB, models_dir=tmp_path / 'models',
                    qdrant_url='http://127.0.0.1:9')


@pytest.fixture
def notes_only(tmp_path):
    """A clean clone: committed notes, no local spec chunks."""
    return (NOTES_PATH, tmp_path / 'absent' / 'standard_chunks.jsonl')


def _fake_models(settings):
    return HashEmbedder(64), KeywordReranker()


def _indexed(chunks, chunk_tokens=250, reranker=None):
    store = InMemoryVectorStore()
    version = index_version_for(chunks, HashEmbedder(64), reranker or KeywordReranker(),
                                chunk_tokens)
    build_index(chunks, version, HashEmbedder(64), store)
    return store


def test_default_retrieval_mode_is_bm25(settings):
    assert settings.retrieval_mode == 'bm25'


def test_clean_clone_runs_bm25_over_the_notes(settings, notes_only):
    r = build_retriever(settings, corpus_paths=notes_only)
    result = r.search('ACLR')
    assert result.mode == 'bm25' and result.hits and result.warnings == []


def test_hybrid_without_models_refuses_to_start(settings, notes_only):
    with pytest.raises(FileNotFoundError, match='model weights'):
        build_retriever(settings.model_copy(update={'retrieval_mode': 'hybrid'}),
                        corpus_paths=notes_only)


def test_unreachable_qdrant_refuses_to_start(settings, notes_only):
    def unreachable(settings):
        raise ConnectionError('refused')

    with pytest.raises(ConnectionError):
        build_retriever(settings.model_copy(update={'retrieval_mode': 'hybrid'}),
                        corpus_paths=notes_only, load_models=_fake_models,
                        make_store=unreachable)


def test_stale_index_refuses_to_start(settings, notes_only):
    store = _indexed(load_corpus(notes_only), chunk_tokens=125)
    with pytest.raises(IndexUnavailable, match='ingest'):
        build_retriever(settings.model_copy(update={'retrieval_mode': 'rerank'}),
                        corpus_paths=notes_only, load_models=_fake_models,
                        make_store=lambda s: store)


def test_partial_index_refuses_to_start(settings, notes_only):
    chunks = load_corpus(notes_only)
    version = index_version_for(chunks, HashEmbedder(64), KeywordReranker(), 250)
    store = InMemoryVectorStore()
    build_index(chunks[:3], version, HashEmbedder(64), store)   # interrupted ingest
    with pytest.raises(IndexUnavailable, match='3 of 7'):
        build_retriever(settings.model_copy(update={'retrieval_mode': 'rerank'}),
                        corpus_paths=notes_only, load_models=_fake_models,
                        make_store=lambda s: store)


def test_matching_index_runs_configured_mode(settings, notes_only):
    store = _indexed(load_corpus(notes_only))
    r = build_retriever(settings.model_copy(update={'retrieval_mode': 'rerank'}),
                        corpus_paths=notes_only, load_models=_fake_models,
                        make_store=lambda s: store)
    assert r.search('ACLR').mode == 'rerank' and retrieval_state(r)['mode'] == 'rerank'


def test_chunk_tokens_can_be_overridden_for_ablation(settings, notes_only):
    store = _indexed(load_corpus(notes_only), chunk_tokens=125)
    r = build_retriever(settings.model_copy(update={'retrieval_mode': 'rerank'}),
                        corpus_paths=notes_only, load_models=_fake_models,
                        make_store=lambda s: store, chunk_tokens=125)
    assert r.config.chunk_tokens == 125 and r.search('ACLR').mode == 'rerank'


def test_hybrid_mode_skips_reranker_but_finds_rerank_built_index(settings, notes_only):
    identity = ModelId('BAAI/bge-reranker-v2-m3', 'pinned-sha')
    store = _indexed(load_corpus(notes_only), reranker=identity)
    loaded = {}

    def models(settings):
        loaded['rerank'] = settings.retrieval_mode == 'rerank'
        return HashEmbedder(64), None

    r = build_retriever(settings.model_copy(update={'retrieval_mode': 'hybrid'}),
                        corpus_paths=notes_only, load_models=models,
                        make_store=lambda s: store, reranker_identity=identity)
    assert loaded == {'rerank': False}
    assert r.search('ACLR').mode == 'hybrid' and retrieval_state(r)['mode'] == 'hybrid'


def test_meta_reports_retrieval_state(settings, notes_only):
    retriever = build_retriever(settings, corpus_paths=notes_only)
    with TestClient(create_app(None, settings=settings, retriever=retriever)) as client:
        body = client.get('/v1/meta').json()['retrieval']
    assert body == {'mode': 'bm25', 'index_suffix': None, 'chunks': 7, 'standard_chunks': 0}
