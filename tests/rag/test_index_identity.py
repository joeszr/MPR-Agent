"""What has to change the index identity, the cache key and the threshold gate."""

import json

from rf_copilot.config.settings import Settings
from rf_copilot.rag.corpus import NOTES_PATH, corpus_sha256, load_corpus
from rf_copilot.rag.embedding import HashEmbedder
from rf_copilot.rag.ingest import build_index, index_version_for
from rf_copilot.rag.rerank import KeywordReranker
from rf_copilot.rag.retrieve import RetrievalConfig, Retriever
from rf_copilot.rag.runtime import build_retriever
from rf_copilot.rag.schemas import Chunk, RetrievalFilter
from rf_copilot.rag.store import InMemoryVectorStore

from .conftest import make_chunk
from .test_retrieve import AB, GLOSSARY, DictCache, _hybrid


def test_stale_content_hash_is_recomputed_from_text():
    original = make_chunk('t1', 'ACLR 30 dB')
    edited = Chunk.model_validate({**original.model_dump(), 'text': 'ACLR 31 dB'})
    assert edited.content_hash != original.content_hash
    assert corpus_sha256([edited]) != corpus_sha256([original])


def test_corpus_hash_covers_section_and_clause():
    base = make_chunk('t1', 'ACLR 30 dB', section='6.5.2.4 > 6.5.2.4.1 NR ACLR', clause='6.5.2.4.1')
    moved = base.model_copy(update={'section': '6.5.2.4 > 6.5.2.4.2 UTRA ACLR'})
    reclaused = base.model_copy(update={'clause': '6.5.2.4.2'})
    assert len({corpus_sha256([c]) for c in (base, moved, reclaused)}) == 3


def test_threshold_only_applies_in_its_calibration_mode():
    embedder, reranker = HashEmbedder(64), KeywordReranker()
    suffix = index_version_for(AB, embedder, reranker, chunk_tokens=250).suffix()
    config = RetrievalConfig(mode='hybrid', score_threshold=0.5, threshold_mode='rerank',
                             threshold_index_suffix=suffix)
    r = _hybrid(config=config).search('ACLR limit PC3', RetrievalFilter(version='A'))
    assert r.mode == 'hybrid' and r.status == 'ok' and 'threshold_uncalibrated' in r.warnings
    calibrated = _hybrid(config=config.model_copy(update={'mode': 'rerank'}))
    assert calibrated.search('weather tomorrow', RetrievalFilter(version='A')).reason == \
        'below_threshold'


def test_cache_key_changes_with_corpus():
    cache = DictCache()
    small = Retriever(AB[:2], GLOSSARY, cache=cache)
    small.search('ACLR limit')
    larger = Retriever(AB, GLOSSARY, cache=cache)
    larger.search('ACLR limit')
    assert larger.cache_hits == 0 and len(cache.data) == 2


def _settings(tmp_path, **extra):
    return Settings(database_url='postgresql+psycopg://u:p@127.0.0.1:5432/db',
                    models_dir=tmp_path, **extra)


def test_partial_index_is_not_used(tmp_path):
    chunks = load_corpus([NOTES_PATH])
    version = index_version_for(chunks, HashEmbedder(64), KeywordReranker(), 250)
    store = InMemoryVectorStore()
    build_index(chunks[:3], version, HashEmbedder(64), store)   # interrupted ingest
    r = build_retriever(_settings(tmp_path, retrieval_mode='rerank'), corpus_paths=[NOTES_PATH],
                        load_models=lambda s: (HashEmbedder(64), KeywordReranker()),
                        make_store=lambda s: store)
    assert 'index_incomplete' in r.startup_warnings and r.search('ACLR').mode == 'bm25'


def test_chunk_tokens_can_be_overridden_for_ablation(tmp_path):
    chunks = load_corpus([NOTES_PATH])
    store = InMemoryVectorStore()
    build_index(chunks, index_version_for(chunks, HashEmbedder(64), KeywordReranker(), 125),
                HashEmbedder(64), store)
    r = build_retriever(_settings(tmp_path, retrieval_mode='rerank'), corpus_paths=[NOTES_PATH],
                        load_models=lambda s: (HashEmbedder(64), KeywordReranker()),
                        make_store=lambda s: store, chunk_tokens=125)
    assert r.startup_warnings == [] and r.config.chunk_tokens == 125


def test_answers_run_does_not_copy_spec_text(tmp_path):
    from rf_copilot.evaluation.answers import answer_question, redact_spec_text
    from rf_copilot.evaluation.dataset import Question

    retriever = Retriever(AB, GLOSSARY)
    question = Question(id='q', split='dev', template_group='g', category='answerable',
                        lang='en', question='ACLR limit PC3', filters=RetrievalFilter(version='A'),
                        gold_refs=['doc#6'], expected_behavior='answer')
    record = redact_spec_text(answer_question(question, retriever))
    dumped = json.dumps(record, ensure_ascii=False)
    assert 'NR ACLR limit PC3 100 MHz 30 dB' not in dumped
    assert record['citations'] and all(c['quote'] is None for c in record['citations'])
