"""Shared RAG fixtures: four tiny chunks and an index version for the hash embedder."""

import pytest

from rf_copilot.rag.schemas import Chunk, IndexVersion

SOURCE = 'https://example.invalid/spec'


def make_chunk(chunk_id: str, text: str, version: str = 'A', **extra) -> Chunk:
    return Chunk(id=chunk_id, text=text, document_id='doc', version=version,
                 kind='standard', source_url=SOURCE, **extra)


@pytest.fixture
def chunks4() -> list[Chunk]:
    return [make_chunk('a1', 'ACLR limit for NR is 30 dB'),
            make_chunk('a2', 'EVM limit for 256QAM is 3.5 %'),
            make_chunk('b1', 'ACLR limit for NR is 31 dB', version='B'),
            make_chunk('b2', 'Maximum power reduction for PC3', version='B')]


@pytest.fixture
def version() -> IndexVersion:
    return IndexVersion(corpus_sha256='c' * 64, embedding_model='hash',
                        embedding_revision='v1', dimension=64, reranker_model=None,
                        reranker_revision=None, tokenizer_version='whitespace',
                        chunk_tokens=250)
