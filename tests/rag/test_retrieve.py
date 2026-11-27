"""Production BM25 retriever: strict metadata filters, ranking and no_evidence."""

from rf_copilot.rag.retrieve import Retriever, tokenize
from rf_copilot.rag.schemas import Chunk, RetrievalFilter


def _chunk(chunk_id: str, text: str, version: str = 'A') -> Chunk:
    return Chunk(id=chunk_id, text=text, document_id='doc', version=version, kind='project_note')


CHUNKS = [
    _chunk('aclr-a', 'ACLR limit for the CP waveform is 31 dB', version='A'),
    _chunk('aclr-b', 'ACLR limit for the CP waveform is 30 dB', version='B'),
    _chunk('evm-a', 'EVM limit for 256QAM is 3.5 %', version='A'),
]


def test_best_lexical_match_ranks_first():
    result = Retriever(CHUNKS).search('256QAM EVM')
    assert result.status == 'ok'
    assert result.hits[0].chunk.id == 'evm-a'


def test_filters_are_strict():
    result = Retriever(CHUNKS).search('ACLR limit', RetrievalFilter(version='B'))
    assert [hit.chunk.id for hit in result.hits] == ['aclr-b']


def test_filter_without_candidates_is_no_evidence():
    result = Retriever(CHUNKS).search('ACLR', RetrievalFilter(version='Z'))
    assert result.status == 'no_evidence' and result.reason == 'no_candidates'


def test_query_without_shared_terms_is_no_evidence():
    result = Retriever(CHUNKS).search('weather forecast tomorrow')
    assert result.status == 'no_evidence' and result.reason == 'no_match' and not result.hits


def test_cjk_is_split_into_characters_and_bigrams():
    assert tokenize('邻道') == ['邻', '道', '邻道']
