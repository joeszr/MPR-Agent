"""Clause-level gold references, real split isolation, threshold calibration and the
local-corpus requirement of the retrieval evaluation."""

import json

import pytest

from rf_copilot.evaluation import cli
from rf_copilot.evaluation.dataset import Question, _check_near_duplicates, validate_dataset
from rf_copilot.evaluation.metrics import calibrate_threshold, question_recall, ref_hit
from rf_copilot.rag.schemas import Chunk


def chunk(document_id='ts38101-1', clause='6.5.2.4.1', chunk_id='c1') -> Chunk:
    return Chunk(id=chunk_id, text='ACLR 30 dB', document_id=document_id, version='17.10.0',
                 kind='standard', clause=clause, source_url='https://example.invalid')


def q(split: str, text: str, **extra) -> Question:
    values = dict(id=f'{split}-{abs(hash(text)) % 10_000}', split=split,
                  template_group=f'{split}-{text}', category='answerable', lang='zh',
                  question=text, gold_refs=['ts38101-1#6.5.2.4'], expected_behavior='answer')
    return Question(**(values | extra))


def test_gold_ref_matches_subclause():
    assert ref_hit('ts38101-1#6.5.2.4', chunk(document_id='ts38101-1', clause='6.5.2.4.1'))
    assert ref_hit('ts38101-1#6.5.2.4', chunk(clause='6.5.2.4'))
    assert not ref_hit('ts38101-1#6.5.2.4', chunk(document_id='ts38101-1', clause='6.5.2.40'))
    assert not ref_hit('ts38101-1#6.5.2.4', chunk(document_id='ts38101-2', clause='6.5.2.4'))


def test_question_recall_counts_refs_not_chunks():
    question = q('test', 'ACLR 与 SEM 的限值', gold_refs=['ts38101-1#6.5.2.4', 'ts38101-1#6.5.2.2'])
    hits = [chunk(clause='6.5.2.4.1', chunk_id='a'), chunk(clause='6.5.2.4.1', chunk_id='b')]
    assert question_recall(question, hits, k=5) == pytest.approx(0.5)


def test_legacy_gold_chunk_ids_still_scored():
    question = q('test', 'old', gold_refs=[], gold_chunk_ids=['c1', 'c2'])
    assert question_recall(question, [chunk(chunk_id='c1')], k=5) == pytest.approx(0.5)


def test_answerable_needs_some_gold():
    with pytest.raises(ValueError, match='gold'):
        q('test', 'x', gold_refs=[], gold_chunk_ids=[])


def test_gold_ref_format_is_checked():
    with pytest.raises(ValueError):
        q('test', 'x', gold_refs=['6.5.2.4'])


def test_near_duplicate_across_splits_rejected():
    with pytest.raises(ValueError, match='near-duplicate'):
        _check_near_duplicates([q('dev', 'CP QPSK 的 EVM 限值是多少？'),
                                q('test', 'CP QPSK 的 EVM 限值是多少')])


def test_distinct_questions_across_splits_pass():
    _check_near_duplicates([q('dev', 'CP QPSK 的 EVM 限值是多少？'),
                            q('test', 'Which bands does power class 2 cover?')])


def test_near_duplicates_within_one_split_are_allowed():
    _check_near_duplicates([q('dev', 'ACLR 限值是多少？'), q('dev', 'ACLR 限值是多少')])


def test_unknown_gold_ref_rejected(write_questions, split_questions, tmp_path):
    questions = split_questions('test')
    questions[0] = questions[0].model_copy(update={'gold_chunk_ids': [],
                                                   'gold_refs': ['ts38101-1#9.9']})
    corpus = tmp_path / 'chunks.jsonl'
    corpus.write_text('\n'.join([
        chunk().model_dump_json(),
        json.dumps({'id': 'pn-aclr', 'text': 't', 'document_id': 'doc', 'version': 'v1',
                    'kind': 'project_note'})]) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='gold_refs'):
        validate_dataset(write_questions(questions), corpus_path=corpus)


def test_calibrate_threshold_separates_classes():
    assert calibrate_threshold([0.9, 0.8, 0.7], [0.3, 0.2]) == pytest.approx(0.7)


def test_calibrate_threshold_prefers_larger_on_ties():
    # 0.5 and 0.9 both reach balanced accuracy 0.75; the larger one wins.
    assert calibrate_threshold([0.9, 0.5], [0.6, 0.1]) == pytest.approx(0.9)


def test_calibrate_threshold_needs_both_classes():
    with pytest.raises(ValueError):
        calibrate_threshold([0.9], [])


def test_eval_refuses_without_local_corpus(tmp_path, monkeypatch):
    assert cli.main(['retrieval', '--mode', 'bm25', '--split', 'dev',
                     '--out', str(tmp_path / 'o.json'), '--corpus-dir', str(tmp_path)]) == 2
    assert not (tmp_path / 'o.json').exists()


def test_baseline_retriever_is_gone():
    import rf_copilot.evaluation.retrieval as retrieval
    assert not hasattr(retrieval, 'BaselineRetriever')
