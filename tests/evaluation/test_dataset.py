"""Dataset validation, freeze hashes and split loading."""

import json

import pytest

from rf_copilot.evaluation.dataset import (Question, dataset_hash, freeze, load_questions,
                                           validate_dataset)


def test_template_leak_detected(write_questions, question_factory):
    path = write_questions([
        question_factory(split='dev', template_group='t1'),
        question_factory(split='test', template_group='t1', id='q2'),
    ])
    with pytest.raises(ValueError, match='t1'):
        validate_dataset(path)


def test_category_counts_enforced(write_questions, split_questions):
    questions = split_questions('test', answerable=17, conditional=7, no_answer=6)
    with pytest.raises(ValueError, match='answerable'):
        validate_dataset(write_questions(questions))


def test_valid_dataset_passes(write_questions, split_questions, corpus_file):
    path = write_questions(split_questions('test'))
    validate_dataset(path, corpus_path=corpus_file(['pn-aclr']))


def test_unknown_gold_chunk_rejected(write_questions, split_questions, corpus_file, question_factory):
    questions = split_questions('test')
    questions[0] = question_factory(split='test', id=questions[0].id,
                                    template_group=questions[0].template_group,
                                    gold_chunk_ids=['missing'])
    with pytest.raises(ValueError, match='unknown gold_chunk_ids'):
        validate_dataset(write_questions(questions), corpus_path=corpus_file(['pn-aclr']))


def test_answerable_requires_gold(question_factory):
    with pytest.raises(ValueError, match='gold_chunk_ids'):
        question_factory(gold_chunk_ids=[])


def test_behavior_must_match_category(question_factory):
    with pytest.raises(ValueError, match='expected_behavior'):
        question_factory(category='answerable', expected_behavior='refuse')


def test_load_questions_filters_split(write_questions, split_questions):
    path = write_questions(split_questions('test'))
    loaded = load_questions(path, 'test')
    assert len(loaded) == 30
    assert all(question.split == 'test' for question in loaded)


def test_dataset_hash_changes_with_content(tmp_path):
    first = tmp_path / 'a.jsonl'
    second = tmp_path / 'b.jsonl'
    first.write_text('{"id": "q1"}\n', encoding='utf-8')
    second.write_text('{"id": "q2"}\n', encoding='utf-8')
    assert dataset_hash(first) != dataset_hash(second)


def test_freeze_writes_hashes(tmp_path, write_questions, split_questions, corpus_file):
    questions = write_questions(split_questions('test'))
    scenarios = tmp_path / 'scenarios.jsonl'
    scenarios.write_text('', encoding='utf-8')
    out = tmp_path / 'FROZEN.json'
    hashes = freeze(questions, scenarios, out, corpus_path=corpus_file(['pn-aclr']))
    stored = json.loads(out.read_text(encoding='utf-8'))
    assert stored == hashes
    assert hashes['questions_sha256'] == dataset_hash(questions)
