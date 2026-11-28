"""Question and scenario factories for the evaluation tests."""

import json
from pathlib import Path

import pytest

from rf_copilot.evaluation.dataset import Question


def make_question(**overrides) -> Question:
    values = {
        'id': 'q1', 'split': 'test', 'template_group': 'g1', 'category': 'answerable',
        'lang': 'zh', 'question': 'ACLR 限值是多少？', 'filters': None,
        'gold_chunk_ids': ['pn-aclr'], 'expected_behavior': 'answer',
        'required_facts': ['31 dB'],
    }
    return Question(**(values | overrides))


@pytest.fixture
def question_factory():
    return make_question


@pytest.fixture
def write_questions(tmp_path):
    def write(questions: list[Question], name: str = 'questions.jsonl') -> Path:
        path = tmp_path / name
        path.write_text('\n'.join(question.model_dump_json() for question in questions) + '\n',
                        encoding='utf-8')
        return path
    return write


@pytest.fixture
def split_questions():
    def build(split: str, answerable: int = 18, conditional: int = 6,
              no_answer: int = 6) -> list[Question]:
        questions = []
        for index in range(answerable):
            questions.append(make_question(
                id=f'{split}-a{index}', split=split, template_group=f'{split}-a{index}',
                category='answerable', lang='zh' if index < 9 else 'en',
                gold_chunk_ids=['pn-aclr'], expected_behavior='answer'))
        for index in range(conditional):
            questions.append(make_question(
                id=f'{split}-c{index}', split=split, template_group=f'{split}-c{index}',
                category='conditional', expected_behavior='clarify', gold_chunk_ids=[]))
        for index in range(no_answer):
            questions.append(make_question(
                id=f'{split}-n{index}', split=split, template_group=f'{split}-n{index}',
                category='no_answer', expected_behavior='refuse', gold_chunk_ids=[]))
        return questions
    return build


@pytest.fixture
def corpus_file(tmp_path):
    def write(ids: list[str]) -> Path:
        path = tmp_path / 'chunks.jsonl'
        path.write_text('\n'.join(
            json.dumps({'id': item, 'text': f'text for {item}', 'document_id': 'doc',
                        'version': 'v1', 'kind': 'project_note'}) for item in ids) + '\n',
            encoding='utf-8')
        return path
    return write


@pytest.fixture
def corpus_dir(tmp_path):
    """DIR/chunks.jsonl with the given note ids plus one local spec chunk."""
    def write(ids: list[str]) -> Path:
        root = tmp_path / 'knowledge'
        (root / 'local').mkdir(parents=True, exist_ok=True)
        (root / 'chunks.jsonl').write_text('\n'.join(
            json.dumps({'id': item, 'text': f'ACLR text for {item}', 'document_id': 'doc',
                        'version': 'v1', 'kind': 'project_note'}) for item in ids) + '\n',
            encoding='utf-8')
        (root / 'local' / 'standard_chunks.jsonl').write_text(json.dumps({
            'id': 'ts-1', 'text': 'NR ACLR 30 dB', 'document_id': 'ts38101-1',
            'version': '17.10.0', 'kind': 'standard', 'clause': '6.5.2.4.1',
            'source_url': 'https://example.invalid'}) + '\n', encoding='utf-8')
        return root
    return write
