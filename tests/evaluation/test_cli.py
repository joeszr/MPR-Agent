"""CLI output contracts and frozen-hash rejection."""

import json

from rf_copilot.evaluation.cli import main
from rf_copilot.evaluation.dataset import freeze
from rf_copilot.evaluation.report import FROZEN_WARNING, build_report


def test_cli_writes_numerators(tmp_path, write_questions, split_questions, corpus_dir):
    questions = write_questions(split_questions('test'))
    corpus = corpus_dir(['pn-aclr'])
    out = tmp_path / 'retrieval.json'
    code = main(['retrieval', '--mode', 'bm25', '--split', 'test',
                 '--questions', str(questions), '--corpus-dir', str(corpus),
                 '--out', str(out)])
    assert code == 0
    data = json.loads(out.read_text(encoding='utf-8'))
    for key in ('numerator', 'denominator', 'config', 'git_sha', 'dataset_hash',
                'random_baseline', 'clarify', 'refusal', 'corpus_sha256'):
        assert key in data
    assert data['denominator'] == 18 and data['recall'] == 1.0
    assert data['random_baseline'] == 1.0  # 5 picks out of 2 candidates
    assert data['corpus']['chunks'] == 2


def test_cli_answers_writes_annotations(tmp_path, write_questions, split_questions,
                                        corpus_dir):
    questions = write_questions(split_questions('test'))
    corpus = corpus_dir(['pn-aclr'])
    out = tmp_path / 'answers.json'
    annotations = tmp_path / 'annotations.jsonl'
    code = main(['answers', '--split', 'test', '--questions', str(questions),
                 '--corpus-dir', str(corpus), '--out', str(out),
                 '--annotations-out', str(annotations), '--mode', 'bm25'])
    assert code == 0
    data = json.loads(out.read_text(encoding='utf-8'))
    assert data['summary']['answers']['denominator'] == 18
    assert annotations.exists()


def test_report_rejects_changed_testset(tmp_path, write_questions, split_questions,
                                        corpus_file):
    questions = write_questions(split_questions('test'))
    scenarios = tmp_path / 'scenarios.jsonl'
    scenarios.write_text('', encoding='utf-8')
    corpus = corpus_file(['pn-aclr'])
    freeze(questions, scenarios, tmp_path / 'FROZEN.json', corpus_path=corpus)
    runs = tmp_path / 'runs' / '2026-11-06'
    runs.mkdir(parents=True)
    questions.write_text(questions.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    out = tmp_path / 'evaluation.md'
    code = build_report(runs, out, questions, scenarios)
    assert code == 1
    assert out.read_text(encoding='utf-8').splitlines()[0] == FROZEN_WARNING
