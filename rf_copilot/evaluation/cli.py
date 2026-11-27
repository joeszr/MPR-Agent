"""Command line entry points for the phase-five evaluation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from rf_copilot.rag.retrieve import load_chunks

from .answers import answer_question, annotate, summarize
from .dataset import DEFAULT_CORPUS, dataset_hash, load_questions, load_scenarios
from .metrics import recall_at_k, retrieval_inputs, wilson_interval
from .retrieval import MODES, BaselineRetriever, frequency_summary

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / 'data' / 'eval' / 'questions.jsonl'
SCENARIOS = ROOT / 'data' / 'eval' / 'scenarios.jsonl'
CONFIG = ROOT / 'data' / 'eval' / 'retrieval_config.json'
RUNS = ROOT / 'data' / 'eval' / 'runs'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    _retrieval_parser(subparsers)
    _answers_parser(subparsers)
    _agent_parser(subparsers)
    _report_parser(subparsers)
    args = parser.parse_args(argv)
    function = {'retrieval': run_retrieval, 'answers': run_answers,
                'agent': run_agent, 'report': run_report}[args.command]
    return function(args)


def run_retrieval(args) -> int:
    questions = load_questions(Path(args.questions), args.split)
    chunks = load_chunks(Path(args.corpus))
    retriever = BaselineRetriever(chunks, args.mode)
    predictions = {question.id: retriever.search(question.question, question.filters, 5)
                   for question in questions}
    gold, predicted = retrieval_inputs(questions, predictions)
    recall = recall_at_k(gold, predicted, 5)
    numerator = sum(len(set(found) & expected) / len(expected)
                    for expected, found in zip(gold, predicted))
    answerable = [question for question in questions if question.category == 'answerable']
    per_language = {}
    for lang in ('zh', 'en'):
        indices = [index for index, question in enumerate(answerable) if question.lang == lang]
        if indices:
            per_language[lang] = {
                'recall': round(recall_at_k([gold[index] for index in indices],
                                            [predicted[index] for index in indices], 5), 6),
                'n': len(indices)}
    successes = round(numerator)
    output = {
        'mode': args.mode, 'split': args.split,
        'numerator': round(numerator, 6), 'denominator': len(gold),
        'recall': round(recall, 6),
        'wilson': list(wilson_interval(successes, len(gold))) if gold else [0.0, 1.0],
        'wilson_basis': 'macro recall rounded to a binomial count',
        'per_language': per_language,
        'per_question': [
            {'id': question.id, 'lang': question.lang, 'gold': sorted(expected),
             'predicted': found, 'recall': round(len(set(found) & expected) / len(expected), 6)}
            for question, expected, found in zip(answerable, gold, predicted)],
        'config': {'mode': args.mode, 'k': 5, 'retriever': 'deterministic baseline'},
        'corpus': frequency_summary(chunks),
        **_metadata(Path(args.questions), Path(args.corpus)),
    }
    _write_json(Path(args.out), output)
    print(json.dumps({'mode': args.mode, 'split': args.split, 'recall': output['recall'],
                      'n': output['denominator'], 'wilson': output['wilson']},
                     ensure_ascii=False))
    return 0


def run_answers(args) -> int:
    config = _retrieval_config(Path(args.config)) if args.mode is None else {}
    mode = args.mode or config.get('mode', 'hybrid')
    questions = load_questions(Path(args.questions), args.split)
    chunks = load_chunks(Path(args.corpus))
    by_id = {chunk.id: chunk for chunk in chunks}
    retriever = BaselineRetriever(chunks, mode)
    records = [answer_question(question, retriever, by_id) for question in questions]
    annotations = []
    for question, record in zip(questions, records):
        annotations.extend(annotate(question, record))
    summary = summarize(questions, records, annotations)
    output = {'mode': mode, 'split': args.split, 'summary': summary,
              'records': records,
              'config': {'mode': mode, 'k': 5, 'retriever': 'extractive baseline',
                         'llm': 'none'},
              **_metadata(Path(args.questions), Path(args.corpus))}
    _write_json(Path(args.out), output)
    annotations_path = (Path(args.annotations_out) if args.annotations_out
                        else Path(args.out).parent / 'annotations.jsonl')
    annotations_path.write_text('\n'.join(json.dumps(item, ensure_ascii=False)
                                          for item in annotations) + '\n', encoding='utf-8')
    print(json.dumps({'summary': summary, 'mode': mode}, ensure_ascii=False, indent=2))
    return 0


def run_agent(args) -> int:
    from .agent_runner import run_scenarios
    scenarios = load_scenarios(Path(args.scenarios))
    output = run_scenarios(scenarios, repeats=args.repeats,
                           database_url=args.database_url)
    output['config'] = {'repeats': args.repeats, 'llm': 'scripted',
                        'retriever': 'real baseline / injected stubs'}
    output.update(_metadata(Path(args.questions)))
    _write_json(Path(args.out), output)
    print(json.dumps({'runs': len(output['runs']),
                      'single_success': output['single_success']['numerator'],
                      'single_total': output['single_success']['denominator'],
                      'all_three': output['all_three'], 'failures': output['failures']},
                     ensure_ascii=False, indent=2))
    return 0


def run_report(args) -> int:
    from .report import build_report
    return build_report(Path(args.runs), Path(args.out),
                        questions_path=Path(args.questions),
                        scenarios_path=Path(args.scenarios))


def _retrieval_parser(subparsers) -> None:
    parser = subparsers.add_parser('retrieval', help='run one retrieval mode')
    parser.add_argument('--mode', choices=MODES, required=True)
    _common(parser)
    parser.add_argument('--out', required=True)


def _answers_parser(subparsers) -> None:
    parser = subparsers.add_parser('answers', help='run the extractive answer baseline')
    _common(parser)
    parser.add_argument('--mode', choices=MODES, default=None)
    parser.add_argument('--config', default=str(CONFIG))
    parser.add_argument('--out', required=True)
    parser.add_argument('--annotations-out', default=None)


def _agent_parser(subparsers) -> None:
    parser = subparsers.add_parser('agent', help='run the frozen agent scenarios')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', required=True)
    parser.add_argument('--scenarios', default=str(SCENARIOS))
    parser.add_argument('--questions', default=str(QUESTIONS))
    parser.add_argument('--database-url', default=None)


def _report_parser(subparsers) -> None:
    parser = subparsers.add_parser('report', help='build docs/project/evaluation.md')
    parser.add_argument('--runs', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--questions', default=str(QUESTIONS))
    parser.add_argument('--scenarios', default=str(SCENARIOS))


def _common(parser) -> None:
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--questions', default=str(QUESTIONS))
    parser.add_argument('--corpus', default=str(DEFAULT_CORPUS))


def _metadata(dataset_path: Path, corpus_path: Path = DEFAULT_CORPUS) -> dict:
    return {'git_sha': _git_sha(), 'dataset_hash': dataset_hash(dataset_path),
            'corpus_hash': dataset_hash(corpus_path)}


def _git_sha() -> str:
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def _retrieval_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + '\n',
                    encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
