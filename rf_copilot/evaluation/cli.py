"""Command line entry points for the phase-five evaluation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from rf_copilot.rag.corpus import corpus_sha256

from .answers import answer_question, annotate, redact_spec_text, summarize
from .dataset import DEFAULT_CORPUS, dataset_hash, load_questions, load_scenarios
from .metrics import question_recall, wilson_interval
from .retrieval import (MODES, LocalCorpusMissing, candidate_count, corpus_paths,
                        eval_retriever, frequency_summary)

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / 'data' / 'eval' / 'questions.jsonl'
SCENARIOS = ROOT / 'data' / 'eval' / 'scenarios.jsonl'
CONFIG = ROOT / 'data' / 'eval' / 'retrieval_config.json'
RUNS = ROOT / 'data' / 'eval' / 'runs'
NL = chr(10)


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
    try:
        paths = corpus_paths(Path(args.corpus_dir))
    except LocalCorpusMissing as exc:
        print(exc, file=sys.stderr)
        return 2
    questions = load_questions(Path(args.questions), args.split)
    retriever = eval_retriever(args.mode, paths, args.device, args.chunk_tokens)
    chunks = retriever.chunks
    results = {question.id: retriever.search(question.question, question.filters, 5,
                                             mode=args.mode)
               for question in questions}
    degraded = sorted({r.mode for r in results.values()} - {args.mode})
    if degraded:
        warnings = sorted({w for r in results.values() for w in r.warnings})
        print(f'requested {args.mode} but ran {degraded}; warnings {warnings}',
              file=sys.stderr)
        return 3
    answerable = [question for question in questions if question.category == 'answerable']
    hits = {qid: [h.chunk for h in result.hits] for qid, result in results.items()}
    recalls = {question.id: question_recall(question, hits[question.id], 5)
               for question in answerable}
    numerator = sum(recalls.values())
    per_language = {}
    for lang in ('zh', 'en'):
        values = [recalls[question.id] for question in answerable if question.lang == lang]
        if values:
            per_language[lang] = {'recall': round(sum(values) / len(values), 6),
                                  'n': len(values)}
    baseline = [min(1.0, 5 / max(1, candidate_count(chunks, question.filters)))
                for question in answerable]

    def accuracy(category: str, status: str) -> dict:
        group = [question for question in questions if question.category == category]
        found = sum(1 for question in group if results[question.id].status == status)
        return {'numerator': found, 'denominator': len(group)}

    def row(question) -> dict:
        result = results[question.id]
        recall = recalls.get(question.id)
        return {'id': question.id, 'category': question.category, 'lang': question.lang,
                'gold': question.gold_refs or sorted(question.gold_chunk_ids),
                'status': result.status,
                'top_score': result.hits[0].score if result.hits else None,
                'predicted': [h.chunk.id for h in result.hits],
                'recall': round(recall, 6) if recall is not None else None}

    output = {
        'mode': args.mode, 'split': args.split,
        'numerator': round(numerator, 6), 'denominator': len(answerable),
        'recall': round(numerator / len(answerable), 6) if answerable else 0.0,
        'wilson': (list(wilson_interval(round(numerator), len(answerable)))
                   if answerable else [0.0, 1.0]),
        'wilson_basis': 'macro recall rounded to a binomial count',
        'random_baseline': round(sum(baseline) / len(baseline), 6) if baseline else None,
        'random_baseline_basis': 'mean over answerable questions of min(1, k / candidates)',
        'clarify': accuracy('conditional', 'clarify'),
        'refusal': accuracy('no_answer', 'no_evidence'),
        'per_language': per_language,
        'per_question': [row(question) for question in questions],
        'config': {'mode': args.mode, 'k': 5, 'retriever': 'production Retriever',
                   'index_suffix': retriever.index_suffix,
                   'retrieval_config': retriever.config.model_dump()},
        'corpus': frequency_summary(chunks),
        'corpus_sha256': corpus_sha256(chunks),
        **_metadata(Path(args.questions), paths[0]),
    }
    _write_json(Path(args.out), output)
    print(json.dumps({'mode': args.mode, 'split': args.split, 'recall': output['recall'],
                      'n': output['denominator'], 'wilson': output['wilson'],
                      'random_baseline': output['random_baseline'],
                      'clarify': output['clarify'], 'refusal': output['refusal']},
                     ensure_ascii=False))
    return 0


def run_answers(args) -> int:
    config = _retrieval_config(Path(args.config)) if args.mode is None else {}
    mode = args.mode or config.get('mode', 'hybrid')
    try:
        paths = corpus_paths(Path(args.corpus_dir))
    except LocalCorpusMissing as exc:
        print(exc, file=sys.stderr)
        return 2
    questions = load_questions(Path(args.questions), args.split)
    retriever = eval_retriever(mode, paths, args.device, args.chunk_tokens)
    records = [answer_question(question, retriever, mode=mode) for question in questions]
    annotations = []
    for question, record in zip(questions, records):
        annotations.extend(annotate(question, record))
    summary = summarize(questions, records, annotations)
    output = {'mode': mode, 'split': args.split, 'summary': summary,
              'records': [redact_spec_text(record) for record in records],
              'config': {'mode': mode, 'k': 5, 'retriever': 'production Retriever, extractive',
                         'index_suffix': retriever.index_suffix, 'llm': 'none'},
              'corpus_sha256': corpus_sha256(retriever.chunks),
              **_metadata(Path(args.questions), paths[0])}
    _write_json(Path(args.out), output)
    annotations_path = (Path(args.annotations_out) if args.annotations_out
                        else Path(args.out).parent / 'annotations.jsonl')
    annotations_path.write_text(NL.join(json.dumps(item, ensure_ascii=False)
                                        for item in annotations) + NL, encoding='utf-8')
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
    # DIR/chunks.jsonl (committed notes) + DIR/local/standard_chunks.jsonl (local only).
    parser.add_argument('--corpus-dir', default=str(DEFAULT_CORPUS.parent))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    # Overrides retrieval_config.json so the 125/250/500 ablation reads each index.
    parser.add_argument('--chunk-tokens', type=int, default=None)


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
