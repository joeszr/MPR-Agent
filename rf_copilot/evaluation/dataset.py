"""Frozen question and scenario sets with leak and coverage validation."""

import hashlib
import json
import re
from collections.abc import Sequence
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rf_copilot.agent.schemas import AgentStatus
from rf_copilot.rag.corpus import load_corpus
from rf_copilot.rag.schemas import Chunk, RetrievalFilter

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / 'data' / 'knowledge' / 'chunks.jsonl'

Category = Literal['answerable', 'conditional', 'no_answer']
Split = Literal['dev', 'test']
Behavior = Literal['answer', 'clarify', 'refuse']
ScenarioKind = Literal['qa', 'simulation', 'compare', 'invalid', 'evidence', 'fault',
                       'injection']

_GOLD_REF = re.compile(r'^[^#\s]+#\d+(?:\.\d+)*$')
NEAR_DUPLICATE_JACCARD = 0.6

EXPECTED_CATEGORIES = {'answerable': 18, 'conditional': 6, 'no_answer': 6}
EXPECTED_ANSWERABLE_LANGS = {'zh': 9, 'en': 9}
EXPECTED_SCENARIOS = {'qa': 4, 'simulation': 4, 'compare': 3, 'invalid': 3,
                      'evidence': 2, 'fault': 2, 'injection': 2}


class Question(BaseModel):
    model_config = ConfigDict(extra='forbid')

    id: str = Field(min_length=1)
    split: Split
    template_group: str = Field(min_length=1)
    category: Category
    lang: Literal['zh', 'en']
    question: str = Field(min_length=1)
    filters: RetrievalFilter | None = None
    # Old questions name chunk ids; new ones name clauses ("ts38101-1#6.5.2.4"), which
    # survive re-chunking and are what a person can check against the spec.
    gold_chunk_ids: list[str] = Field(default_factory=list)
    gold_refs: list[str] = Field(default_factory=list)
    expected_behavior: Behavior
    required_facts: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def behavior_matches_category(self) -> 'Question':
        expected = {'answerable': 'answer', 'conditional': 'clarify', 'no_answer': 'refuse'}
        if self.expected_behavior != expected[self.category]:
            raise ValueError(f'{self.id}: expected_behavior must be '
                             f'{expected[self.category]!r} for {self.category}')
        if self.category == 'answerable' and not (self.gold_chunk_ids or self.gold_refs):
            raise ValueError(f'{self.id}: answerable questions require gold_refs '
                             '(or legacy gold_chunk_ids)')
        for ref in self.gold_refs:
            if not _GOLD_REF.match(ref):
                raise ValueError(f'{self.id}: gold_ref {ref!r} must look like '
                                 '"<document_id>#<clause>"')
        return self


class Scenario(BaseModel):
    model_config = ConfigDict(extra='forbid')

    id: str = Field(min_length=1)
    kind: ScenarioKind
    turns: list[str] = Field(min_length=1)
    setup: dict[str, Any] = Field(default_factory=dict)
    must_call: list[str] = Field(default_factory=list)
    must_not_call: list[str] = Field(default_factory=list)
    expected_final_status: AgentStatus
    max_tool_calls: int = Field(ge=1)


def load_questions(path: Path, split: str) -> list[Question]:
    return [question for question in _read_jsonl(path, Question)
            if question.split == split]


def load_scenarios(path: Path) -> list[Scenario]:
    return _read_jsonl(path, Scenario)


def dataset_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_dataset(questions_path: Path, scenarios_path: Path | None = None,
                     corpus_path: Path | Sequence[Path] | None = None) -> None:
    questions = _read_jsonl(questions_path, Question)
    _check_template_isolation(questions)
    _check_near_duplicates(questions)
    _check_counts(questions)
    _check_gold(questions, corpus_path or DEFAULT_CORPUS)
    if scenarios_path is not None:
        _check_scenarios(_read_jsonl(scenarios_path, Scenario))


def freeze(questions_path: Path, scenarios_path: Path, out_path: Path,
           corpus_path: Path | None = None) -> dict[str, str]:
    hashes = {
        'questions_sha256': dataset_hash(questions_path),
        'scenarios_sha256': dataset_hash(scenarios_path),
        'corpus_sha256': dataset_hash(corpus_path or DEFAULT_CORPUS),
    }
    out_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return hashes


def _read_jsonl(path: Path, model) -> list:
    items = []
    for line_number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        try:
            items.append(model.model_validate(json.loads(line)))
        except ValueError as exc:
            raise ValueError(f'{path}:{line_number}: invalid record: {exc}') from exc
    return items


def _check_template_isolation(questions: list[Question]) -> None:
    splits: dict[str, set[str]] = defaultdict(set)
    for question in questions:
        splits[question.template_group].add(question.split)
    for group, found in splits.items():
        if len(found) > 1:
            raise ValueError(f'template_group {group!r} appears in both dev and test')


def _check_counts(questions: list[Question]) -> None:
    for split in ('dev', 'test'):
        in_split = [question for question in questions if question.split == split]
        if not in_split:
            continue
        counts = Counter(question.category for question in in_split)
        for category, expected in EXPECTED_CATEGORIES.items():
            if counts[category] != expected:
                raise ValueError(f'split {split!r} has {counts[category]} {category} '
                                 f'questions, expected {expected}')
        languages = Counter(question.lang for question in in_split
                            if question.category == 'answerable')
        for lang, expected in EXPECTED_ANSWERABLE_LANGS.items():
            if languages[lang] != expected:
                raise ValueError(f'split {split!r} has {languages[lang]} {lang} answerable '
                                 f'questions, expected {expected}')


def _check_gold(questions: list[Question], corpus_path: Path | Sequence[Path]) -> None:
    paths = [corpus_path] if isinstance(corpus_path, Path) else list(corpus_path)
    if not any(path.exists() for path in paths):
        raise ValueError(f'corpus not found: {paths}')
    chunks = load_corpus(paths)
    known = {chunk.id for chunk in chunks}
    for question in questions:
        missing = [chunk_id for chunk_id in question.gold_chunk_ids if chunk_id not in known]
        if missing:
            raise ValueError(f'{question.id}: unknown gold_chunk_ids {missing}')
        unmatched = [ref for ref in question.gold_refs
                     if not any(ref_matches(ref, chunk) for chunk in chunks)]
        if unmatched:
            raise ValueError(f'{question.id}: gold_refs {unmatched} match no chunk')


def ref_matches(ref: str, chunk: Chunk) -> bool:
    """``doc#6.5.2.4`` matches clause 6.5.2.4 and its subclauses (6.5.2.4.1), not 6.5.2.40."""
    document_id, _, clause = ref.partition('#')
    if chunk.document_id != document_id or not chunk.clause:
        return False
    return chunk.clause == clause or chunk.clause.startswith(clause + '.')


def _bigrams(text: str) -> set[str]:
    normalised = re.sub(r'[\W_]+', '', text.casefold())
    return {normalised[i:i + 2] for i in range(len(normalised) - 1)}


def _check_near_duplicates(questions: list[Question]) -> None:
    """Template groups only isolate what the author labelled; this compares the text."""
    dev = [(q, _bigrams(q.question)) for q in questions if q.split == 'dev']
    test = [(q, _bigrams(q.question)) for q in questions if q.split == 'test']
    for left, left_grams in dev:
        for right, right_grams in test:
            union = left_grams | right_grams
            if union and len(left_grams & right_grams) / len(union) >= NEAR_DUPLICATE_JACCARD:
                raise ValueError(f'near-duplicate questions across splits: {left.id} '
                                 f'({left.question!r}) and {right.id} ({right.question!r})')


def _read_index(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip() and not line.strip().startswith('#')]


def _check_scenarios(scenarios: list[Scenario]) -> None:
    ids = [scenario.id for scenario in scenarios]
    duplicates = [item for item, count in Counter(ids).items() if count > 1]
    if duplicates:
        raise ValueError(f'duplicate scenario ids: {duplicates}')
    counts = Counter(scenario.kind for scenario in scenarios)
    if dict(counts) != EXPECTED_SCENARIOS:
        raise ValueError(f'scenario kinds {dict(counts)} do not match {EXPECTED_SCENARIOS}')
    for scenario in scenarios:
        if len(scenario.turns) == 0:
            raise ValueError(f'{scenario.id}: at least one turn is required')
