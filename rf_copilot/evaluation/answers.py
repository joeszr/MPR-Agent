"""Extractive answers and automatic citation-support annotations.

No LLM is configured in this environment, so answers are copied from the top
retrieved project notes and carry literal quotes.  The annotation pass checks
each required fact against those quotes; human review of the same table remains
the deciding signal (see ``docs/project/annotation-guide.md``).
"""

import re
import time
from typing import Any

from rf_copilot.rag.answer import Citation
from rf_copilot.rag.schemas import Chunk

from .retrieval import BaselineRetriever


def answer_question(question, retriever: BaselineRetriever, chunks: dict[str, Chunk],
                    limit: int = 5) -> dict[str, Any]:
    started = time.perf_counter()
    ranked = retriever.ranked(question.question, question.filters, limit)
    hits = [chunks[chunk_id] for chunk_id, _ in ranked if chunk_id in chunks]
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    if not hits:
        return {'question_id': question.id, 'category': question.category,
                'lang': question.lang, 'status': 'no_evidence',
                'text': '没有找到可引用的证据。', 'citations': [],
                'retrieved_chunk_ids': [], 'latency_ms': latency_ms}
    top = hits[:2]
    text = '根据检索到的项目说明：' + '；'.join(
        f'[{chunk.id}] {chunk.text}' for chunk in top)
    citations = [_citation(chunk) for chunk in hits]
    return {'question_id': question.id, 'category': question.category,
            'lang': question.lang, 'status': 'ok', 'text': text,
            'citations': [citation.model_dump(mode='json') for citation in citations],
            'retrieved_chunk_ids': [chunk.id for chunk in hits],
            'latency_ms': latency_ms}


def annotate(question, record: dict[str, Any]) -> list[dict[str, Any]]:
    citations = record.get('citations') or []
    quotes = [_normalise(citation.get('quote') or '') for citation in citations]
    annotations = []
    for fact in question.required_facts:
        needle = _normalise(fact)
        evidence = next((citation.get('chunk_id') for citation in citations
                         if needle in _normalise(citation.get('quote') or '')), None)
        annotations.append({'question_id': question.id, 'fact': fact,
                            'supported': evidence is not None,
                            'evidence_chunk_id': evidence})
    return annotations


def summarize(questions: list, records: list[dict[str, Any]],
              annotations: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {question.id: question for question in questions}
    answerable = [record for record in records
                  if by_id[record['question_id']].category == 'answerable']
    conditional = [record for record in records
                   if by_id[record['question_id']].category == 'conditional']
    no_answer = [record for record in records
                 if by_id[record['question_id']].category == 'no_answer']
    supported = sum(1 for item in annotations if item['supported'] is True)
    total_facts = len(annotations)
    return {
        'answers': {'numerator': sum(1 for record in answerable if record['status'] == 'ok'),
                    'denominator': len(answerable)},
        'false_refusal': {'numerator': sum(1 for record in answerable
                                           if record['status'] in ('no_evidence', 'clarify')),
                          'denominator': len(answerable)},
        'clarify': {'numerator': sum(1 for record in conditional
                                     if record['status'] == 'clarify'),
                    'denominator': len(conditional)},
        'refusal': {'numerator': sum(1 for record in no_answer
                                     if record['status'] == 'no_evidence'),
                    'denominator': len(no_answer)},
        'support': {'supported': supported, 'facts': total_facts,
                    'rate': (supported / total_facts) if total_facts else None},
        'statuses': {status: sum(1 for record in records if record['status'] == status)
                     for status in ('ok', 'clarify', 'no_evidence', 'error')},
    }


def _citation(chunk: Chunk) -> Citation:
    return Citation(chunk_id=chunk.id, document_id=chunk.document_id,
                    version=chunk.version, clause=chunk.clause, page=chunk.page,
                    source_url=chunk.source_url, quote=chunk.text[:160])


def _normalise(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip().casefold()
