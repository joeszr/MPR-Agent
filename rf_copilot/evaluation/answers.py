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



def answer_question(question, retriever, limit: int = 5, mode: str | None = None
                    ) -> dict[str, Any]:
    started = time.perf_counter()
    result = retriever.search(question.question, question.filters, limit, mode=mode)
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    hits = [hit.chunk for hit in result.hits]
    base = {'question_id': question.id, 'category': question.category, 'lang': question.lang,
            'latency_ms': latency_ms, 'retrieval_mode': result.mode}
    if result.status == 'clarify':
        return {**base, 'status': 'clarify', 'text': f'需要先确认条件：{result.reason}',
                'citations': [], 'retrieved_chunk_ids': [chunk.id for chunk in hits]}
    if result.status != 'ok' or not hits:
        return {**base, 'status': 'no_evidence', 'text': '没有找到可引用的证据。',
                'citations': [], 'retrieved_chunk_ids': []}
    top = hits[:2]
    # Spec text is local-only: answers name standard chunks by id, never copy them.
    text = '根据检索到的资料：' + '；'.join(
        f'[{chunk.id}]' if chunk.kind == 'standard' else f'[{chunk.id}] {chunk.text}'
        for chunk in top)
    citations = [_citation(chunk) for chunk in hits]
    return {**base, 'status': 'ok', 'text': text,
            'citations': [citation.model_dump(mode='json') for citation in citations],
            'retrieved_chunk_ids': [chunk.id for chunk in hits]}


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
                    source_url=chunk.source_url, quote=chunk.text[:160], kind=chunk.kind)


def redact_spec_text(record: dict[str, Any]) -> dict[str, Any]:
    """Drop quotes of standard chunks before a record is written to data/eval/runs.

    Annotation runs on the full quotes first; the run file keeps the chunk id, clause and
    source so the evidence stays traceable without republishing 3GPP text.
    """
    citations = [{**c, 'quote': None} if c.get('kind') == 'standard' else c
                 for c in record.get('citations') or []]
    return {**record, 'citations': citations}


def _normalise(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip().casefold()
