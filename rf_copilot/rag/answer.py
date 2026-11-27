"""Attributable answers produced from retrieved evidence."""

from typing import Literal

from pydantic import Field

from .schemas import Contract, Hit

AnswerStatus = Literal['ok', 'clarify', 'no_evidence', 'error']


class Citation(Contract):
    chunk_id: str
    document_id: str
    version: str
    clause: str | None = None
    page: int | None = None
    source_url: str | None = None
    quote: str = ''
    # 'standard' (3GPP text) or 'project_note'; decides whether it may be shown as 规范依据.
    kind: str | None = None


class Answer(Contract):
    status: AnswerStatus
    text: str
    citations: list[Citation] = Field(default_factory=list)

    @classmethod
    def from_hits(cls, text: str, hits: list[Hit], quote_chars: int = 160) -> 'Answer':
        """Cite every retrieved chunk with a quote that is a literal prefix of its text."""
        citations = [
            Citation(chunk_id=hit.chunk.id, document_id=hit.chunk.document_id,
                     version=hit.chunk.version, clause=hit.chunk.clause, page=hit.chunk.page,
                     source_url=hit.chunk.source_url, quote=hit.chunk.text[:quote_chars])
            for hit in hits
        ]
        return cls(status='ok' if citations else 'no_evidence', text=text,
                   citations=citations)
