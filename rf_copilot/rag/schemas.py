"""Traceable knowledge chunks and the retrieval contracts the agent depends on."""

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ChunkKind = Literal['standard', 'project_note', 'experiment']
RetrievalStatus = Literal['ok', 'clarify', 'no_evidence']


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Chunk(Contract):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    kind: ChunkKind = 'standard'
    release: str | None = None
    clause: str | None = None
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    band: str | None = None
    duplex: str | None = None
    power_class: str | None = None
    source_url: str | None = None
    is_table: bool = False
    content_hash: str = ''

    @model_validator(mode='before')
    @classmethod
    def fill_content_hash(cls, data: Any) -> Any:
        # Always recomputed: a reviewer editing ``text`` in a JSONL file must not leave a
        # stale hash behind (the index identity is derived from the content).
        if isinstance(data, dict):
            text = data.get('text') or ''
            digest = hashlib.sha256(str(text).encode('utf-8')).hexdigest()
            return {**data, 'content_hash': digest}
        return data

    @model_validator(mode='after')
    def validate_source(self) -> 'Chunk':
        if self.kind == 'standard' and not self.source_url:
            raise ValueError('standard chunks require a source_url')
        return self


class RetrievalFilter(Contract):
    document_id: str | None = None
    version: str | None = None
    band: str | None = None
    power_class: str | None = None


class Hit(Contract):
    chunk: Chunk
    score: float


class RetrievalResult(Contract):
    status: RetrievalStatus
    hits: list[Hit] = Field(default_factory=list)
    reason: str | None = None
    expanded_query: str = ''
    mode: str = 'bm25'
    warnings: list[str] = Field(default_factory=list)


class IndexVersion(Contract):
    """Everything that, if changed, makes stored vectors unusable for the running code."""

    corpus_sha256: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    embedding_revision: str = Field(min_length=1)
    dimension: int = Field(gt=0)
    reranker_model: str | None = None
    reranker_revision: str | None = None
    tokenizer_version: str = Field(min_length=1)
    chunk_tokens: int = Field(gt=0)

    def suffix(self) -> str:
        canonical = json.dumps(self.model_dump(mode='json'), sort_keys=True,
                               separators=(',', ':'))
        return hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:12]
