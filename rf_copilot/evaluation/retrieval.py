"""Evaluation side of retrieval: the production ``Retriever`` assembled for a corpus
directory, and a short description of the corpus a run used.

The deterministic stand-ins that phase five used before the real index existed are
gone; every evaluation run now goes through ``rf_copilot.rag.runtime.build_retriever``.
"""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rf_copilot.rag.retrieve import MODES, Retriever, _matches
from rf_copilot.rag.schemas import Chunk, RetrievalFilter

__all__ = ['MODES', 'corpus_paths', 'eval_retriever', 'candidate_count', 'frequency_summary']

# Settings insists on a database URL; retrieval evaluation never opens it.
_UNUSED_DATABASE = 'postgresql+psycopg://unused@127.0.0.1:1/unused'


class LocalCorpusMissing(FileNotFoundError):
    """The spec chunks are local-only; without them the frozen questions cannot be scored."""


def corpus_paths(corpus_dir: Path) -> tuple[Path, Path]:
    notes = corpus_dir / 'chunks.jsonl'
    local = corpus_dir / 'local' / 'standard_chunks.jsonl'
    if not local.exists():
        raise LocalCorpusMissing(
            f'需要本地语料：{local} 不存在。规范块只在本机（见 docs/project/data-card.md 1.1 节）。')
    return notes, local


def eval_retriever(mode: str, paths: Sequence[Path], device: str = 'cpu',
                   chunk_tokens: int | None = None) -> Retriever:
    from rf_copilot.config.settings import Settings
    from rf_copilot.rag.runtime import build_retriever

    settings = Settings(database_url=_UNUSED_DATABASE, retrieval_mode=mode,
                        retrieval_device=device)
    return build_retriever(settings, corpus_paths=paths, chunk_tokens=chunk_tokens)


def candidate_count(chunks: Sequence[Chunk], filters: RetrievalFilter | None) -> int:
    return sum(1 for chunk in chunks if _matches(chunk, filters))


def frequency_summary(chunks: list[Chunk]) -> dict[str, Any]:
    return {'chunks': len(chunks), 'documents': len({chunk.document_id for chunk in chunks}),
            'versions': sorted({chunk.version for chunk in chunks}),
            'kinds': dict(Counter(chunk.kind for chunk in chunks))}
