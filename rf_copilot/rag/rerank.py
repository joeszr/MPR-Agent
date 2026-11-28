"""Cross-encoder rerankers; the real one imports FlagEmbedding only when constructed."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from .embedding import pinned_revision


@runtime_checkable
class Reranker(Protocol):
    model_id: str
    revision: str

    def score(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text, higher is better."""


class KeywordReranker:
    """Share of query tokens present in the text; a deterministic test double."""

    model_id = 'keyword-overlap'
    revision = 'v1'

    def score(self, query: str, texts: list[str]) -> list[float]:
        from .retrieve import tokenize

        wanted = set(tokenize(query))
        if not wanted:
            return [0.0 for _ in texts]
        return [len(wanted & set(tokenize(text))) / len(wanted) for text in texts]


class BgeReranker:
    model_id = 'BAAI/bge-reranker-v2-m3'

    def __init__(self, model_dir: Path, device: str = 'cpu', fp16: bool = False,
                 revision: str | None = None, max_length: int = 1024):
        from FlagEmbedding import FlagReranker

        self.revision = revision or pinned_revision(self.model_id)
        self._model = FlagReranker(str(model_dir), use_fp16=fp16, devices=[device])
        self._max_length = max_length

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.compute_score([[query, text] for text in texts],
                                           max_length=self._max_length, normalize=True)
        return [float(s) for s in (scores if isinstance(scores, list) else [scores])]
