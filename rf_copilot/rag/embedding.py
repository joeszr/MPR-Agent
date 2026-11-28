"""Query/passage encoders.  Heavy libraries are imported only when a real model is built,
so the module imports (and the BM25 fallback works) without the ``rag`` extra."""

import hashlib
import json
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .corpus import ROOT

MODEL_MANIFEST = ROOT / 'data' / 'models' / 'manifest.json'


@runtime_checkable
class Embedder(Protocol):
    model_id: str
    revision: str
    dimension: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """float32 matrix, one L2-normalised row per text."""


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def pinned_revision(repo: str, manifest: Path = MODEL_MANIFEST) -> str:
    for item in json.loads(manifest.read_text(encoding='utf-8')).get('models', []):
        if item['repo'] == repo and item.get('revision'):
            return item['revision']
    raise ValueError(f'{repo} has no pinned revision in {manifest}')


def model_folder(models_dir: Path, repo: str) -> Path:
    """Where ``rf_copilot.rag.models download`` puts a repository."""
    return Path(models_dir) / repo.replace('/', '__')


class HashEmbedder:
    """Deterministic bag-of-tokens hashing; a test double with no model download."""

    model_id = 'hash-bow'
    revision = 'v1'

    def __init__(self, dimension: int = 64):
        self.dimension = dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        from .retrieve import tokenize

        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                bucket = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], 'little')
                matrix[row, bucket % self.dimension] += 1.0
        return _normalise(matrix)


class BgeM3Embedder:
    """Dense vectors from BAAI/bge-m3 at the pinned revision (sparse/colbert outputs unused)."""

    model_id = 'BAAI/bge-m3'

    def __init__(self, model_dir: Path, device: str = 'cpu', fp16: bool = False,
                 revision: str | None = None, batch_size: int = 8, max_length: int = 1024):
        from FlagEmbedding import BGEM3FlagModel

        self.revision = revision or pinned_revision(self.model_id)
        self._model = BGEM3FlagModel(str(model_dir), use_fp16=fp16, devices=[device])
        self._batch_size = batch_size
        self._max_length = max_length
        self.dimension = int(self.encode(['dimension probe']).shape[1])

    def encode(self, texts: list[str]) -> np.ndarray:
        output = self._model.encode(texts, batch_size=self._batch_size,
                                    max_length=self._max_length, return_dense=True,
                                    return_sparse=False, return_colbert_vecs=False)
        dense = np.asarray(output['dense_vecs'], dtype=np.float32).reshape(len(texts), -1)
        return _normalise(dense)
