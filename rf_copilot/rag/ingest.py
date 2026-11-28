"""Build the vector index for the current corpus.

Usage (host GPU)::

    python -m rf_copilot.rag.ingest --device cuda --chunk-tokens 250

The collection name is derived from ``IndexVersion.suffix()``; re-running with the same
corpus and models rewrites the same points, any change writes a new collection.
"""

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass

from .corpus import corpus_sha256
from .embedding import Embedder
from .rerank import Reranker
from .schemas import Chunk, IndexVersion
from .store import VectorStore, collection_name


@dataclass(frozen=True)
class ModelId:
    """A reranker identity without loading the model (the index only records it)."""

    model_id: str
    revision: str


def passage_text(chunk: Chunk) -> str:
    return f'{chunk.section}\n{chunk.text}' if chunk.section else chunk.text


def index_version_for(chunks: Sequence[Chunk], embedder: Embedder,
                      reranker: Reranker | ModelId | None, chunk_tokens: int) -> IndexVersion:
    return IndexVersion(
        corpus_sha256=corpus_sha256(chunks), embedding_model=embedder.model_id,
        embedding_revision=embedder.revision, dimension=embedder.dimension,
        reranker_model=reranker.model_id if reranker else None,
        reranker_revision=reranker.revision if reranker else None,
        tokenizer_version=f'{embedder.model_id}@{embedder.revision}', chunk_tokens=chunk_tokens)


def build_index(chunks: Sequence[Chunk], version: IndexVersion, embedder: Embedder,
                store: VectorStore, batch: int = 32) -> int:
    if embedder.dimension != version.dimension:
        raise ValueError(f'embedder dimension {embedder.dimension} != index dimension '
                         f'{version.dimension}')
    count = 0
    for start in range(0, len(chunks), batch):
        part = list(chunks[start:start + batch])
        vectors = embedder.encode([passage_text(c) for c in part])
        if vectors.shape != (len(part), version.dimension):
            raise ValueError(f'encoder returned shape {vectors.shape}, expected dimension '
                             f'{version.dimension}')
        count = store.upsert(version, part, vectors)
    return count


def main(argv: list[str] | None = None) -> int:
    from rf_copilot.config.settings import Settings

    from .corpus import load_corpus
    from .embedding import BgeM3Embedder, model_folder, pinned_revision
    from .rerank import BgeReranker
    from .store import QdrantVectorStore

    parser = argparse.ArgumentParser(prog='python -m rf_copilot.rag.ingest')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--chunk-tokens', type=int, default=250)
    args = parser.parse_args(argv)
    settings = Settings()
    chunks = load_corpus()
    started = time.perf_counter()
    embedder = BgeM3Embedder(model_folder(settings.models_dir, BgeM3Embedder.model_id),
                             device=args.device, fp16=args.device == 'cuda')
    reranker = ModelId(BgeReranker.model_id, pinned_revision(BgeReranker.model_id))
    version = index_version_for(chunks, embedder, reranker, args.chunk_tokens)
    store = QdrantVectorStore(settings.qdrant_url)
    count = build_index(chunks, version, embedder, store)
    print(f'{collection_name(version)}: {count} points, dimension {version.dimension}, '
          f'{len(chunks)} chunks, {time.perf_counter() - started:.1f}s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
