"""Assemble the production retriever; a configured mode runs as configured or not at all.

``RETRIEVAL_MODE=bm25`` (the default) needs nothing beyond the corpus.  Any dense mode
needs the pinned model weights, a reachable Qdrant and a complete collection for the
*current* ``IndexVersion``; otherwise startup raises (``FileNotFoundError``, the Qdrant
client's error, ``IndexUnavailable``) and the API does not come up half-working.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rf_copilot.config.settings import Settings

from .corpus import DEFAULT_CORPUS_PATHS, ROOT, load_corpus
from .glossary import load_glossary
from .ingest import ModelId, index_version_for
from .retrieve import Retriever, load_retrieval_config

GLOSSARY_PATH = ROOT / 'data' / 'knowledge' / 'glossary.jsonl'
CONFIG_PATH = ROOT / 'data' / 'knowledge' / 'retrieval_config.json'
_REQUIRED_FILES = ('config.json', 'model.safetensors', 'tokenizer.json')


def _require_weights(folder: Path) -> Path:
    missing = [name for name in _REQUIRED_FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f'pinned model weights not found in {folder} (missing '
                                f'{", ".join(missing)}); run python -m rf_copilot.rag.models '
                                'download, or set RETRIEVAL_MODE=bm25')
    return folder


def load_bge_models(settings: Settings):
    """Encoder (always) and reranker (rerank mode only) on ``settings.retrieval_device``."""
    from .embedding import BgeM3Embedder, model_folder
    from .rerank import BgeReranker

    device = settings.retrieval_device
    fp16 = device == 'cuda'
    embedder = BgeM3Embedder(
        _require_weights(model_folder(settings.models_dir, BgeM3Embedder.model_id)),
        device=device, fp16=fp16)
    reranker = None
    if settings.retrieval_mode == 'rerank':  # 2.2 GB and ~20 s of startup; skip if unused
        reranker = BgeReranker(
            _require_weights(model_folder(settings.models_dir, BgeReranker.model_id)),
            device=device, fp16=fp16)
    return embedder, reranker


def pinned_reranker_identity() -> ModelId:
    """The reranker the index records (ingest writes the same identity)."""
    from .embedding import pinned_revision
    from .rerank import BgeReranker

    return ModelId(BgeReranker.model_id, pinned_revision(BgeReranker.model_id))


def qdrant_store(settings: Settings):
    from .store import QdrantVectorStore

    return QdrantVectorStore(settings.qdrant_url)


class IndexUnavailable(RuntimeError):
    """The vector collection for the current IndexVersion is missing or incomplete."""


def build_retriever(settings: Settings, redis=None, *,
                    corpus_paths: Sequence[Path] = DEFAULT_CORPUS_PATHS,
                    glossary_path: Path = GLOSSARY_PATH, config_path: Path = CONFIG_PATH,
                    load_models: Callable[[Settings], tuple[Any, Any]] = load_bge_models,
                    make_store: Callable[[Settings], Any] = qdrant_store,
                    reranker_identity: ModelId | None = None,
                    chunk_tokens: int | None = None) -> Retriever:
    chunks = load_corpus(corpus_paths)
    config = load_retrieval_config(config_path).model_copy(
        update={'mode': settings.retrieval_mode})
    if chunk_tokens is not None:  # chunk-length ablation: pick the index built at that length
        config = config.model_copy(update={'chunk_tokens': chunk_tokens})
    base = dict(chunks=chunks, glossary=load_glossary(glossary_path), config=config,
                cache=redis)
    if config.mode == 'bm25':
        return Retriever(**base)

    embedder, reranker = load_models(settings)
    # The index identity names the reranker whether or not this process loads it, so a
    # hybrid-mode API finds the collection that ingest built.
    identity = (ModelId(reranker.model_id, reranker.revision) if reranker is not None
                else reranker_identity or pinned_reranker_identity())
    version = index_version_for(chunks, embedder, identity, config.chunk_tokens)
    store = make_store(settings)
    if not store.exists(version):
        raise IndexUnavailable(
            f'no collection for index {version.suffix()} (corpus, model revision or chunk '
            f'length changed); run python -m rf_copilot.rag.ingest --chunk-tokens '
            f'{config.chunk_tokens}, or set RETRIEVAL_MODE=bm25')
    points = store.count(version)
    if points != len(chunks):
        raise IndexUnavailable(
            f'collection for index {version.suffix()} holds {points} of {len(chunks)} chunks '
            '(interrupted ingest?); re-run python -m rf_copilot.rag.ingest')
    return Retriever(**base, embedder=embedder, store=store, reranker=reranker,
                     index_version=version)


def retrieval_state(retriever: Retriever) -> dict[str, Any]:
    """What ``/v1/meta`` reports about retrieval."""
    chunks = retriever.chunks
    return {'mode': retriever.config.mode, 'index_suffix': retriever.index_suffix,
            'chunks': len(chunks),
            'standard_chunks': sum(c.kind == 'standard' for c in chunks)}
