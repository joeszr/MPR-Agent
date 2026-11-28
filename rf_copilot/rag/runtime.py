"""Assemble the production retriever, degrading instead of failing.

Startup checks, in order; the first failure decides what is left out and is recorded in
``Retriever.startup_warnings`` (and reported by ``/v1/meta``):

* ``models_missing``     – the pinned BGE-M3 / reranker weights are not in ``models_dir``;
* ``qdrant_unreachable`` – the vector store cannot be reached;
* ``index_missing``      – no collection for the *current* ``IndexVersion`` (a changed
  corpus, model revision or chunk length never reads an old collection);
* ``index_incomplete``   – the collection has fewer points than the corpus has chunks
  (an interrupted ingest).

Without dense components every request runs BM25 and says so.
"""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rf_copilot.config.settings import Settings

from .corpus import DEFAULT_CORPUS_PATHS, ROOT, load_corpus
from .glossary import Glossary, load_glossary
from .ingest import ModelId, index_version_for
from .retrieve import RetrievalConfig, Retriever, load_retrieval_config

logger = logging.getLogger(__name__)

GLOSSARY_PATH = ROOT / 'data' / 'knowledge' / 'glossary.jsonl'
CONFIG_PATH = ROOT / 'data' / 'knowledge' / 'retrieval_config.json'
_REQUIRED_FILES = ('config.json', 'model.safetensors', 'tokenizer.json')


def _models_present(settings: Settings) -> bool:
    from .embedding import BgeM3Embedder, model_folder
    from .rerank import BgeReranker

    return all((model_folder(settings.models_dir, repo) / name).is_file()
               for repo in (BgeM3Embedder.model_id, BgeReranker.model_id)
               for name in _REQUIRED_FILES)


def load_bge_models(settings: Settings):
    """Real encoder + reranker on ``settings.retrieval_device``; FileNotFoundError if absent."""
    from .embedding import BgeM3Embedder, model_folder
    from .rerank import BgeReranker

    if not _models_present(settings):
        raise FileNotFoundError(f'pinned model weights not found under {settings.models_dir}')
    device = settings.retrieval_device
    fp16 = device == 'cuda'
    embedder = BgeM3Embedder(model_folder(settings.models_dir, BgeM3Embedder.model_id),
                             device=device, fp16=fp16)
    reranker = None
    if settings.retrieval_mode == 'rerank':  # 2.2 GB and ~20 s of startup; skip if unused
        reranker = BgeReranker(model_folder(settings.models_dir, BgeReranker.model_id),
                               device=device, fp16=fp16)
    return embedder, reranker


def pinned_reranker_identity() -> ModelId | None:
    """The reranker the index records (ingest writes the same identity)."""
    from .embedding import pinned_revision
    from .rerank import BgeReranker

    try:
        return ModelId(BgeReranker.model_id, pinned_revision(BgeReranker.model_id))
    except ValueError:
        return None


def qdrant_store(settings: Settings):
    from .store import QdrantVectorStore

    return QdrantVectorStore(settings.qdrant_url)


def build_retriever(settings: Settings, redis=None, *,
                    corpus_paths: Sequence[Path] = DEFAULT_CORPUS_PATHS,
                    glossary_path: Path = GLOSSARY_PATH, config_path: Path = CONFIG_PATH,
                    load_models: Callable[[Settings], tuple[Any, Any]] = load_bge_models,
                    make_store: Callable[[Settings], Any] = qdrant_store,
                    reranker_identity: ModelId | None = None,
                    chunk_tokens: int | None = None) -> Retriever:
    chunks = load_corpus(corpus_paths)
    glossary = load_glossary(glossary_path) if glossary_path.exists() else Glossary([])
    config = load_retrieval_config(config_path) if config_path.exists() else RetrievalConfig()
    config = config.model_copy(update={'mode': settings.retrieval_mode})
    if chunk_tokens is not None:  # chunk-length ablation: pick the index built at that length
        config = config.model_copy(update={'chunk_tokens': chunk_tokens})
    base = dict(chunks=chunks, glossary=glossary, config=config, cache=redis)
    if config.mode == 'bm25':
        return Retriever(**base)

    try:
        embedder, reranker = load_models(settings)
    except Exception as exc:  # noqa: BLE001 - any failure means "no dense leg"
        logger.warning('retrieval models unavailable: %s', exc)
        return Retriever(**base, startup_warnings=['models_missing'])

    # The index identity names the reranker whether or not this process loads it, so a
    # hybrid-mode API finds the collection that ingest built.
    identity = (ModelId(reranker.model_id, reranker.revision) if reranker is not None
                else reranker_identity or pinned_reranker_identity())
    version = index_version_for(chunks, embedder, identity, config.chunk_tokens)
    try:
        store = make_store(settings)
        present = store.exists(version)
        complete = present and store.count(version) == len(chunks)
    except Exception as exc:  # noqa: BLE001
        logger.warning('vector store unreachable: %s', exc)
        return Retriever(**base, reranker=reranker, startup_warnings=['qdrant_unreachable'])
    if not present:
        logger.warning('no collection for index %s; run python -m rf_copilot.rag.ingest',
                       version.suffix())
        return Retriever(**base, reranker=reranker, startup_warnings=['index_missing'])
    if not complete:
        logger.warning('collection for index %s is incomplete; re-run ingest', version.suffix())
        return Retriever(**base, reranker=reranker, startup_warnings=['index_incomplete'])
    return Retriever(**base, embedder=embedder, store=store, reranker=reranker,
                     index_version=version)


def retrieval_state(retriever: Retriever) -> dict[str, Any]:
    """What ``/v1/meta`` reports: the mode a request will actually run, and why."""
    dense = (retriever.index_version is not None and retriever._embedder is not None
             and retriever._store is not None)
    mode = retriever.config.mode
    if mode != 'bm25' and not dense:
        mode = 'bm25'
    elif mode == 'rerank' and retriever._reranker is None:
        mode = 'hybrid'
    chunks = retriever.chunks
    return {'mode': mode, 'index_suffix': retriever.index_suffix if dense else None,
            'chunks': len(chunks),
            'standard_chunks': sum(c.kind == 'standard' for c in chunks),
            'warnings': list(retriever.startup_warnings)}
