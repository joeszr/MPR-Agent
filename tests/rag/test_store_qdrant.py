"""The same store contract against a real Qdrant (docker compose service)."""

import os

import pytest

pytest.importorskip('qdrant_client')

from rf_copilot.rag.embedding import HashEmbedder  # noqa: E402
from rf_copilot.rag.ingest import build_index  # noqa: E402
from rf_copilot.rag.store import QdrantVectorStore  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture
def qdrant_url():
    url = os.environ.get('QDRANT_URL', 'http://127.0.0.1:6333')
    import httpx
    try:
        httpx.get(f'{url}/readyz', timeout=2).raise_for_status()
    except httpx.HTTPError:
        pytest.skip(f'Qdrant is not reachable at {url}')
    return url


def test_qdrant_store_round_trip(qdrant_url, chunks4, version):
    store = QdrantVectorStore(qdrant_url)
    test_version = version.model_copy(update={'corpus_sha256': 'pytest-' + 'c' * 57})
    store.drop(test_version)
    try:
        emb = HashEmbedder(test_version.dimension)
        assert build_index(chunks4, test_version, emb, store) == 4
        assert build_index(chunks4, test_version, emb, store) == 4
        assert store.count(test_version) == 4
        hits = store.search(test_version, emb.encode(['ACLR'])[0], {'a1', 'b2'}, limit=5)
        assert {cid for cid, _ in hits} == {'a1', 'b2'}
        assert not store.exists(test_version.model_copy(update={'chunk_tokens': 125}))
    finally:
        store.drop(test_version)
