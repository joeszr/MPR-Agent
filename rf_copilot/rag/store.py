"""Vector stores keyed by ``IndexVersion``: a changed corpus or model never reads old vectors."""

from collections.abc import Collection
from typing import Protocol, runtime_checkable
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from .schemas import Chunk, IndexVersion


def collection_name(version: IndexVersion) -> str:
    return f'rf_chunks__{version.suffix()}'


def point_id(chunk_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, chunk_id))


@runtime_checkable
class VectorStore(Protocol):
    def upsert(self, version: IndexVersion, chunks: list[Chunk], vectors: np.ndarray) -> int: ...

    def search(self, version: IndexVersion, vector: np.ndarray, allowed_ids: Collection[str],
               limit: int) -> list[tuple[str, float]]: ...

    def count(self, version: IndexVersion) -> int: ...

    def exists(self, version: IndexVersion) -> bool: ...


class InMemoryVectorStore:
    def __init__(self):
        self._collections: dict[str, dict[str, np.ndarray]] = {}

    def upsert(self, version, chunks, vectors) -> int:
        collection = self._collections.setdefault(collection_name(version), {})
        for chunk, vector in zip(chunks, vectors, strict=True):
            collection[chunk.id] = np.asarray(vector, dtype=np.float32)
        return len(collection)

    def search(self, version, vector, allowed_ids, limit):
        collection = self._collections.get(collection_name(version))
        if collection is None:
            raise LookupError(f'{collection_name(version)} does not exist')
        scored = [(cid, float(np.dot(vec, vector))) for cid, vec in collection.items()
                  if cid in allowed_ids]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]

    def count(self, version) -> int:
        return len(self._collections.get(collection_name(version), {}))

    def exists(self, version) -> bool:
        return collection_name(version) in self._collections


class QdrantVectorStore:
    """Cosine distance, exact search; ``allowed_ids`` become a ``HasIdCondition``."""

    def __init__(self, url: str, timeout_s: int = 5):
        from qdrant_client import QdrantClient

        self._client = QdrantClient(url=url, timeout=timeout_s)

    def upsert(self, version, chunks, vectors) -> int:
        from qdrant_client import models

        name = collection_name(version)
        if not self._client.collection_exists(name):
            self._client.create_collection(name, vectors_config=models.VectorParams(
                size=version.dimension, distance=models.Distance.COSINE))
        points = [models.PointStruct(id=point_id(chunk.id), vector=np.asarray(vector).tolist(),
                                     payload={'chunk_id': chunk.id})
                  for chunk, vector in zip(chunks, vectors, strict=True)]
        for start in range(0, len(points), 128):
            self._client.upsert(name, points=points[start:start + 128], wait=True)
        return self.count(version)

    def search(self, version, vector, allowed_ids, limit):
        from qdrant_client import models

        allowed = list(allowed_ids)
        if not allowed:
            return []
        response = self._client.query_points(
            collection_name(version), query=np.asarray(vector).tolist(), limit=limit,
            query_filter=models.Filter(must=[models.HasIdCondition(
                has_id=[point_id(cid) for cid in allowed])]),
            search_params=models.SearchParams(exact=True), with_payload=True)
        return [(point.payload['chunk_id'], float(point.score)) for point in response.points]

    def count(self, version) -> int:
        name = collection_name(version)
        if not self._client.collection_exists(name):
            return 0
        return self._client.count(name, exact=True).count

    def exists(self, version) -> bool:
        return self._client.collection_exists(collection_name(version))

    def drop(self, version) -> None:
        name = collection_name(version)
        if self._client.collection_exists(name):
            self._client.delete_collection(name)
