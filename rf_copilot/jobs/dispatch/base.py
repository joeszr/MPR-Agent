"""Queue dispatcher contract."""

from typing import Protocol
from uuid import UUID


class Dispatcher(Protocol):
    """Make a submitted job visible to a worker."""

    def enqueue(self, job_id: UUID) -> None: ...
