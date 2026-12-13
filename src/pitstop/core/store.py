"""The Store interface: how the apps read Pitstop's data, wherever it's kept.

Stage 1 has `SqliteStore`; stage 2 adds a Postgres one. The apps only ever see a `Store`, so
they won't change. Methods for recalls and so on are added by the milestones that
need them.

Every search takes a `vehicle_id` and returns chunks of that vehicle only. There is no method
that searches across vehicles, so an answer can't quote another car's manual by accident.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pitstop.core.models import Chunk, EmbeddingInfo, Figure, ScoredChunk, Vehicle


class StoreError(Exception):
    """The stored data is missing, or can't be used as asked."""


class Store(Protocol):
    @property
    def embedding_info(self) -> EmbeddingInfo:
        """What made the stored embeddings. Questions must be embedded the same way."""
        ...

    def get_vehicle(self, vehicle_id: str) -> Vehicle | None: ...

    def list_vehicles(self) -> list[Vehicle]: ...

    def get_chunk(self, chunk_id: str) -> Chunk:
        """Raises KeyError for an unknown ID."""
        ...

    def chunks_on_page(self, vehicle_id: str, page: int) -> list[Chunk]:
        """The chunks that cover a printed page, in reading order. Empty if there are none."""
        ...

    def figures_for_chunks(self, chunk_ids: Sequence[str]) -> list[Figure]:
        """The pictures that belong to these chunks, in the manual's order."""
        ...

    def figures_on_page(self, vehicle_id: str, page: int) -> list[Figure]:
        """The pictures on a printed page, in the manual's order. Empty if there are none."""
        ...

    def figure_bytes(self, figure_id: str) -> bytes:
        """A picture's WebP file. Raises KeyError for an unknown ID."""
        ...

    def vector_search(
        self, vehicle_id: str, embedding: Sequence[float], k: int
    ) -> list[ScoredChunk]:
        """The `k` chunks closest in meaning. Scores are cosine similarity, 1.0 at most."""
        ...

    def keyword_search(self, vehicle_id: str, query: str, k: int) -> list[ScoredChunk]:
        """The `k` chunks that best match the query's words. `query` is the owner's own text."""
        ...
