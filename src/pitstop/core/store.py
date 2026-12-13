"""The Store interface: how the apps read Pitstop's data, wherever it's kept.

Stage 1 has `SqliteStore`; stage 2 adds a Postgres one. The apps only ever see a `Store`, so
they won't change.

Every search takes a `vehicle_id` and returns chunks of that vehicle only. There is no method
that searches across vehicles, so an answer can't quote another car's manual by accident.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pitstop.core.car_data import (
    Complaint,
    Recall,
    SafetyRating,
    Snapshot,
    TroubleCode,
    Tsb,
    Variant,
)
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

    def figures(self, vehicle_id: str) -> list[Figure]:
        """All of a vehicle's pictures, in the manual's order."""
        ...

    def figure_bytes(self, figure_id: str) -> bytes:
        """A picture's WebP file. Raises KeyError for an unknown ID."""
        ...

    # Each of these is None if that data was never loaded. A car that has no recalls has a
    # snapshot with nothing in it. The two must not be mixed up: only one of them is good news.

    def recalls(self, vehicle_id: str) -> Snapshot[Recall] | None: ...

    def complaints(self, vehicle_id: str) -> Snapshot[Complaint] | None: ...

    def tsbs(self, vehicle_id: str) -> Snapshot[Tsb] | None:
        """Newest first."""
        ...

    def safety_ratings(self, vehicle_id: str) -> Snapshot[SafetyRating] | None: ...

    def variants(self, vehicle_id: str) -> Snapshot[Variant] | None: ...

    def trouble_code(self, code: str) -> TroubleCode | None:
        """A generic code such as "P0420", or None if it isn't one.

        Raises StoreError if the codes were never loaded.
        """
        ...

    def vector_search(
        self, vehicle_id: str, embedding: Sequence[float], k: int
    ) -> list[ScoredChunk]:
        """The `k` chunks closest in meaning. Scores are cosine similarity, 1.0 at most."""
        ...

    def keyword_search(self, vehicle_id: str, query: str, k: int) -> list[ScoredChunk]:
        """The `k` chunks that best match the query's words. `query` is the owner's own text."""
        ...
