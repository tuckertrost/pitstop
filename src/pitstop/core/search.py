"""Finds the parts of a vehicle's manual that answer a question.

Two searches run side by side, because each misses things the other finds:

- by meaning (embeddings): "my tires look flat" finds "low tire pressure";
- by keyword: "P0420" or "CR1620" finds the exact code, which means nothing to a model.

Their scores can't be compared, so the results are merged by rank (reciprocal rank fusion): a
chunk scores 1 / (60 + its rank) in each list it's in. Chunks found by both searches rise to
the top.

Both also look through the descriptions of warning lights and dashboard messages. One that
matches brings up the chunk that explains it, not a result of its own.
"""

from __future__ import annotations

from collections.abc import Sequence

from pitstop.core.embedding import Embedder
from pitstop.core.models import ScoredChunk
from pitstop.core.store import Store, StoreError

CANDIDATES = 20  # results taken from each search before merging
RRF_K = 60  # the usual constant; a larger one makes the top ranks count for less


class UnknownVehicleError(StoreError):
    """The vehicle isn't in the store."""


def search_manual(
    store: Store, embedder: Embedder, vehicle_id: str, question: str, k: int = 8
) -> list[ScoredChunk]:
    """The `k` chunks of this vehicle's manual that best match the question, best first."""
    if not question.strip():
        raise ValueError("the question is empty")
    if embedder.info != store.embedding_info:
        raise StoreError(
            f"The manuals were embedded with {store.embedding_info.describe()}, but questions "
            f"would be with {embedder.info.describe()}. Set EMBED_MODEL to match, or rebuild."
        )
    if store.get_vehicle(vehicle_id) is None:
        known = ", ".join(v.vehicle_id for v in store.list_vehicles()) or "none"
        raise UnknownVehicleError(f"Unknown vehicle {vehicle_id!r}. In the database: {known}.")

    [embedding] = embedder.embed([question])
    return merge_by_rank(
        [
            store.vector_search(vehicle_id, embedding, CANDIDATES),
            store.keyword_search(vehicle_id, question, CANDIDATES),
        ]
    )[:k]


def merge_by_rank(results: Sequence[Sequence[ScoredChunk]]) -> list[ScoredChunk]:
    """Merge ranked lists with reciprocal rank fusion. Ties go to the chunk listed first."""
    scores: dict[str, float] = {}
    chunks = {}
    for ranked in results:
        for rank, result in enumerate(ranked, start=1):
            chunk_id = result.chunk.chunk_id
            chunks[chunk_id] = result.chunk
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_K + rank)
    best_first = sorted(scores, key=lambda chunk_id: -scores[chunk_id])
    return [ScoredChunk(chunks[chunk_id], scores[chunk_id]) for chunk_id in best_first]
