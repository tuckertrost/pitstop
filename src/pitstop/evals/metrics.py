"""The scores for search. Each is computed from the rank of the first right result.

Ranks count from 1. None means nothing right was in the results.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pitstop.core.models import Figure, ScoredChunk
from pitstop.evals.gold import GoldQuestion

TOP = 5  # the "5" in recall@5


@dataclass(frozen=True)
class Hit:
    """How far down the results the first right one is."""

    page: int | None  # the first chunk on an expected page
    passage: int | None  # the first one there that also contains the answer


def first_hit(question: GoldQuestion, results: Sequence[ScoredChunk]) -> Hit:
    """Find the first right result for a question, by page and by passage."""

    def first(is_right) -> int | None:
        ranks = (rank for rank, r in enumerate(results, start=1) if is_right(r.chunk))
        return next(ranks, None)

    return Hit(page=first(question.on_expected_page), passage=first(question.is_answered_by))


def first_figure(
    question: GoldQuestion, results: Sequence[ScoredChunk], figures: Sequence[Figure]
) -> int | None:
    """The rank of the first result that brings a right picture with it.

    `figures` are the ones that belong to the results' chunks.
    """
    right = {figure.chunk_id for figure in figures if question.expects_figure(figure)}
    ranks = (rank for rank, r in enumerate(results, start=1) if r.chunk.chunk_id in right)
    return next(ranks, None)


def recall_at(k: int, ranks: Sequence[int | None]) -> float:
    """The share of questions with a right result in the top `k`."""
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """1 for a right result in first place, 1/2 in second, 1/3 in third, 0 for none; averaged."""
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
