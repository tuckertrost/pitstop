"""Runs gold questions through search and records what came back."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pitstop.core.embedding import Embedder
from pitstop.core.models import ScoredChunk
from pitstop.core.search import search_manual
from pitstop.core.store import Store
from pitstop.evals.gold import GoldQuestion
from pitstop.evals.metrics import TOP, Hit, first_figure, first_hit

# How to search: as the apps do, or with only one of the two searches, to see what each adds.
METHODS = ("combined", "meaning", "words")
DEPTH = 20  # results looked at per question; a right one further down counts as not found


@dataclass(frozen=True)
class QuestionResult:
    question: GoldQuestion
    results: tuple[ScoredChunk, ...]  # best first
    hit: Hit | None  # None for a question to decline: it has no right result
    seconds: float
    figure: int | None = None  # rank of the first result with a right picture, if one is expected
    pictures: int = 0  # how many different pictures the top results bring with them

    @property
    def leaked(self) -> int:
        """Results from another vehicle's manual. Must be 0."""
        return sum(r.chunk.vehicle_id != self.question.vehicle_id for r in self.results)


@dataclass(frozen=True)
class RetrievalRun:
    method: str  # one of METHODS
    results: tuple[QuestionResult, ...]  # in the order the questions were given


def run_retrieval(
    store: Store,
    embedder: Embedder,
    questions: Sequence[GoldQuestion],
    method: str = "combined",
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> RetrievalRun:
    """Search for every question. Ones to decline are searched too, to check for leakage."""
    embedder.embed(["warm up"])  # so loading the model isn't counted in the first question's time
    results = []
    for question in questions:
        start = clock()
        found = _search(store, embedder, question, method)
        seconds = clock() - start
        hit = None if question.must_decline else first_hit(question, found)
        figures = store.figures_for_chunks([r.chunk.chunk_id for r in found])
        top = {r.chunk.chunk_id for r in found[:TOP]}
        results.append(
            QuestionResult(
                question,
                tuple(found),
                hit,
                seconds,
                figure=first_figure(question, found, figures),
                pictures=len({f.figure_id for f in figures if f.chunk_id in top}),
            )
        )
    return RetrievalRun(method, tuple(results))


def _search(
    store: Store, embedder: Embedder, question: GoldQuestion, method: str
) -> list[ScoredChunk]:
    if method == "combined":
        return search_manual(store, embedder, question.vehicle_id, question.question, DEPTH)
    if method == "meaning":
        [embedding] = embedder.embed([question.question])
        return store.vector_search(question.vehicle_id, embedding, DEPTH)
    if method == "words":
        return store.keyword_search(question.vehicle_id, question.question, DEPTH)
    raise ValueError(f"method must be one of {METHODS}, not {method!r}")
