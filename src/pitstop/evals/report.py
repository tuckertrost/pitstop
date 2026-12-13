"""Turns a retrieval run into scores, a readable summary and a detailed record.

Each run gets its own folder, `evals/runs/{time}/`, with:

- `summary.md`: the scores and every miss, to read;
- `results.jsonl`: one line per question and method, with every rank, to compare or dig into.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pitstop.core.models import Chunk
from pitstop.evals.baseline import Change, Comparison
from pitstop.evals.metrics import TOP, mean_reciprocal_rank, recall_at
from pitstop.evals.retrieval import DEPTH, QuestionResult, RetrievalRun

TARGET = 0.85  # the spec's goal for recall@5 by page
SHOWN_FOR_A_MISS = 3

# Details that can change the scores, so a comparison says when they differ. Changed questions
# aren't here: those are left out of the comparison one by one, and listed.
CAN_CHANGE_SCORES = ("Embedding model", "Results checked per question", "Database", "Code")


@dataclass(frozen=True)
class Scores:
    """Scores for a group of questions that have an answer."""

    count: int
    page_recall: float  # share with the right page in the top 5
    passage_recall: float  # share with the right passage in the top 5
    page_mrr: float
    passage_mrr: float


@dataclass(frozen=True)
class FigureScores:
    """Scores for the questions that expect a picture."""

    count: int
    recall: float  # share with a right picture among those of the top 5
    pictures: float  # how many pictures that top 5 has, on average. More make it easier.
    missed: tuple[QuestionResult, ...]


@dataclass(frozen=True)
class Summary:
    method: str
    overall: Scores
    figures: FigureScores | None  # None if no question expects a picture
    by_type: dict[str, Scores]  # in the order the types first appear
    leaked: int  # results from another vehicle, over all questions
    median_seconds: float
    slowest_seconds: float
    misses: tuple[QuestionResult, ...]  # no right passage in the top 5


def summarize(run: RetrievalRun) -> Summary:
    """Score a run. It needs at least one question that has an answer."""
    scored = [r for r in run.results if r.hit is not None]
    if not scored:
        raise ValueError("none of the questions has an answer to look for")
    seconds = [r.seconds for r in run.results]
    types = dict.fromkeys(r.question.type for r in scored)
    return Summary(
        method=run.method,
        overall=_scores(scored),
        figures=_figure_scores([r for r in scored if r.question.expected_figures]),
        by_type={t: _scores([r for r in scored if r.question.type == t]) for t in types},
        leaked=sum(r.leaked for r in run.results),
        median_seconds=statistics.median(seconds),
        slowest_seconds=max(seconds),
        misses=tuple(r for r in scored if r.hit.passage is None or r.hit.passage > TOP),
    )


def format_summary(
    runs: Sequence[RetrievalRun],
    details: Mapping[str, str],
    comparisons: Sequence[Comparison] = (),
    *,
    target: float | None = TARGET,
) -> str:
    """The summary as Markdown. `target` is the goal for recall@5 by page, if there is one.

    The first run is the one the apps use: the scores at the top, the misses and the
    comparisons with earlier baselines are about it.
    """
    summaries = [summarize(run) for run in runs]
    main = summaries[0]
    total, to_decline = len(runs[0].results), len(runs[0].results) - main.overall.count
    goal = ""
    if target is not None:
        met = "met" if main.overall.page_recall >= target else "NOT met"
        goal = f" Target {target:.0%}: {met}."
    lines = [
        "# Search scores",
        "",
        f"{total} questions: {main.overall.count} scored, {to_decline} to decline (only checked "
        "for leakage).",
        "",
        f"- Right page in the top {TOP}: {_share(main.overall, main.overall.page_recall)}.{goal}",
        f"- Right passage in the top {TOP}: {_share(main.overall, main.overall.passage_recall)}.",
        *_figures(main.figures),
        f"- MRR: {main.overall.page_mrr:.2f} by page, {main.overall.passage_mrr:.2f} by passage "
        "(1.00 means always first).",
        f"- Results from another car, in all searches: {sum(s.leaked for s in summaries)}.",
        f"- Time per search: {main.median_seconds * 1000:.0f} ms typical, "
        f"{main.slowest_seconds * 1000:.0f} ms slowest.",
        "",
        *(line for comparison in comparisons for line in _comparison(comparison, details)),
        "## By type of question",
        "",
        *_table("Type", main.by_type),
        "",
        "## By search method",
        "",
        *_table("Method", {s.method: s.overall for s in summaries}),
        *(
            line
            for s in summaries
            if s.leaked
            for line in ("", f"**Results from another car in the {s.method} search: {s.leaked}.**")
        ),
        "",
        f"## Misses: no right passage in the top {TOP}",
        "",
        *_misses(main.misses),
        "## Details",
        "",
        *(f"- {name}: {value}" for name, value in details.items()),
    ]
    return "\n".join(lines) + "\n"


def write_run(
    folder: Path,
    runs: Sequence[RetrievalRun],
    details: Mapping[str, str],
    comparisons: Sequence[Comparison] = (),
    *,
    target: float | None = TARGET,
) -> tuple[Path, Path]:
    """Write `summary.md` and `results.jsonl` into a new folder. Returns their paths."""
    folder.mkdir(parents=True)
    summary, results = folder / "summary.md", folder / "results.jsonl"
    text = format_summary(runs, details, comparisons, target=target)
    summary.write_text(text, encoding="utf-8")
    lines = [json.dumps(row, ensure_ascii=False) for run in runs for row in _rows(run)]
    results.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary, results


def _scores(results: Sequence[QuestionResult]) -> Scores:
    pages = [r.hit.page for r in results]
    passages = [r.hit.passage for r in results]
    return Scores(
        count=len(results),
        page_recall=recall_at(TOP, pages),
        passage_recall=recall_at(TOP, passages),
        page_mrr=mean_reciprocal_rank(pages),
        passage_mrr=mean_reciprocal_rank(passages),
    )


def _figure_scores(results: Sequence[QuestionResult]) -> FigureScores | None:
    if not results:
        return None
    return FigureScores(
        count=len(results),
        recall=recall_at(TOP, [r.figure for r in results]),
        pictures=statistics.mean(r.pictures for r in results),
        missed=tuple(r for r in results if r.figure is None or r.figure > TOP),
    )


def _figures(scores: FigureScores | None) -> Iterator[str]:
    if scores is None:
        return
    missed = f" Missed: {', '.join(r.question.id for r in scores.missed)}." if scores.missed else ""
    yield (
        f"- Right picture with the top {TOP}: {_share(scores, scores.recall)} of the questions "
        f"about one, among {scores.pictures:.0f} pictures on average.{missed}"
    )


def _share(scores: Scores | FigureScores, recall: float) -> str:
    return f"{round(recall * scores.count)} of {scores.count} ({recall:.0%})"


def _table(name: str, rows: Mapping[str, Scores]) -> Iterator[str]:
    yield f"| {name} | Questions | Page in top {TOP} | Passage in top {TOP} | Passage MRR |"
    yield "| --- | --- | --- | --- | --- |"
    for label, s in rows.items():
        in_top = [round(recall * s.count) for recall in (s.page_recall, s.passage_recall)]
        yield f"| {label} | {s.count} | {in_top[0]} | {in_top[1]} | {s.passage_mrr:.2f} |"


def _misses(misses: Sequence[QuestionResult]) -> Iterator[str]:
    if not misses:
        yield from ("None.", "")
    for miss in misses:
        question = miss.question
        pages = ", ".join(str(page) for page in question.expected_pages)
        yield f"**{question.id}: {question.question}**"
        yield ""
        yield f"- Expected: {question.vehicle_id}, p. {pages}"
        yield f"- Right page: {_rank(miss.hit.page)}. Right passage: {_rank(miss.hit.passage)}."
        for number, result in enumerate(miss.results[:SHOWN_FOR_A_MISS], start=1):
            yield f"- Came back {number}: {_where(result.chunk)}"
        yield ""


def _comparison(comparison: Comparison, details: Mapping[str, str]) -> Iterator[str]:
    baseline, count = comparison.baseline, comparison.count
    yield f"## Compared with the baseline: {baseline.vehicle_id}"
    yield ""
    changed = [n for n in CAN_CHANGE_SCORES if baseline.details.get(n) != details.get(n)]
    differs = ", ".join(changed).lower() or "nothing"
    saved = baseline.details.get("Run", "an unknown date")
    yield f"Baseline from {saved}. Changed since: {differs}."
    yield ""
    if count:
        for name, (before, after) in (
            ("Right page", comparison.page_recall),
            ("Right passage", comparison.passage_recall),
        ):
            yield (
                f"- {name} in the top {TOP}: {round(before * count)} -> {round(after * count)} "
                f"of {count}"
            )
        before, after = comparison.passage_mrr
        yield f"- MRR by passage: {before:.2f} -> {after:.2f}"
        yield from _changes(f"Dropped out of the top {TOP}", comparison.dropped)
        yield from _changes(f"Came into the top {TOP}", comparison.gained)
    if comparison.not_compared:
        yield f"- Not compared (added, changed or removed): {', '.join(comparison.not_compared)}"
    yield ""


def _changes(title: str, changes: Sequence[Change]) -> Iterator[str]:
    yield f"- {title}: {len(changes) or 'none'}"
    for c in changes:
        yield (
            f"  - {c.question.id}: {c.question.question} "
            f"Page: {_short(c.before.page)} -> {_short(c.after.page)}. "
            f"Passage: {_short(c.before.passage)} -> {_short(c.after.passage)}."
        )


def _short(rank: int | None) -> str:
    return f">{DEPTH}" if rank is None else str(rank)


def _rank(rank: int | None) -> str:
    return f"not in the top {DEPTH}" if rank is None else f"number {rank}"


def _where(chunk: Chunk) -> str:
    return f"{chunk.pages} | {' > '.join(chunk.heading_path.split(' > ')[-2:])}"


def _rows(run: RetrievalRun) -> Iterator[dict]:
    for r in run.results:
        yield {
            "method": run.method,
            "vehicle_id": r.question.vehicle_id,
            "id": r.question.id,
            "type": r.question.type,
            "question": r.question.question,
            "page_rank": r.hit.page if r.hit else None,
            "passage_rank": r.hit.passage if r.hit else None,
            "figure_rank": r.figure,
            "leaked": r.leaked,
            "seconds": round(r.seconds, 4),
            "results": [
                {"chunk_id": s.chunk.chunk_id, "pages": s.chunk.pages, "score": round(s.score, 4)}
                for s in r.results
            ],
        }
