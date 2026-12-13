"""Saves one run's scores, and compares later runs with them.

A baseline is a small file in Git, `evals/baselines/{vehicle_id}.json`, with the rank of the
first right result for every question. Practice questions have theirs in `practice/` there.
Comparing question by question shows what a change to search fixed and what it broke, which the
overall score can hide.

A question whose wording or right answer has changed since isn't compared: it's a new test.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pitstop.evals.gold import GoldQuestion
from pitstop.evals.metrics import TOP, Hit, mean_reciprocal_rank, recall_at
from pitstop.evals.retrieval import RetrievalRun


class BaselineError(ValueError):
    """A baseline file can't be read."""


@dataclass(frozen=True)
class Entry:
    fingerprint: str  # of the question, to notice when it changes
    hit: Hit


@dataclass(frozen=True)
class Baseline:
    vehicle_id: str
    details: Mapping[str, str]  # when and how the run was made
    entries: Mapping[str, Entry]  # by question ID


@dataclass(frozen=True)
class Change:
    """A question whose place in or out of the top 5 changed."""

    question: GoldQuestion
    before: Hit
    after: Hit


@dataclass(frozen=True)
class Comparison:
    """What changed since the baseline. The scores cover only the questions in both."""

    baseline: Baseline
    count: int  # questions compared
    page_recall: tuple[float, float]  # before, after
    passage_recall: tuple[float, float]
    passage_mrr: tuple[float, float]
    dropped: tuple[Change, ...]  # right page or passage fell out of the top 5
    gained: tuple[Change, ...]  # came into the top 5, with nothing dropped
    not_compared: tuple[str, ...]  # IDs of questions added, changed or removed since


def make_baseline(vehicle_id: str, run: RetrievalRun, details: Mapping[str, str]) -> Baseline:
    """A baseline from one vehicle's scored questions."""
    return Baseline(
        vehicle_id,
        dict(details),
        {
            r.question.id: Entry(_fingerprint(r.question), r.hit)
            for r in run.results
            if r.hit is not None and r.question.vehicle_id == vehicle_id
        },
    )


def save_baseline(path: Path, baseline: Baseline) -> None:
    data = {
        "vehicle_id": baseline.vehicle_id,
        "details": dict(baseline.details),
        "questions": {
            question_id: {
                "fingerprint": entry.fingerprint,
                "page_rank": entry.hit.page,
                "passage_rank": entry.hit.passage,
            }
            for question_id, entry in baseline.entries.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_baseline(path: Path) -> Baseline | None:
    """Read a baseline, or None if there isn't one yet."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["vehicle_id"] != path.stem:
            raise ValueError(f"it's for {data['vehicle_id']}")
        return Baseline(
            data["vehicle_id"],
            data["details"],
            {
                question_id: Entry(
                    q["fingerprint"], Hit(_rank(q["page_rank"]), _rank(q["passage_rank"]))
                )
                for question_id, q in data["questions"].items()
            },
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise BaselineError(
            f"{path} isn't a usable baseline ({exc!r}). Delete it and save a new one."
        ) from exc


def compare(baseline: Baseline, run: RetrievalRun) -> Comparison:
    """Compare a run with the baseline, question by question."""
    now = {
        r.question.id: r
        for r in run.results
        if r.hit is not None and r.question.vehicle_id == baseline.vehicle_id
    }
    both = [
        Change(result.question, entry.hit, result.hit)
        for question_id, result in now.items()
        if (entry := baseline.entries.get(question_id))
        and entry.fingerprint == _fingerprint(result.question)
    ]
    compared = {change.question.id for change in both}
    dropped = tuple(c for c in both if _left_top(c.before, c.after))
    gained = tuple(c for c in both if c not in dropped and _left_top(c.after, c.before))

    def before_and_after(score, kind: str) -> tuple[float, float]:
        if not both:
            return 0.0, 0.0
        return (
            score([getattr(c.before, kind) for c in both]),
            score([getattr(c.after, kind) for c in both]),
        )

    return Comparison(
        baseline=baseline,
        count=len(both),
        page_recall=before_and_after(lambda ranks: recall_at(TOP, ranks), "page"),
        passage_recall=before_and_after(lambda ranks: recall_at(TOP, ranks), "passage"),
        passage_mrr=before_and_after(mean_reciprocal_rank, "passage"),
        dropped=dropped,
        gained=gained,
        not_compared=tuple(sorted((now.keys() | baseline.entries.keys()) - compared)),
    )


def _rank(value: object) -> int | None:
    if value is not None and type(value) is not int:
        raise ValueError(f"{value!r} isn't a rank")
    return value


def _left_top(before: Hit, after: Hit) -> bool:
    """True if the right page or the right passage was in the top 5 and no longer is."""

    def in_top(rank: int | None) -> bool:
        return rank is not None and rank <= TOP

    return (in_top(before.page) and not in_top(after.page)) or (
        in_top(before.passage) and not in_top(after.passage)
    )


def _fingerprint(question: GoldQuestion) -> str:
    """A short code for what the question tests. `key_facts` isn't part of it: search ignores it."""
    parts = [question.question, sorted(question.expected_pages), sorted(question.answer_text)]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]
