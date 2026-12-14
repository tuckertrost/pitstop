"""Turns judged answers into scores, a readable summary and a detailed record.

A run's folder, `evals/runs/{time}/`, gets:

- `summary.md`: the scores, and every answer that isn't right, to read;
- `results.jsonl`: one line per question, with its scores and the judge's reasons;
- `answers.jsonl`: the answers themselves, saved while they're written (see `answers.py`).

An answer is right if it says every key fact and nothing that the model hadn't read. If Pitstop
doesn't have the answer, it's right to decline, again without claims of its own. Whether a picture
is shown and the right page is cited is counted apart, without the judge.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from pitstop.evals.answers import SavedAnswer
from pitstop.evals.gold import GoldQuestion
from pitstop.evals.judge import Judgment

DECLINE_TARGET = 0.90  # the spec's goal for declining what the manual doesn't have


@dataclass(frozen=True)
class Scored:
    """One question with its answer and what the judge made of it."""

    question: GoldQuestion
    answer: SavedAnswer
    judgment: Judgment

    @property
    def judged(self) -> bool:
        return not self.judgment.error

    @property
    def declined(self) -> bool:
        """It says Pitstop doesn't have the answer. If it has every key fact, it answered."""
        return self.judgment.declines and not (self.judgment.facts and all(self.judgment.facts))

    @property
    def declined_rightly(self) -> bool:
        """It declined a question to decline, or answered one to answer."""
        return self.judged and self.declined == self.question.must_decline

    @property
    def faithful(self) -> bool:
        """Everything it claims is in what the model read."""
        return self.judged and not self.judgment.unsupported

    @property
    def right(self) -> bool:
        return self.declined_rightly and self.faithful and all(self.judgment.facts)

    @property
    def cites_expected_page(self) -> bool:
        return bool(set(self.question.expected_pages) & set(self.answer.cited_pages))

    @property
    def missing_facts(self) -> tuple[str, ...]:
        facts = zip(self.question.key_facts, self.judgment.facts, strict=False)
        return tuple(fact for fact, said in facts if not said)


def format_answers(
    results: Sequence[Scored], details: Mapping[str, str], *, target: float | None = DECLINE_TARGET
) -> str:
    """The summary as Markdown. `target` is the goal for declining, if there is one."""
    to_answer = [r for r in results if not r.question.must_decline]
    to_decline = [r for r in results if r.question.must_decline]
    manual = [r for r in to_answer if not r.question.needs_data]
    pictured = [r for r in results if r.question.expected_figures]
    not_judged = [r for r in results if not r.judged]
    cut_off = [r for r in results if r.answer.cut_off]
    facts = [said for r in to_answer for said in r.judgment.facts]
    lines = [
        "# Answer scores",
        "",
        f"{len(results)} questions: {len(to_answer)} to answer, {len(to_decline)} to decline.",
        "",
        f"- Right answers: {_share(results, lambda r: r.right)}. They say every key fact, or "
        "decline if they should, and claim nothing the model hadn't read.",
        f"- Says none of the key facts: "
        f"{_share(to_answer, lambda r: r.judged and not any(r.judgment.facts))}.",
        f"- Key facts said: {_count(sum(facts), len(facts))}.",
        f"- Answers with every claim in what the model read: "
        f"{_share(results, lambda r: r.faithful)}.",
        f"- Declined what Pitstop doesn't have: {_share(to_decline, lambda r: r.declined_rightly)}."
        f"{_goal(to_decline, target)}",
        f"- Declined though the answer is there: {_share(to_answer, lambda r: r.declined)}.",
        "",
        "Counted without the judge:",
        "",
        f"- Model read the right passage or record: "
        f"{_share(to_answer, lambda r: r.answer.read_passage)}.",
        f"- Cites a right page, of the questions about the manual: "
        f"{_share(manual, lambda r: r.cites_expected_page)}.",
        f"- Cites no page, of the same questions: "
        f"{_share(manual, lambda r: not r.answer.cited_pages)}.",
        f"- Cites a page the model hadn't read: "
        f"{_share(results, lambda r: bool(r.answer.unread_pages))}.",
        f"- Shows the right picture, of the questions about one: "
        f"{_share(pictured, lambda r: r.answer.showed_figure)}.",
        f"- Seconds per answer: {_seconds(results)}.",
        *([f"- **Cut off, because they got too long: {_names(cut_off)}.**"] if cut_off else []),
        *([f"- **Not judged: {_ids(not_judged)}.**"] if not_judged else []),
        "",
        "## By type of question",
        "",
        "| Type | Questions | Right | Key facts said | Every claim supported |",
        "| --- | --- | --- | --- | --- |",
        *_by_type(results),
        "",
        "## Answers that aren't right",
        "",
        *_wrong([r for r in results if not r.right]),
        "## Details",
        "",
        *(f"- {name}: {value}" for name, value in details.items()),
    ]
    return "\n".join(lines) + "\n"


def write_answers(
    folder: Path,
    results: Sequence[Scored],
    details: Mapping[str, str],
    *,
    target: float | None = DECLINE_TARGET,
) -> None:
    """Write `summary.md` and `results.jsonl` into the run's folder."""
    text = format_answers(results, details, target=target)
    (folder / "summary.md").write_text(text, encoding="utf-8")
    rows = [json.dumps(_row(result), ensure_ascii=False) for result in results]
    (folder / "results.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


def percentile(values: Sequence[float], share: float) -> float:
    """The smallest value that at least this share of the values don't exceed."""
    return sorted(values)[max(0, math.ceil(share * len(values)) - 1)]


def _share(results: Sequence[Scored], is_so: Callable[[Scored], bool]) -> str:
    return _count(sum(is_so(result) for result in results), len(results))


def _count(number: int, total: int) -> str:
    return f"{number} of {total} ({number / total:.0%})" if total else "no such questions"


def _goal(to_decline: Sequence[Scored], target: float | None) -> str:
    if target is None or not to_decline:
        return ""
    reached = sum(r.declined_rightly for r in to_decline) / len(to_decline)
    return f" Target {target:.0%}: {'met' if reached >= target else 'NOT met'}."


def _seconds(results: Sequence[Scored]) -> str:
    seconds = [r.answer.seconds for r in results]
    p50, p95 = percentile(seconds, 0.5), percentile(seconds, 0.95)
    return f"{p50:.0f} typical, {p95:.0f} for the slowest 1 in 20, {max(seconds):.0f} at most"


def _ids(results: Sequence[Scored]) -> str:
    return ", ".join(f"{r.question.id} ({r.answer.error or r.judgment.error})" for r in results)


def _names(results: Sequence[Scored]) -> str:
    return ", ".join(r.question.id for r in results)


def _by_type(results: Sequence[Scored]) -> Iterator[str]:
    for kind in dict.fromkeys(r.question.type for r in results):
        group = [r for r in results if r.question.type == kind]
        facts = [said for r in group for said in r.judgment.facts]
        said = f"{sum(facts)} of {len(facts)}" if facts else "-"
        right, faithful = sum(r.right for r in group), sum(r.faithful for r in group)
        yield f"| {kind} | {len(group)} | {right} | {said} | {faithful} |"


def _wrong(results: Sequence[Scored]) -> Iterator[str]:
    if not results:
        yield from ("None.", "")
    for r in results:
        yield f"**{r.question.id}: {r.question.question}**"
        yield ""
        if not r.judged:
            yield f"- Not judged: {r.answer.error or r.judgment.error}"
        elif not r.declined_rightly:
            yield "- It declined." if r.declined else "- It should have declined."
        yield from (f"- Doesn't say: {fact}" for fact in r.missing_facts)
        for claim in r.judgment.unsupported:
            read = (
                f"it had read: {_one_line(claim.source)}" if claim.source else "not in its sources"
            )
            yield f"- Claims: {_one_line(claim.text)} ({read})"
        if r.answer.text:
            yield from ("", *(f"> {line}".rstrip() for line in r.answer.text.splitlines()))
        yield ""


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _row(r: Scored) -> dict:
    return {
        "vehicle_id": r.question.vehicle_id,
        "id": r.question.id,
        "type": r.question.type,
        "question": r.question.question,
        "right": r.right,
        "faithful": r.faithful,
        "declined_rightly": r.declined_rightly,
        "cites_expected_page": r.cites_expected_page,
        "read_passage": r.answer.read_passage,
        "unread_pages": r.answer.unread_pages,
        "showed_figure": r.answer.showed_figure if r.question.expected_figures else None,
        "seconds": round(r.answer.seconds, 1),
        "judgment": asdict(r.judgment),
    }
