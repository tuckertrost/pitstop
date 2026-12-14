"""Has the answer model answer gold questions, and records what it said and read.

Answers take about 25 seconds each, so every one is saved as soon as it's written: a run that
stops halfway, or a change to the judge, doesn't mean writing them all again. `judge.py` scores
them afterwards. The two models take turns, because a laptop can't hold both in memory.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from pitstop.core.models import Vehicle
from pitstop.evals.gold import GoldError, GoldQuestion
from pitstop.llm.agent import Answer, answer_question
from pitstop.llm.client import ChatModel, ModelError
from pitstop.llm.toolbox import Toolbox


@dataclass(frozen=True)
class Lookup:
    """One tool the model ran, and the text it got to read."""

    tool: str
    arguments: str  # JSON
    text: str


@dataclass(frozen=True)
class SavedAnswer:
    """An answer to one question, with all that's needed to score it later."""

    id: str
    question: str
    text: str
    seconds: float
    lookups: tuple[Lookup, ...] = ()
    cited_pages: tuple[int, ...] = ()
    unread_pages: tuple[int, ...] = ()  # cited, but in nothing the model read
    read_passage: bool = False  # it read a passage with the answer, or an expected record
    showed_figure: bool = False  # it showed a picture the question expects
    cut_off: bool = False
    error: str = ""  # why there is no answer


def answer_all(
    model: ChatModel,
    toolboxes: dict[str, tuple[Vehicle, Toolbox]],
    questions: Sequence[GoldQuestion],
    path: Path,
    *,
    clock: Callable[[], float] = time.perf_counter,
    on_answer: Callable[[SavedAnswer], None] = lambda answer: None,
) -> list[SavedAnswer]:
    """Answer every question, adding each answer to the file at `path` right away.

    `toolboxes` has each vehicle's own. A question the model fails on is recorded as such, unless
    it's the first: then something is wrong with the setup, and ModelError is raised.
    """
    answers = []
    for question in questions:
        vehicle, toolbox = toolboxes[question.vehicle_id]
        start = clock()
        try:
            answer = answer_question(model, toolbox, vehicle, question.question)
        except ModelError as exc:
            if not answers:
                raise
            saved = SavedAnswer(question.id, question.question, "", clock() - start, error=str(exc))
        else:
            saved = _saved(question, answer, clock() - start)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(saved), ensure_ascii=False) + "\n")
        answers.append(saved)
        on_answer(saved)
    return answers


def load_answers(path: Path, questions: Iterable[GoldQuestion]) -> list[SavedAnswer]:
    """The answers of an earlier run to these questions. Raises GoldError if they don't fit."""
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        saved = {row["id"]: _load(row) for row in rows}
    except FileNotFoundError:
        raise GoldError(f"{path} not found") from None
    except (ValueError, KeyError, TypeError) as exc:
        raise GoldError(f"{path} isn't a file of saved answers: {exc!r}") from exc
    answers = []
    for question in questions:
        answer = saved.get(question.id)
        if answer is None:
            raise GoldError(f"{path} has no answer to {question.id}")
        if answer.question != question.question:
            raise GoldError(f"{question.id} was worded differently when {path} was written")
        answers.append(answer)
    return answers


def _saved(question: GoldQuestion, answer: Answer, seconds: float) -> SavedAnswer:
    read = [result.chunk for result in answer.chunks]
    records = set(question.expected_records) & set(answer.records)
    return SavedAnswer(
        id=question.id,
        question=question.question,
        text=answer.text,
        seconds=seconds,
        lookups=tuple(Lookup(step.tool, step.arguments, step.text) for step in answer.steps),
        cited_pages=answer.cited_pages,
        unread_pages=answer.unread_pages,
        read_passage=bool(records) or any(question.is_answered_by(chunk) for chunk in read),
        showed_figure=any(question.expects_figure(figure) for figure in answer.figures),
        cut_off=answer.cut_off,
    )


def _load(row: dict) -> SavedAnswer:
    lookups = tuple(Lookup(**lookup) for lookup in row["lookups"])
    pages = {name: tuple(row[name]) for name in ("cited_pages", "unread_pages")}
    return SavedAnswer(**(row | pages | {"lookups": lookups}))
