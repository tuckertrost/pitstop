"""Has a second model judge the written answers.

It decides three things that can't be counted: whether the answer says each key fact, whether it
declines, and whether everything it claims is in the text the answer model had read. Each time it
first copies the words it compares, and then gives its verdict. Without that, it made up reasons for
a verdict it already had. The judge isn't the model that wrote the answers, because a model tends
to like its own work.

Its instructions are in `evals/judge.md`. Each part is a separate, narrow task: a small model does
two of those better than one long one. The judge is a model too, so its judgments have to be
checked by hand before its scores mean anything.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pitstop.core.models import Vehicle
from pitstop.evals.answers import Lookup, SavedAnswer
from pitstop.evals.gold import GoldError, GoldQuestion
from pitstop.llm.agent import NOT_FOUND
from pitstop.llm.client import ChatModel
from pitstop.llm.toolbox import ANOTHER_CAR

PARTS = ("Facts", "Claims")
SAID = ("said", "different", "not said")
# "other" is for what needs no support, such as "the manual doesn't say". The judge kept listing
# those as unsupported when it was only told not to.
SUPPORT = ("supported", "different", "absent", "other")
WORDS_TO_COPY = 5  # a shorter claim, such as "Press ENTER", can be in the sources by chance
NO_FACTS = (
    '(nothing: there is no right answer to this question, so leave "facts" empty and only decide B)'
)
NOT_JSON = "That can't be used: {problem}. Reply again, with JSON only, in exactly the form asked."


@dataclass(frozen=True)
class Claim:
    """Something the answer says that isn't in what the model read."""

    text: str
    verdict: str  # "different" from what it read, or "absent" in it
    source: str  # the closest words in it, if there are any


@dataclass(frozen=True)
class Judgment:
    """What the judge made of one answer."""

    facts: tuple[bool, ...] = ()  # for each of the question's key facts: does the answer say it?
    words: tuple[str, ...] = ()  # the answer's words the judge went by, for each fact
    declines: bool = False
    unsupported: tuple[Claim, ...] = ()
    error: str = ""  # why there is no judgment


class Judge:
    """Judges one answer at a time. Raises GoldError if the instructions are incomplete."""

    def __init__(self, model: ChatModel, instructions: Path) -> None:
        self._model = model
        self._prompts = load_instructions(instructions)

    def judge(self, question: GoldQuestion, answer: SavedAnswer, vehicle: Vehicle) -> Judgment:
        """Raises ModelError if the judge can't be reached."""
        if answer.error:
            return Judgment(error="there is no answer")
        numbered = [f"{n}. {fact}" for n, fact in enumerate(question.key_facts, start=1)]
        texts = {
            "car": vehicle.name,
            "question": question.question,
            "answer": answer.text,
            "facts": "\n".join(numbered) or NO_FACTS,
            "count": str(len(numbered)),
            "sources": "\n\n".join(_source(lookup) for lookup in answer.lookups),
        }
        try:
            said, words, declines = self._ask(
                "Facts", texts, lambda reply: _read_facts(reply, len(question.key_facts))
            )
            unsupported = self._ask(
                "Claims", texts, lambda reply: _read_claims(reply, texts["sources"])
            )
        except _BadReplyError as exc:
            return Judgment(error=f"the judge's reply can't be used: {exc}")
        return Judgment(said, words, declines, unsupported)

    def _ask[T](self, part: str, texts: dict[str, str], read: Callable[[dict], T]) -> T:
        """Ask for one part, and once more if the reply isn't in the right form."""
        messages = [{"role": "user", "content": _fill(self._prompts[part], texts)}]
        reply = self._model.reply(messages, []).text
        try:
            return read(_json(reply))
        except _BadReplyError as exc:
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": NOT_JSON.format(problem=exc)},
            ]
            return read(_json(self._model.reply(messages, []).text))


def load_instructions(path: Path) -> dict[str, str]:
    """The two parts of the judge's instructions, by heading."""
    try:
        pieces = re.split(r"^# (.+)$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    except FileNotFoundError:
        raise GoldError(f"{path} not found") from None
    parts = {
        name.strip(): text.strip() for name, text in zip(pieces[1::2], pieces[2::2], strict=True)
    }
    if missing := [part for part in PARTS if not parts.get(part)]:
        raise GoldError(f"{path} has no part called {missing[0]!r}")
    return parts


class _BadReplyError(ValueError):
    """The judge's reply isn't in the form asked for."""


def _source(lookup: Lookup) -> str:
    """What the model read. Which other car was asked about is only in what it looked up."""
    if lookup.tool == ANOTHER_CAR:
        return f"The question is about another car: {lookup.arguments}\n{lookup.text}"
    return lookup.text


def _fill(prompt: str, texts: dict[str, str]) -> str:
    """Put the texts in, all at once: an answer with "{facts}" in it is left as it is."""
    names = "|".join(texts)
    return re.sub(rf"\{{({names})\}}", lambda match: texts[match[1]], prompt)


def _json(reply: str) -> dict[str, Any]:
    """The JSON object in a reply. Models like to put ``` or a sentence around it."""
    start, end = reply.find("{"), reply.rfind("}")
    try:
        value = json.loads(reply[start : end + 1], strict=False)
    except ValueError:
        raise _BadReplyError("it isn't valid JSON") from None
    return value


def _read_facts(reply: dict, count: int) -> tuple[tuple[bool, ...], tuple[str, ...], bool]:
    facts = _entries(reply, "facts") if count else []
    by_number = {str(fact.get("number")): fact for fact in facts}
    numbers = [str(number) for number in range(1, count + 1)]
    if len(facts) != count or set(by_number) != set(numbers):
        raise _BadReplyError(f"'facts' must have one entry for each number from 1 to {count}")
    declines = reply.get("declines")
    if not isinstance(declines, bool):
        raise _BadReplyError("'declines' must be true or false")
    ordered = [by_number[number] for number in numbers]
    said = tuple(_verdict(fact, SAID) == "said" for fact in ordered)
    return said, tuple(str(fact.get("words") or "") for fact in ordered), declines


def _read_claims(reply: dict, sources: str) -> tuple[Claim, ...]:
    """The claims without support. The judge also lists some that have it, or don't need any."""
    claims = []
    read = _plain(sources)
    for claim in _entries(reply, "claims"):
        text, verdict = str(claim.get("claim") or ""), _verdict(claim, SUPPORT)
        # "The manual doesn't say" is right if the sources have nothing on it.
        says_so = verdict == "absent" and NOT_FOUND.search(text)
        copied = len(text.split()) >= WORDS_TO_COPY and _plain(text) in read
        if verdict in ("different", "absent") and not says_so and not copied:
            claims.append(Claim(text, verdict, str(claim.get("source") or "")))
    return tuple(claims)


def _plain(text: str) -> str:
    """The words alone, to see if a sentence was copied: no page reference, bold or line breaks."""
    without_marks = re.sub(r"\(owner's manual [^)]*\)|[*_`]", " ", text.casefold())
    return " ".join(without_marks.split()).rstrip(" .")


def _entries(reply: dict, name: str) -> Sequence[dict]:
    entries = reply.get(name)
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise _BadReplyError(f"{name!r} must be a list of entries")
    return entries


def _verdict(entry: dict, choices: Sequence[str]) -> str:
    verdict = str(entry.get("verdict")).strip().lower()
    if verdict not in choices:
        raise _BadReplyError(f"'verdict' must be one of {', '.join(choices)}")
    return verdict
