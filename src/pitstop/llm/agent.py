"""Answers a question about one car: the model asks for lookups, reads them, and writes an answer.

Each round, the model either answers or asks for tools to be run. After `MAX_ROUNDS` rounds, or
once it has read `MAX_CHARS` of results, the tools are taken away and it has to answer with what
it has.

The model gets one prompt to find the information, and another to write the answer once it has
looked something up. With the rules for writing in view from the start, qwen3:14b wrote an answer
from memory right away for 9 of 13 practice questions, with made-up page numbers. With only the
instructions to find something, it did for none.

Three things are checked here and not left to the prompt, because models do them anyway:

- **Answering from memory.** An answer without a lookup isn't accepted. The model is told to look
  it up. If it still doesn't, the manual is searched for it, with the owner's own question.
- **Giving up after one search.** An answer that the manual doesn't have it is only accepted after
  a second search, in other words.
- **Citing pages it never read.** It's asked once to correct them. Any that are still wrong are
  in `Answer.unread_pages`, so the apps can say so.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pitstop.core.models import Figure, ScoredChunk, Vehicle
from pitstop.core.tools import NoDataError, ToolError, ToolResult
from pitstop.llm.client import ChatModel, ModelError, Reply, ToolCall
from pitstop.llm.toolbox import ANOTHER_CAR, Toolbox

PROMPTS = Path(__file__).parent / "prompts"
FIND, ANSWER = PROMPTS / "find.md", PROMPTS / "answer.md"

MAX_ROUNDS = 5
# About 15,000 tokens. Ollama gives a model 32,000 by default, and silently drops the start of
# the conversation, with the rules for answering, once that's full.
MAX_CHARS = 60_000
MAX_TURNS = 4  # earlier questions and answers the model gets to see

# How an answer says that nothing was found.
NOT_FOUND = re.compile(
    r"\b(?:manual|results?|passages?)\b[^.\n]{0,60}"
    r"\b(?:do|does|did|is|are)(?:n['’]t| not)\b"
    r"|\b(?:could|can)(?:n['’]t|['’]t| ?not) find\b",
    re.IGNORECASE,
)
# honda/b2d929eae4db. The digit tells it from words, as in "year/decade".
FIGURE_ID = re.compile(r"(?<![\w./-])[a-z0-9-]+/(?=[a-f]*\d)[0-9a-f]{6,}\b")
# "p. 12", "pp. 12-14", "p. 12, 14". Not the "PDF p. 2" of a page without a number.
CITED_PAGES = re.compile(r"(?<!PDF )\b(?:pp?\.|pages?)\s*(\d+(?:\s*(?:-|–|,|and|&)\s*\d+)*)", re.I)
# [figure honda/b2d929eae4db], and the other ways models write it: without "figure", in round
# brackets, as a Markdown picture, or the bare ID.
FIGURE_MARK = re.compile(
    rf"[ \t]*(?:!?\[[^\]\n]*\]\({FIGURE_ID.pattern}\)"
    rf"|[\[(](?:figure(?: ID)?:?\s*)?{FIGURE_ID.pattern}[\])]"
    rf"|\[figure\b[^\]\n]*\]|{FIGURE_ID.pattern})"
)

ANSWER_NOW = (
    "No more lookups. Answer now from what you found. If it doesn't have the answer, say so."
)
# Put after the results, because they're long: a small model forgets the question and the rules
# above them.
CHECK = """The owner asked: "{question}"

Check before you answer:
- Do the results name the very thing the question is about? Compare the words one by one: \
"door lock" isn't "door". If not, say that the manual doesn't cover it, or search again in \
other words.
- Does it ask for steps? Then use the passage whose heading names that very task. Steps for \
turning something on aren't the steps for turning it off.
- Does the question describe a light? Then compare it with what each picture looks like, after \
the colon.

Otherwise answer it, with the page after each fact."""
LOOK_IT_UP = (
    "Call a tool now. An answer from memory may be wrong for this car, so it can't be used."
)
TRY_AGAIN = (
    "Before you say that, search the manual once more, in different words: the name a manual would "
    "give the part, the setting or the task. If that doesn't have the answer either, say so."
)
WRONG_PAGES = (
    "You cited pages that aren't in the results: {pages}. The pages you read are: {read}. Write "
    "the answer again. Cite the page each fact is on, and leave out facts that aren't in the "
    "results."
)
NOTHING_NEW = "You already ran this, and the result is above. Try other words, or answer."


@dataclass(frozen=True)
class Step:
    """One lookup the model asked for."""

    tool: str
    arguments: str  # JSON
    text: str  # what the model got to read
    result: ToolResult | None  # None if the tool couldn't do it
    no_data: bool = False  # because that data was never loaded, which is an answer too


@dataclass(frozen=True)
class Turn:
    """An earlier question and its answer."""

    question: str
    answer: str


@dataclass(frozen=True)
class Answer:
    raw: str  # as the model wrote it, with marks such as [figure make/0123456789ab]
    steps: tuple[Step, ...]
    cut_off: bool = False  # it got too long, and stops in the middle

    @property
    def text(self) -> str:
        """The answer without the marks for pictures."""
        return FIGURE_MARK.sub("", self.raw).strip()

    @property
    def chunks(self) -> tuple[ScoredChunk, ...]:
        """The parts of the manual the model read, each once, in the order it got them."""
        found: dict[str, ScoredChunk] = {}
        for step in self.steps:
            for result in step.result.chunks if step.result else ():
                found.setdefault(result.chunk.chunk_id, result)
        return tuple(found.values())

    @property
    def cited_pages(self) -> tuple[int, ...]:
        """The manual pages the answer gives as its source, as printed on them."""
        cited = " ".join(CITED_PAGES.findall(self.text))
        return tuple(dict.fromkeys(int(page) for page in re.findall(r"\d+", cited)))

    @property
    def unread_pages(self) -> tuple[int, ...]:
        """Cited pages that weren't in anything the model read, so it made them up."""
        read = [(r.chunk.page_start, r.chunk.page_end or r.chunk.page_start) for r in self.chunks]
        return tuple(
            page
            for page in self.cited_pages
            if not any(start is not None and start <= page <= end for start, end in read)
        )

    @property
    def records(self) -> tuple[str, ...]:
        """IDs of the recalls, bulletins and so on the model read."""
        found = (record for step in self.steps if step.result for record in step.result.records)
        return tuple(dict.fromkeys(found))

    @property
    def figures(self) -> tuple[Figure, ...]:
        """The pictures to show: those the answer marks, and those the model fetched."""
        marked = set(FIGURE_ID.findall(self.raw))
        shown: dict[str, Figure] = {}
        for step in self.steps:
            for figure in step.result.figures if step.result else ():
                if figure.figure_id in marked or step.tool == "get_figure":
                    shown.setdefault(figure.figure_id, figure)
        return tuple(shown.values())


def system_prompt(vehicle: Vehicle, path: Path) -> str:
    """One of the two prompts, for this car."""
    text = path.read_text(encoding="utf-8")
    return text.replace("{vehicle}", vehicle.name).replace("{power}", " and ".join(vehicle.power))


def answer_question(
    model: ChatModel,
    toolbox: Toolbox,
    vehicle: Vehicle,
    question: str,
    earlier: Sequence[Turn] = (),
    *,
    on_step: Callable[[Step], None] = lambda step: None,
) -> Answer:
    """Answer one question. `on_step` is called after each lookup, to show progress.

    Raises ModelError if the model can't be reached or has nothing to say.
    """
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt(vehicle, FIND)}]
    for turn in earlier[-MAX_TURNS:]:
        messages.append({"role": "user", "content": turn.question})
        messages.append({"role": "assistant", "content": turn.answer})
    messages.append({"role": "user", "content": question})

    steps: list[Step] = []

    def run(calls: Sequence[ToolCall], text: str = "") -> None:
        messages.append(_asked(text, calls))
        for call in calls:
            step = _run(toolbox, call, steps, question)
            steps.append(step)
            on_step(step)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": step.text})
        if _looked(steps):
            messages[0]["content"] = system_prompt(vehicle, ANSWER)

    if other := toolbox.names_another_year(question):
        run([ToolCall("pitstop-car", ANOTHER_CAR, json.dumps({"car": other}))])

    arguments = json.dumps({"question": question}, ensure_ascii=False)
    search = ToolCall("pitstop-search", "search_manual", arguments)
    reply = Reply("")
    told = False
    gave_up: Reply | None = None
    for _ in range(MAX_ROUNDS):
        check = []
        if messages[-1]["role"] == "tool" and _looked(steps):
            check = [{"role": "user", "content": CHECK.format(question=question)}]
        reply = model.reply([*messages, *check], toolbox.schemas)
        if reply.tool_calls:
            run(reply.tool_calls, reply.text)
            if sum(len(step.text) for step in steps) >= MAX_CHARS:
                break
        elif _looked(steps):
            if gave_up and messages[-1]["role"] != "tool":
                reply = gave_up  # it didn't search again, so what it wrote first is as good
                break
            if not _gives_up_early(reply.text, steps):
                break
            gave_up = reply
            messages.append({"role": "user", "content": TRY_AGAIN})
        elif not told:
            told = True
            # What it wrote isn't kept: parts of it would end up in the real answer.
            messages.append({"role": "user", "content": LOOK_IT_UP})
        else:
            run([search])

    if not _looked(steps):  # every call was a wrong one
        run([search])
        reply = Reply("")
    if reply.tool_calls or not reply.text:
        messages.append({"role": "user", "content": ANSWER_NOW})
        reply = model.reply(messages, [])
    if not reply.text:
        raise ModelError("The model didn't write an answer. Try asking in other words.")
    return _with_right_pages(model, messages, Answer(reply.text, tuple(steps), reply.cut_off))


def _with_right_pages(model: ChatModel, messages: list[dict[str, Any]], answer: Answer) -> Answer:
    """The answer, written again if it cites pages the model never read."""
    if not answer.unread_pages:
        return answer
    read = ", ".join(dict.fromkeys(result.chunk.pages for result in answer.chunks)) or "none"
    told = WRONG_PAGES.format(pages=", ".join(map(str, answer.unread_pages)), read=read)
    again = model.reply([*messages, _said(answer.raw), {"role": "user", "content": told}], [])
    better = Answer(again.text, answer.steps, again.cut_off)
    return better if again.text and not better.unread_pages else answer


def _looked(steps: Sequence[Step]) -> bool:
    """True once there's something to answer from. A call that went wrong isn't a lookup."""
    return any(step.result or step.no_data for step in steps)


def _gives_up_early(text: str, steps: Sequence[Step]) -> bool:
    """True if the answer is that the manual doesn't have it, after only one search."""
    searches = [step for step in steps if step.tool == "search_manual"]
    return len(steps) == len(searches) == 1 and bool(NOT_FOUND.search(text))


def _run(toolbox: Toolbox, call: ToolCall, earlier: Sequence[Step], question: str) -> Step:
    if any(s.tool == call.name and s.arguments == call.arguments for s in earlier):
        return Step(call.name, call.arguments, NOTHING_NEW, None)
    room = MAX_CHARS - sum(len(step.text) for step in earlier)
    if room <= 0:
        return Step(call.name, call.arguments, ANSWER_NOW, None)
    try:
        # Once is enough: a second search with the same words would bring the same passages back.
        searched = any(step.tool == call.name and step.result for step in earlier)
        result = toolbox.run(call.name, call.arguments, "" if searched else question)
    except ToolError as exc:
        no_data = isinstance(exc, NoDataError)
        return Step(call.name, call.arguments, f"Error: {exc}", None, no_data)
    return Step(call.name, call.arguments, result.text, result)


def _said(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def _asked(text: str, calls: Sequence[ToolCall]) -> dict[str, Any]:
    """The model's own message, as it has to be sent back with the results."""
    return {
        "role": "assistant",
        "content": text,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in calls
        ],
    }
