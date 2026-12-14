"""`pitstop-chat`: ask questions about one car.

    uv run pitstop-chat 2022-honda-cr-v "How do I reset the tire pressure light?"
    uv run pitstop-chat 2022-honda-cr-v

With a question, it answers and stops. Without one, you can keep asking; an empty line ends it.
Each lookup is shown as the model makes it, and the sources are listed under the answer.

Set LLM_MODEL to the model to use, such as qwen3:14b in Ollama. Build the database first with
`pitstop-ingest build`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from pitstop.config import ConfigError, Settings, load_settings
from pitstop.core.embedding import Embedder
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError
from pitstop.llm.agent import Answer, Step, Turn, answer_question
from pitstop.llm.client import ChatModel, ModelError, OpenAIChat
from pitstop.llm.toolbox import Toolbox
from pitstop.tool_cli import open_tools


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    model: ChatModel | None = None,
    ask: Callable[[str], str] = input,
    out: TextIO | None = None,
) -> int:
    """Entry point for `pitstop-chat`. Returns the exit code."""
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="pitstop-chat", description=__doc__.split("\n")[0])
    parser.add_argument("vehicle_id", help="for example 2022-honda-cr-v")
    parser.add_argument("question", nargs="?", help="in quotes; leave it out to keep asking")
    args = parser.parse_args(argv)

    try:
        settings = settings or load_settings()
        model = model or OpenAIChat.from_settings(settings)
        with SqliteStore.open(settings.db_path) as store:
            vehicle = store.get_vehicle(args.vehicle_id)
            known = ", ".join(v.vehicle_id for v in store.list_vehicles())
        if vehicle is None:
            raise StoreError(f"Unknown vehicle {args.vehicle_id!r}. In the database: {known}.")

        with open_tools(settings, embedder=embedder) as tools:
            toolbox = Toolbox(tools, vehicle)
            figures_dir = settings.data_dir / "figures"

            def reply_to(question: str, earlier: Sequence[Turn] = ()) -> Answer:
                answer = answer_question(
                    model, toolbox, vehicle, question, earlier, on_step=lambda s: _show(s, out)
                )
                out.write(f"\n{answer.text}\n{_sources(answer, figures_dir)}\n")
                return answer

            if args.question:
                reply_to(args.question)
                return 0
            out.write(f"Ask about the {vehicle.name}. An empty line ends the chat.\n\n")
            earlier: list[Turn] = []
            while question := _next(ask):
                try:
                    earlier.append(Turn(question, reply_to(question, earlier).text))
                except ModelError as exc:
                    out.write(f"\n{exc}\n\n")  # the chat goes on; it may work next time
    except KeyboardInterrupt:  # an answer takes a while, so some owners won't wait for it
        out.write("\nStopped.\n")
        return 130
    except (ConfigError, ModelError, StoreError, ValueError) as exc:
        parser.error(str(exc))
    return 0


def _next(ask: Callable[[str], str]) -> str:
    try:
        return ask("> ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""


def _show(step: Step, out: TextIO) -> None:
    problem = "" if step.result else f" -> {step.text.splitlines()[0]}"
    out.write(f"  [{step.tool} {step.arguments}]{problem}\n")
    out.flush()


def _sources(answer: Answer, figures_dir: Path) -> str:
    """What the model read. The answer's own citations say which of it was used."""
    lines = []
    if answer.chunks:
        pages = dict.fromkeys(result.chunk.pages for result in answer.chunks)
        lines.append(f"Manual pages read: {', '.join(pages)}")
    if answer.cut_off:
        lines.append("WARNING: the answer got too long and was cut off.")
    if answer.unread_pages:
        pages = ", ".join(map(str, answer.unread_pages))
        lines.append(f"WARNING: the answer cites pages the model didn't read: {pages}")
    if answer.records:
        lines.append(f"Records read: {', '.join(answer.records)}")
    for figure in answer.figures:
        lines.append(f"Picture: {figures_dir / figure.storage_key}")
    return "".join(f"\n{line}" for line in lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
