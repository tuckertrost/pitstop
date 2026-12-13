"""Stand-ins for slow or downloaded parts, shared by tests."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

from pitstop.core.models import EmbeddingInfo
from pitstop.llm.client import Reply, ToolCall

TOPICS = ("tire", "fuse", "oil", "audio")


class FakeEmbedder:
    """Embeds text as how often it mentions each topic word, so closeness is predictable."""

    def __init__(self, model: str = "fake-model") -> None:
        self.info = EmbeddingInfo(model=model, dims=len(TOPICS), runtime="fake")
        self.texts: list[str] = []  # everything embedded so far

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.texts += texts
        return [self._embed(text.lower()) for text in texts]

    def _embed(self, text: str) -> list[float]:
        counts = [text.count(topic) + 0.01 for topic in TOPICS]
        length = math.hypot(*counts)
        return [count / length for count in counts]


class FakeModel:
    """A chat model that says what it's told to, one reply per call, and records what it read."""

    def __init__(self, *replies: Reply | Exception) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict]] = []  # the messages of each call
        self.offered: list[list[dict]] = []  # the tools of each call

    def reply(self, messages, tools) -> Reply:
        self.seen.append([dict(message) for message in messages])
        self.offered.append(list(tools))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def asks_for(*calls: tuple[str, dict]) -> Reply:
    """The model asks for these tools, each a name and its arguments."""
    return Reply(
        "",
        tuple(
            ToolCall(f"call-{number}", name, json.dumps(arguments))
            for number, (name, arguments) in enumerate(calls)
        ),
    )
