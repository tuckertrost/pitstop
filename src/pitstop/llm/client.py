"""Talks to the language model that writes the answers.

Any service with an OpenAI-style API works: Ollama on this computer by default, or a hosted one
such as Groq. `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` choose it. The `openai` package is
only the client; nothing goes to OpenAI unless the URL says so.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import openai

from pitstop.config import Settings

TIMEOUT = 300  # seconds. A model on a laptop needs time to read several pages of the manual.
MAX_TOKENS = 1500  # the longest answer. Without a limit, a model that repeats itself never stops.
MAX_TOKENS_THINKING = 8000  # thinking counts too

# Some models put their thinking in the answer, instead of keeping it apart.
THINKING = re.compile(r"<think>.*?(</think>|\Z)", re.DOTALL)


class ModelError(Exception):
    """The model can't be reached or refuses. The message says what to do about it."""


@dataclass(frozen=True)
class ToolCall:
    """The model asks for a tool to be run."""

    id: str
    name: str
    arguments: str  # JSON, as the model wrote it, so it may be wrong


@dataclass(frozen=True)
class Reply:
    """What the model said: text, or the tools it wants run first."""

    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    cut_off: bool = False  # it reached the token limit before it was done


class ChatModel(Protocol):
    def reply(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> Reply:
        """The model's next message. With no `tools` it can only answer. Raises ModelError."""
        ...


def _client(base_url: str, api_key: str | None = None) -> openai.OpenAI:
    # Ollama has no keys, but the package insists on one.
    return openai.OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=TIMEOUT)


class OpenAIChat:
    """A model behind an OpenAI-style API.

    `reasoning` is how long the model thinks before it answers: "none", "low", "medium" or
    "high", or "default" to leave it to the service, for those that don't have the setting.
    """

    def __init__(
        self, client: openai.OpenAI, model: str, base_url: str, reasoning: str = "none"
    ) -> None:
        self._client = client
        self._base_url = base_url
        self.model = model
        self.reasoning = reasoning

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAIChat:
        """The model that answers. Raises ConfigError if none is chosen."""
        model, url = settings.require("llm_model"), settings.llm_base_url
        return cls(_client(url, settings.llm_api_key), model, url, settings.llm_reasoning)

    @classmethod
    def judge_from_settings(cls, settings: Settings) -> OpenAIChat:
        """The model that judges answers. Raises ConfigError if none is chosen."""
        model, url = settings.require("judge_model"), settings.judge_base_url
        return cls(_client(url, settings.judge_api_key), model, url)

    def reply(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> Reply:
        options: dict[str, Any] = {"max_tokens": MAX_TOKENS}
        if self.reasoning == "none":
            options["temperature"] = 0  # the same question gets the same answer
        else:
            # Always picking the likeliest word makes some models think in circles.
            options["max_tokens"] = MAX_TOKENS_THINKING
        if self.reasoning != "default":
            options["reasoning_effort"] = self.reasoning
        if tools:
            options["tools"] = list(tools)

        try:
            response = self._client.chat.completions.create(
                model=self.model, messages=list(messages), **options
            )
        except openai.OpenAIError as exc:
            raise ModelError(self._explain(exc)) from exc
        if not response.choices:
            raise ModelError(f"{self.model} sent back an empty response. Try again.")
        choice = response.choices[0]
        return Reply(
            text=THINKING.sub("", choice.message.content or "").strip(),
            tool_calls=tuple(
                ToolCall(call.id, call.function.name, call.function.arguments)
                for call in choice.message.tool_calls or ()
                if call.type == "function"
            ),
            cut_off=choice.finish_reason == "length",
        )

    def _explain(self, exc: openai.OpenAIError) -> str:
        if isinstance(exc, openai.APITimeoutError):
            return f"{self.model} took more than {TIMEOUT} seconds to answer. Try again."
        if isinstance(exc, openai.APIConnectionError):
            return f"Can't reach a model at {self._base_url}. If it's Ollama, is it running?"
        if isinstance(exc, openai.NotFoundError):
            return (
                f"There is no model {self.model!r} at {self._base_url}. Check LLM_MODEL, or "
                f"JUDGE_MODEL for the judge. With Ollama, `ollama list` shows the ones you have."
            )
        if isinstance(exc, openai.RateLimitError):
            return "The model has had too many questions for now. Wait a minute and try again."
        if isinstance(exc, openai.AuthenticationError):
            return (
                f"{self._base_url} refused the key. Check LLM_API_KEY, or JUDGE_API_KEY for the "
                "judge."
            )
        return f"{self.model} failed: {exc}"
