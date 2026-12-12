"""Stand-ins for slow or downloaded parts, shared by tests."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pitstop.core.models import EmbeddingInfo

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
