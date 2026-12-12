"""Turns text into embeddings: lists of numbers where similar meanings are close together.

Manuals and questions must go through the same model, or their numbers can't be compared. So
ingestion and search both use this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from pitstop.core.models import EmbeddingInfo

if TYPE_CHECKING:
    from fastembed import TextEmbedding

# Texts in a batch are padded to the longest one, so small batches of similar lengths are both
# faster and far lighter on memory than fastembed's default of 256 (0.5 GB against 7.5 GB).
BATCH_SIZE = 8


class Embedder(Protocol):
    @property
    def info(self) -> EmbeddingInfo: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One embedding per text, in the same order."""
        ...


class FastEmbedder:
    """Runs an embedding model on this machine through fastembed (ONNX Runtime, no PyTorch).

    The model is loaded on first use, which keeps app startup fast. The first load ever
    downloads it into `cache_dir` (about 65 MB for bge-small).

    fastembed's bge-small keeps its weights at half precision. On the CR-V gold questions it
    ranked every answer the same as the full model, which is twice the size.
    """

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: TextEmbedding | None = None
        self._info: EmbeddingInfo | None = None

    @property
    def info(self) -> EmbeddingInfo:
        if self._info is None:
            from fastembed import TextEmbedding

            dims = TextEmbedding.get_embedding_size(self._model_name)
            self._info = EmbeddingInfo(self._model_name, dims, "fastembed")
        return self._info

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            from fastembed import TextEmbedding

            # A fixed folder: fastembed's default is a temporary one that the system clears.
            self._model = TextEmbedding(self._model_name, cache_dir=str(self._cache_dir))
        by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = self._model.embed([texts[i] for i in by_length], batch_size=BATCH_SIZE)
        out: list[list[float]] = [[] for _ in texts]
        for index, vector in zip(by_length, vectors, strict=True):
            out[index] = vector.tolist()
        return out
