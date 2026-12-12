"""The records Pitstop stores and returns. Plain data: no SQL, files or models here."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Vehicle:
    vehicle_id: str  # "2022-honda-cr-v"
    year: int
    make: str
    model: str
    # How each data source spells this vehicle.
    source_names: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Document:
    """Something chunks come from, such as an owner's manual."""

    document_id: str
    vehicle_id: str
    kind: str  # "owners_manual", "maintenance_guide" or "tsb"
    title: str | None = None
    source_url: str | None = None
    retrieved_on: str | None = None
    page_count: int | None = None


@dataclass(frozen=True)
class Chunk:
    """A piece of a document that search can find and an answer can cite."""

    chunk_id: str
    vehicle_id: str
    document_id: str
    heading_path: str  # "Driving > Tires > Warning light"
    page_start: int | None  # the page numbers owners see; None if none is printed
    page_end: int | None
    source_file: str  # where the chunk starts: its file and that file's page, counted from 1
    source_page: int
    kind: str  # "text", "table" or "figure_description"
    text: str
    token_count: int

    @property
    def pages(self) -> str:
        """The pages to cite: "p. 594" or "p. 594-596"; "PDF p. 2" where none is printed."""
        if self.page_start is None:
            return f"PDF p. {self.source_page}"
        if self.page_end is None or self.page_end == self.page_start:
            return f"p. {self.page_start}"
        return f"p. {self.page_start}-{self.page_end}"


@dataclass(frozen=True)
class ScoredChunk:
    """A search result. Higher scores are better; scores of different searches don't compare."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class EmbeddingInfo:
    """What made a set of embeddings. Only embeddings made the same way can be compared."""

    model: str  # "BAAI/bge-small-en-v1.5"
    dims: int
    runtime: str  # "fastembed"

    def describe(self) -> str:
        return f"{self.model} ({self.dims} dimensions, {self.runtime})"
