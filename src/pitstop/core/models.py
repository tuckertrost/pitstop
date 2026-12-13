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
    power: tuple[str, ...] = ("gas",)  # what its manual covers, from vin.POWER_TYPES

    @property
    def name(self) -> str:
        return f"{self.year} {self.make} {self.model}"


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
class Figure:
    """A picture at one place in a manual, such as a warning light beside its explanation.

    The same picture can be in several places, with a different name in each: the lane-keeping
    light means one thing in amber and another in green. Its `figure_id` is then the same.
    """

    figure_id: str  # "honda/3f9a1c04d2e7"
    vehicle_id: str
    chunk_id: str | None  # the text it belongs to; None if its page has none
    kind: str  # "symbol" (the sign a table row is about) or "picture"
    name: str  # what its table row is called, such as "Low Fuel Indicator"; "" outside tables
    page: int | None  # the page number owners see; None if none is printed
    source_file: str  # its PDF, and that PDF's page, counted from 1
    source_page: int
    width: int  # pixels
    height: int
    words: str = ""  # the words in it, such as "Shift To Park"; "" if it has none
    looks: str = ""  # how it looks, for those who don't know it; "" if not described

    @property
    def search_text(self) -> str:
        """What search looks through to find it; "" if it isn't described.

        Its name isn't part of it. That moved a light up when asked for by name, but pushed more
        of the right answers to the practice questions out of the top 5.
        """
        return "\n".join(text for text in (self.words, self.looks) if text)

    @property
    def storage_key(self) -> str:
        """Its file inside the `figures` folder."""
        return f"{self.figure_id}.webp"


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
