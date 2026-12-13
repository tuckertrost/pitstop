"""The clean page record: what every manual loader outputs, whatever the manual's format.

A loader turns a manual (one PDF, several PDFs, or a web page) into one ordered list of
`Page`s. Every later step (cleaning, headings, chunking, figures) reads only these pages,
never the raw files, so those steps are written once and work for every vehicle.

Positions are PDF points (1/72 inch) measured from the page's top-left corner, as
`(x0, y0, x1, y1)`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Span:
    """A run of text in one font."""

    text: str
    font: str
    size: float
    bold: bool
    light: bool = False  # white or nearly, as on a dark label


@dataclass(frozen=True)
class Line:
    """One line of text, made of spans."""

    spans: tuple[Span, ...]
    bbox: BBox
    vertical: bool = False  # rotated text, such as a chapter tab on the page edge

    @property
    def text(self) -> str:
        return "".join(span.text for span in self.spans)


@dataclass(frozen=True)
class TextBlock:
    """A paragraph-like group of lines, as the PDF reader found it."""

    lines: tuple[Line, ...]
    bbox: BBox

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def font_size(self) -> float:
        """The size most of the block's characters use."""
        sizes: Counter[float] = Counter()
        for span in self._spans:
            sizes[span.size] += len(span.text)
        return sizes.most_common(1)[0][0] if sizes else 0.0

    @property
    def bold(self) -> bool:
        """True when most of the block's characters are bold."""
        bold = sum(len(span.text) for span in self._spans if span.bold)
        return bold * 2 > sum(len(span.text) for span in self._spans)

    @property
    def vertical(self) -> bool:
        return bool(self.lines) and all(line.vertical for line in self.lines)

    @property
    def _spans(self) -> list[Span]:
        return [span for line in self.lines for span in line.spans]


@dataclass(frozen=True)
class ImageBlock:
    """An embedded image. A whole picture, often made of several, is a `Figure`."""

    bbox: BBox
    width: int  # pixels of the stored image
    height: int
    xref: int  # the image's ID inside its PDF (0 if it has none)


@dataclass(frozen=True)
class Figure:
    """Where a picture is on the page: a drawing, a screenshot or a warning-light symbol."""

    bbox: BBox
    kind: str = "picture"  # or "symbol": the sign a table row is about, such as a warning light
    name_lines: tuple[Line, ...] = ()  # the first text in its table row

    @property
    def name(self) -> str:
        """What its table row is called, such as "Low Fuel Indicator". Empty outside tables."""
        return " ".join(" ".join(line.text for line in self.name_lines).split())


@dataclass(frozen=True)
class Page:
    """One page of a manual, in reading order across all of its files."""

    position: int  # 1, 2, 3 ... across the whole manual
    source_file: str  # path under data/manuals/, e.g. honda-2022-cr-v/owners-manual.pdf
    source_index: int  # 0-based page index inside source_file
    printed_page: str | None  # the number printed on the page, e.g. "412"; None if absent
    width: float
    height: float
    text_blocks: tuple[TextBlock, ...]
    image_blocks: tuple[ImageBlock, ...]
    # Where the page's tables are. Their text stays in `text_blocks`.
    table_areas: tuple[BBox, ...] = ()
    figures: tuple[Figure, ...] = ()
    # True if a table has pictures whose row isn't known, so warning lights may be missing.
    loose_symbols: bool = False
    # Running headers, footers and side tabs that cleaning took out of `text_blocks`. Kept
    # because a breadcrumb header can name the page's section.
    margin_lines: tuple[Line, ...] = ()

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.text_blocks)


@dataclass(frozen=True)
class Bookmark:
    """An entry of the manual's own table of contents (PDF bookmarks)."""

    level: int  # 1 for a chapter, 2 for a section inside it, ...
    title: str
    position: int  # the page it opens, as a Page.position


@dataclass(frozen=True)
class Manual:
    """What a loader returns: the pages in reading order and the manual's bookmarks."""

    pages: tuple[Page, ...]
    bookmarks: tuple[Bookmark, ...] = ()


def page_ranges(positions: Iterable[int]) -> str:
    """Compress page numbers into ranges: [1, 2, 3, 7] -> '1-3, 7'."""
    parts: list[str] = []
    start = previous = None
    for position in sorted(set(positions)):
        if previous is not None and position == previous + 1:
            previous = position
            continue
        if start is not None:
            parts.append(_range(start, previous))
        start = previous = position
    if start is not None:
        parts.append(_range(start, previous))
    return ", ".join(parts)


def _range(start: int, end: int | None) -> str:
    return str(start) if start == end else f"{start}-{end}"
