"""Finds the chunk each picture belongs to, so an answer from that text can show it.

A symbol in a table belongs to the chunk with its row. Any other picture belongs to the text
nearest to it on the page. Manuals print the step or heading a picture shows above or beside
it, so text below a picture counts as further away than it is.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pitstop.ingest.chunking import DraftChunk
from pitstop.ingest.pages import BBox, Figure, Page

BELOW = 3.0  # text below a picture counts as this many times further away
MIN_LETTERS = 5  # shorter lines, such as "OK", are in too many chunks to tell them apart
EDGE = 2.0  # points: a label may stick out of its picture this far


def link_figure(figure: Figure, page: Page, chunks: Sequence[DraftChunk]) -> int | None:
    """The index of the picture's chunk, or None if its page has no chunks."""
    on_page = {
        index: _words(f"{' '.join(chunk.heading_path)} {chunk.text}")
        for index, chunk in enumerate(chunks)
        if chunk.position_start <= page.position <= chunk.position_end
    }
    if figure.name:
        for index, text in on_page.items():
            if _words(figure.name) in text:
                return index

    lines = [
        line
        for block in page.text_blocks
        for line in block.lines
        if len(_words(line.text).strip()) >= MIN_LETTERS and not _inside(line.bbox, figure.bbox)
    ]
    # The nearest line may be in several chunks, as a heading is. The next ones settle it.
    left = on_page
    for line in sorted(lines, key=lambda line: _distance(figure.bbox, line.bbox)):
        found = {index: text for index, text in left.items() if _words(line.text) in text}
        left = found or left
        if len(left) == 1:
            break
    return min(left, default=None)


def _words(text: str) -> str:
    """Only the words, with a space around each, so "oil" isn't found in "soil"."""
    return f" {' '.join(re.findall(r'\w+', text.casefold()))} "


def _inside(box: BBox, outer: BBox) -> bool:
    return (
        box[0] >= outer[0] - EDGE
        and box[1] >= outer[1] - EDGE
        and box[2] <= outer[2] + EDGE
        and box[3] <= outer[3] + EDGE
    )


def _distance(picture: BBox, line: BBox) -> float:
    aside = max(line[0] - picture[2], picture[0] - line[2], 0)
    above = max(picture[1] - line[3], 0)
    below = max(line[1] - picture[3], 0)
    return aside + above + BELOW * below
