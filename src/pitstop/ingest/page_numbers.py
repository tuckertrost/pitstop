"""Finds the page number printed on each page, the number owners see and cite.

A short number in the top or bottom margin is only a candidate: a margin can also hold a
figure label or a part number. A candidate is accepted when a nearby page agrees with it,
that is when the page before has n - 1, the page after has n + 1, or the same two pages
away. Numbering that restarts (as split manuals may do) still works, because only
neighbours are compared.

Two candidates can both pass: a step number at the top of three pages in a row also counts
up. The one that more of the nearby pages agree with wins.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pitstop.ingest.pages import TextBlock

NUMBER = re.compile(r"^\d{1,4}$")
NEAR = 5  # pages to each side that are counted when two candidates compete
MARGIN_SHARE = 0.12  # a page number sits within this share of the page height from an edge


def number_candidates(blocks: Sequence[TextBlock], page_height: float) -> set[int]:
    """Numbers that could be this page's printed number."""
    margin = page_height * MARGIN_SHARE
    found = set()
    for line in (line for block in blocks for line in block.lines):
        # Lines, not blocks: a footer such as "Continued" can share a block with the number.
        text = line.text.strip()
        if line.vertical or not NUMBER.match(text):
            continue
        top, bottom = line.bbox[1], line.bbox[3]
        if bottom <= margin or top >= page_height - margin:
            found.add(int(text))
    return found


def assign_printed_pages(candidates: Sequence[set[int]]) -> list[str | None]:
    """Pick each page's printed number from its candidates, checked against neighbours.

    `candidates[i]` holds the candidates of the i-th page, in reading order.
    """

    def agreeing(index: int, number: int, reach: int) -> int:
        return sum(
            number + step in candidates[index + step]
            for step in range(-reach, reach + 1)
            if step and 0 <= index + step < len(candidates)
        )

    printed: list[str | None] = []
    for index, numbers in enumerate(candidates):
        likely = [number for number in sorted(numbers) if agreeing(index, number, 2)]
        best = max(likely, key=lambda number: agreeing(index, number, NEAR), default=None)
        printed.append(None if best is None else str(best))
    return printed
