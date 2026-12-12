"""Page measurements shared by `inspect` and the cleaning rules.

Each function looks at one page (or one line) and answers a narrow question: is this line
in the page margin, is it a pointer to another page, does this text look English.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pitstop.ingest.pages import Bookmark, Line, Page

# A line that only points elsewhere: an index entry with dot leaders ("Battery ..... 603"),
# or a contents entry ending in a page reference ("Child Safety P. 66", "Gauges (P118)").
POINTER_LINE = re.compile(
    r"(\.{3,}\s*\d{1,4}(\s*,\s*\d{1,4})*"  # dot leaders, then page numbers
    r"|\(?\bP\.?\s?\d{1,4}(\s*,\s*\d{1,4})*\)?)"  # P. 66, (P175), P. 395, 419
    r"\s*$"
)
MIN_POINTER_SHARE = 0.4  # a page whose lines are mostly pointers is a contents or index page
MIN_POINTER_LINES = 5

# Bookmark titles of sections that only point to other pages.
CONTENTS_OR_INDEX = re.compile(r"^\s*(table of )?contents\s*$|^\s*index\s*$", re.IGNORECASE)

# Margins, as shares of the page size, where running headers, footers, page numbers and
# chapter tabs sit.
TOP_SHARE = 0.06
BOTTOM_SHARE = 0.06
SIDE_SHARE = 0.06

WORD = re.compile(r"[^\W\d_]+")
ENGLISH = frozenset(
    "the and of to in is it you that for on with as are be this or your if not when from "
    "by at can may will do have an use into than then there these they which".split()
)
# Common short words of the other languages North American manuals are printed in.
OTHER = (
    frozenset(
        "le la les des du et est pour une dans sur avec que qui pas ne vous votre "
        "el los las del y para con por una que es en se no su".split()
    )
    - ENGLISH
)
MIN_OTHER_WORDS = 5
MIN_DIFFERENT_WORDS = 3  # a list can repeat one of them, such as "no"


def margin_of(line: Line, page: Page) -> str | None:
    """Which margin a line sits in ("top", "bottom", "left", "right"), or None."""
    x0, y0, x1, y1 = line.bbox
    if y1 <= page.height * TOP_SHARE:
        return "top"
    if y0 >= page.height * (1 - BOTTOM_SHARE):
        return "bottom"
    if x1 <= page.width * SIDE_SHARE:
        return "left"
    if x0 >= page.width * (1 - SIDE_SHARE):
        return "right"
    return None


def is_pointer_page(page: Page) -> bool:
    """True when most lines point to other pages: a contents, index or quick-reference page."""
    lines = [line.text.strip() for block in page.text_blocks for line in block.lines]
    lines = [text for text in lines if text]
    pointers = sum(1 for text in lines if POINTER_LINE.search(text))
    return pointers >= MIN_POINTER_LINES and pointers >= MIN_POINTER_SHARE * len(lines)


def looks_non_english(text: str) -> bool:
    """True when the text has more common French or Spanish words than English ones.

    Comparing languages, not only counting English words, keeps lists (an index, a fuse
    table) from being flagged just because they have few English words. Capitals don't count
    as French or Spanish: "LE" and "SE" are trim levels, and "No." is a number.
    """
    words = WORD.findall(text)
    english = sum(1 for word in words if word.lower() in ENGLISH)
    other = [word for word in words if word in OTHER]
    return (
        len(other) >= MIN_OTHER_WORDS
        and len(set(other)) >= MIN_DIFFERENT_WORDS
        and len(other) > english
    )


def contents_and_index(
    bookmarks: Sequence[Bookmark], page_count: int
) -> tuple[tuple[str, int, int], ...]:
    """Bookmarked contents and index sections, as (title, first page, last page).

    A section runs until the next bookmark that points further on, whatever its level: a
    "Table of Contents" bookmark can hold every chapter of the manual. Later pages of a long
    index are still found by what's on them (`is_pointer_page`).
    """
    sections = []
    for index, mark in enumerate(bookmarks):
        if not CONTENTS_OR_INDEX.match(mark.title):
            continue
        following = [b.position for b in bookmarks[index + 1 :] if b.position > mark.position]
        last = (following[0] - 1) if following else page_count
        sections.append((mark.title.strip(), mark.position, max(mark.position, last)))
    return tuple(sections)
