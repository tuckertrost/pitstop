"""Turns cleaned pages into sections: a heading path and the text that belongs under it.

Headings are found by how they look. A line is a heading when it's clearly larger than body
text and is also bold or in another font, or when it's a bold line starting with a square
("■Fuse Box A"). Larger headings contain smaller ones, and the bookmarked chapter contains
them all, which gives paths such as `Maintenance > Checking and Maintaining Tires > Tire
Labeling`.

Text is matched to its heading by position on the page, because a PDF may list several
headings before any of their text. Text with no heading above it continues the section
from the page before.

A label such as "Models with Display Audio" says which cars a heading is for. It's added to the
heading, `Phone Setup (Models with Display Audio)`, so every chunk under it carries it.

Sidebar notes start with a marked title that repeats the heading they're about. Notes are
filed under that heading, after its main text, so they never interrupt a procedure.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from pitstop.ingest.glyphs import NOTE_MARK
from pitstop.ingest.pages import BBox, Bookmark, Line, Page

HEADING_SIZE = 1.2  # times the body size
MAX_HEADING_CHARS = 150
SQUARE = "■"
ALERT = re.compile(r"^⚠?\s*(WARNING|CAUTION|DANGER|NOTICE|NOTE)\s*$")
# A line starting a list item, a numbered step or a footnote starts a new line of text.
ITEM_START = re.compile(r"^\s*(■|●|•|❚|▶|\d{1,2}\.\s|\*\d*\s*:|⚠|See\s)")
FOOTNOTE = re.compile(r"^\*\d*\s*:")

# A long heading is printed slightly smaller to fit its line. A size used for far fewer
# headings than a size just above it counts as that size, so it doesn't look like a subheading.
SHRUNK_SIZE = 0.9  # at least this share of the larger size
SHRUNK_COUNT = 0.1  # at most this share of the larger size's headings

# Which cars a part of the manual is for, printed in small type by itself.
LABEL = re.compile(r"^(Models? (with|without) .{1,60}|(U\.S\.|Canadian) models)$")
LABEL_SUFFIX = re.compile(r" \((Models? (with|without) |(U\.S\.|Canadian) models)[^()]*\)$")
LABEL_ABOVE = 8.0  # points: at most this far above its heading
LABEL_BELOW = 40.0  # points: at most this far below its heading

SAME_COLUMN = 100.0  # points: headings this close in x share a column; subheadings are indented
COLUMN_GAP = 60.0  # points: text this far apart on one line is in different columns
SLACK = 8.0  # points: text may start this far left of its heading
SLACK_ABOVE = 4.0  # points: or this far above it, when they share a line


@dataclass(frozen=True)
class Passage:
    """Text that belongs together, on one page."""

    lines: tuple[str, ...]  # paragraphs and list items, or table rows
    position: int
    printed_page: str | None
    table: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class Section:
    path: tuple[str, ...]
    passages: list[Passage] = field(default_factory=list)
    notes: list[Passage] = field(default_factory=list)

    @property
    def all_passages(self) -> list[Passage]:
        return self.passages + self.notes


@dataclass(frozen=True)
class _Piece:
    """Part of a page: a heading, a note title, or text."""

    lines: tuple[Line, ...]
    bbox: BBox
    kind: str  # "heading", "note_title", "label", "text" or "table"
    size: float = 0.0
    label: str = ""  # which cars a heading is for, if it says

    @property
    def text(self) -> str:
        return " ".join(" ".join(line.text for line in self.lines).split())


def build_sections(pages: Sequence[Page], bookmarks: Sequence[Bookmark] = ()) -> list[Section]:
    """Split cleaned pages into sections, in reading order.

    Every heading starts a section, even one whose path was seen before. A manual can have
    near-identical chapters for different equipment (the CR-V's two audio systems), and their
    instructions must not be mixed.
    """
    body_size, body_font = _body_style(pages)
    chapters = sorted((b.position, _plain(b.title)) for b in bookmarks if b.level == 1)
    sections: list[Section] = []
    latest: dict[tuple[str, ...], Section] = {}  # the newest section with each path
    stack: list[tuple[float, str]] = []  # the open headings, largest first
    chapter: str | None = None
    opened: list[tuple[Section, Page]] = []  # each heading's section, and the page it's on

    def start(path: tuple[str, ...]) -> Section:
        latest[path] = section = Section(path)
        sections.append(section)
        return section

    split = [_pieces(page, body_size, body_font) for page in pages]
    levels = _heading_levels(split)
    split = _attach_labels(split)

    for page, pieces in zip(pages, split, strict=True):
        started = [title for position, title in chapters if position <= page.position]
        if started and started[-1] != chapter:
            chapter = started[-1]
            stack = []

        anchors: list[tuple[_Piece, tuple[str, ...], bool]] = []  # (piece, path, is a note)
        carried = _path(chapter, stack)
        for piece in _by_column([p for p in pieces if p.kind == "heading"]):
            level = levels[piece.size]
            while stack and stack[-1][0] <= level:
                stack.pop()
            title = _plain(piece.text)
            stack.append((level, f"{title} ({piece.label})" if piece.label else title))
            path = _path(chapter, stack)
            opened.append((start(path), page))
            anchors.append((piece, path, False))
        known = [carried, *(path for _, path, _ in anchors)]
        for piece in pieces:
            if piece.kind == "note_title":
                anchors.append((piece, _note_path(_plain(piece.text), known), True))

        for piece in pieces:
            if piece.kind not in ("text", "table"):
                continue
            anchor = _anchor_for(piece.bbox, anchors)
            parts = [(anchor, piece.lines)]
            if piece.kind == "table":
                parts = _split_table(piece, anchor, anchors)
            for anchor, lines in parts:
                path, is_note = (anchor[1], anchor[2]) if anchor else (carried, False)
                section = latest.get(path) or start(path)
                _add(
                    section.notes if is_note else section.passages,
                    Passage(
                        tuple(table_rows(lines) if piece.kind == "table" else paragraphs(lines)),
                        page.position,
                        page.printed_page,
                        piece.kind == "table",
                    ),
                )

    # A heading with nothing under it can be the information itself ("Fuel tank capacity:
    # 14 US gal"), so its words become its text.
    parents = {s.path[:depth] for s in sections for depth in range(1, len(s.path))}
    for section, page in opened:
        if not section.all_passages and section.path not in parents:
            section.passages.append(Passage((section.path[-1],), page.position, page.printed_page))
    return [section for section in sections if section.all_passages]


# --- splitting a page into headings and text ------------------------------------------------


def _body_style(pages: Sequence[Page]) -> tuple[float, str]:
    styles: Counter[tuple[float, str]] = Counter()
    for page in pages:
        for block in page.text_blocks:
            for line in block.lines:
                for span in line.spans:
                    styles[(span.size, span.font)] += len(span.text.strip())
    return styles.most_common(1)[0][0] if styles else (0.0, "")


def _pieces(page: Page, body_size: float, body_font: str) -> list[_Piece]:
    pieces: list[_Piece] = []
    tables: dict[BBox, list[Line]] = {}
    for block in page.text_blocks:
        run: list[Line] = []
        run_kind, run_size = "", 0.0
        for line in block.lines:
            kind, size = _line_kind(line, body_size, body_font)
            area = _table_area(line, page) if kind == "text" else None
            if area is not None:
                if area not in tables:
                    tables[area] = []
                    pieces.append(_Piece((), area, "table"))  # holds the table's place
                tables[area].append(line)
                kind = "table"
            elif kind == "text" and _is_label(line, body_size):
                kind = "label"
            # A title may wrap onto a second line that looks the same but has no mark.
            wraps = (
                run_kind in ("heading", "note_title")
                and kind == "text"
                and not ITEM_START.match(line.text)
                and _same_look(run[-1], line)
            )
            same = kind == run_kind and (kind != "heading" or size == run_size)
            if (same or wraps) and not _apart(run, line):
                run.append(line)
                continue
            _close(pieces, run, run_kind, run_size)
            run, run_kind, run_size = [line], kind, size
        _close(pieces, run, run_kind, run_size)
    return _join_wrapped_titles(
        [_Piece(tuple(tables[p.bbox]), p.bbox, "table") if p.kind == "table" else p for p in pieces]
    )


def _join_wrapped_titles(pieces: list[_Piece]) -> list[_Piece]:
    """Give a heading back its second line when the PDF puts that in the next block."""
    out: list[_Piece] = []
    for piece in pieces:
        title = out[-1] if out else None
        if title and title.kind == "heading" and piece.kind in ("heading", "text"):
            lines = list(piece.lines)
            moved: list[Line] = []
            while lines and _continues_title((*title.lines, *moved)[-1], lines[0]):
                moved.append(lines.pop(0))
            if moved:
                out[-1] = _piece([*title.lines, *moved], "heading", title.size)
                if lines:
                    out.append(_piece(lines, piece.kind, piece.size))
                continue
        out.append(piece)
    # A heading that ends like a sentence is one, in large or bold type.
    return [
        replace(p, kind="text", size=0.0) if p.kind == "heading" and p.text.endswith(".") else p
        for p in out
    ]


def _continues_title(title: Line, line: Line) -> bool:
    height = title.bbox[3] - title.bbox[1]
    return (
        not ITEM_START.match(line.text)
        and _same_look(title, line)
        and -height / 2 < line.bbox[1] - title.bbox[3] < height / 2
        and line.bbox[0] < title.bbox[2]
        and line.bbox[2] > title.bbox[0]
    )


def _is_label(line: Line, body_size: float) -> bool:
    text = line.text.strip()
    small = all(span.size < body_size for span in line.spans)
    return small and not text.endswith(".") and bool(LABEL.match(text))


def _attach_labels(split: Sequence[list[_Piece]]) -> list[list[_Piece]]:
    """Move each label that covers a whole heading onto that heading.

    A label just above a heading is about that heading. One just below a heading covers it only
    if the heading comes up again with another label, as the CR-V's two audio chapters do;
    otherwise a second label may follow under the same heading, so it stays in the text.
    """
    above: dict[tuple[int, int], int] = {}  # (page, heading) -> label, as indexes
    below: dict[tuple[int, int], int] = {}
    for page, pieces in enumerate(split):
        headings = [i for i, piece in enumerate(pieces) if piece.kind == "heading"]
        for i, label in enumerate(pieces):
            if label.kind != "label":
                continue
            x, top, bottom = label.bbox[0], label.bbox[1], label.bbox[3]
            for h in headings:
                box = pieces[h].bbox
                if abs(box[0] - x) < SLACK and -2 <= box[1] - bottom <= LABEL_ABOVE:
                    above[(page, h)] = i
                elif (
                    abs(box[0] - x) < SLACK
                    and 0 <= top - box[3] <= LABEL_BELOW
                    and not any(
                        box[3] <= other.bbox[1] < top and other.bbox[0] < label.bbox[2]
                        for other in pieces
                    )
                ):
                    below[(page, h)] = i

    labels_of: dict[str, set[str]] = {}  # heading -> the labels found below it
    for (page, h), i in below.items():
        labels_of.setdefault(_key(split[page][h].text), set()).add(split[page][i].text)
    covering = {
        (page, h): i
        for (page, h), i in below.items()
        if len(labels_of[_key(split[page][h].text)]) > 1
    } | above

    out = []
    for page, pieces in enumerate(split):
        used = {i for (p, _), i in covering.items() if p == page}
        new = []
        for i, piece in enumerate(pieces):
            if (page, i) in covering:
                piece = replace(piece, label=pieces[covering[(page, i)]].text)
            elif piece.kind == "label":
                if i in used:
                    continue
                piece = replace(piece, kind="text")
            new.append(piece)
        out.append(new)
    return out


def _heading_levels(split: Sequence[Sequence[_Piece]]) -> dict[float, float]:
    """The level of each heading size: itself, or the larger size it was shrunk from."""
    counts = Counter(p.size for pieces in split for p in pieces if p.kind == "heading")
    levels: dict[float, float] = {}
    for size, count in counts.items():
        larger = [
            other
            for other, uses in counts.items()
            if size < other <= size / SHRUNK_SIZE and count <= uses * SHRUNK_COUNT
        ]
        levels[size] = min(larger, default=size)
    return levels


def _apart(run: list[Line], line: Line) -> bool:
    """True when a line is in another column than the run, such as a figure label."""
    left, right = min(r.bbox[0] for r in run), max(r.bbox[2] for r in run)
    gap = max(line.bbox[0] - right, left - line.bbox[2])
    beside = line.bbox[1] < run[-1].bbox[3] - 1 and line.bbox[3] > run[-1].bbox[1] + 1
    return gap > (COLUMN_GAP if beside else 0)


def _close(pieces: list[_Piece], run: list[Line], kind: str, size: float) -> None:
    if run and kind != "table":
        pieces.append(_piece(run, kind, size))


def _piece(lines: Sequence[Line], kind: str, size: float) -> _Piece:
    box = (
        min(line.bbox[0] for line in lines),
        min(line.bbox[1] for line in lines),
        max(line.bbox[2] for line in lines),
        max(line.bbox[3] for line in lines),
    )
    return _Piece(tuple(lines), box, kind, size)


def _line_kind(line: Line, body_size: float, body_font: str) -> tuple[str, float]:
    text = line.text.strip()
    if text.startswith(NOTE_MARK):
        return "note_title", 0.0
    spans = [span for span in line.spans if any(char.isalnum() for char in span.text)]
    if not spans or line.vertical or len(text) > MAX_HEADING_CHARS or ALERT.match(text):
        return "text", 0.0
    span = max(spans, key=lambda s: len(s.text.strip()))
    large = span.size >= body_size * HEADING_SIZE and (span.bold or span.font != body_font)
    square = text.startswith(SQUARE) and all(s.bold for s in spans if len(s.text.strip()) > 2)
    return ("heading", span.size) if large or square else ("text", 0.0)


def _same_look(a: Line, b: Line) -> bool:
    def look(line: Line) -> tuple[float, str]:
        span = max(line.spans, key=lambda s: len(s.text.strip()))
        return (span.size, span.font)

    return look(a) == look(b)


def _table_area(line: Line, page: Page) -> BBox | None:
    x, y = (line.bbox[0] + line.bbox[2]) / 2, (line.bbox[1] + line.bbox[3]) / 2
    for area in page.table_areas:
        if area[0] - 2 <= x <= area[2] + 2 and area[1] - 2 <= y <= area[3] + 2:
            return area
    return None


# --- matching text to headings --------------------------------------------------------------


def _by_column(headings: list[_Piece]) -> list[_Piece]:
    """Headings column by column, top to bottom."""
    starts: list[float] = []
    for x in sorted(h.bbox[0] for h in headings):
        if not starts or x - starts[-1] > SAME_COLUMN:
            starts.append(x)

    def column(heading: _Piece) -> int:
        return max(i for i, start in enumerate(starts) if start <= heading.bbox[0])

    return sorted(headings, key=lambda h: (column(h), h.bbox[1]))


def _anchor_for(box: BBox, anchors: list) -> tuple | None:
    """The closest heading above the text, in the nearest column at or left of it."""
    x, y = box[0], box[1]
    above = [a for a in anchors if a[0].bbox[0] <= x + SLACK and a[0].bbox[1] <= y + SLACK_ABOVE]
    if not above:
        return None
    nearest = max(a[0].bbox[0] for a in above)
    column = [a for a in above if nearest - a[0].bbox[0] <= SAME_COLUMN]
    return max(column, key=lambda a: a[0].bbox[1])


def _split_table(table: _Piece, anchor: tuple | None, anchors: list) -> list[tuple]:
    """Split a table area at the headings inside it, as (heading, lines) pairs.

    Small tables stacked under their own headings can be found as one table.
    """
    x0, y0, x1, y1 = table.bbox
    inside = [a for a in anchors if x0 - 2 <= a[0].bbox[0] <= x1 and y0 - 2 <= a[0].bbox[1] <= y1]
    parts: dict[int, tuple] = {}
    for line in table.lines:
        own = _anchor_for(line.bbox, inside) or anchor
        parts.setdefault(id(own), (own, []))[1].append(line)
    return list(parts.values())


def _add(passages: list[Passage], new: Passage) -> None:
    """Append a passage, first rejoining a sentence that was split between two blocks."""
    last = passages[-1] if passages else None
    if (
        last
        and not (last.table or new.table)
        and new.lines[0][:1].islower()
        and not last.lines[-1].endswith((".", ":", "!", "?"))
        and last.position == new.position
    ):
        joined = f"{last.lines[-1]} {new.lines[0]}"
        new = Passage((*last.lines[:-1], joined, *new.lines[1:]), last.position, last.printed_page)
        passages.pop()
    passages.append(new)


def _note_path(title: str, known: Sequence[tuple[str, ...]]) -> tuple[str, ...]:
    """The path of the heading a note is about: the one its title repeats."""
    wanted = _key(title)
    for path in reversed(known):
        for depth in range(len(path), 0, -1):
            if _key(path[depth - 1]) == wanted:
                return path[:depth]
    return (*known[0], title)


def _path(chapter: str | None, stack: Sequence[tuple[float, str]]) -> tuple[str, ...]:
    titles = [title for _, title in stack]
    if chapter and (not titles or _key(titles[0]) != _key(chapter)):
        titles.insert(0, chapter)
    return tuple(titles)


def _plain(title: str) -> str:
    return " ".join(title.replace(SQUARE, " ").replace(NOTE_MARK, " ").split()).rstrip("*").strip()


def _key(title: str) -> str:
    """A title in a form that can be compared: no label, spacing, punctuation or case."""
    return re.sub(r"\W+", "", LABEL_SUFFIX.sub("", title)).casefold()


# --- text -----------------------------------------------------------------------------------


def paragraphs(lines: Sequence[Line]) -> list[str]:
    """Join wrapped lines into paragraphs, keeping list items and steps on their own lines."""
    out: list[str] = []
    for line in lines:
        text = " ".join(line.text.split())
        if out and not ITEM_START.match(text):
            out[-1] += " " + text
        else:
            out.append(text)
    return out


def table_rows(lines: Sequence[Line]) -> list[str]:
    """Rebuild table rows from the lines' positions, with ` | ` between cells.

    A PDF lists a table cell by cell, row by row. So a line below the last one in the same
    place continues its cell, a line to the right starts the next cell, and anything else
    starts a new row.
    """
    rows: list[list[str]] = []
    previous: Line | None = None
    top = bottom = 0.0
    for line in lines:
        text = " ".join(line.text.split())
        x0, y0, x1, y1 = line.bbox
        if previous is not None and not FOOTNOTE.match(text):
            px0, py0, px1, _ = previous.bbox
            beside = y0 < bottom and y1 > top
            # A row's label may be centred beside several rows, so it needn't line up.
            if x0 >= px1 - 1 and (beside or len(rows[-1]) == 1):
                rows[-1].append(text)
                top, bottom = (min(top, y0), max(bottom, y1)) if beside else (y0, y1)
                previous = line
                continue
            if x0 < px1 and x1 > px0 and py0 < y0 < bottom + (y1 - y0):
                rows[-1][-1] += " " + text
                bottom = max(bottom, y1)
                previous = line
                continue
        rows.append([text])
        previous, top, bottom = line, y0, y1
    return [" | ".join(row) for row in rows]
