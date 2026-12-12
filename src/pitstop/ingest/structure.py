"""Turns cleaned pages into sections: a heading path and the text that belongs under it.

Headings are found by how they look (see `pieces.py`). Larger headings contain smaller ones,
and the bookmarked chapter contains them all, which gives paths such as `Maintenance >
Checking and Maintaining Tires > Tire Labeling`.

Text is matched to its heading by position on the page, because a PDF may list several
headings before any of their text. Text with no heading above it continues the section
from the page before, or from the column before.

Whatever changes the meaning of some text stays with it. A label such as "Models with Display
Audio" joins the heading or text it's printed above, a footnote goes to the table or section
that points to it, and a star becomes "(not available on all models)".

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
from pitstop.ingest.pieces import (
    FOOTNOTE,
    ITEM_START,
    MARK,
    SLACK,
    SQUARE,
    Footnote,
    Piece,
    footnotes,
    key,
    split_pages,
)

# A long heading is printed slightly smaller to fit its line. A size used for far fewer
# headings than a size just above it counts as that size, so it doesn't look like a subheading.
SHRUNK_SIZE = 0.9  # at least this share of the larger size
SHRUNK_COUNT = 0.1  # at most this share of the larger size's headings

SAME_COLUMN = 100.0  # points: headings this close in x share a column; subheadings are indented
SLACK_ABOVE = 4.0  # points: text may start this far above its heading, when they share a line
MAX_TITLE_NOTE = 60  # characters: a longer footnote to a heading goes in the text instead
COUNTRY = re.compile(r"^(U\.S\.|Canadian) models$")


@dataclass(frozen=True)
class Passage:
    """Text that belongs together, on one page."""

    lines: tuple[str, ...]  # paragraphs and list items, or table rows
    position: int
    printed_page: str | None
    table: bool = False
    labels: tuple[str, ...] = ()  # which cars or case it's for, as printed above it
    notes: tuple[str, ...] = ()  # the footnotes a table points to

    @property
    def text(self) -> str:
        return "\n".join((*self.labels, *self.lines, *self.notes))


@dataclass
class Section:
    path: tuple[str, ...]
    passages: list[Passage] = field(default_factory=list)
    notes: list[Passage] = field(default_factory=list)

    @property
    def all_passages(self) -> list[Passage]:
        return self.passages + self.notes


@dataclass(frozen=True)
class _Open:
    """A heading that text can fall under."""

    title: str  # without footnote marks or label, to compare with note titles and bookmarks
    path: tuple[str, ...]  # its full path


_Trail = tuple[_Open, ...]  # the open headings at some point, outermost first


@dataclass(frozen=True)
class _Anchor:
    """Something on the page that text can belong to: a heading or a note title."""

    bbox: BBox
    path: tuple[str, ...]
    is_note: bool = False


def build_sections(pages: Sequence[Page], bookmarks: Sequence[Bookmark] = ()) -> list[Section]:
    """Split cleaned pages into sections, in reading order.

    Every heading starts a section, even one whose path was seen before. A manual can have
    near-identical chapters for different equipment (the CR-V's two audio systems), and their
    instructions must not be mixed.
    """
    split = split_pages(pages)
    notes = [footnotes(page, pieces) for page, pieces in zip(pages, split, strict=True)]
    trails = _heading_trails(pages, split, notes, bookmarks)

    sections: list[Section] = []
    latest: dict[tuple[str, ...], Section] = {}  # the newest section with each path
    opened: list[tuple[Section, Page]] = []  # each heading's section, and the page it's on

    def start(path: tuple[str, ...]) -> Section:
        latest[path] = section = Section(path)
        sections.append(section)
        return section

    for page, pieces, page_notes, (carried, headings) in zip(
        pages, split, notes, trails, strict=True
    ):
        anchors: list[_Anchor] = []
        pending: list[tuple[list[Passage], Footnote]] = []  # footnotes, and where they go
        for piece, trail in headings:
            section = start(_path(trail))
            opened.append((section, page))
            anchors.append(_Anchor(piece.bbox, section.path))
            pending += [
                (section.passages, note)
                for note in _notes_for(piece.lines, page_notes)
                if not _fits_title(note)
            ]
        known = [carried, *(trail for _, trail in headings)]
        for piece in pieces:
            if piece.kind == "note_title":
                path = _note_path(_title(piece), known)
                anchors.append(_Anchor(piece.bbox, path, is_note=True))

        filed: list[tuple[Section, bool]] = []  # the lists that got text from this page
        for piece in _texts(pieces, page_notes):
            anchor = _anchor_for(piece.bbox, anchors, pieces)
            parts = [(anchor, piece.lines)]
            if piece.kind == "table":
                parts = _split_table(piece, anchor, anchors)
            for number, (own, lines) in enumerate(parts):
                path = own.path if own else _path(carried)
                section = latest.get(path) or start(path)
                is_note = bool(own and own.is_note)
                passages = section.notes if is_note else section.passages
                labels = piece.labels if number == 0 else ()
                _add(passages, _passage(piece, lines, labels, page, page_notes))
                if (section, is_note) not in filed:
                    filed.append((section, is_note))
                if piece.kind == "text":
                    pending += [
                        (passages, note)
                        for note in _notes_for(lines, page_notes)
                        # A star is written out in the text; a footnote can be the text.
                        if note.mark != "*" and note.bbox != piece.bbox
                    ]
        _add_footnotes(pending, page)
        for section, is_note in filed:
            if is_note:
                _label_country_notes(section, page)

    # A heading with nothing under it can be the information itself ("Fuel tank capacity:
    # 14 US gal"), so its words become its text.
    parents = {s.path[:depth] for s in sections for depth in range(1, len(s.path))}
    for section, page in opened:
        if not section.all_passages and section.path not in parents:
            section.passages.append(Passage((section.path[-1],), page.position, page.printed_page))
    return [section for section in sections if section.all_passages]


# --- headings and paths ---------------------------------------------------------------------


@dataclass
class _Heading:
    piece: Piece
    page: int
    level: float
    title: str
    shown: str  # the title with its label and short footnotes
    parent: _Heading | None
    chapter: int  # index into the chapters, or -1
    under: str = ""  # the heading before it that says which of several it is


def _heading_trails(
    pages: Sequence[Page],
    split: Sequence[Sequence[Piece]],
    notes: Sequence[Sequence[Footnote]],
    bookmarks: Sequence[Bookmark],
) -> list[tuple[_Trail, list[tuple[Piece, _Trail]]]]:
    """For each page, the trail it starts with, and each heading with its own trail."""
    levels = _heading_levels(split)
    chapters = sorted((b.position, _plain(b.title)) for b in bookmarks if b.level == 1)

    found: list[_Heading] = []
    starts: list[tuple[int, _Heading | None]] = []  # each page's chapter and open heading
    current: _Heading | None = None
    chapter = -1
    for number, (page, pieces) in enumerate(zip(pages, split, strict=True)):
        started = sum(position <= page.position for position, _ in chapters) - 1
        if started != chapter:
            chapter, current = started, None
        starts.append((chapter, current))
        for piece in _by_column([p for p in pieces if p.kind == "heading"]):
            level = levels[piece.size]
            while current and current.level <= level:
                current = current.parent
            title = _title(piece)
            shown = _shown_title(piece, notes[number])
            current = _Heading(piece, number, level, title, shown, current, chapter)
            found.append(current)
    _tell_repeats_apart(found)

    def trail(heading: _Heading | None, chapter: int) -> _Trail:
        chain = []
        while heading:
            chain.append(heading)
            heading = heading.parent
        name = chapters[chapter][1] if chapter >= 0 else None
        out: list[_Open] = []
        if name and (not chain or key(chain[-1].title) != key(name)):
            out.append(_Open(name, (name,)))
        for item in reversed(chain):
            before = out[-1].path if out else ()
            own = (item.under, item.shown) if item.under else (item.shown,)
            out.append(_Open(item.title, (*before, *own)))
        return tuple(out)

    on_page: list[list[tuple[Piece, _Trail]]] = [[] for _ in pages]
    for heading in found:
        on_page[heading.page].append((heading.piece, trail(heading, heading.chapter)))
    return [
        (trail(heading, chapter), on_page[number])
        for number, (chapter, heading) in enumerate(starts)
    ]


def _tell_repeats_apart(headings: Sequence[_Heading]) -> None:
    """Say which one a repeated heading is, when only the heading before it does.

    The CR-V lists "Fuse Box A", "Circuit protected", "Fuse Box B", "Circuit protected", all in
    the same type. Each fuse table needs its box in its path.
    """
    families: dict[tuple, list[_Heading]] = {}
    for heading in headings:
        families.setdefault((id(heading.parent), heading.chapter), []).append(heading)
    for family in families.values():
        counts = Counter(heading.shown for heading in family)
        before: _Heading | None = None  # the last heading that isn't repeated
        groups: dict[int, int] = {}  # how many repeated headings follow each of those
        follows: dict[str, list[tuple[_Heading, _Heading | None]]] = {}
        for heading in family:
            if counts[heading.shown] == 1:
                before = heading
                continue
            groups[id(before)] = groups.get(id(before), 0) + 1
            follows.setdefault(heading.shown, []).append((heading, before))
        for repeats in follows.values():
            first = repeats[0][1]
            pairs = all(groups[id(owner)] == 1 for _, owner in repeats)
            for heading, owner in repeats:
                if owner and (pairs or owner is not first):
                    heading.under = owner.shown


def _path(trail: _Trail) -> tuple[str, ...]:
    return trail[-1].path if trail else ()


def _note_path(title: str, known: Sequence[_Trail]) -> tuple[str, ...]:
    """The path of the heading a note is about: the one its title repeats."""
    for trail in reversed(known):
        for heading in reversed(trail):
            if key(heading.title) == key(title):
                return heading.path
    return (*_path(known[0]), title)


def _title(piece: Piece) -> str:
    """A heading's words, without any footnote marks."""
    return re.sub(r"(?<=\S)\*\d*", "", _plain(piece.text)).strip()


def _shown_title(piece: Piece, notes: Sequence[Footnote]) -> str:
    """The title for the path: short footnotes written out where they're marked, then the label.

    "Moonroof* or Panoramic Roof*1" needs each note beside the right roof.
    """
    asides = {n.mark: f" ({_aside(n)})" for n in _notes_for(piece.lines, notes) if _fits_title(n)}
    title = re.sub(r"(?<=\S)\*\d*", lambda m: asides.get(m[0], ""), _plain(piece.text)).strip()
    return f"{title} ({piece.label})" if piece.label else title


def _fits_title(note: Footnote) -> bool:
    return len(note.text) <= MAX_TITLE_NOTE


def _plain(title: str) -> str:
    return " ".join(title.replace(SQUARE, " ").replace(NOTE_MARK, " ").split()).strip()


def _heading_levels(split: Sequence[Sequence[Piece]]) -> dict[float, float]:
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


def _by_column(headings: list[Piece]) -> list[Piece]:
    """Headings column by column, top to bottom."""
    starts: list[float] = []
    for x in sorted(h.bbox[0] for h in headings):
        if not starts or x - starts[-1] > SAME_COLUMN:
            starts.append(x)

    def column(heading: Piece) -> int:
        return max(i for i, start in enumerate(starts) if start <= heading.bbox[0])

    return sorted(headings, key=lambda h: (column(h), h.bbox[1]))


# --- matching text to headings --------------------------------------------------------------


def _anchor_for(box: BBox, anchors: Sequence[_Anchor], pieces: Sequence[Piece]) -> _Anchor | None:
    """The closest heading above the text, in the nearest column at or left of it."""
    x, y = box[0], box[1]
    above = [a for a in anchors if a.bbox[0] <= x + SLACK and a.bbox[1] <= y + SLACK_ABOVE]
    if not above:
        return None
    if before := _from_last_column(box, anchors, pieces):
        return before
    nearest = max(a.bbox[0] for a in above)
    column = [a for a in above if nearest - a.bbox[0] <= SAME_COLUMN]
    return max(column, key=lambda a: a.bbox[1])


def _from_last_column(
    box: BBox, anchors: Sequence[_Anchor], pieces: Sequence[Piece]
) -> _Anchor | None:
    """The last heading of the column before, for text that runs on from its bottom.

    That's text at the top of a column whose own headings all come later.
    """
    own = [a for a in anchors if -SLACK <= box[0] - a.bbox[0] <= SAME_COLUMN]
    if not own or any(a.bbox[1] <= box[1] + SLACK_ABOVE for a in own):
        return None
    left = [a for a in anchors if a.bbox[0] < min(o.bbox[0] for o in own) - SAME_COLUMN]
    if not left or any(a.is_note for a in (*own, *left)):
        return None
    top = min(
        piece.bbox[1]
        for piece in pieces
        if abs(piece.bbox[0] - box[0]) <= SLACK and piece.bbox[1] <= box[1]
    )
    if top > min(a.bbox[1] for a in left) + SLACK:
        return None  # it starts below a heading that may cover both columns
    nearest = max(a.bbox[0] for a in left)
    return max((a for a in left if nearest - a.bbox[0] <= SAME_COLUMN), key=lambda a: a.bbox[1])


def _split_table(
    table: Piece, anchor: _Anchor | None, anchors: Sequence[_Anchor]
) -> list[tuple[_Anchor | None, list[Line]]]:
    """Split a table area at the headings inside it, as (heading, lines) pairs.

    Small tables stacked under their own headings can be found as one table.
    """
    x0, y0, x1, y1 = table.bbox
    inside = [a for a in anchors if x0 - 2 <= a.bbox[0] <= x1 and y0 - 2 <= a.bbox[1] <= y1]
    parts: dict[int, tuple[_Anchor | None, list[Line]]] = {}
    for line in table.lines:
        own = _anchor_for(line.bbox, inside, ()) or anchor
        parts.setdefault(id(own), (own, []))[1].append(line)
    return list(parts.values())


def _passage(
    piece: Piece,
    lines: Sequence[Line],
    labels: Sequence[str],
    page: Page,
    notes: Sequence[Footnote],
) -> Passage:
    table = piece.kind == "table"
    legend = next((note for note in notes if note.mark == "*"), None)

    def written_out(text: str) -> str:
        if not legend:
            return text
        return re.sub(r"(?<=\S)\*(?!\d)", f" ({_aside(legend)})", text)

    words = table_rows(lines) if table else [written_out(text) for text in paragraphs(lines)]
    return Passage(
        tuple(words),
        page.position,
        page.printed_page,
        table,
        tuple(written_out(label) for label in labels),
        tuple(note.line for note in _notes_for(lines, notes)) if table else (),
    )


def _add(passages: list[Passage], new: Passage) -> None:
    """Append a passage, first rejoining a sentence that was split between two blocks."""
    last = passages[-1] if passages else None
    if (
        last
        and not (last.table or new.table or new.labels)
        and new.lines[0][:1].islower()
        and not last.lines[-1].endswith((".", ":", "!", "?"))
        and last.position == new.position
    ):
        joined = f"{last.lines[-1]} {new.lines[0]}"
        new = replace(last, lines=(*last.lines[:-1], joined, *new.lines[1:]))
        passages.pop()
    passages.append(new)


# --- footnotes and labels -------------------------------------------------------------------


def _texts(pieces: Sequence[Piece], notes: Sequence[Footnote]) -> list[Piece]:
    """The text and tables, with any footnote that nothing points to kept as text."""
    used = [
        note
        for piece in pieces
        if piece.kind != "footnote"
        for note in _notes_for(piece.lines, notes)
    ]
    boxes = {note.bbox for note in used}
    out = []
    for piece in pieces:
        if piece.kind in ("text", "table"):
            out.append(piece)
        elif piece.kind == "footnote" and piece.bbox not in boxes:
            out.append(replace(piece, kind="text"))
    return out


def _notes_for(lines: Sequence[Line], notes: Sequence[Footnote]) -> list[Footnote]:
    """The footnotes that some lines point to, in the order they're listed."""
    found = []
    for line in lines:
        for mark in MARK.findall(line.text) if notes else ():
            same = [note for note in notes if note.mark == mark]
            if same:
                found.append(min(same, key=lambda note: _distance(line.bbox, note.bbox)))
    return [note for note in notes if note in found]


def _distance(line: BBox, note: BBox | None) -> tuple[bool, float]:
    """How far a footnote is from the line pointing to it. One below it in its column wins.

    A page with several small tables can have a "*1" for each.
    """
    if note is None:
        return (False, 0.0)
    in_column = note[0] < line[2] + SLACK and note[2] > line[0] - SLACK and note[1] >= line[1]
    return (not in_column, abs(note[1] - line[1]) + abs(note[0] - line[0]))


def _aside(note: Footnote) -> str:
    """A footnote's words, to write inside a sentence or title."""
    text = note.text.rstrip(".")
    return text[0].lower() + text[1:] if note.mark == "*" and text else text


def _add_footnotes(pending: Sequence[tuple[list[Passage], Footnote]], page: Page) -> None:
    """Add each footnote once, after the text of this page that points to it."""
    done = []
    for passages, note in pending:
        if (id(passages), note) not in done:
            done.append((id(passages), note))
            passages.append(Passage((note.line,), page.position, page.printed_page))


def _label_country_notes(section: Section, page: Page) -> None:
    """Label a page's sidebar notes "U.S. models" when all its tables are.

    The CR-V prints its maintenance schedule once for each country, on facing pages.
    """
    labels = {p.labels for p in section.passages if p.table and p.position == page.position}
    if len(labels) != 1:
        return
    [label] = labels
    if any(COUNTRY.match(text) for text in label):
        section.notes[:] = [
            replace(note, labels=label)
            if note.position == page.position and not note.labels
            else note
            for note in section.notes
        ]


# --- text -----------------------------------------------------------------------------------


def paragraphs(lines: Sequence[Line]) -> list[str]:
    """Join wrapped lines into paragraphs, keeping list items and steps on their own lines.

    A line that starts no further right than the list item above it isn't part of that item:
    "For tire chains:" under a bullet about winter tires.
    """
    out: list[str] = []
    item: Line | None = None  # the list item being read
    for line in lines:
        text = " ".join(line.text.split())
        starts = bool(ITEM_START.match(text))
        outdented = (
            item is not None
            and line.bbox[0] <= item.bbox[0] + 1
            and line.bbox[1] > item.bbox[1] + 1
        )
        if starts or outdented or not out:
            out.append(text)
            item = line if starts else None
        else:
            out[-1] += " " + text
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
