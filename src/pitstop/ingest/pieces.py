"""Splits a cleaned page into pieces: headings, text, tables, footnotes and note titles.

A PDF lists text in the order it was drawn, not the order it's read, and small print is often
drawn last. Left there, it loses its meaning: "Models with 235/60R18 tires" must sit right
above the tire chain it's about. So this module also puts each label directly above its text,
and each answer after its question.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

from pitstop.ingest.glyphs import NOTE_MARK
from pitstop.ingest.pages import BBox, Line, Page, Span

HEADING_SIZE = 1.2  # times the body size
MAX_HEADING_CHARS = 150
SQUARE = "■"
ALERT = re.compile(r"^⚠?\s*(WARNING|CAUTION|DANGER|NOTICE|NOTE)\s*:?\s*$")
# A line starting a list item, a numbered step or a footnote starts a new line of text.
ITEM_START = re.compile(r"^\s*(■|●|•|❚|▶|\d{1,2}\.\s|\*\d*\s*:|⚠|See\s|NOTE:)")

# A footnote is "*1: 2WD models" or "# : See page 655". The legend for a bare star has no colon.
FOOTNOTE = re.compile(r"^(\*\d+|[*#])\s*:\s*(.*)$")
LEGEND = re.compile(r"^(\*)\s+(\S.*)$")
MARK = re.compile(r"\*\d+|[*#]")

# Which cars a part of the manual is for: "Models with Display Audio", "U.S. models".
ALL_MODELS = "All models"  # ends what an earlier label covered
LABEL = re.compile(r"^(?!All )(\S{1,12} )?[Mm]odels?( (with|without) .{1,60})?$")
MAX_LABEL_CHARS = 80
LABEL_ABOVE = 14.0  # points: at most this far above its heading
LABEL_BELOW = 40.0  # points: at most this far below its heading
LABEL_GAP = 14.0  # points: at most this far above its text
LABEL_INDENT = 30.0  # points: its text starts at most this far to either side

SLACK = 8.0  # points: text may start this far left of its heading
COLUMN_GAP = 60.0  # points: text this far apart on one line is in different columns


@dataclass(frozen=True)
class Piece:
    """Part of a page."""

    lines: tuple[Line, ...]
    bbox: BBox
    kind: str  # "heading", "note_title", "label", "footnote", "text" or "table"
    size: float = 0.0
    label: str = ""  # which cars a heading is for, if it says
    labels: tuple[str, ...] = ()  # the labels printed right above some text or a table

    @property
    def text(self) -> str:
        return " ".join(" ".join(line.text for line in self.lines).split())


@dataclass(frozen=True)
class Footnote:
    mark: str  # "*1", "*" or "#"
    text: str
    bbox: BBox | None  # None for a legend in the page margin, which covers the whole page

    @property
    def line(self) -> str:
        return f"{self.mark}: {self.text}"


def split_pages(pages: Sequence[Page]) -> list[list[Piece]]:
    """Each page's pieces, with labels, questions and answers in reading order."""
    body_size, body_font = _body_style(pages)
    split = [_pieces(page, body_size, body_font) for page in pages]
    return [_place_labels(pieces) for pieces in _attach_labels(split)]


def footnotes(page: Page, pieces: Sequence[Piece]) -> list[Footnote]:
    """The page's footnotes, including the legend for a bare star."""
    found = []
    legends = sum(p.kind == "footnote" and bool(LEGEND.match(p.text)) for p in pieces)
    for piece in pieces:
        if piece.kind != "footnote" or (LEGEND.match(piece.text) and legends > 1):
            continue  # several lines starting with a star are a list, not a legend
        if match := _footnote(piece.text):
            found.append(Footnote(match[1], match[2], piece.bbox))
    for line in page.margin_lines:
        if match := LEGEND.match(" ".join(line.text.split())):
            found.append(Footnote(match[1], match[2], None))
    return found


def is_small_label(text: str) -> bool:
    return bool(LABEL.match(text))


# --- splitting ------------------------------------------------------------------------------


def _body_style(pages: Sequence[Page]) -> tuple[float, str]:
    styles: Counter[tuple[float, str]] = Counter()
    for page in pages:
        for block in page.text_blocks:
            for line in block.lines:
                for span in line.spans:
                    styles[(span.size, span.font)] += len(span.text.strip())
    return styles.most_common(1)[0][0] if styles else (0.0, "")


def _pieces(page: Page, body_size: float, body_font: str) -> list[Piece]:
    questions = _questions(page)
    pieces: list[Piece] = []
    tables: dict[BBox, list[Line]] = {}
    for block in page.text_blocks:
        run: list[Line] = []
        run_kind, run_size = "", 0.0
        for line in block.lines:
            if run_kind == "footnote" and _continues_footnote(run, line):
                run.append(line)
                continue
            kind, size = _line_kind(line, body_size, body_font)
            # A title may wrap onto a second line that looks the same but has no mark.
            wraps = (
                run_kind in ("heading", "note_title")
                and kind == "text"
                and not ITEM_START.match(line.text)
                and _same_look(run[-1], line)
                and not _apart(run, line)
            )
            area = None
            ends_title = (
                not run
                and pieces
                and pieces[-1].kind == "heading"
                and _continues_title(pieces[-1].lines[-1], line)
            )
            if kind == "text" and not (wraps or ends_title or questions):
                area = _table_area(line, page)
            if kind == "text" and _is_label(line, body_size):
                kind = "label"
            elif area is not None:
                if area not in tables:
                    tables[area] = []
                    pieces.append(Piece((), area, "table"))  # holds the table's place
                tables[area].append(line)
                kind = "table"
            same = kind == run_kind and (kind != "heading" or size == run_size)
            if wraps or same and kind not in ("footnote", "label") and not _apart(run, line):
                run.append(line)
                continue
            _close(pieces, run, run_kind, run_size)
            run, run_kind, run_size = [line], kind, size
        _close(pieces, run, run_kind, run_size)
    pieces = [
        Piece(tuple(tables[p.bbox]), p.bbox, "table") if p.kind == "table" else p for p in pieces
    ]
    return _answers_after_questions(_join_wrapped_titles(pieces), questions)


def _line_kind(line: Line, body_size: float, body_font: str) -> tuple[str, float]:
    text = line.text.strip()
    if text.startswith(NOTE_MARK):
        return "note_title", 0.0
    if _footnote(text):
        return "footnote", 0.0
    spans = [span for span in line.spans if any(char.isalnum() for char in span.text)]
    if not spans or line.vertical or len(text) > MAX_HEADING_CHARS or ALERT.match(text):
        return "text", 0.0
    span = max(spans, key=lambda s: len(s.text.strip()))
    large = span.size >= body_size * HEADING_SIZE and (span.bold or span.font != body_font)
    bold = sum(len(s.text.strip()) for s in spans if s.bold)
    square = text.startswith(SQUARE) and bold * 2 > sum(len(s.text.strip()) for s in spans)
    return ("heading", span.size) if large or square else ("text", 0.0)


def _footnote(text: str) -> re.Match | None:
    return FOOTNOTE.match(text) or LEGEND.match(text)


def _continues_footnote(run: Sequence[Line], line: Line) -> bool:
    """True for the next line of a footnote, or its text when only the mark came first."""
    last = run[-1]
    height = last.bbox[3] - last.bbox[1]
    return (
        not _footnote(line.text.strip())
        and abs(_size(line) - _size(last)) < 0.1
        and line.bbox[0] >= run[0].bbox[0] - 2
        and -height - 1 <= line.bbox[1] - last.bbox[3] <= height / 2
    )


def _is_label(line: Line, body_size: float) -> bool:
    """A short line of small print by itself: light text on a dark box, or a known wording."""
    text = line.text.strip()
    spans = [span for span in line.spans if span.text.strip()]
    if not spans or line.vertical or any(span.size >= body_size for span in spans):
        return False
    if text.endswith(".") or len(text) > MAX_LABEL_CHARS or ALERT.match(text):
        return False
    words = len(re.findall(r"[^\W\d_]", text)) > 2 and not text.startswith("(")
    return (words and all(span.light for span in spans)) or is_small_label(text)


def _join_wrapped_titles(pieces: list[Piece]) -> list[Piece]:
    """Give a heading back its second line when the PDF puts that in the next block."""
    out: list[Piece] = []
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


def _apart(run: list[Line], line: Line) -> bool:
    """True when a line is in another column than the run, such as a figure label."""
    left, right = min(r.bbox[0] for r in run), max(r.bbox[2] for r in run)
    gap = max(line.bbox[0] - right, left - line.bbox[2])
    beside = line.bbox[1] < run[-1].bbox[3] - 1 and line.bbox[3] > run[-1].bbox[1] + 1
    return gap > (COLUMN_GAP if beside else 0)


def _close(pieces: list[Piece], run: list[Line], kind: str, size: float) -> None:
    if run and kind != "table":
        pieces.append(_piece(run, kind, size))


def _piece(lines: Sequence[Line], kind: str, size: float = 0.0) -> Piece:
    box = (
        min(line.bbox[0] for line in lines),
        min(line.bbox[1] for line in lines),
        max(line.bbox[2] for line in lines),
        max(line.bbox[3] for line in lines),
    )
    return Piece(tuple(lines), box, kind, size)


def _main_span(line: Line) -> Span:
    return max(line.spans, key=lambda s: len(s.text.strip()))


def _size(line: Line) -> float:
    return _main_span(line).size


def _same_look(a: Line, b: Line) -> bool:
    return (_size(a), _main_span(a).font) == (_size(b), _main_span(b).font)


def _table_area(line: Line, page: Page) -> BBox | None:
    x, y = (line.bbox[0] + line.bbox[2]) / 2, (line.bbox[1] + line.bbox[3]) / 2
    for area in page.table_areas:
        if area[0] - 2 <= x <= area[2] + 2 and area[1] - 2 <= y <= area[3] + 2:
            return area
    return None


# --- questions and answers ------------------------------------------------------------------


def _questions(page: Page) -> list[BBox]:
    """The questions on a question-and-answer page: bold, in one column, answers beside them.

    The PDF may list every question before the first answer.
    """
    blocks = [
        block.bbox
        for block in page.text_blocks
        if block.text.strip().endswith("?") and all(_main_span(line).bold for line in block.lines)
    ]
    asked = [
        box
        for box in blocks
        if any(
            other.bbox[0] > box[2] and abs(other.bbox[1] - box[1]) < 2 * SLACK
            for other in page.text_blocks
        )
    ]
    in_column = len(asked) > 1 and max(b[0] for b in asked) - min(b[0] for b in asked) < SLACK
    return sorted(asked, key=lambda box: box[1]) if in_column else []


def _answers_after_questions(pieces: list[Piece], questions: Sequence[BBox]) -> list[Piece]:
    if not questions:
        return pieces

    def place(piece: Piece) -> tuple[int, bool]:
        started = sum(box[1] <= piece.bbox[1] + 2 * SLACK for box in questions)
        return started, piece.bbox not in questions  # the question, then its answer

    return sorted(pieces, key=place)


# --- labels ---------------------------------------------------------------------------------


def _attach_labels(split: Sequence[list[Piece]]) -> list[list[Piece]]:
    """Move each label that covers a whole heading onto that heading.

    A label just above a heading is about that heading. One just below a heading covers it only
    if the heading comes up again with another label, as the CR-V's two audio chapters do;
    otherwise a second label may follow under the same heading, so it stays with the text.
    """
    split = [_join_wrapped_labels(pieces) for pieces in split]
    above: dict[tuple[int, int], int] = {}  # (page, heading) -> label, as indexes
    below: dict[tuple[int, int], int] = {}
    for page, pieces in enumerate(split):
        headings = [i for i, piece in enumerate(pieces) if piece.kind == "heading"]
        for i, label in enumerate(pieces):
            if label.kind != "label":
                continue
            for_some = is_small_label(label.text)
            if not for_some and label.text != ALL_MODELS:
                continue
            x, top, bottom = label.bbox[0], label.bbox[1], label.bbox[3]
            for h in headings:
                box = pieces[h].bbox
                if abs(box[0] - x) < SLACK and -2 <= box[1] - bottom <= LABEL_ABOVE:
                    above[(page, h)] = i
                elif (
                    for_some
                    and abs(box[0] - x) < SLACK
                    and 0 <= top - box[3] <= LABEL_BELOW
                    and not any(
                        box[3] <= other.bbox[1] < top and other.bbox[0] < label.bbox[2]
                        for other in pieces
                    )
                ):
                    below[(page, h)] = i

    labels_of: dict[str, set[str]] = {}  # heading -> the labels found below it
    for (page, h), i in below.items():
        labels_of.setdefault(key(split[page][h].text), set()).add(split[page][i].text)
    covering = {
        (page, h): i
        for (page, h), i in below.items()
        if len(labels_of[key(split[page][h].text)]) > 1
    } | above

    out = []
    for page, pieces in enumerate(split):
        used = {i for (p, _), i in covering.items() if p == page}
        out.append(
            [
                replace(piece, label=pieces[covering[(page, i)]].text)
                if (page, i) in covering
                else piece
                for i, piece in enumerate(pieces)
                if i not in used
            ]
        )
    return out


def _join_wrapped_labels(pieces: list[Piece]) -> list[Piece]:
    """Join a label printed on two lines: "Models without" + "keyless access system"."""
    out: list[Piece] = []
    for piece in pieces:
        last = out[-1] if out else None
        if (
            last
            and last.kind == piece.kind == "label"
            and (re.search(r"\b(with|without|the)$", last.text) or piece.text[0].islower())
            and (_below(last.bbox, piece.bbox) or _right_after(last.bbox, piece.bbox))
        ):
            out[-1] = _piece([*last.lines, *piece.lines], "label")
        else:
            out.append(piece)
    return out


def _below(first: BBox, second: BBox) -> bool:
    return abs(first[0] - second[0]) < SLACK and -2 <= second[1] - first[3] <= SLACK


def _right_after(first: BBox, second: BBox) -> bool:
    """True when the second box follows on the same line, perhaps after a button's picture."""
    return abs(first[1] - second[1]) < SLACK and 0 <= second[0] - first[2] <= COLUMN_GAP


def _place_labels(pieces: list[Piece]) -> list[Piece]:
    """Put every other label on the text right below it. One with no text below it is text."""
    labels = sorted((p for p in pieces if p.kind == "label"), key=lambda p: -p.bbox[1])
    placed = [p for p in pieces if p.kind != "label"]
    tops: dict[int, BBox] = {}  # a labelled piece's id -> its topmost label
    left: list[Piece] = []
    for label in labels:  # from the bottom up, so stacked labels keep their order
        target = _labelled_line(label, placed, tops)
        if target is None:
            left.append(label)
            continue
        index, line = target
        piece = placed[index]
        if piece.kind == "table" and line > 0 and not _first_row(piece, line):
            marked = replace(label.lines[0], spans=_one_span(label, f"{label.text}: "))
            lines = (*piece.lines[:line], marked, *piece.lines[line:])
            placed[index] = replace(piece, lines=lines)
            continue
        if piece.kind != "table" and line > 0:
            rest = _piece(piece.lines[line:], piece.kind, piece.size)
            placed[index] = replace(
                _piece(piece.lines[:line], piece.kind, piece.size), labels=piece.labels
            )
            index += 1
            placed.insert(index, rest)
            piece = rest
        placed[index] = replace(piece, labels=(label.text, *piece.labels))
        tops[id(placed[index])] = label.bbox
    for label in left:
        if is_small_label(label.text) and _place_in_row(label, left, placed):
            continue
        before = [p for p in pieces[: pieces.index(label)] if p.kind != "label"]
        placed.insert(_index_of_last(before, placed), replace(label, kind="text"))
    return _share_table_labels(placed)


def _labelled_line(
    label: Piece, pieces: Sequence[Piece], tops: dict[int, BBox]
) -> tuple[int, int] | None:
    """The (piece, line) closest below a label, starting near the same place on the page."""
    best: tuple[float, int, int] | None = None
    for i, piece in enumerate(pieces):
        for j, line in enumerate(piece.lines):
            box = line.bbox
            if j == 0 and id(piece) in tops:
                box = tops[id(piece)]
            gap = box[1] - label.bbox[3]
            if gap < -3 or abs(box[0] - label.bbox[0]) > LABEL_INDENT or line.vertical:
                continue
            if best is None or gap < best[0]:
                best = (gap, i, j)
    if best is None or pieces[best[1]].kind not in ("text", "table"):
        return None
    # The wording "U.S. models" can stand well above the table it's for.
    if best[0] > LABEL_GAP and not is_small_label(label.text):
        return None
    return best[1], best[2]


def _place_in_row(label: Piece, others: Sequence[Piece], pieces: list[Piece]) -> bool:
    """Put a label from a table's first column in front of its row. False if it has none.

    Two labels stacked in one cell tell two pictures apart, so neither is about the whole row.
    """
    for index, piece in enumerate(pieces):
        x0, y0, x1, y1 = piece.bbox
        if piece.kind != "table" or not (x0 <= label.bbox[0] <= x1 and y0 <= label.bbox[1] <= y1):
            continue

        def beside(box: BBox, table: Piece = piece) -> list[int]:
            return [
                i
                for i, line in enumerate(table.lines)
                if line.bbox[0] >= box[2] and abs(line.bbox[1] - box[1]) <= SLACK
            ]

        row = beside(label.bbox)
        stacked = any(
            other.bbox[1] > label.bbox[1]
            and abs(other.bbox[0] - label.bbox[0]) <= LABEL_INDENT
            and other.bbox[1] <= y1
            and not beside(other.bbox)
            for other in others
        )
        if not row or stacked:
            return False
        words = replace(label.lines[0], spans=_one_span(label, label.text), bbox=label.bbox)
        lines = (*piece.lines[: row[0]], words, *piece.lines[row[0] :])
        pieces[index] = replace(piece, lines=lines)
        return True
    return False


def _first_row(table: Piece, index: int) -> bool:
    return table.lines[index].bbox[1] <= min(line.bbox[1] for line in table.lines) + 3


def _one_span(label: Piece, text: str) -> tuple[Span, ...]:
    return (replace(label.lines[0].spans[0], text=text),)


def _index_of_last(before: Sequence[Piece], placed: Sequence[Piece]) -> int:
    """Where to put back a label: after the last of the pieces that came before it."""
    for piece in reversed(before):
        for index in range(len(placed) - 1, -1, -1):
            if placed[index].lines[-1:] == piece.lines[-1:]:
                return index + 1
    return 0


def _share_table_labels(pieces: list[Piece]) -> list[Piece]:
    """A label above one of two side-by-side tables is for both."""
    tables = [p for p in pieces if p.kind == "table"]
    out = []
    for piece in pieces:
        if piece.kind == "table" and not piece.labels:
            beside = [t for t in tables if t.labels and abs(t.bbox[1] - piece.bbox[1]) <= SLACK]
            if beside and all(is_small_label(label) for label in beside[0].labels):
                piece = replace(piece, labels=beside[0].labels)
        out.append(piece)
    return out


def key(title: str) -> str:
    """A title in a form that can be compared: no marks, spacing, punctuation or case."""
    return re.sub(r"\W+", "", re.sub(r"\*\d*", "", title)).casefold()
