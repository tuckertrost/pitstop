"""Finds where a PDF page has pictures: drawings, screenshots and warning-light symbols.

A manual's drawing is rarely one image. It's built from image tiles, vector shapes and text
labels, and a warning light is often only vector shapes in a table cell. So this looks for
"ink", which is any image or any shape that isn't a plain box or line, and then:

- ink inside a framed or shaded box is one picture, as big as the box, labels included;
- ink inside a table cell is a symbol, named by the text in the rest of its row;
- other ink that's close together is one picture, with the labels its pointer lines lead to.

Boxes full of text (warnings, notes) aren't pictures, and neither are small icons in a line of
text or the marks repeated on every page.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import pymupdf

from pitstop.ingest.pages import BBox, Figure, Line, TextBlock

REPEATED = 0.1  # a shape in the same place on this share of pages is part of the page design
MIN_REPEATS = 5
TINT_PIXELS = 2  # an image this narrow or low is a solid colour or a line
LINE = 1.5  # points: a shape this thin is a line
EDGE = 2.0  # points: boxes this close touch
GAP = 8.0  # points between the parts of one picture
REACH = 8.0  # points from the end of a pointer line to its label
MIN_PICTURE = 30.0  # points, both ways: smaller ones are icons in a line of text
MIN_SYMBOL = 10.0  # points: the longer side of a symbol in a table cell
BESIDE = 60.0  # points: a column of warning lights is about this wide
MAX_SHARE = 0.75  # a box covering more of the page than this is a background
MOSTLY = 0.6  # ink is in a box when this share of it is: an image can be cut off by its frame
NESTED = 3.0  # a box up to this many times bigger than the one inside it is its frame
MAX_LABELS = 0.5  # a box, or a picture with its labels, with more of its area under text is text
MAX_TEXT = 0.35  # the same for a picture without a box or labels


@dataclass(frozen=True)
class Shapes:
    """What's drawn on one page, apart from its text."""

    ink: tuple[BBox, ...]  # images, and shapes that aren't plain boxes
    boxes: tuple[BBox, ...]  # plain rectangles: frames, table cells, backgrounds
    lines: tuple[BBox, ...] = ()  # straight lines, such as those from a picture to its labels


def read_shapes(page: pymupdf.Page) -> Shapes:
    """The page's images and vector shapes, cut off at the page's edges."""
    edges = page.rect
    ink, boxes, lines = [], [], []
    for image in page.get_image_info():
        if min(image["width"], image["height"]) > TINT_PIXELS:
            ink.append(pymupdf.Rect(image["bbox"]) & edges)
    for drawing in page.get_drawings():
        shape = pymupdf.Rect(drawing["rect"]) & edges
        if not _is_plain(drawing["items"]):
            ink.append(shape)
        elif min(shape.width, shape.height) > LINE:
            boxes.append(shape)
        else:
            lines.append(shape)
    return Shapes(_boxes(ink), _boxes(boxes), _boxes(lines))


def without_repeats(pages: Sequence[Shapes], tables: Sequence[Sequence[BBox]]) -> list[Shapes]:
    """The pages' shapes without those in the same place on many pages, such as side tabs.

    Those in the page's `tables` are kept. In a short PDF, the same table on every page can have
    its warning lights in the same places.
    """
    limit = max(MIN_REPEATS, REPEATED * len(pages))
    seen = Counter(shape for page in pages for shape in {*page.ink, *page.boxes, *page.lines})

    def rare(shapes: Iterable[BBox], areas: Sequence[BBox]) -> tuple[BBox, ...]:
        return tuple(
            shape
            for shape in shapes
            if seen[shape] < limit or any(_inside(shape, area, EDGE) for area in areas)
        )

    return [
        Shapes(rare(page.ink, areas), rare(page.boxes, areas), rare(page.lines, areas))
        for page, areas in zip(pages, tables, strict=True)
    ]


def has_loose_symbols(shapes: Shapes, tables: Sequence[BBox]) -> bool:
    """True if a table on the page has a picture that isn't in one of its boxes.

    That happens when its rows are drawn with lines. Their cells aren't known, so a warning light
    there has no name, and a small one isn't found at all. The table's area can also leave out a
    first column with no text in it, so this looks beside the table too.
    """
    return any(
        _inside(ink, (table[0] - BESIDE, table[1], table[2] + BESIDE, table[3]), EDGE)
        and max(_width(ink), _height(ink)) >= MIN_SYMBOL
        and not any(_share(ink, box) >= MOSTLY for box in shapes.boxes if _inside(box, table, EDGE))
        for table in tables
        for ink in shapes.ink
    )


def find_figures(
    shapes: Shapes, blocks: Sequence[TextBlock], tables: Sequence[BBox], page: tuple[float, float]
) -> tuple[Figure, ...]:
    """The pictures on a page of this width and height, from top to bottom."""
    text = [line.bbox for block in blocks for line in block.lines if line.text.strip()]
    frames = sorted(
        (
            box
            for box in set(shapes.boxes)
            if _area(box) <= MAX_SHARE * page[0] * page[1] and _covered(box, text) <= MAX_LABELS
        ),
        key=_area,
    )
    framed: dict[BBox, list[BBox]] = {}
    loose: list[BBox] = []
    for ink in shapes.ink:
        home = next((frame for frame in frames if _share(ink, frame) >= MOSTLY), None)
        if home:
            framed.setdefault(home, []).append(ink)
        else:
            loose.append(ink)

    figures: list[Figure] = []
    pictures: list[BBox] = []
    for frame, inks in framed.items():
        if any(_inside(frame, table, EDGE) for table in tables):
            figure = _in_a_cell(frame, inks, framed, shapes.boxes, tables, blocks)
            figures += [figure] if figure else []
        else:
            # A screen inside a drawing has its own box, so take the box around that one.
            around = [f for f in frames if _inside(frame, f, EDGE)]
            pictures.append([f for f in around if _area(f) <= NESTED * _area(frame)][-1])
    # Text is never a picture, so loose ink under it (a highlight, an icon) doesn't count.
    pictures += [
        group
        for group in _join(loose, lambda a, b: _overlaps(a, b, GAP))
        if _covered(group, text) <= MAX_TEXT
    ]
    pictures = [
        picture
        if any(_overlaps(picture, table, 0) for table in tables)
        else _with_labels(picture, shapes.lines, text)
        for picture in _join(pictures, lambda a, b: _overlaps(a, b, 0))
        if min(_width(picture), _height(picture)) >= MIN_PICTURE
    ]
    figures += [
        Figure(picture)
        for picture in _join(pictures, lambda a, b: _overlaps(a, b, 0))
        if not any(_inside(picture, figure.bbox, EDGE) for figure in figures)
    ]
    return tuple(sorted(figures, key=lambda figure: (figure.bbox[1], figure.bbox[0])))


def _with_labels(picture: BBox, lines: Sequence[BBox], text: Sequence[BBox]) -> BBox:
    """The picture grown to take in the labels that lines lead to, outside it."""
    left = [line for line in lines if not _inside(line, picture, 0)]
    # A pointer runs into the picture. A line along its edge is only an outline.
    reached = [line for line in left if _overlaps(line, picture, -EDGE)]
    for line in reached:  # a pointer with a bend is several lines
        reached += [
            other for other in left if other not in reached and _overlaps(line, other, LINE)
        ]
    labels = [
        label
        for label in text
        if not _inside(label, picture, 0)
        and any(
            _overlaps((x, y, x, y), label, REACH) and not _inside((x, y, x, y), picture, 0)
            for x0, y0, x1, y1 in reached
            for x, y in ((x0, y0), (x1, y1))
        )
    ]
    if not labels:
        return picture
    whole = _around([picture, *reached, *labels])
    return whole if _covered(whole, text) <= MAX_LABELS else picture


def _in_a_cell(
    cell: BBox,
    inks: Sequence[BBox],
    framed: dict[BBox, list[BBox]],
    boxes: Sequence[BBox],
    tables: Sequence[BBox],
    blocks: Sequence[TextBlock],
) -> Figure | None:
    """The picture in a table cell, with any labels around it, named by its row.

    One that starts the row is a symbol, and the text after it is its name. One after that is a
    message that belongs to it, unless the row's columns start over: some tables have two lights
    in each row.
    """
    if max(_width(_around(inks)), _height(_around(inks))) < MIN_SYMBOL:
        return None
    table = next(table for table in tables if _inside(cell, table, EDGE))
    row = [
        box
        for box in boxes
        if _inside(box, table, EDGE)
        and (box[2] <= cell[0] + EDGE or box[0] >= cell[2] - EDGE)
        and _shared_height(box, cell) >= 0.6 * min(_height(box), _height(cell))
    ]
    names = sorted(
        ((box, name) for box in row if box not in framed and (name := _lines_in(box, blocks))),
        key=lambda named: (named[0][0], _area(named[0])),
    )
    if not names:
        return Figure(_around(inks))
    beside, name = names[0]
    kind = "symbol" if cell[0] < beside[0] else "picture"
    if kind == "picture":
        first = min(row)
        after = [named for named in names if 0 <= named[0][0] - cell[2] + EDGE <= 2 * EDGE]
        if first in framed and abs(_width(first) - _width(cell)) <= EDGE and after:
            kind, (_, name) = "symbol", after[0]
    labels = [line.bbox for line in _lines_in(cell, blocks)]
    return Figure(_around([*inks, *labels]), kind=kind, name_lines=name)


def _lines_in(box: BBox, blocks: Sequence[TextBlock]) -> tuple[Line, ...]:
    return tuple(
        line
        for block in blocks
        for line in block.lines
        if line.text.strip() and _inside(line.bbox, box, EDGE)
    )


def _is_plain(items: Sequence[tuple]) -> bool:
    """True for a rectangle or a straight line, drawn as either."""
    for kind, *points in items:
        if kind == "re":
            continue
        if kind != "l":
            return False
        start, end = points[:2]
        if abs(start.x - end.x) > 0.1 and abs(start.y - end.y) > 0.1:
            return False
    return len(items) <= 5


def _join(boxes: Iterable[BBox], belong: Callable[[BBox, BBox], bool]) -> list[BBox]:
    """Merge boxes that belong together, until none do."""
    out: list[BBox] = []
    for box in boxes:
        while near := [other for other in out if belong(box, other)]:
            out = [other for other in out if other not in near]
            box = _around([box, *near])
        out.append(box)
    return out


def _overlaps(a: BBox, b: BBox, gap: float) -> bool:
    return a[0] < b[2] + gap and b[0] < a[2] + gap and a[1] < b[3] + gap and b[1] < a[3] + gap


def _inside(inner: BBox, outer: BBox, slack: float) -> bool:
    return (
        inner[0] >= outer[0] - slack
        and inner[1] >= outer[1] - slack
        and inner[2] <= outer[2] + slack
        and inner[3] <= outer[3] + slack
    )


def _share(inner: BBox, outer: BBox) -> float:
    """The share of `inner` that's inside `outer`. A shape with no area counts as a point."""
    if not _area(inner):
        return float(_inside(inner, outer, EDGE))
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, _shared_height(inner, outer))
    return width * height / _area(inner)


def _covered(box: BBox, text: Sequence[BBox]) -> float:
    """The share of a box that lies under lines of text."""
    under = sum(_share(box, line) for line in text)
    return under if _area(box) else 1.0


def _shared_height(a: BBox, b: BBox) -> float:
    return min(a[3], b[3]) - max(a[1], b[1])


def _width(box: BBox) -> float:
    return box[2] - box[0]


def _height(box: BBox) -> float:
    return box[3] - box[1]


def _area(box: BBox) -> float:
    return _width(box) * _height(box)


def _around(boxes: Sequence[BBox]) -> BBox:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _boxes(rects: Iterable[pymupdf.Rect]) -> tuple[BBox, ...]:
    """Each rectangle once, rounded, leaving out the empty ones (those off the page)."""
    found = (
        (round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1))
        for r in rects
        if not r.is_empty
    )
    return tuple(dict.fromkeys(found))
