"""Finds where a PDF page has tables.

PyMuPDF's own table finder misses tables drawn without full grid lines, so this also looks
for two common designs: rows of shaded cells, and columns between horizontal rules. A missed
table would be read as loose lines, and a value could land beside the wrong item.

Only the areas are kept. PyMuPDF's cells merge side-by-side tables and lump rows together,
which in a fuse table could put the wrong rating beside a fuse.
"""

from __future__ import annotations

from collections.abc import Sequence

import pymupdf

from pitstop.ingest.pages import BBox, TextBlock

TOP_SHARE = 0.08  # a rule this near the top of the page sits under the running header
RULE_HEIGHT = 1.5  # points: a filled shape this thin is a line
RULE_WIDTH = 60.0
DARK = 0.6  # at most this much of every colour
CELL_WIDTH, CELL_HEIGHT = 30.0, 9.0  # a shaded cell is at least this big
CELL_SHARE = 0.75  # and at most this share of the page width and height
EDGE = 3.0  # points: edges this close together line up
MIN_RULES = 3
SHARED = 0.1  # areas that share more than this are parts of one table
HEADER_HEIGHT = 40.0  # points: at most this far between the rules around a header row


def find_table_areas(page: pymupdf.Page, blocks: Sequence[TextBlock]) -> tuple[BBox, ...]:
    """The area of each table on the page."""
    found = [_box(table.bbox) for table in page.find_tables().tables]
    shapes = [
        (_box(d["rect"]), d["fill"])
        for d in page.get_drawings()
        if d["type"] in ("f", "fs") and d["fill"]
    ]
    shaded = _join_overlapping(_shaded_areas(shapes, page))
    whole: list[BBox] = []
    for area in found:
        parts = [part for part in shaded if _overlap(part, area) > 0.5]
        whole += [] if _stacked(parts, area) else [area]
    # Where both found a table, PyMuPDF's area can leave out its header row, so take them all.
    ruled = _ruled_areas(shapes, page.rect.height, blocks)
    return tuple(_join_overlapping([*whole, *ruled, *shaded]))


def _stacked(parts: Sequence[BBox], area: BBox) -> bool:
    """True when an area that was found as one table is really several, one above another.

    Each can have its own label: "Models without keyless access system", then "Models with".
    """
    height = sum(part[3] - part[1] for part in parts)
    wide = all(part[2] - part[0] >= (area[2] - area[0]) * 0.9 for part in parts)
    return len(parts) > 1 and wide and height >= (area[3] - area[1]) * 0.8


def _join_overlapping(areas: Sequence[BBox]) -> list[BBox]:
    out: list[BBox] = []
    for area in areas:
        while touching := [other for other in out if _share(area, other) > SHARED]:
            out = [other for other in out if other not in touching]
            area = _around([area, *touching])
        out.append(area)
    return out


def _share(a: BBox, b: BBox) -> float:
    return max(_overlap(a, b), _overlap(b, a))


def _ruled_areas(shapes, page_height: float, blocks: Sequence[TextBlock]) -> list[BBox]:
    """Tables made of horizontal rules: three or more of one width, over a row of headers.

    The header row is what tells a table from a boxed warning or a framed figure.
    """
    rules = sorted(
        {
            box
            for box, fill in shapes
            if box[3] - box[1] <= RULE_HEIGHT
            and box[2] - box[0] >= RULE_WIDTH
            and max(fill) < DARK
            and box[1] > page_height * TOP_SHARE
        },
        key=lambda box: box[1],
    )
    groups: list[list[BBox]] = []
    for rule in rules:
        for group in groups:
            if abs(group[0][0] - rule[0]) < EDGE and abs(group[0][2] - rule[2]) < EDGE:
                if rule[1] - group[-1][1] > EDGE:  # a rule can be drawn twice
                    group.append(rule)
                break
        else:
            groups.append([rule])
    return [
        _around(group)
        for group in groups
        if len(group) >= MIN_RULES
        and group[1][1] - group[0][1] <= HEADER_HEIGHT
        and _side_by_side(_around(group[:2]), blocks)
    ]


def _side_by_side(area: BBox, blocks: Sequence[TextBlock]) -> bool:
    """True when the area holds two pieces of text beside each other."""
    inside = [
        line.bbox
        for block in blocks
        for line in block.lines
        if area[0] - EDGE <= line.bbox[0]
        and line.bbox[2] <= area[2] + EDGE
        and area[1] - EDGE <= (line.bbox[1] + line.bbox[3]) / 2 <= area[3] + EDGE
    ]
    return any(
        a[2] < b[0] and min(a[3], b[3]) - max(a[1], b[1]) > EDGE for a in inside for b in inside
    )


def _shaded_areas(shapes, page: pymupdf.Page) -> list[BBox]:
    """Tables made of shaded cells: at least two rows, each of two or more touching cells."""
    cells = list(
        dict.fromkeys(
            box
            for box, fill in shapes
            if CELL_WIDTH <= box[2] - box[0] <= page.rect.width * CELL_SHARE
            and CELL_HEIGHT <= box[3] - box[1] <= page.rect.height * CELL_SHARE
            and min(fill) < 0.98
        )
    )
    rows: list[list[BBox]] = []
    for cell in sorted(cells, key=lambda c: (round(c[1]), round(c[3]), c[0])):
        last = rows[-1][-1] if rows else None
        if (
            last
            and abs(last[1] - cell[1]) <= 1
            and abs(last[3] - cell[3]) <= 1
            and abs(last[2] - cell[0]) <= EDGE
        ):
            rows[-1].append(cell)
        else:
            rows.append([cell])

    areas: list[list[BBox]] = []  # each table as its rows
    for row in (_around(row) for row in rows if len(row) > 1):
        for area in areas:
            above = area[-1]
            if (
                abs(above[0] - row[0]) < EDGE
                and abs(above[2] - row[2]) < EDGE
                and abs(row[1] - above[3]) <= EDGE
            ):
                area.append(row)
                break
        else:
            areas.append([row])
    return [_grow(_around(area), cells) for area in areas if len(area) > 1]


def _grow(area: BBox, cells: Sequence[BBox]) -> BBox:
    """Take in the cells that touch the area: those that span several rows or columns."""
    left = [cell for cell in cells if _overlap(cell, area) < 1]
    while True:
        touching = [c for c in left if _touches(c, area)]
        if not touching:
            return area
        area = _around([area, *touching])
        left = [cell for cell in left if cell not in touching]


def _touches(a: BBox, b: BBox) -> bool:
    return (
        a[0] <= b[2] + EDGE and a[2] >= b[0] - EDGE and a[1] <= b[3] + EDGE and a[3] >= b[1] - EDGE
    )


def _overlap(a: BBox, b: BBox) -> float:
    """The share of `a` that `b` covers."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    size = (a[2] - a[0]) * (a[3] - a[1])
    return width * height / size if size else 0.0


def _around(boxes: Sequence[BBox]) -> BBox:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _box(values) -> BBox:
    x0, y0, x1, y1 = (round(float(v), 1) for v in values)
    return (x0, y0, x1, y1)
