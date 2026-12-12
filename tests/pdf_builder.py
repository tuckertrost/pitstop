"""Builds small PDFs for ingest tests, so no real (copyrighted) manual is needed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf

WIDTH, HEIGHT = 596, 420  # landscape, like Honda's manuals


@dataclass(frozen=True)
class Text:
    """Text placed with its baseline starting at (x, y)."""

    x: float
    y: float
    text: str
    size: float = 9
    bold: bool = False
    rotate: int = 0


@dataclass(frozen=True)
class Image:
    rect: tuple[float, float, float, float]


@dataclass(frozen=True)
class Table:
    """A ruled table, its top-left corner at (x, y)."""

    x: float
    y: float
    rows: Sequence[Sequence[str]]
    column_width: float = 100
    row_height: float = 16


Item = Text | Image | Table


def build_pdf(
    path: Path,
    pages: Sequence[Sequence[Item]],
    *,
    toc: Sequence[list] = (),
) -> Path:
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=WIDTH, height=HEIGHT)
        for item in items:
            if isinstance(item, Image):
                pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 3), False)
                pixmap.clear_with(200)
                page.insert_image(pymupdf.Rect(item.rect), pixmap=pixmap)
            elif isinstance(item, Table):
                _draw_table(page, item)
            else:
                page.insert_text(
                    (item.x, item.y),
                    item.text,
                    fontsize=item.size,
                    fontname="hebo" if item.bold else "helv",
                    rotate=item.rotate,
                )
    if toc:
        doc.set_toc(list(toc))
    doc.save(path)
    doc.close()
    return path


def manual_page(printed: int | None, *body: Item, header: str = "uuDrivinguTires") -> list[Item]:
    """A page laid out like a Honda manual page: breadcrumb header, body, page number."""
    items: list[Item] = [Text(37, 20, header, size=7.5), *body]
    if printed is not None:
        items.append(Text(570 if printed % 2 else 13, 407, str(printed), size=10))
    return items


def _draw_table(page: pymupdf.Page, table: Table) -> None:
    for r, row in enumerate(table.rows):
        for c, text in enumerate(row):
            x, y = table.x + c * table.column_width, table.y + r * table.row_height
            page.draw_rect(pymupdf.Rect(x, y, x + table.column_width, y + table.row_height))
            page.insert_text((x + 4, y + 11), text, fontsize=9, fontname="helv")
