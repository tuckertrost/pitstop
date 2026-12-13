"""The `pdf_single` loader: a manual that is one PDF (Honda, GM, Ford).

Reads every page with PyMuPDF into the clean page record: text with font, size, boldness
and position, embedded images, and the printed page number. `read_pdf` is shared with
`pdf_multi`, which reads several PDFs and joins their pages.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from pitstop.ingest.loaders import ManualLoadError
from pitstop.ingest.loaders.pdf_figures import (
    find_figures,
    has_loose_symbols,
    read_shapes,
    without_repeats,
)
from pitstop.ingest.loaders.pdf_tables import find_table_areas
from pitstop.ingest.page_numbers import assign_printed_pages, number_candidates
from pitstop.ingest.pages import BBox, Bookmark, ImageBlock, Line, Manual, Page, Span, TextBlock
from pitstop.vehicles import ManualConfig

# Text, ligatures and whitespace as the PDF has them, without image bytes (images are
# listed separately, without their data).
TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
LIGHT = 200  # out of 255, in red, green and blue: text meant for a dark background


def load(manual: ManualConfig, manuals_dir: Path) -> Manual:
    """Load a `pdf_single` manual: exactly one file, under `manuals_dir`."""
    if len(manual.files) != 1:
        raise ManualLoadError(
            f"pdf_single needs exactly one file, got {len(manual.files)}; "
            "use pdf_multi for a manual split into several PDFs"
        )
    [name] = manual.files
    path = manuals_dir / name
    return Manual(
        pages=tuple(read_pdf(path, source_file=name, layout=True)),
        bookmarks=tuple(read_bookmarks(path)),
    )


def read_pdf(
    path: Path, *, source_file: str, first_position: int = 1, layout: bool = False
) -> list[Page]:
    """Read one PDF into pages numbered from `first_position`.

    `layout` also finds where the tables and pictures are, which is slow (about 40 seconds for
    670 pages).
    """
    with open_pdf(path) as doc:
        raw = [_read_page(page) for page in doc]
        areas = [
            find_table_areas(page, blocks) if layout else ()
            for page, (_, _, blocks, _) in zip(doc, raw, strict=True)
        ]
        shapes = without_repeats([read_shapes(page) for page in doc], areas) if layout else []
    figures = (
        [
            find_figures(drawn, blocks, tables, (width, height))
            for drawn, tables, (width, height, blocks, _) in zip(shapes, areas, raw, strict=True)
        ]
        if layout
        else [()] * len(raw)
    )

    printed = assign_printed_pages(
        [number_candidates(blocks, height) for _, height, blocks, _ in raw]
    )
    return [
        Page(
            position=first_position + index,
            source_file=source_file,
            source_index=index,
            printed_page=printed[index],
            width=width,
            height=height,
            text_blocks=blocks,
            image_blocks=images,
            table_areas=areas[index],
            figures=figures[index],
            loose_symbols=layout and has_loose_symbols(shapes[index], areas[index]),
        )
        for index, (width, height, blocks, images) in enumerate(raw)
    ]


def _read_page(
    page: pymupdf.Page,
) -> tuple[float, float, tuple[TextBlock, ...], tuple[ImageBlock, ...]]:
    blocks = []
    for block in page.get_text("dict", flags=TEXT_FLAGS)["blocks"]:
        if block["type"] != 0:
            continue
        lines = tuple(line for line in (_line(raw) for raw in block["lines"]) if line.text.strip())
        if lines:
            blocks.append(TextBlock(lines=lines, bbox=_bbox(block["bbox"])))

    images = tuple(
        ImageBlock(
            bbox=_bbox(info["bbox"]),
            width=info["width"],
            height=info["height"],
            xref=info.get("xref", 0),
        )
        for info in page.get_image_info(xrefs=True)
    )
    return round(page.rect.width, 1), round(page.rect.height, 1), tuple(blocks), images


def _line(raw: dict) -> Line:
    spans = tuple(
        Span(
            text=span["text"],
            font=span["font"],
            size=round(span["size"], 1),
            bold=bool(span["flags"] & pymupdf.TEXT_FONT_BOLD),
            light=all(span["color"] >> shift & 255 >= LIGHT for shift in (0, 8, 16)),
        )
        for span in raw["spans"]
        if span["text"]
    )
    direction_x = raw["dir"][0]
    return Line(spans=spans, bbox=_bbox(raw["bbox"]), vertical=abs(direction_x) < 0.5)


def _bbox(values) -> BBox:
    x0, y0, x1, y1 = (round(float(v), 1) for v in values)
    return (x0, y0, x1, y1)


def read_bookmarks(path: Path, *, first_position: int = 1) -> list[Bookmark]:
    """The PDF's bookmarks, pointing at pages numbered from `first_position`.

    Bookmarks that point nowhere are skipped.
    """
    with open_pdf(path) as doc:
        toc = doc.get_toc(simple=True)
    return [
        Bookmark(level, title, first_position + page - 1) for level, title, page in toc if page >= 1
    ]


def open_pdf(path: Path) -> pymupdf.Document:
    """Open a PDF with its pages upright, or raise ManualLoadError saying what's wrong with it."""
    if not path.is_file():
        raise ManualLoadError(f"Manual file not found: {path}")
    # PyMuPDF also opens HTML, images and e-books, even when told the file is a PDF, so a
    # saved sign-in page would load as a one-page "manual". Check the PDF signature first.
    with path.open("rb") as file:
        if b"%PDF-" not in file.read(1024):
            raise ManualLoadError(f"{path} is not a readable PDF: it has no PDF signature")
    try:
        doc = pymupdf.open(path, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ManualLoadError(f"{path} is not a readable PDF: {exc}") from exc
    if doc.needs_pass:
        doc.close()
        raise ManualLoadError(f"{path} is password protected")
    for page in doc:
        if page.rotation:
            # Positions on a turned page don't match how it's shown. This makes them match.
            page.remove_rotation()
    return doc
