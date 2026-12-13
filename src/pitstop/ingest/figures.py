"""Cuts a manual's pictures out of its pages, and lists them in a report to look through.

Each picture is drawn from the PDF at print quality, so the tiles, lines and labels it's made of
come out as the reader sees them.
"""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from html import escape
from io import BytesIO
from itertools import groupby
from pathlib import Path

import pymupdf
from PIL import Image

from pitstop.ingest.loaders.pdf_single import open_pdf
from pitstop.ingest.pages import Figure, Page

DPI = {"picture": 200, "symbol": 400}  # symbols are under half an inch wide
MAX_WIDTH = 1024  # pixels
MARGIN = 1.0  # points left around a picture, so its frame isn't cut off

STYLE = """
body { font: 14px system-ui, sans-serif; margin: 24px; color: #222; background: #fff }
h2 { margin-top: 40px }
section { display: flex; flex-wrap: wrap; gap: 16px }
figure { margin: 0; width: 260px }
img { max-width: 260px; max-height: 220px; border: 1px solid #ccc }
.symbols figure { width: 150px }
.symbols img { max-width: 110px; max-height: 110px }
figcaption { margin-top: 4px; font-size: 12px }
"""


@dataclass(frozen=True)
class Crop:
    """A picture cut out of its page."""

    page: Page
    figure: Figure
    image: Image.Image


def crop_figures(pages: Sequence[Page], manuals_dir: Path) -> Iterator[Crop]:
    """Every picture on these pages, in reading order, drawn from its PDF."""
    for source_file, group in groupby(pages, key=lambda page: page.source_file):
        with open_pdf(manuals_dir / source_file) as doc:
            for page in group:
                for figure in page.figures:
                    yield Crop(page, figure, _draw(doc[page.source_index], figure))


def _draw(page: pymupdf.Page, figure: Figure) -> Image.Image:
    area = (pymupdf.Rect(figure.bbox) + (-MARGIN, -MARGIN, MARGIN, MARGIN)) & page.rect
    zoom = min(DPI[figure.kind] / 72, MAX_WIDTH / area.width)
    # Pixels are counted from the picture's own corner, not the page's. So a symbol comes out
    # the same wherever it's printed, and `picture_files.py` can see that it's a repeat.
    from_corner = pymupdf.Matrix(zoom, 0, 0, zoom, -area.x0 * zoom, -area.y0 * zoom)
    drawn = page.get_pixmap(matrix=from_corner, clip=area, alpha=False)
    return Image.frombytes("RGB", (drawn.width, drawn.height), drawn.samples)


def figure_report(crops: Sequence[Crop], vehicle_id: str) -> str:
    """One web page with every picture in it: the symbols first, then the rest by page."""
    symbols = [crop for crop in crops if crop.figure.kind == "symbol"]
    pictures = [crop for crop in crops if crop.figure.kind != "symbol"]
    return "\n".join(
        [
            "<!doctype html>",
            f'<html lang="en"><meta charset="utf-8"><title>Pictures: {escape(vehicle_id)}</title>',
            f"<style>{STYLE}</style>",
            f"<h1>Pictures: {escape(vehicle_id)}</h1>",
            f"<h2>Symbols in tables ({len(symbols)})</h2>",
            "<p>Each is named by the first text in its table row.</p>",
            '<section class="symbols">',
            *(_entry(crop) for crop in symbols),
            "</section>",
            f"<h2>Other pictures ({len(pictures)})</h2>",
            "<section>",
            *(_entry(crop) for crop in pictures),
            "</section></html>",
            "",
        ]
    )


def _entry(crop: Crop) -> str:
    printed = crop.page.printed_page
    where = f"p. {printed}" if printed else f"PDF page {crop.page.source_index + 1}"
    caption = f"{where}: {crop.figure.name}" if crop.figure.name else where
    file = BytesIO()
    crop.image.save(file, "JPEG", quality=70)
    picture = b64encode(file.getvalue()).decode()
    return (
        f'<figure><img src="data:image/jpeg;base64,{picture}" alt="" loading="lazy">'
        f"<figcaption>{escape(caption)}</figcaption></figure>"
    )
