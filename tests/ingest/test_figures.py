"""Cutting pictures out of their pages, and the report that shows them."""

import pymupdf

from pitstop.ingest.figures import MAX_WIDTH, Crop, crop_figures, figure_report
from pitstop.ingest.pages import Figure, Page

RED, BLUE = (255, 0, 0), (0, 0, 255)


def page(source_file: str, index: int, *figures: Figure, printed: str | None = None) -> Page:
    return Page(index + 1, source_file, index, printed, 596, 420, (), (), figures=figures)


def two_colours(path):
    """A PDF whose first page is red and second page is blue."""
    doc = pymupdf.open()
    for colour in (RED, BLUE):
        sheet = doc.new_page(width=596, height=420)
        sheet.draw_rect(sheet.rect, color=None, fill=[c / 255 for c in colour])
    doc.save(path)


def test_each_picture_is_cut_from_its_own_page(tmp_path):
    two_colours(tmp_path / "a.pdf")
    two_colours(tmp_path / "b.pdf")
    figure = Figure((100, 100, 171, 136))

    crops = list(
        crop_figures(
            [page("a.pdf", 1, figure), page("b.pdf", 0, figure), page("b.pdf", 1)], tmp_path
        )
    )

    assert [crop.page.source_file for crop in crops] == ["a.pdf", "b.pdf"]
    assert [crop.pixels.pixel(50, 50) for crop in crops] == [BLUE, RED]
    # A margin of one point each side, at 200 dots an inch.
    assert abs(crops[0].pixels.width - 73 / 72 * 200) <= 2


def test_symbols_are_sharper_and_wide_pictures_are_capped(tmp_path):
    two_colours(tmp_path / "a.pdf")
    small, wide = (100, 100, 130, 130), (0, 0, 596, 300)

    symbol, picture, whole = crop_figures(
        [page("a.pdf", 0, Figure(small, kind="symbol"), Figure(small), Figure(wide))], tmp_path
    )

    assert symbol.pixels.width > 1.9 * picture.pixels.width
    assert MAX_WIDTH <= whole.pixels.width <= MAX_WIDTH + 1


def test_the_report_shows_symbols_first_with_their_names():
    pixels = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 4), False)
    pixels.clear_with(90)
    picture, symbol = Figure((0, 0, 50, 50)), Figure((0, 0, 9, 9), "symbol", "Brake <Red>")

    report = figure_report(
        [
            Crop(page("a.pdf", 0), picture, pixels),
            Crop(page("a.pdf", 6, printed="5"), symbol, pixels),
        ],
        "2022-honda-cr-v",
    )

    assert report.index("p. 5: Brake &lt;Red&gt;") < report.index("PDF page 1<")
    assert "Symbols in tables (1)" in report and "Other pictures (1)" in report
    assert report.count("data:image/jpeg;base64,/9j/") == 2
