"""Cutting pictures out of their pages, and the report that shows them."""

import pymupdf
from PIL import Image

from pitstop.ingest.figures import MAX_WIDTH, Crop, crop_figures, figure_report
from pitstop.ingest.loaders.pdf_single import read_pdf
from pitstop.ingest.pages import Figure, Line, Page, Span
from pitstop.ingest.picture_files import PictureFolder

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
    assert [crop.image.getpixel((50, 50)) for crop in crops] == [BLUE, RED]
    # A margin of one point each side, at 200 dots an inch.
    assert abs(crops[0].image.width - 73 / 72 * 200) <= 2


def test_a_picture_on_a_turned_page_is_cut_out_whole(tmp_path):
    doc = pymupdf.open()
    sheet = doc.new_page(width=596, height=420)
    sheet.draw_rect(pymupdf.Rect(40, 60, 240, 160), color=None, fill=(0.8, 0.8, 0.8))
    sheet.draw_oval(pymupdf.Rect(60, 70, 220, 150), color=None, fill=(0, 0, 0))
    sheet.set_rotation(90)
    doc.save(tmp_path / "a.pdf")

    [crop] = crop_figures(read_pdf(tmp_path / "a.pdf", source_file="a.pdf", layout=True), tmp_path)

    assert crop.image.height > 1.8 * crop.image.width  # it lay flat before the page was turned
    middle = crop.image.getpixel((crop.image.width // 2, crop.image.height // 2))
    assert max(middle) < 20


def test_symbols_are_sharper_and_wide_pictures_are_capped(tmp_path):
    two_colours(tmp_path / "a.pdf")
    small, wide = (100, 100, 130, 130), (0, 0, 596, 300)

    symbol, picture, whole = crop_figures(
        [page("a.pdf", 0, Figure(small, kind="symbol"), Figure(small), Figure(wide))], tmp_path
    )

    assert symbol.image.width > 1.9 * picture.image.width
    assert MAX_WIDTH <= whole.image.width <= MAX_WIDTH + 1


def test_a_symbol_comes_out_the_same_wherever_it_is_printed(tmp_path):
    """Otherwise each of its repeats would be saved as another picture."""
    places = [(50, 50), (200.3, 161.7), (321.45, 300.21)]
    doc = pymupdf.open()
    sheet = doc.new_page(width=596, height=420)
    for x, y in places:
        sheet.draw_oval(pymupdf.Rect(x + 3, y + 3, x + 17, y + 11), fill=(0, 0, 0))
    doc.save(tmp_path / "a.pdf")
    figures = [Figure((x, y, x + 20, y + 14), kind="symbol") for x, y in places]

    crops = list(crop_figures([page("a.pdf", 0, *figures)], tmp_path))

    folder = PictureFolder(tmp_path, "Honda")
    assert len({folder.add(crop.image) for crop in crops}) == 1


def test_the_report_shows_symbols_first_with_their_names():
    image = Image.new("RGB", (4, 4), "gray")
    name = Line((Span("Brake <Red>", "Sans", 9, False),), (0, 0, 50, 9))
    picture, symbol = Figure((0, 0, 50, 50)), Figure((0, 0, 9, 9), "symbol", (name,))

    report = figure_report(
        [
            Crop(page("a.pdf", 0), picture, image),
            Crop(page("a.pdf", 6, printed="5"), symbol, image),
        ],
        "2022-honda-cr-v",
    )

    assert report.index("p. 5: Brake &lt;Red&gt;") < report.index("PDF page 1<")
    assert "Symbols in tables (1)" in report and "Other pictures (1)" in report
    assert report.count("data:image/jpeg;base64,/9j/") == 2
