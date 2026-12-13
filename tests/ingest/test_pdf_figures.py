"""Pictures on a page: framed drawings, symbols in tables, and loose drawings with labels."""

import pymupdf
import pytest

from pitstop.ingest.loaders.pdf_single import read_pdf

BLACK, GREY, DARK = (0, 0, 0), (0.8, 0.8, 0.8), (0.3, 0.3, 0.3)


@pytest.fixture
def figures(tmp_path):
    """Draws a page with `draw(page)` and returns the figures found on it."""

    def find(draw, pages: int = 1):
        doc = pymupdf.open()
        for _ in range(pages):
            draw(doc.new_page(width=596, height=420))
        doc.save(tmp_path / "f.pdf")
        doc.close()
        pages = read_pdf(tmp_path / "f.pdf", source_file="f.pdf", layout=True)
        assert not pages[0].loose_symbols
        return pages[0].figures

    return find


def box(page, x0, y0, x1, y1, fill=GREY):
    page.draw_rect(pymupdf.Rect(x0, y0, x1, y1), color=None, fill=fill)


def blob(page, x0, y0, x1, y1, fill=BLACK):
    page.draw_oval(pymupdf.Rect(x0, y0, x1, y1), color=None, fill=fill)


def line(page, x0, y0, x1, y1):
    box(page, x0, y0, max(x1, x0 + 0.5), max(y1, y0 + 0.5), fill=BLACK)


def write(page, x, y, text):
    page.insert_text((x, y), text, fontsize=9)


def photo(page, x0, y0, x1, y1):
    pixels = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 30), False)
    pixels.clear_with(120)
    page.insert_image(pymupdf.Rect(x0, y0, x1, y1), pixmap=pixels, keep_proportion=False)


def rounded(figure) -> tuple[int, ...]:
    return tuple(round(n) for n in figure.bbox)


def test_a_framed_drawing_is_one_picture_with_its_labels(figures):
    def draw(page):
        box(page, 40, 80, 170, 180)
        photo(page, 60, 90, 110, 130)
        blob(page, 130, 140, 160, 170)  # far from the photo, but in the same frame
        write(page, 50, 175, "Lever")
        write(page, 180, 95, "Pull the lever.")

    [figure] = figures(draw)
    assert rounded(figure) == (40, 80, 170, 180)
    assert (figure.kind, figure.name) == ("picture", "")


def test_an_image_cut_off_by_its_frame_does_not_widen_it(figures):
    def draw(page):
        box(page, 40, 80, 170, 180)
        photo(page, 30, 75, 165, 185)

    assert [rounded(f) for f in figures(draw)] == [(40, 80, 170, 180)]


def test_a_screen_inside_a_drawing_belongs_to_the_drawing(figures):
    def draw(page):
        box(page, 40, 80, 170, 200)
        box(page, 50, 90, 160, 150, fill=DARK)
        blob(page, 60, 100, 100, 140, fill=(1, 1, 1))

    assert [rounded(f) for f in figures(draw)] == [(40, 80, 170, 200)]


def test_framed_drawings_side_by_side_stay_apart(figures):
    def draw(page):
        for x in (40, 144):
            box(page, x, 80, x + 100, 180)
            blob(page, x + 20, 100, x + 80, 160)

    assert [rounded(f) for f in figures(draw)] == [(40, 80, 140, 180), (144, 80, 244, 180)]


def test_a_symbol_in_a_table_is_named_by_its_row(figures):
    """A warning light is shapes in the first cell. The message screen beside it isn't one."""

    def draw(page):
        columns = [(40, 90), (90, 190), (190, 390), (390, 450)]
        rows = [(80, 98, ["Indicator", "Name", "Explanation", "Message"])]
        rows += [(98, 148, ["", "Low Fuel Indicator", "Comes on when fuel is low.", ""])]
        rows += [(148, 198, ["", "Low Oil Indicator", "Stop in a safe place.", ""])]
        for y0, y1, texts in rows:
            for (x0, x1), text in zip(columns, texts, strict=True):
                box(page, x0, y0, x1, y1, fill=GREY if text else DARK)
                write(page, x0 + 4, y0 + 12, text)
        blob(page, 55, 110, 75, 135, fill=(1, 1, 1))
        blob(page, 55, 160, 75, 185, fill=(1, 1, 1))
        photo(page, 400, 160, 440, 180)

    fuel, *oil = figures(draw)
    assert (fuel.kind, fuel.name, rounded(fuel)) == (
        "symbol",
        "Low Fuel Indicator",
        (55, 110, 75, 135),
    )
    assert {(f.kind, f.name) for f in oil} == {
        ("symbol", "Low Oil Indicator"),
        ("picture", "Low Oil Indicator"),
    }


def lights_table(page, *, boxes: bool = True):
    """Three warning lights, with a box around each cell or only lines between the rows."""
    rows = ["Low Fuel Indicator", "Low Oil Indicator", "Airbag Indicator"]
    for number, texts in enumerate([["Indicator", "Name"], *(["", name] for name in rows)]):
        y = 80 + number * 50
        for (x0, x1), text in zip([(40, 90), (90, 290)], texts, strict=True):
            if boxes:
                box(page, x0, y, x1, y + 50, fill=GREY if text else DARK)
            write(page, x0 + 4, y + 14, text)
        if number:
            blob(page, 55, y + 10, 75, y + 30, fill=(0.1, 0.1, 0.1))
    if not boxes:
        for number in range(5):
            page.draw_line((40, 80 + number * 50), (290, 80 + number * 50), width=0.7)
        for x in (40, 90, 290):
            page.draw_line((x, 80), (x, 280), width=0.7)


def test_each_of_two_symbols_in_a_row_gets_its_own_name(figures):
    """A name from the wrong half of the table would show the wrong warning."""

    def draw(page):
        columns = [(40, 90), (90, 240), (240, 290), (290, 440)]
        rows = [["Indicator", "Name"] * 2, ["", "Low Fuel", "", "Seat Belt"]]
        rows += [["", "Low Oil", "", "Airbag"]]
        for number, texts in enumerate(rows):
            y = 80 + number * 50
            for (x0, x1), text in zip(columns, texts, strict=True):
                box(page, x0, y, x1, y + 50, fill=GREY if text else DARK)
                write(page, x0 + 4, y + 14, text)
                if not text:
                    blob(page, x0 + 15, y + 10, x0 + 35, y + 30)

    found = {(f.kind, f.name, round(f.bbox[0])) for f in figures(draw)}
    assert found == {
        ("symbol", "Low Fuel", 55),
        ("symbol", "Seat Belt", 255),
        ("symbol", "Low Oil", 55),
        ("symbol", "Airbag", 255),
    }


def test_the_same_table_on_many_pages_keeps_its_symbols(figures):
    """In a short PDF, lights in the same places on 5 pages aren't the page's design."""
    assert len(figures(lights_table, pages=8)) == 3


def test_a_table_without_boxes_is_reported(tmp_path):
    """Its lights can't be matched to their rows yet, and that mustn't go unnoticed."""
    doc = pymupdf.open()
    lights_table(doc.new_page(width=596, height=420), boxes=False)
    lights_table(doc.new_page(width=596, height=420))
    doc.save(tmp_path / "f.pdf")

    ruled, boxed = read_pdf(tmp_path / "f.pdf", source_file="f.pdf", layout=True)
    assert (ruled.loose_symbols, boxed.loose_symbols) == (True, False)
    assert len(boxed.figures) == 3


def test_pointer_lines_lead_to_the_labels_around_a_drawing(figures):
    def draw(page):
        photo(page, 100, 100, 200, 200)
        line(page, 150, 60, 150, 120)  # up, then right, to a label
        line(page, 150, 60, 300, 60)
        write(page, 304, 63, "Hazard Warning Button")
        write(page, 304, 260, "Text about something else")

    [figure] = figures(draw)
    x0, y0, x1, y1 = rounded(figure)
    assert (x0, y1) == (100, 200)
    assert y0 < 60 and x1 > 380


def test_a_line_along_the_edge_of_a_picture_is_not_a_pointer(figures):
    def draw(page):
        photo(page, 100, 100, 200, 200)
        line(page, 100, 100, 290, 100.5)
        write(page, 294, 102, "A heading above its rule")

    assert [rounded(f) for f in figures(draw)] == [(100, 100, 200, 200)]


def test_text_boxes_and_small_icons_are_not_pictures(figures):
    def draw(page):
        box(page, 40, 80, 190, 125)
        for y in (91, 102, 113, 123):
            write(page, 42, y, "Never put hands in the fan.")
        blob(page, 44, 82, 52, 90)  # a warning sign in the box
        blob(page, 300, 80, 312, 92)  # a button's icon in a line of text

    assert figures(draw) == ()


def test_an_image_under_text_is_not_a_picture(figures):
    def draw(page):
        photo(page, 40, 80, 190, 125)  # a background, with no box around it
        for y in (91, 102, 113, 123):
            write(page, 42, y, "Never put your hands in the fan.")

    assert figures(draw) == ()


def test_marks_repeated_on_every_page_are_not_pictures(figures):
    def draw(page):
        blob(page, 500, 10, 550, 60)

    assert figures(draw, pages=8) == ()
    assert len(figures(draw, pages=2)) == 1  # too few pages to call it the design


def test_figures_are_found_only_when_asked_for(tmp_path):
    doc = pymupdf.open()
    photo(doc.new_page(width=596, height=420), 100, 100, 200, 200)
    doc.save(tmp_path / "f.pdf")

    [page] = read_pdf(tmp_path / "f.pdf", source_file="f.pdf")
    assert page.figures == ()
