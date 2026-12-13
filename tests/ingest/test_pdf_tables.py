"""Tables PyMuPDF misses, found by their shaded cells or horizontal rules."""

import pymupdf
import pytest

from pitstop.ingest.loaders.pdf_single import read_pdf

GREY, WHITE = (0.8, 0.8, 0.8), (1, 1, 1)


@pytest.fixture
def areas(tmp_path):
    """Draws a page with `draw(page)` and returns the table areas found on it."""

    def find(draw) -> list[tuple[int, ...]]:
        doc = pymupdf.open()
        page = doc.new_page(width=596, height=420)
        draw(page)
        doc.save(tmp_path / "t.pdf")
        doc.close()
        [read] = read_pdf(tmp_path / "t.pdf", source_file="t.pdf", layout=True)
        return [tuple(round(n) for n in area) for area in read.table_areas]

    return find


def rule(page, y, x0=40, x1=290):
    page.draw_rect(pymupdf.Rect(x0, y, x1, y + 0.5), color=None, fill=(0, 0, 0))


def cell(page, x0, y0, x1, y1, text="Cell"):
    page.draw_rect(pymupdf.Rect(x0, y0, x1, y1), color=None, fill=GREY)
    page.insert_text((x0 + 4, y0 + 11), text, fontsize=9)


def test_a_table_between_rules_is_found(areas):
    """The CR-V's maintenance codes: a rule above and below the headers, and one at the end."""

    def draw(page):
        for y in (100, 114, 200):
            rule(page, y)
        for y, code, item in ((110, "CODE", "Items"), (126, "1", "Rotate tires")):
            page.insert_text((44, y), code, fontsize=9)
            page.insert_text((120, y), item, fontsize=9)

    [(x0, y0, x1, y1)] = areas(draw)
    assert (x0, x1) == (40, 290)
    assert y0 == 100 and 200 <= y1 <= 201


def test_a_box_of_text_between_rules_is_not_a_table(areas):
    def draw(page):
        for y in (100, 114, 200):
            rule(page, y)
        page.insert_text((44, 110), "WARNING", fontsize=9)
        page.insert_text((44, 126), "Use the right chains.", fontsize=9)

    assert areas(draw) == []


def test_shaded_cells_are_a_table_even_when_one_spans_rows(areas):
    def draw(page):
        for x0, x1 in ((40, 140), (140, 300), (300, 500)):
            cell(page, x0, 60, x1, 78)
            cell(page, x0, 78, x1, 120)
        cell(page, 40, 120, 140, 200)
        for y in (120, 160):
            cell(page, 140, y, 500, y + 40)

    assert areas(draw) == [(40, 60, 500, 200)]


def test_tables_under_one_another_stay_apart(areas):
    """They can be for different cars, each with its own label above it."""

    def draw(page):
        for top in (80, 180):
            for row in range(3):
                for x0, x1 in ((40, 200), (200, 500)):
                    cell(page, x0, top + row * 25, x1, top + (row + 1) * 25)

    assert sorted(areas(draw)) == [(40, 80, 500, 155), (40, 180, 500, 255)]


def test_white_text_is_marked_light(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((40, 60), "U.S. models", color=WHITE)
    page.insert_text((40, 90), "Body text", color=(0, 0, 0))
    doc.save(tmp_path / "t.pdf")
    doc.close()

    [read] = read_pdf(tmp_path / "t.pdf", source_file="t.pdf")

    spans = [s for b in read.text_blocks for line in b.lines for s in line.spans]
    assert [(s.text, s.light) for s in spans] == [("U.S. models", True), ("Body text", False)]
