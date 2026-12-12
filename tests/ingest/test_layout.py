from pitstop.ingest.layout import (
    contents_and_index,
    is_pointer_page,
    looks_non_english,
    margin_of,
)
from pitstop.ingest.pages import Bookmark, Line, Page, Span, TextBlock


def page_of(*lines: str) -> Page:
    blocks = tuple(
        TextBlock(
            lines=(Line((Span(text, "F", 9, False),), (40, 50, 300, 60)),), bbox=(40, 50, 300, 60)
        )
        for text in lines
    )
    return Page(1, "m.pdf", 0, "1", 596, 420, blocks, ())


def line_at(x0, y0, x1, y1) -> Line:
    return Line((Span("x", "F", 9, False),), (x0, y0, x1, y1))


def test_margin_of_each_edge():
    page = page_of()

    assert margin_of(line_at(37, 13, 230, 21), page) == "top"
    assert margin_of(line_at(13, 399, 24, 409), page) == "bottom"
    assert margin_of(line_at(11, 94, 19, 140), page) == "left"
    assert margin_of(line_at(575, 231, 583, 258), page) == "right"
    assert margin_of(line_at(37, 59, 356, 103), page) is None


def test_index_pages_with_dot_leaders_are_pointer_pages():
    page = page_of(
        "Index",
        "B",
        "Battery ........................ 603",
        "Charging System Indicator .......... 87, 633",
        "Brakes ............ 532",
        "Brake Fluid ........... 580",
        "Bulbs ............ 585",
    )

    assert is_pointer_page(page)


def test_contents_pages_with_page_references_are_pointer_pages():
    page = page_of(
        "Contents",
        "Child Safety P. 66",
        "Safety Labels P. 81",
        "Gauges (P118)",
        "Bluetooth HandsFreeLink P. 395, 419",
        "Braking P. 532",
    )

    assert is_pointer_page(page)


def test_body_pages_with_a_few_references_are_not_pointer_pages():
    page = page_of(
        "Tire Pressure",
        "Check the pressure of each tire once a month.",
        "Use a gauge when the tires are cold.",
        "See the label on the driver's door jamb.",
        "Precautions While Driving P. 476",
        "Off-Highway Driving Guidelines P. 467",
    )

    assert not is_pointer_page(page)


def test_french_text_looks_non_english():
    text = (
        "Vérifiez la pression des pneus une fois par mois. Utilisez un manomètre lorsque "
        "les pneus sont froids et consultez l'étiquette sur le montant de la portière."
    )

    assert looks_non_english(text)


def test_english_text_and_lists_look_english():
    english = "Check the pressure of each tire once a month, when the tires are cold."
    index_list = "Battery Brakes Bulbs Climate Control Defroster Engine Oil Fuses Horn Lights"

    assert not looks_non_english(english)
    assert not looks_non_english(index_list)


def test_trim_levels_and_numbers_are_not_french():
    """ "LE" and "SE" are Toyota trims, and fuse lists are full of "No. 1"."""
    fuses = "\n".join(f"NO.{i} no. {i} LE SE 10A" for i in range(20))

    assert not looks_non_english(fuses)


def test_a_contents_bookmark_holding_every_chapter_skips_only_the_contents():
    bookmarks = [
        Bookmark(1, "Table of Contents", 1),
        Bookmark(2, "Safety", 4),
        Bookmark(2, "Index", 90),
    ]

    assert contents_and_index(bookmarks, 100) == (("Table of Contents", 1, 3), ("Index", 90, 100))
