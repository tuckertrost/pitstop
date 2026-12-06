from pathlib import Path

from pdf_builder import Text, manual_page

from pitstop.ingest.inspect import (
    Bookmark,
    PrintedRun,
    build_report,
    format_report,
    inspect_pdf,
    page_ranges,
)
from pitstop.ingest.pages import Page

FRENCH = (
    "Vérifiez la pression des pneus une fois par mois. Utilisez un manomètre lorsque les "
    "pneus sont froids et consultez l'étiquette sur le montant de la portière."
)
INDEX_LINES = [
    "Battery ........................ 603",
    "Brakes ......................... 532",
    "Brake Fluid .................... 580",
    "Bulbs .......................... 585",
    "Charging System Indicator ...... 87, 633",
]


def index_page(printed: int) -> list:
    return manual_page(
        printed,
        *(Text(37, 60 + 14 * i, line) for i, line in enumerate(INDEX_LINES)),
        header="Index",
    )


def body_page(printed: int, text: str = "Check the tire pressure once a month.") -> list:
    return manual_page(
        printed,
        Text(37, 50, "Tire Pressure", size=13, bold=True),
        Text(37, 80, text),
        Text(14, 200, "Driving", size=8, rotate=90),
    )


def sample_manual(make_pdf) -> Path:
    return make_pdf(
        [
            [Text(100, 200, "Owner's Manual", size=20, bold=True)],  # cover: no number
            [],  # blank page
            body_page(1),
            body_page(2),
            body_page(3, FRENCH),
            body_page(4),
            index_page(5),
            index_page(6),
        ],
        toc=[[1, "Driving", 3], [2, "Tires", 4], [1, "Index", 7]],
    )


def test_report_measures_a_manual(make_pdf):
    report = inspect_pdf(sample_manual(make_pdf))

    assert report.page_count == 8
    assert report.pages_without_text == (2,)
    assert report.bookmarks == (
        Bookmark(1, "Driving", 3),
        Bookmark(2, "Tires", 4),
        Bookmark(1, "Index", 7),
    )
    assert report.printed_runs == (PrintedRun(3, 8, -2),)
    assert report.pages_without_printed == (1, 2)
    assert report.non_english_pages == (5,)
    assert report.skip_sections == (("Index", 7, 8),)
    assert report.pointer_pages == (7, 8)


def test_report_finds_repeating_margin_text(make_pdf):
    report = inspect_pdf(sample_manual(make_pdf))
    repeats = {(r.margin, r.text): r.pages for r in report.margin_repeats}
    styles = {(s.margin, s.size): s.pages for s in report.margin_styles}

    assert repeats[("bottom", "#")] == 6  # the page numbers
    assert repeats[("top", "uuDrivinguTires")] == 4
    assert repeats[("left", "Driving")] == 4
    assert styles[("top", 7.5)] == 6  # breadcrumb and "Index" headers together


def test_font_sizes_are_shares_of_all_characters(make_pdf):
    report = inspect_pdf(sample_manual(make_pdf))
    sizes = {font.size: font for font in report.font_sizes}

    assert sizes[9].share > sizes[13].share
    assert sizes[13].bold_share == 1.0
    assert abs(sum(font.share for font in report.font_sizes) - 1) < 0.01


def test_formatted_report_shows_the_findings(make_pdf):
    text = format_report(inspect_pdf(sample_manual(make_pdf)))

    assert "Pages: 8" in text
    assert "1 pages have no text: 2" in text
    assert "pages 3-8: printed = PDF page - 2" in text
    assert "no printed number: 1-2" in text
    assert "pages that look non-English: 5" in text
    assert "bookmark 'Index': pages 7-8" in text
    assert "mostly references to other pages: 7-8" in text


def test_a_manual_with_no_text_is_reported_as_scanned():
    pages = [Page(i, "m.pdf", i - 1, None, 596, 420, (), ()) for i in (1, 2)]

    text = format_report(build_report(Path("m.pdf"), pages, []))

    assert "NONE" in text and "OCR" in text
    assert "Bookmarks: none" in text
    assert "no 'Contents' or 'Index' bookmark" in text


def test_page_ranges():
    assert page_ranges([7, 1, 2, 3, 9, 10]) == "1-3, 7, 9-10"
    assert page_ranges([]) == ""
