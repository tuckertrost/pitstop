from pitstop.ingest.cleaning_report import cleaning_report
from pitstop.ingest.normalize import CleaningResult, MarginText, SkippedPage
from pitstop.ingest.pages import Line, Page, Span, TextBlock


def page_with(position: int, text: str) -> Page:
    line = Line((Span(text, "Body", 9, False),), (37, 60, 300, 69))
    return Page(
        position, "m.pdf", position - 1, None, 596, 420, (TextBlock((line,), line.bbox),), ()
    )


def result(**changes) -> CleaningResult:
    values = dict(
        pages=(
            page_with(
                3,
                "A full page of useful text about checking the tire pressure monthly, when cold."
                * 2,
            ),
        ),
        skipped=(
            SkippedPage(1, None, "blank"),
            SkippedPage(7, "5", "'Index' section (bookmark)"),
            SkippedPage(8, "6", "'Index' section (bookmark)"),
        ),
        margin_text=(MarginText("bottom", "#", 6), MarginText("top", "a|b", 3)),
        symbol_fonts=("HONDACommon",),
        unknown_symbols=(("OtherIcons", "a b", 9),),
        two_column_pages=4,
        rejoined=("seat-backs",),
        total_pages=8,
    )
    values.update(changes)
    return CleaningResult(**values)


def test_report_lists_what_was_dropped_and_why():
    text = cleaning_report(result(), "2022-honda-cr-v", ("honda/manual.pdf",))

    assert text.startswith("# Cleaning report: 2022-honda-cr-v\n")
    assert "Manual: honda/manual.pdf. 8 pages: 1 kept, 3 skipped." in text
    assert "| blank | 1 | 1 | - |" in text
    assert "| 'Index' section (bookmark) | 7-8 | 2 | 5-6 |" in text
    assert "| bottom | `#` | 6 |" in text
    assert "| top | `a\\|b` | 3 |" in text  # pipes escaped, so the table holds
    assert "Translated into text: HONDACommon." in text
    assert "- OtherIcons: `a b` (9 times)" in text
    assert "Pages read column by column: 4" in text
    assert "(for example `seat-backs`)" in text
    assert "Kept pages with little text (under 80 characters)\n\nNone." in text


def test_report_lists_kept_pages_with_little_text():
    text = cleaning_report(result(pages=(page_with(52, "Airbags 6 11 8"),)), "v", ("m.pdf",))

    assert "- Page 52: `Airbags 6 11 8`" in text


def test_report_says_none_when_nothing_was_removed():
    empty = result(skipped=(), margin_text=(), symbol_fonts=(), unknown_symbols=(), rejoined=())

    text = cleaning_report(empty, "v", ("m.pdf",))

    assert text.count("None.") == 3  # skipped, running text, little text
    assert "No unrecognised symbols." in text
