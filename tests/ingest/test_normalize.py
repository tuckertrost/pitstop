from dataclasses import replace

from pitstop.ingest.normalize import clean_manual, find_gutter, find_icon_fonts
from pitstop.ingest.pages import Bookmark, Figure, Line, Manual, Page, Span, TextBlock

WIDTH, HEIGHT = 596, 420
BODY = "The tire pressure should be checked once a month when the tires are cold."


def span(text, *, font="Body", size=9.0, bold=False) -> Span:
    return Span(text=text, font=font, size=size, bold=bold)


def block(*lines, at=(37, 60), width=300, line_height=12, size=9.0, font="Body") -> TextBlock:
    """A block of lines; each line is a string or a tuple of spans."""
    x, y = at
    built = []
    for index, line in enumerate(lines):
        spans = (span(line, size=size, font=font),) if isinstance(line, str) else tuple(line)
        top = y + index * line_height
        built.append(Line(spans=spans, bbox=(x, top, x + width, top + size)))
    bottom = y + len(lines) * line_height
    return TextBlock(lines=tuple(built), bbox=(x, y, x + width, bottom))


def footer(number: int) -> TextBlock:
    return block(str(number), at=(570, 399), width=12, size=10)


def header(text: str) -> TextBlock:
    return block(text, at=(37, 13), width=200, size=7.5)


def page(position, *blocks, printed=None, source_file="m.pdf") -> Page:
    return Page(position, source_file, position - 1, printed, WIDTH, HEIGHT, tuple(blocks), ())


def body_page(position: int, *extra: TextBlock, text: str = BODY) -> Page:
    """A normal page: breadcrumb header, body text, page number."""
    return page(
        position,
        header(f"Driving > Section {position}"),
        block(text),
        *extra,
        footer(position + 10),
        printed=str(position + 10),
    )


def manual(*pages, bookmarks=()) -> Manual:
    return Manual(pages=tuple(pages), bookmarks=tuple(bookmarks))


def kept_positions(result) -> list[int]:
    return [p.position for p in result.pages]


def reasons(result) -> dict[int, str]:
    return {s.position: s.reason for s in result.skipped}


# --- skipping pages -------------------------------------------------------------------------


def test_pages_listed_by_hand_are_skipped():
    pages = [body_page(i) for i in range(1, 5)]

    result = clean_manual(manual(*pages), skip_pages=[("m.pdf", 2)])

    assert kept_positions(result) == [1, 3, 4]
    assert reasons(result) == {2: "listed in skip_pages"}


def test_contents_and_index_sections_are_skipped_by_bookmark():
    pages = [body_page(i) for i in range(1, 9)]
    bookmarks = [
        Bookmark(1, "Contents", 1),
        Bookmark(1, "Driving", 3),
        Bookmark(2, "Tires", 4),
        Bookmark(1, "Index", 7),
    ]

    result = clean_manual(manual(*pages, bookmarks=bookmarks))

    assert kept_positions(result) == [3, 4, 5, 6]
    assert reasons(result)[2] == "'Contents' section (bookmark)"
    assert reasons(result)[8] == "'Index' section (bookmark)"


def test_pages_of_references_are_skipped():
    entries = [f"Item {n} ............ {100 + n}" for n in range(8)]
    pages = [body_page(1), page(2, block(*entries)), body_page(3)]

    result = clean_manual(manual(*pages))

    assert reasons(result) == {2: "mostly references to other pages"}


def test_blank_pages_are_skipped():
    pages = [
        body_page(1),
        page(2, footer(12), printed="12"),  # only a page number
        body_page(3, text="This page intentionally left blank."),
        body_page(4, text="Keep your car from unintentionally leaving the lane."),
    ]

    result = clean_manual(manual(*pages))

    assert reasons(result) == {2: "blank", 3: "intentionally left blank"}
    assert kept_positions(result) == [1, 4]


def test_pages_in_another_language_are_skipped():
    french = (
        "Vérifiez la pression des pneus une fois par mois. Utilisez un manomètre lorsque "
        "les pneus sont froids et consultez l'étiquette sur le montant de la portière."
    )
    pages = [body_page(1), body_page(2, text=french), body_page(3)]

    result = clean_manual(manual(*pages))

    assert reasons(result) == {2: "not English"}


def test_skipped_pages_keep_their_printed_number():
    pages = [body_page(i) for i in range(1, 4)]

    result = clean_manual(manual(*pages), skip_pages=[("m.pdf", 2)])

    [skipped] = result.skipped
    assert (skipped.position, skipped.printed_page) == (2, "12")
    assert result.total_pages == 3


# --- running headers and footers ------------------------------------------------------------


def test_page_numbers_and_repeating_footers_are_removed():
    pages = [
        page(i, block(BODY), block("Continued", at=(520, 399), width=40, size=7.5), footer(i))
        for i in range(1, 6)
    ]

    result = clean_manual(manual(*pages))

    assert all(p.text == BODY for p in result.pages)
    removed = {(m.margin, m.text): m.pages for m in result.margin_text}
    assert removed == {("bottom", "#"): 5, ("bottom", "Continued"): 5}


def test_removed_margin_text_is_kept_aside():
    pages = [body_page(i) for i in range(1, 6)]

    result = clean_manual(manual(*pages))

    assert [line.text for line in result.pages[0].margin_lines] == ["Driving > Section 1", "11"]


def test_breadcrumb_headers_whose_words_change_are_removed_by_style():
    # Every header says something different, but all share one margin, size and weight.
    pages = [body_page(i) for i in range(1, 11)]

    result = clean_manual(manual(*pages))

    assert all("Section" not in p.text for p in result.pages)


def test_margin_text_on_only_a_few_pages_is_kept():
    pages = [body_page(i) for i in range(1, 21)]
    note = block("Models with automatic wipers", at=(37, 13), width=150, size=7)
    pages[4] = page(5, note, block(BODY), footer(15), printed="15")

    result = clean_manual(manual(*pages))

    assert "Models with automatic wipers" in result.pages[4].text


def test_large_margin_titles_are_not_running_text():
    title = block("For Safe Driving", at=(42, 12), width=150, size=14)
    pages = [page(i, title, block(BODY), footer(i)) for i in range(1, 6)]

    result = clean_manual(manual(*pages))

    assert all(p.text.startswith("For Safe Driving") for p in result.pages)


# --- icon fonts -----------------------------------------------------------------------------


def icon_page(position: int) -> Page:
    breadcrumb_like = block(
        (span("1", font="Icons"), span("Important Handling Information")),
        (span("Read "), span("2", font="Icons"), span("Precautions While Driving P. 476")),
        (span("Bluetooth"), span("®", font="Symbols"), span(" HandsFreeLink")),
        (span("Indicator"), span("P", font="Icons"), span("comes on")),
        at=(37, 60),
    )
    return page(position, breadcrumb_like)


def test_icon_fonts_are_found():
    pages = [icon_page(i) for i in range(1, 4)]

    assert find_icon_fonts(pages) == ("Icons",)  # Symbols draws a real ®, so it stays


def test_fonts_with_any_long_text_are_not_icon_fonts():
    pages = [icon_page(i) for i in range(1, 4)]
    pages.append(page(4, block([span("Icons used as a real font", font="Icons")])))

    assert find_icon_fonts(pages) == ()


def test_unknown_symbol_fonts_are_reported_and_their_text_kept():
    pages = [icon_page(i) for i in range(1, 4)]

    result = clean_manual(manual(*pages))

    assert result.unknown_symbols == (("Icons", "1 2 P", 9),)
    assert "IndicatorPcomes on" in result.pages[0].text  # nothing is dropped on a guess


def test_symbols_in_a_picture_name_become_text():
    name = Line((span("Shift to "), span("(P", font="TextItems")), (60, 60, 200, 69))
    icons = Line((span("8", font="Icons"),), (60, 72, 200, 81))
    sheet = replace(
        page(1, block(BODY)), figures=(Figure((9, 60, 50, 90), "symbol", (name, icons)),)
    )

    result = clean_manual(manual(sheet))

    assert result.pages[0].figures[0].name == "Shift to P 8"
    assert result.unknown_symbols == ()  # it's counted where it stands in the text


def test_known_symbols_become_text():
    lines = block(
        (span("Shift to "), span("(P", font="TextItems"), span(".")),
        (span("the battery's "), span("+", font="HONDACommon"), span(" terminal")),
    )

    result = clean_manual(manual(page(1, lines)))

    assert result.pages[0].text == "Shift to P.\nthe battery's + terminal"
    assert result.symbol_fonts == ("HONDACommon", "TextItems")
    assert result.unknown_symbols == ()


def test_private_use_glyphs_are_removed():
    pages = [page(1, block("Press  the button"))]

    result = clean_manual(manual(*pages))

    assert result.pages[0].text == "Press  the button"


# --- reading order --------------------------------------------------------------------------


def test_two_column_pages_read_left_column_first():
    sidebar = block("Sidebar note about tires.", at=(370, 60), width=180)
    main_top = block("Main column first paragraph.", at=(37, 60), width=310)
    main_bottom = block("Main column second paragraph.", at=(37, 200), width=310)
    # The PDF lists the sidebar between the two main paragraphs.
    pages = [page(1, main_top, sidebar, main_bottom)]

    result = clean_manual(manual(*pages))

    assert result.pages[0].text.splitlines() == [
        "Main column first paragraph.",
        "Main column second paragraph.",
        "Sidebar note about tires.",
    ]
    assert result.two_column_pages == 1


def test_within_a_column_the_pdf_order_is_kept():
    # A figure label sits between two lines of a paragraph by height, but the PDF lists
    # it after the paragraph; keeping the PDF order keeps the sentence whole.
    first = block("2. Insert the latch plate,", at=(177, 197), width=170)
    rest = block("then tug on the belt.", at=(197, 243), width=80)
    label = block("Latch Plate", at=(89, 201), width=22)
    sidebar = block("Note.", at=(370, 60), width=100)
    pages = [page(1, first, rest, label, sidebar)]

    result = clean_manual(manual(*pages))

    assert result.pages[0].text.splitlines() == [
        "2. Insert the latch plate,",
        "then tug on the belt.",
        "Latch Plate",
        "Note.",
    ]


def test_full_width_text_means_one_column():
    wide = block("A paragraph across the whole page.", at=(37, 60), width=520)
    sidebar = block("Sidebar.", at=(370, 200), width=100)
    left = block("Left.", at=(37, 200), width=100)

    assert find_gutter(page(1, wide, sidebar, left)) is None


def test_gutter_is_between_the_columns():
    left = block("Left.", at=(37, 60), width=319)  # ends at 356
    right = block("Right.", at=(364, 60), width=190)

    gutter = find_gutter(page(1, left, right))

    assert gutter is not None and 356 <= gutter <= 364


def test_warning_boxes_stay_where_they_are():
    pages = [
        page(
            1,
            block("Tire Pressure", size=13, at=(37, 40)),
            block("WARNING", "Underinflated tires can fail.", at=(37, 60)),
            block("Check the pressure monthly.", at=(37, 100)),
        )
    ]

    result = clean_manual(manual(*pages))

    assert result.pages[0].text.splitlines() == [
        "Tire Pressure",
        "WARNING",
        "Underinflated tires can fail.",
        "Check the pressure monthly.",
    ]


# --- hyphenation ----------------------------------------------------------------------------


def test_lines_split_at_a_hyphen_are_rejoined_keeping_the_hyphen():
    pages = [page(1, block("Adjust the seat-", "backs before driving."))]

    result = clean_manual(manual(*pages))

    assert result.pages[0].text.splitlines() == ["Adjust the seat-backs", "before driving."]
    assert result.rejoined == ("seat-backs",)


def test_soft_hyphens_are_removed_when_rejoining():
    pages = [page(1, block("Check the pres­", "sure monthly."))]

    result = clean_manual(manual(*pages))

    assert result.pages[0].text.splitlines() == ["Check the pressure", "monthly."]


def test_a_hyphen_before_a_capital_is_left_alone():
    pages = [page(1, block("Bluetooth-", "HandsFreeLink pairing."))]

    result = clean_manual(manual(*pages))

    assert result.pages[0].text.splitlines() == ["Bluetooth-", "HandsFreeLink pairing."]
    assert result.rejoined == ()


def test_a_one_word_line_moved_up_is_dropped():
    pages = [page(1, block("then re-", "connected.", "Done."))]

    result = clean_manual(manual(*pages))

    assert result.pages[0].text.splitlines() == ["then re-connected.", "Done."]


def test_kept_pages_keep_position_and_printed_number():
    pages = [body_page(i) for i in range(1, 4)]

    result = clean_manual(manual(*pages))

    assert [(p.position, p.printed_page) for p in result.pages] == [(1, "11"), (2, "12"), (3, "13")]


def test_text_that_fills_the_page_is_not_a_running_header():
    """Full pages put body text in the margins, in the same style on every page."""

    def full_page(n: int) -> Page:
        word = chr(ord("a") + n) * 3  # so that no line repeats on another page
        lines = [f"{word} {chr(ord('a') + i % 26)} the tires" for i in range(33)]
        return page(n, *(block(text, at=(37, 12 + 12 * i)) for i, text in enumerate(lines)))

    result = clean_manual(manual(*map(full_page, range(1, 21))))

    assert {len(p.text.splitlines()) for p in result.pages} == {33}


def test_a_breadcrumb_shrunk_to_fit_is_removed_by_its_symbol():
    def crumb(n: int) -> TextBlock:
        arrow = span("uu", font="HONDACommon", size=7.5)
        return block([arrow, span(f"Section {n}", size=7.2 if n == 3 else 7.5)], at=(37, 13))

    result = clean_manual(manual(*(page(n, crumb(n), block(BODY)) for n in range(1, 11))))

    assert [p.text for p in result.pages] == [BODY] * 10
