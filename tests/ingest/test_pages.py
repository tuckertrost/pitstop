from pitstop.ingest.pages import Line, Page, Span, TextBlock, page_ranges


def line(*spans: Span, vertical: bool = False) -> Line:
    return Line(spans=spans, bbox=(0, 0, 10, 10), vertical=vertical)


def span(text: str, size: float = 9, bold: bool = False) -> Span:
    return Span(text=text, font="Helvetica", size=size, bold=bold)


def test_block_text_joins_lines_and_spans():
    block = TextBlock(
        lines=(line(span("Check the "), span("tire")), line(span("pressure."))), bbox=(0, 0, 1, 1)
    )

    assert block.text == "Check the tire\npressure."


def test_font_size_and_bold_follow_most_characters():
    block = TextBlock(
        lines=(
            line(span("1", size=8, bold=True), span("Tire pressure", size=13, bold=True)),
            line(span("ok", size=8)),
        ),
        bbox=(0, 0, 1, 1),
    )

    assert block.font_size == 13
    assert block.bold


def test_mostly_regular_text_is_not_bold():
    block = TextBlock(
        lines=(line(span("Note:", bold=True), span(" check it monthly please")),), bbox=(0, 0, 1, 1)
    )

    assert not block.bold


def test_block_is_vertical_only_when_every_line_is():
    side_tab = TextBlock(lines=(line(span("Driving"), vertical=True),), bbox=(0, 0, 1, 1))
    mixed = TextBlock(lines=(line(span("a"), vertical=True), line(span("b"))), bbox=(0, 0, 1, 1))

    assert side_tab.vertical
    assert not mixed.vertical


def test_page_text_joins_blocks():
    blocks = tuple(TextBlock(lines=(line(span(t)),), bbox=(0, 0, 1, 1)) for t in ("A", "B"))
    page = Page(1, "m.pdf", 0, None, 100, 100, blocks, ())

    assert page.text == "A\nB"


def test_page_ranges():
    assert page_ranges([7, 1, 2, 3, 9, 10]) == "1-3, 7, 9-10"
    assert page_ranges([]) == ""
