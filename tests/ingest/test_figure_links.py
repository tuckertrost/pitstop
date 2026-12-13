"""Matching each picture to the chunk it belongs to."""

from pitstop.ingest.chunking import DraftChunk
from pitstop.ingest.figure_links import link_figure
from pitstop.ingest.pages import BBox, Figure, Line, Page, Span, TextBlock


def line(text: str, x: float, y: float) -> Line:
    return Line((Span(text, "Sans", 9, False),), (x, y, x + 5 * len(text), y + 10))


def page(*lines: Line, position: int = 1) -> Page:
    blocks = tuple(TextBlock((one,), one.bbox) for one in lines)
    return Page(position, "m.pdf", position - 1, str(position), 596, 420, blocks, ())


def chunk(text: str, *path: str, pages: tuple[int, int] = (1, 1)) -> DraftChunk:
    return DraftChunk(path, "text", text, *pages, None, None, 5)


def picture(*box: float) -> Figure:
    bbox: BBox = box  # type: ignore[assignment]
    return Figure(bbox)


def test_a_symbol_goes_with_its_table_row():
    chunks = [
        chunk("Low Oil Pressure Indicator | Comes on when the pressure is low"),
        chunk("Low Fuel Indicator | Comes on when fuel is low"),
    ]
    sheet = page(line("Low Oil Pressure Indicator", 60, 100), line("Low Fuel Indicator", 60, 200))
    # The name is split over two lines, and the nearest text is the other row's.
    name = (line("Low Fuel", 60, 200), line("Indicator*", 60, 210))

    assert link_figure(Figure((20, 110, 40, 130), "symbol", name), sheet, chunks) == 1


def test_a_picture_goes_with_the_text_beside_it():
    chunks = [chunk("Pull the hood release handle."), chunk("Push the latch lever.")]
    sheet = page(
        line("Pull the hood release handle.", 180, 60), line("Push the latch lever.", 180, 200)
    )

    assert link_figure(picture(40, 60, 160, 160), sheet, chunks) == 0
    assert link_figure(picture(40, 195, 160, 295), sheet, chunks) == 1


def test_text_above_a_picture_wins_over_text_just_below_it():
    chunks = [chunk("Open the cover."), chunk("This is the next topic.")]
    sheet = page(line("Open the cover.", 40, 70), line("This is the next topic.", 40, 210))

    assert link_figure(picture(40, 100, 160, 200), sheet, chunks) == 0


def test_text_found_in_several_chunks_is_settled_by_the_next_line():
    """Both parts of a split section have its heading."""
    chunks = [
        chunk("Remove the bolt.", "Changing a Tire"),
        chunk("Lower the jack.", "Changing a Tire"),
    ]
    sheet = page(
        line("Changing a Tire", 40, 60),
        line("Lower the jack.", 180, 90),
        line("Remove the bolt.", 180, 300),
    )

    assert link_figure(picture(40, 80, 160, 180), sheet, chunks) == 1


def test_labels_inside_a_picture_are_not_the_text_beside_it():
    chunks = [chunk("Spare Tire storage."), chunk("Take out the jack.")]
    sheet = page(line("Spare Tire", 60, 100), line("Take out the jack.", 180, 90))

    assert link_figure(picture(40, 80, 160, 180), sheet, chunks) == 1


def test_only_chunks_of_the_same_page_count():
    chunks = [
        chunk("Check the oil.", pages=(1, 1)),
        chunk("Something else that runs on.", pages=(1, 3)),
    ]
    sheet = page(line("Check the oil.", 180, 90), position=2)
    figure = picture(40, 80, 160, 180)

    assert link_figure(figure, sheet, chunks) == 1
    assert link_figure(figure, page(position=9), chunks) is None
