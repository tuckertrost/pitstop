from pitstop.core.models import Document
from pitstop.ingest.build import final_chunks
from pitstop.ingest.chunking import DraftChunk
from pitstop.ingest.pages import Page


def draft(start: int, end: int, printed: tuple[str | None, str | None]) -> DraftChunk:
    return DraftChunk(("Driving", "Tires"), "text", "Text.", start, end, *printed, 5)


def test_chunks_get_ids_printed_pages_and_where_they_start():
    """Page 3 of the manual is page 1 of its second file."""
    pages = [
        Page(1, "a.pdf", 0, None, 596, 420, (), ()),
        Page(2, "a.pdf", 1, "10", 596, 420, (), ()),
        Page(3, "b.pdf", 0, "11", 596, 420, (), ()),
    ]
    document = Document("2022-x/owners-manual", "2022-x", "owners_manual")

    cover, later = final_chunks(
        [draft(1, 1, (None, None)), draft(3, 3, ("11", "11"))], pages, document
    )

    assert (cover.page_start, cover.page_end, cover.source_page) == (None, None, 1)
    assert (later.page_start, later.page_end) == (11, 11)
    assert (later.source_file, later.source_page) == ("b.pdf", 1)
    assert [c.chunk_id for c in (cover, later)] == [
        "2022-x/owners-manual/0001",
        "2022-x/owners-manual/0002",
    ]
    assert later.heading_path == "Driving > Tires"
    assert later.vehicle_id == "2022-x"
