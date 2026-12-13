import pytest
from fakes import FakeEmbedder

from pitstop.config import PROJECT_ROOT
from pitstop.core.models import Document
from pitstop.core.sqlite_store import SqliteStore
from pitstop.ingest.build import final_chunks, store_manual
from pitstop.ingest.chunking import DraftChunk
from pitstop.ingest.loaders import ManualLoadError
from pitstop.ingest.normalize import clean_manual
from pitstop.ingest.pages import Manual, Page
from pitstop.vehicles import load_vehicles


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


def test_a_manual_with_no_text_is_refused(tmp_path):
    """It must not replace a good manual with nothing."""
    [vehicle] = [v for v in load_vehicles(PROJECT_ROOT / "vehicles.yaml") if v.year == 2022]
    embedder = FakeEmbedder()
    store = SqliteStore.build(tmp_path / "pitstop.db", embedder.info)
    cleaning = clean_manual(Manual((), ()))

    with store, pytest.raises(ManualLoadError, match="nothing was stored"):
        store_manual(vehicle, cleaning, [], [], store, embedder)
