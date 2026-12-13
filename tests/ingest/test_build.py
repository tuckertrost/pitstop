import pytest
from fakes import FakeEmbedder
from PIL import Image

from pitstop.config import PROJECT_ROOT
from pitstop.core.models import Document
from pitstop.core.sqlite_store import SqliteStore
from pitstop.ingest.build import final_chunks, store_manual
from pitstop.ingest.chunking import DraftChunk
from pitstop.ingest.descriptions import Description
from pitstop.ingest.figures import Crop
from pitstop.ingest.loaders import ManualLoadError
from pitstop.ingest.normalize import clean_manual
from pitstop.ingest.pages import Figure, Line, Manual, Page, Span, TextBlock
from pitstop.ingest.picture_files import PictureFolder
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
        store_manual(vehicle, cleaning, [], [], {}, store, embedder)


def test_only_checked_descriptions_are_stored_and_searched(tmp_path):
    """A draft may name the wrong warning."""
    [vehicle] = [v for v in load_vehicles(PROJECT_ROOT / "vehicles.yaml") if v.year == 2022]
    line = Line((Span("Comes on when fuel is low.", "Sans", 9, False),), (60, 100, 200, 110))
    page = Page(1, "a.pdf", 0, "89", 596, 420, (TextBlock((line,), line.bbox),), ())
    crops = [
        Crop(page, Figure((0, 0, 9, 9), "symbol"), Image.new("RGB", (9, 9), colour))
        for colour in ("black", "white")
    ]
    good, bad = (PictureFolder(tmp_path / "ids", "Honda").add(crop.image) for crop in crops)
    descriptions = {
        good: Description(good, "", "Hood Open", "A car.", checked=True),
        bad: Description(bad, "", "CHECK ENGINE", "A box."),
    }
    embedder = FakeEmbedder()

    with SqliteStore.build(tmp_path / "pitstop.db", embedder.info) as store:
        stored = store_manual(
            vehicle,
            clean_manual(Manual((page,), ())),
            [draft(1, 1, ("89", "89"))],
            crops,
            descriptions,
            store,
            embedder,
        )

        assert store.figures(vehicle.vehicle_id) == stored
        [found] = store.keyword_search(vehicle.vehicle_id, "hood", k=5)
        assert found.chunk.chunk_id == stored[0].chunk_id
        assert store.keyword_search(vehicle.vehicle_id, "check engine", k=5) == []
    assert "Hood Open\nA car." in embedder.texts
    assert [(f.words, f.looks) for f in stored] == [("Hood Open", "A car."), ("", "")]
