import sqlite3

import pytest
from fakes import FakeEmbedder

from pitstop.core.models import Chunk, Document, EmbeddingInfo, Vehicle
from pitstop.core.sqlite_store import SqliteStore, fts_query
from pitstop.core.store import StoreError

CRV = "2022-honda-cr-v"
RAV4 = "2021-toyota-rav4"
EMBEDDER = FakeEmbedder()


def vehicle(vehicle_id: str = CRV) -> Vehicle:
    year, make, model = vehicle_id.split("-", 2)
    return Vehicle(vehicle_id, int(year), make, model, {"epa_models": ["CR-V AWD"]})


def chunk(number: int, text: str, vehicle_id: str = CRV, **changes) -> Chunk:
    values = dict(
        chunk_id=f"{vehicle_id}/owners-manual/{number:04}",
        vehicle_id=vehicle_id,
        document_id=f"{vehicle_id}/owners-manual",
        heading_path="Maintenance",
        page_start=number,
        page_end=number + 1,
        source_file="m.pdf",
        source_page=number + 2,
        kind="text",
        text=text,
        token_count=len(text.split()),
    )
    return Chunk(**(values | changes))


def add(store: SqliteStore, *chunks: Chunk, vehicle_id: str = CRV) -> None:
    document = Document(f"{vehicle_id}/owners-manual", vehicle_id, "owners_manual")
    embeddings = EMBEDDER.embed([c.text for c in chunks])
    store.replace_vehicle(vehicle(vehicle_id), [document], chunks, embeddings)


def ids(results) -> list[str]:
    return [r.chunk.chunk_id for r in results]


def counts(path) -> dict[str, int]:
    """Rows per table, read without the store's help."""
    with SqliteStore.open(path) as store:
        return {
            table: store._db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            for table in ("vehicles", "documents", "chunks", "chunk_vectors", "chunk_fts")
        }


@pytest.fixture
def path(tmp_path):
    return tmp_path / "data" / "pitstop.db"


@pytest.fixture
def store(path):
    with SqliteStore.build(path, EMBEDDER.info) as store:
        yield store


# --- storing and reading back ---------------------------------------------------------------


def test_what_is_stored_can_be_read_back_from_the_file(path, store):
    stored = chunk(1, "Check the tire pressure.", page_start=None, page_end=None)
    add(store, stored)

    with SqliteStore.open(path) as reopened:
        assert reopened.get_chunk(stored.chunk_id) == stored
        assert reopened.get_vehicle(CRV) == vehicle()
        assert reopened.list_vehicles() == [vehicle()]
        assert reopened.embedding_info == EMBEDDER.info


def test_unknown_ids(store):
    assert store.get_vehicle("1999-nope") is None
    with pytest.raises(KeyError):
        store.get_chunk("nope")


def test_chunks_on_a_page_include_those_that_run_onto_it(store):
    add(
        store,
        chunk(1, "Runs over two pages.", page_start=10, page_end=11),
        chunk(2, "Starts here.", page_start=11, page_end=None),
        chunk(3, "Later.", page_start=12, page_end=12),
        chunk(4, "No printed page.", page_start=None, page_end=None),
    )
    add(store, chunk(5, "Another car.", RAV4, page_start=11), vehicle_id=RAV4)

    assert [c.text for c in store.chunks_on_page(CRV, 11)] == [
        "Runs over two pages.",
        "Starts here.",
    ]
    assert store.chunks_on_page(CRV, 99) == []


def test_storing_a_vehicle_again_replaces_only_that_vehicle(path, store):
    add(store, chunk(1, "Old tire text."), chunk(2, "Old fuse text."))
    add(store, chunk(1, "Toyota tire text.", RAV4), vehicle_id=RAV4)

    add(store, chunk(1, "New oil text."))

    assert counts(path) == {
        "vehicles": 2,
        "documents": 2,
        "chunks": 2,
        "chunk_vectors": 2,
        "chunk_fts": 2,
    }
    assert store.keyword_search(CRV, "old", 5) == []
    assert len(store.keyword_search(RAV4, "tire", 5)) == 1


def test_a_failed_store_leaves_the_old_data(path, store):
    add(store, chunk(1, "Old tire text."))
    twice = [chunk(2, "One."), chunk(2, "Same ID.")]

    with pytest.raises(sqlite3.IntegrityError):
        add(store, *twice)

    assert store.get_chunk(f"{CRV}/owners-manual/0001").text == "Old tire text."
    assert counts(path)["chunks"] == counts(path)["chunk_vectors"] == 1


def test_mismatched_input_is_refused(store):
    with pytest.raises(ValueError, match="1 chunks but 0 embeddings"):
        store.replace_vehicle(vehicle(), [], [chunk(1, "Text.")], [])
    with pytest.raises(ValueError, match="must belong to 2022-honda-cr-v"):
        store.replace_vehicle(vehicle(), [], [chunk(1, "Text.", RAV4)], [[0.0] * 4])


# --- searching ------------------------------------------------------------------------------


def test_vector_search_returns_the_closest_first(store):
    add(store, chunk(1, "fuse fuse"), chunk(2, "tire tire"), chunk(3, "tire fuse"))
    [question] = EMBEDDER.embed(["tire"])

    results = store.vector_search(CRV, question, 2)

    assert ids(results) == [f"{CRV}/owners-manual/0002", f"{CRV}/owners-manual/0003"]
    assert results[0].score == pytest.approx(1, abs=1e-3)  # cosine similarity
    assert results[0].score > results[1].score


def test_keyword_search_matches_word_forms_headings_and_codes(store):
    add(
        store,
        chunk(1, "Checks of the tires."),
        chunk(2, "Every month.", heading_path="Maintenance > Wipers"),
        chunk(3, "Code P0420 means the catalyst."),
    )

    assert ids(store.keyword_search(CRV, "checking tire", 5)) == [f"{CRV}/owners-manual/0001"]
    assert ids(store.keyword_search(CRV, "wiper", 5)) == [f"{CRV}/owners-manual/0002"]
    assert ids(store.keyword_search(CRV, "what is p0420?", 5)) == [f"{CRV}/owners-manual/0003"]


def test_searches_never_return_another_vehicle(store):
    """The other car's chunk is the perfect match, and must still not come back."""
    add(store, chunk(1, "oil"), chunk(2, "audio"))
    add(store, *[chunk(n, "tire pressure", RAV4) for n in range(1, 30)], vehicle_id=RAV4)
    [question] = EMBEDDER.embed(["tire pressure"])

    assert {r.chunk.vehicle_id for r in store.vector_search(CRV, question, 20)} == {CRV}
    assert store.keyword_search(CRV, "tire pressure", 20) == []
    assert store.vector_search("1999-nope", question, 20) == []


def test_a_question_embedded_with_the_wrong_size_is_refused(store):
    with pytest.raises(StoreError, match="has 2 dimensions; stored ones have 4"):
        store.vector_search(CRV, [1.0, 0.0], 5)


@pytest.mark.parametrize(
    "question",
    [
        'what does "VSA" mean?',
        "NOT AND OR",
        "0W-20",
        "text:tire*",
        "(",
        "^tire",
        "a'b",
        "",
        "?!",
        "oil\x00type",
    ],
)
def test_any_text_is_a_safe_keyword_search(store, question):
    add(store, chunk(1, "tire"))

    store.keyword_search(CRV, question, 5)  # doesn't raise


def test_fts_query_quotes_each_word():
    assert fts_query('Is "0W-20" ok ?') == '"Is" OR "0W-20" OR "ok"'
    assert fts_query(" ?! ") == ""
    assert fts_query("oil\x00type") == '"oil" OR "type"'


# --- opening files --------------------------------------------------------------------------


def test_open_is_read_only(path, store):
    with SqliteStore.open(path) as reader, pytest.raises(sqlite3.OperationalError):
        add(reader, chunk(1, "Text."))


def test_open_of_a_missing_file_says_how_to_build_it(tmp_path):
    with pytest.raises(StoreError, match="pitstop-ingest build"):
        SqliteStore.open(tmp_path / "pitstop.db")

    assert not (tmp_path / "pitstop.db").exists()


def test_a_file_that_isnt_a_pitstop_database_is_refused(tmp_path):
    other = tmp_path / "pitstop.db"
    other.write_text("This is not a database, only some text in a file. " * 20)

    with pytest.raises(StoreError, match="isn't a finished Pitstop database"):
        SqliteStore.open(other)


def test_embeddings_from_two_models_are_never_mixed(path, store):
    other = EmbeddingInfo("other-model", EMBEDDER.info.dims, "fake")

    with pytest.raises(StoreError, match="from fake-model .*, not other-model"):
        SqliteStore.build(path, other)
