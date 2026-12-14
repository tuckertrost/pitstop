import sqlite3
from dataclasses import replace

import pytest
from fakes import FakeEmbedder

from pitstop.core.models import Chunk, Document, EmbeddingInfo, Figure, Vehicle
from pitstop.core.sqlite_store import SqliteStore, fts_query
from pitstop.core.store import StoreError

CRV = "2022-honda-cr-v"
RAV4 = "2021-toyota-rav4"
EMBEDDER = FakeEmbedder()


def vehicle(vehicle_id: str = CRV) -> Vehicle:
    year, make, model = vehicle_id.split("-", 2)
    return Vehicle(
        vehicle_id, int(year), make, model, {"epa_models": ["CR-V AWD"]}, ("gas", "hybrid")
    )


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


def figure(code: str, chunk: int | None = 1, vehicle_id: str = CRV, **changes) -> Figure:
    values = dict(
        figure_id=f"honda/{code}",
        vehicle_id=vehicle_id,
        chunk_id=chunk and f"{vehicle_id}/owners-manual/{chunk:04}",
        kind="symbol",
        name="Low Fuel Indicator",
        page=89,
        source_file="m.pdf",
        source_page=91,
        width=120,
        height=80,
    )
    return Figure(**(values | changes))


def add(
    store: SqliteStore, *chunks: Chunk, vehicle_id: str = CRV, figures: list[Figure] | None = None
) -> None:
    document = Document(f"{vehicle_id}/owners-manual", vehicle_id, "owners_manual")
    embeddings = EMBEDDER.embed([c.text for c in chunks])
    figures = figures or []
    described = {f.figure_id: EMBEDDER.embed([f.search_text])[0] for f in figures if f.search_text}
    store.replace_vehicle(vehicle(vehicle_id), [document], chunks, embeddings, figures, described)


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


# --- pictures -------------------------------------------------------------------------------


def test_pictures_come_back_with_their_chunk_or_page(store):
    amber = figure("a1", 1, name="LKAS Indicator (Amber)", page=99)
    green = figure("a1", 2, name="LKAS Indicator (Green)", page=100)  # the same picture
    cover = figure("b2", None, kind="picture", name="", page=None)
    add(store, chunk(1, "Amber."), chunk(2, "Green."), figures=[amber, green, cover])
    one, two = amber.chunk_id, green.chunk_id

    assert store.figures_for_chunks([two, one]) == [amber, green]
    assert store.figures_for_chunks([two]) == [green]
    assert store.figures_for_chunks([]) == []
    assert store.figures_on_page(CRV, 100) == [green]
    assert store.figures_on_page(RAV4, 100) == []
    assert store.figure_ids() == {"honda/a1", "honda/b2"}


def test_a_picture_is_kept_while_any_vehicle_uses_it(store):
    civic = "2022-honda-civic"
    add(store, chunk(1, "Text."), figures=[figure("shared"), figure("own")])
    add(
        store,
        chunk(1, "Text.", civic),
        vehicle_id=civic,
        figures=[figure("shared", vehicle_id=civic)],
    )
    assert store.figure_ids(except_vehicle=CRV) == {"honda/shared"}

    add(store, chunk(1, "Text."))

    assert store.figures_on_page(CRV, 89) == []
    assert [f.vehicle_id for f in store.figures_on_page(civic, 89)] == [civic]
    left = store._db.execute("SELECT figure_id FROM figures").fetchall()
    assert left == [("honda/shared",)]


def test_a_shared_picture_gets_the_newest_description(store):
    civic = "2022-honda-civic"
    add(store, chunk(1, "Text."), figures=[figure("a1", words="Hood Opn")])
    fixed = figure("a1", vehicle_id=civic, words="Hood Open", looks="A car.")

    add(store, chunk(1, "Text.", civic), vehicle_id=civic, figures=[fixed])

    assert store.figures(civic) == [fixed]
    assert [(f.words, f.looks) for f in store.figures(CRV)] == [("Hood Open", "A car.")]


def test_a_corrected_description_is_searched_for_every_vehicle_that_shares_it(store):
    """Otherwise the other car would still be found by the mistake."""
    civic = "2022-honda-civic"
    add(store, chunk(1, "Text."), chunk(2, "More."), figures=[figure("a1", words="fuse")])

    def found(query: str) -> dict[str, list[str]]:
        return {v: ids(store.keyword_search(v, query, 5)) for v in (CRV, civic)}

    for words, right, wrong in (("oil", "oil", "fuse"), ("", "text", "oil")):
        add(
            store,
            chunk(1, "Text.", civic),
            vehicle_id=civic,
            figures=[figure("a1", vehicle_id=civic, words=words)],
        )
        both = {v: [f"{v}/owners-manual/0001"] for v in (CRV, civic)}
        assert found(right) == both
        assert found(wrong) == {CRV: [], civic: []}
        if words:
            nearest = store.vector_search(CRV, EMBEDDER.embed(["oil"])[0], 1)
            assert (ids(nearest), round(nearest[0].score, 3)) == (both[CRV], 1.0)


def test_any_number_of_pictures_without_a_description_can_be_stored(store):
    """sqlite-vec looks at 4,096 rows at most, so they mustn't count."""
    add(store, chunk(1, "Tires."), figures=[figure(f"x{n}") for n in range(4100)])

    assert len(store.vector_search(CRV, EMBEDDER.embed(["tire"])[0], 5)) == 1


def test_only_stored_pictures_can_be_read(path, store):
    add(store, chunk(1, "Text."), figures=[figure("a1"), figure("lost")])
    folder = path.parent / "figures" / "honda"
    folder.mkdir(parents=True)
    (folder / "a1.webp").write_bytes(b"picture")
    (path.parent / "secret.webp").write_bytes(b"secret")

    assert store.figure_bytes("honda/a1") == b"picture"
    with pytest.raises(KeyError):
        store.figure_bytes("../secret")
    with pytest.raises(StoreError, match="lost.webp is missing. Run `pitstop-ingest build`"):
        store.figure_bytes("honda/lost")


def test_a_picture_of_an_unknown_chunk_or_vehicle_is_refused(store):
    with pytest.raises(sqlite3.IntegrityError):
        add(store, chunk(1, "Text."), figures=[figure("a1", 7)])
    with pytest.raises(ValueError, match="must belong to 2022-honda-cr-v"):
        add(store, chunk(1, "Text."), figures=[figure("a1", vehicle_id=RAV4)])


# --- searching ------------------------------------------------------------------------------


def test_vector_search_returns_the_closest_first(store):
    add(store, chunk(1, "fuse fuse"), chunk(2, "tire tire"), chunk(3, "tire fuse"))
    [question] = EMBEDDER.embed(["tire"])

    results = store.vector_search(CRV, question, 2)

    assert ids(results) == [f"{CRV}/owners-manual/0002", f"{CRV}/owners-manual/0003"]
    assert results[0].score == pytest.approx(1, abs=1e-3)  # cosine similarity
    assert results[0].score > results[1].score


def test_a_described_picture_brings_up_the_chunk_that_explains_it(path, store):
    light = chunk(1, "Comes on when the fuel is low.")
    add(
        store,
        light,
        chunk(2, "Check the fuse."),
        figures=[
            figure("pump", looks="A pump with an oil stain."),
            figure("plain"),  # not described, so there's nothing to find it by
        ],
    )

    by_meaning = store.vector_search(CRV, EMBEDDER.embed(["oil"])[0], k=2)
    by_words = store.keyword_search(CRV, "pumps", k=2)

    assert ids(by_meaning)[0] == ids(by_words)[0] == light.chunk_id
    assert by_words[0].chunk == light  # the explanation, not the description
    assert counts(path)["chunk_vectors"] == counts(path)["chunk_fts"] == 3


def test_a_chunk_comes_back_once_however_many_of_its_pictures_match(path, store):
    """Its pictures must not use up the places of other chunks either."""
    pictures = [figure(f"p{n}", words=f"Oil {n}") for n in range(9)]
    add(
        store,
        chunk(1, "Comes on when the oil is low."),
        chunk(2, "Change the oil filter at the tire shop."),
        chunk(3, "Check the fuse. Oil doesn't matter."),
        figures=[*pictures, replace(pictures[0], page=90)],  # printed twice
    )

    by_meaning = store.vector_search(CRV, EMBEDDER.embed(["oil"])[0], k=3)
    by_words = store.keyword_search(CRV, "oil", k=3)

    assert counts(path)["chunk_fts"] == counts(path)["chunk_vectors"] == 3 + 9
    assert len(set(ids(by_meaning))) == len(by_meaning) == 3
    assert len(set(ids(by_words))) == len(by_words) == 3
    for results in (by_meaning, by_words):  # each by its best match
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)
        assert ids(results)[0].endswith("0001")


def test_a_chunk_is_ranked_by_whichever_matches_best_its_text_or_a_picture(store):
    add(
        store,
        chunk(1, "Tire, fuse and audio: a long page that says pump only once, among other words."),
        chunk(2, "Oil, oil and tire. The pump is here."),
        figures=[figure("a1", words="Oil pump")],
    )

    assert ids(store.vector_search(CRV, EMBEDDER.embed(["oil"])[0], k=2))[0].endswith("0001")
    assert ids(store.keyword_search(CRV, "pump", k=2))[0].endswith("0001")


def test_a_described_picture_without_text_around_it_cant_be_found(path, store):
    add(store, chunk(1, "Fuse."), figures=[figure("cover", None, looks="A car by a lake.")])

    assert store.keyword_search(CRV, "lake", k=5) == []
    assert counts(path)["chunk_fts"] == 1
    assert [f.looks for f in store.figures(CRV)] == ["A car by a lake."]


def test_storing_a_vehicle_again_forgets_its_old_descriptions(path, store):
    add(store, chunk(1, "Fuse."), figures=[figure("a1", words="Hood Opn")])
    add(store, chunk(1, "Fuse."), figures=[figure("a1", words="Hood Open")])

    assert store.keyword_search(CRV, "opn", k=5) == []
    assert len(store.keyword_search(CRV, "open", k=5)) == 1
    assert counts(path)["chunk_vectors"] == 2


def test_a_description_without_an_embedding_is_refused(store):
    with pytest.raises(ValueError, match="honda/a1 has a description but no embedding"):
        store.replace_vehicle(vehicle(), [], [], [], [figure("a1", None, words="Hood Open")])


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


def test_a_database_with_other_tables_is_refused(path, store):
    """One made before pictures were stored has no version."""
    store._db.execute("DELETE FROM build_info WHERE key = 'schema'")
    store._db.commit()

    for opening in (lambda: SqliteStore.open(path), lambda: SqliteStore.build(path, EMBEDDER.info)):
        with pytest.raises(StoreError, match="another version of Pitstop. Delete it and build"):
            opening()


def test_embeddings_from_two_models_are_never_mixed(path, store):
    other = EmbeddingInfo("other-model", EMBEDDER.info.dims, "fake")

    with pytest.raises(StoreError, match="from fake-model .*, not other-model"):
        SqliteStore.build(path, other)
