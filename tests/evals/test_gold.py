import re
from pathlib import Path

import pytest
import yaml

from pitstop.config import load_settings
from pitstop.core.models import Chunk
from pitstop.core.sqlite_store import SqliteStore
from pitstop.evals.gold import GoldError, GoldQuestion, check_gold, contains, load_gold
from pitstop.ingest.descriptions import to_describe
from pitstop.ingest.loaders import load_manual
from pitstop.ingest.normalize import clean_manual
from pitstop.vehicles import load_vehicles

CRV = "2022-honda-cr-v"
EVALS = Path(__file__).resolve().parents[2] / "evals"
REPO_GOLD = EVALS / "gold"
REPO_SETS = sorted([*REPO_GOLD.glob("*.yaml"), *(EVALS / "practice").glob("*.yaml")])


def set_name(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"


SETTINGS = load_settings({})
REAL_DB = SETTINGS.db_path

HORN = {
    "id": "crv-001",
    "vehicle_id": CRV,
    "type": "fact",
    "question": "Which fuse is the horn?",
    "expected_pages": [640],
    "answer_text": ["Horn | 10 A"],
    "key_facts": ["Fuse 24 in the engine compartment box"],
}
TORQUE = {
    "id": "crv-002",
    "vehicle_id": CRV,
    "type": "unanswerable",
    "question": "What's the head bolt torque?",
}


def write(tmp_path, *entries, name: str = f"{CRV}.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(list(entries)))
    return path


def without(entry: dict, key: str) -> dict:
    return {k: v for k, v in entry.items() if k != key}


def question(**changes) -> GoldQuestion:
    values = dict(
        id="crv-001",
        vehicle_id=CRV,
        type="fact",
        question="Which fuse is the horn?",
        expected_pages=(640,),
        answer_text=("Horn | 10 A",),
        key_facts=("Fuse 24",),
    )
    return GoldQuestion(**(values | changes))


def chunk(text: str, start: int | None, end: int | None = None) -> Chunk:
    return Chunk("c", CRV, "d", "Fuses", start, end, "m.pdf", 1, "text", text, 5)


# --- reading the file -----------------------------------------------------------------------


def test_a_valid_file_loads_in_order(tmp_path):
    horn, torque = load_gold(write(tmp_path, HORN, TORQUE))

    assert horn == question(key_facts=("Fuse 24 in the engine compartment box",))
    assert not horn.must_decline
    assert torque.must_decline
    assert torque.expected_pages == torque.answer_text == torque.key_facts == ()


@pytest.mark.parametrize("key", list(HORN))
def test_a_missing_field_is_named(tmp_path, key):
    with pytest.raises(GoldError, match=f"entry 1.*'{key}'"):
        load_gold(write(tmp_path, without(HORN, key)))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"type": "trivia"}, "'type' must be one of: fact"),
        ({"vehicle_id": "2021-toyota-rav4"}, "must match the file name"),
        ({"expected_pages": 640}, "list of page numbers"),
        ({"expected_pages": ["640"]}, "list of page numbers"),
        ({"expected_pages": [0]}, "list of page numbers"),
        ({"expected_pages": [True]}, "list of page numbers"),
        ({"answer_text": "Horn"}, "'answer_text' must be a list of texts"),
        ({"answer_text": [35]}, "put quotes around numbers"),
        ({"answer_text": [" "]}, "'answer_text' must be a list of texts"),
        ({"expected_page": [640]}, "unknown field 'expected_page'"),
    ],
)
def test_wrong_values_name_the_question(tmp_path, changes, message):
    with pytest.raises(GoldError, match=rf"entry 1 \(crv-001\).*{message}"):
        load_gold(write(tmp_path, HORN | changes))


@pytest.mark.parametrize("key", ["expected_pages", "answer_text", "key_facts", "expected_figures"])
def test_a_question_to_decline_has_no_answer(tmp_path, key):
    with pytest.raises(GoldError, match=f"'unanswerable' question can't have '{key}'"):
        load_gold(write(tmp_path, TORQUE | {key: HORN.get(key, ["Horn"])}))


def test_a_question_about_data_names_records_and_not_pages(tmp_path):
    recall = without(without(HORN, "expected_pages"), "answer_text") | {
        "type": "recall",
        "expected_records": ["23V858000"],
    }

    [loaded] = load_gold(write(tmp_path, recall))
    assert loaded.expected_records == ("23V858000",)
    assert loaded.needs_data and not loaded.must_decline

    with pytest.raises(GoldError, match="missing or empty 'expected_records'"):
        load_gold(write(tmp_path, without(recall, "expected_records")))
    with pytest.raises(GoldError, match="a 'recall' question can't have 'expected_pages'"):
        load_gold(write(tmp_path, recall | {"expected_pages": [640]}))
    with pytest.raises(GoldError, match="a 'fact' question can't have 'expected_records'"):
        load_gold(write(tmp_path, HORN | {"expected_records": ["23V858000"]}))


def test_a_question_can_name_the_right_picture(tmp_path):
    [horn] = load_gold(write(tmp_path, HORN | {"expected_figures": ["Horn Indicator"]}))

    assert horn.expected_figures == ("Horn Indicator",)


def test_repeated_ids_and_questions_are_rejected(tmp_path):
    with pytest.raises(GoldError, match="id 'crv-001' appears more than once"):
        load_gold(write(tmp_path, HORN, TORQUE | {"id": "crv-001"}))
    with pytest.raises(GoldError, match="question .* appears more than once"):
        load_gold(
            write(tmp_path, HORN, HORN | {"id": "crv-003", "question": "which FUSE is the horn?"})
        )


def test_a_field_written_twice_is_rejected(tmp_path):
    path = write(tmp_path, HORN)
    path.write_text(path.read_text() + "  expected_pages: [12]\n")

    with pytest.raises(GoldError, match="'expected_pages' appears twice"):
        load_gold(path)


def test_unusable_files_are_reported(tmp_path):
    with pytest.raises(GoldError, match="not found"):
        load_gold(tmp_path / "nope.yaml")
    with pytest.raises(GoldError, match="non-empty list"):
        load_gold(write(tmp_path))
    with pytest.raises(GoldError, match="entry 1 must be a mapping"):
        load_gold(write(tmp_path, "Which fuse is the horn?"))
    broken = tmp_path / "broken.yaml"
    broken.write_text("- id: [")
    with pytest.raises(GoldError, match="not valid YAML"):
        load_gold(broken)
    broken.write_bytes("- id: café".encode("latin-1"))
    with pytest.raises(GoldError, match="not valid YAML"):
        load_gold(broken)


# --- what counts as right -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "phrase", "found"),
    [
        ("24 | Horn | 10 A", "horn | 10 a", True),
        ("Press and hold\nthe button", "hold the button", True),
        ("Fuse: 5 A.", "5 A", True),
        ("Fuse: 15 A", "5 A", False),
        ("Fuse: 7.5 A", "5 A", False),
        ("Capacity 3.75 qt", "3.7", False),
        ("Torque: 10.5", "10", False),
        ("Cable-type: TC2111MM", "TC2111", False),
        ("Rated (10 A) here", "(10 A)", True),
    ],
)
def test_contains_matches_whole_words_and_numbers(text, phrase, found):
    assert contains(text, phrase) is found


def test_the_right_page_without_the_answer_is_only_half_right():
    other_fuse = chunk("25 | Fog lights | 15 A", 640)

    assert question().on_expected_page(other_fuse)
    assert not question().is_answered_by(other_fuse)


def test_the_answer_text_on_another_page_is_wrong():
    assert not question().is_answered_by(chunk("Horn | 10 A", 200))


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [(640, 640, True), (640, None, True), (638, 641, True), (641, 642, False), (None, None, False)],
)
def test_a_chunk_counts_for_every_page_it_covers(start, end, expected):
    assert question().is_answered_by(chunk("Horn | 10 A", start, end)) is expected


# --- checking against the stored manual -----------------------------------------------------


def test_questions_that_match_the_manual_have_no_problems(store):
    torque = question(
        id="crv-002", type="unanswerable", expected_pages=(), answer_text=(), key_facts=()
    )

    assert check_gold([question(), torque], store) == []


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"vehicle_id": "1999-nope"}, "1999-nope isn't in the database"),
        ({"expected_pages": (640, 999)}, "page 999 has no searchable text"),
        ({"expected_pages": (640, 594)}, "page 594 has none of its answer_text"),
        (
            {"answer_text": ("Horn | 10 A", "Horn | 20 A")},
            "'Horn | 20 A' isn't on any of its pages",
        ),
        ({"expected_pages": (594,)}, "page 594 has none of its answer_text"),
        # Page 10 and this text are in the database, but in another car's manual.
        (
            {"expected_pages": (640, 10)},
            "page 10 has no searchable text",
        ),
        (
            {"expected_figures": ("Horn Indicator",)},
            "no light or message 'Horn Indicator' is on its pages",
        ),
        (  # it's there, but it's a message that comes with the light
            {
                "expected_pages": (594,),
                "answer_text": ("tire is cold",),
                "expected_figures": ("Tire Pressure Message",),
            },
            "no light or message 'Tire Pressure Message' is on its pages",
        ),
    ],
)
def test_problems_name_the_question_and_what_is_wrong(store, changes, problem):
    assert check_gold([question(**changes)], store) == [f"crv-001: {problem}"]


@pytest.mark.parametrize(
    ("kind", "record"),
    [
        ("recall", "23V858000"),
        ("known_issue", "A24-011"),
        ("spec", "44434"),
        ("spec", "2022 Honda CR-V SUV AWD"),
        ("trouble_code", "P0420"),
    ],
)
def test_expected_records_must_be_in_the_database(store, data_path, kind, record):
    asked = question(type=kind, expected_pages=(), answer_text=(), expected_records=(record, "X9"))
    with SqliteStore.open(data_path) as with_data:
        assert check_gold([asked], with_data) == [f"crv-001: no {kind} record 'X9' in the database"]
    if kind != "trouble_code":  # the other database has no data at all
        assert len(check_gold([asked], store)) == 2


def test_every_question_is_checked(store):
    questions = [question(), question(id="crv-002", expected_pages=(594,))]

    assert check_gold(questions, store) == ["crv-002: page 594 has none of its answer_text"]


# --- the question sets in this project ------------------------------------------------------


@pytest.mark.parametrize("path", REPO_SETS, ids=set_name)
def test_the_repo_sets_load(path):
    assert load_gold(path)


def test_practice_questions_do_not_copy_gold_questions():
    """Tuning on the practice set must not be tuning on the test."""

    def plain(texts) -> set[str]:
        return {" ".join(re.findall(r"\w+", text.casefold())) for text in texts}

    gold = load_gold(REPO_GOLD / f"{CRV}.yaml")
    practice = load_gold(EVALS / "practice" / f"{CRV}.yaml")

    assert len(practice) == 131
    assert not {q.id for q in gold} & {q.id for q in practice}
    assert not plain(q.question for q in gold) & plain(q.question for q in practice)
    assert not plain(p for q in gold for p in q.answer_text) & plain(
        p for q in practice for p in q.answer_text
    )


def test_the_crv_set_has_questions_for_the_manual_and_the_data_and_some_to_decline():
    questions = load_gold(REPO_GOLD / f"{CRV}.yaml")

    assert sum(q.needs_data for q in questions) == 9
    assert sum(q.must_decline for q in questions) == 6
    assert len(questions) == 25 + 9 + 6


@pytest.mark.integration
@pytest.mark.skipif(not REAL_DB.exists(), reason="run `pitstop-ingest build` first")
@pytest.mark.parametrize("path", REPO_SETS, ids=set_name)
def test_the_repo_sets_match_the_stored_manual(path):
    with SqliteStore.open(REAL_DB) as store:
        assert check_gold(load_gold(path), store) == []


@pytest.mark.integration
@pytest.mark.skipif(not REAL_DB.exists(), reason="run `pitstop-ingest build` first")
def test_practice_questions_have_their_own_right_passages():
    """A long table can answer two different questions, but most of the passages can't be shared."""
    gold = [q for q in load_gold(REPO_GOLD / f"{CRV}.yaml") if q.expected_pages]
    practice = load_gold(EVALS / "practice" / f"{CRV}.yaml")
    with SqliteStore.open(REAL_DB) as store:
        right = {
            q.id: {
                chunk.chunk_id
                for page in q.expected_pages
                for chunk in store.chunks_on_page(CRV, page)
                if q.is_answered_by(chunk)
            }
            for q in [*gold, *practice]
        }

    def mostly_shared(a: set[str], b: set[str]) -> bool:
        return len(a & b) > min(len(a), len(b)) / 2

    assert [
        f"{p.id} and {g.id}"
        for p in practice
        for g in gold
        if mostly_shared(right[p.id], right[g.id])
    ] == []


@pytest.mark.integration
@pytest.mark.skipif(not REAL_DB.exists(), reason="run `pitstop-ingest build` first")
def test_stored_pictures_have_files_and_symbols_have_their_row():
    with SqliteStore.open(REAL_DB) as store:
        signs = to_describe(store.figures(CRV))
        assert [f.figure_id for f in signs if not (f.words or f.looks)] == []
        for figure_id in store.figure_ids():
            assert store.figure_bytes(figure_id)[8:12] == b"WEBP"
        symbols = [
            figure
            for page in range(84, 118)
            for figure in store.figures_on_page(CRV, page)
            if figure.kind == "symbol"
        ]
        assert len(symbols) == 109
        for symbol in symbols:
            row = " ".join(re.findall(r"\w+", symbol.name)[:8])
            assert row in " ".join(re.findall(r"\w+", store.get_chunk(symbol.chunk_id).text))


@pytest.mark.integration
@pytest.mark.parametrize("path", REPO_SETS, ids=set_name)
def test_expected_pages_are_right_in_the_manual_itself(path):
    """`check_gold` can be off by a page where a chunk covers two. The manual's pages can't."""
    [vehicle] = [v for v in load_vehicles(SETTINGS.vehicles_file) if v.vehicle_id == path.stem]
    manuals = SETTINGS.data_dir / "manuals"
    if not all((manuals / file).exists() for file in vehicle.manual.files):
        pytest.skip("the manual isn't on this computer")

    def words(text: str) -> str:  # tables and symbols are written differently in a chunk
        return " ".join(re.findall(r"\w+", text.casefold()))

    manual = clean_manual(load_manual(vehicle.manual, manuals), vehicle.manual.skip_pages)
    text = {page.printed_page: words(page.text) for page in manual.pages}
    wrong = [
        f"{q.id}: p. {page}"
        for q in load_gold(path)
        for page in q.expected_pages
        if not any(words(phrase) in text[str(page)] for phrase in q.answer_text)
    ]
    assert wrong == []
