import json

import pytest
from conftest import TIRE_LIGHT
from fakes import FakeModel, asks_for

from pitstop.core.models import Chunk, ScoredChunk, Vehicle
from pitstop.core.tools import ToolResult
from pitstop.evals.answers import Lookup, SavedAnswer, answer_all, load_answers
from pitstop.evals.gold import GoldError, GoldQuestion
from pitstop.llm.client import ModelError, Reply

CRV = "2022-honda-cr-v"
CAR = Vehicle(CRV, 2022, "Honda", "CR-V")
OIL = GoldQuestion("crv-001", CRV, "fact", "How much oil?", (12,), ("3 quarts",), ("3 quarts",))
FUSE = GoldQuestion("crv-002", CRV, "fact", "Which fuse?", (30,), ("Fuse 24",), ("Fuse 24",))
RECALL = GoldQuestion("crv-003", CRV, "recall", "Any recalls?", expected_records=("23V1",))
SEARCH = ("search_manual", {"question": "oil"})


def passage(page: int, text: str) -> ScoredChunk:
    return ScoredChunk(
        Chunk(f"c{page}", CRV, "d", "Oil", page, page, "m.pdf", 2, "text", text, 2), 1.0
    )


class FakeToolbox:
    schemas = [{"function": {"name": "search_manual"}}]

    def __init__(self, *results: ToolResult) -> None:
        self.results = list(results)

    def names_another_year(self, question):
        return ""

    def run(self, name, arguments, owners_words=""):
        return self.results.pop(0)


def clock():
    """Every look at the clock is 10 seconds later than the last."""
    now = iter(range(0, 1000, 10))
    return lambda: float(next(now))


def answer(tmp_path, model, questions, *results):
    toolboxes = {CRV: (CAR, FakeToolbox(*results))}
    path = tmp_path / "answers.jsonl"
    return answer_all(model, toolboxes, questions, path, clock=clock())


def test_an_answer_is_saved_with_what_the_model_read(tmp_path):
    model = FakeModel(asks_for(SEARCH), Reply("3 quarts (p. 12)."))
    found = ToolResult("[p. 12] 3 quarts", chunks=(passage(12, "Use 3 quarts."),))

    answers = answer(tmp_path, model, [OIL], found)

    assert answers == [
        SavedAnswer(
            "crv-001",
            "How much oil?",
            "3 quarts (p. 12).",
            10.0,
            lookups=(Lookup("search_manual", '{"question": "oil"}', "[p. 12] 3 quarts"),),
            cited_pages=(12,),
            read_passage=True,
        )
    ]
    assert load_answers(tmp_path / "answers.jsonl", [OIL]) == answers


def test_the_right_page_without_the_answer_on_it_is_told_apart(tmp_path):
    model = FakeModel(asks_for(SEARCH), Reply("4 quarts (p. 12)."))

    [saved] = answer(tmp_path, model, [OIL], ToolResult("x", chunks=(passage(12, "Warm up."),)))

    assert saved.cited_pages == (12,) and not saved.read_passage


@pytest.mark.parametrize(("record", "right"), [("23V1", True), ("99V9", False)])
def test_the_right_record_counts_as_the_right_passage(tmp_path, record, right):
    model = FakeModel(asks_for(("get_recalls", {})), Reply("Yes."))

    [saved] = answer(tmp_path, model, [RECALL], ToolResult("x", records=(record,)))

    assert saved.read_passage is right


@pytest.mark.parametrize(("expected", "right"), [("Low Tire Pressure", True), ("Oil", False)])
def test_the_picture_has_to_be_the_expected_one(tmp_path, expected, right):
    light = GoldQuestion("crv-004", CRV, "warning_light", "?", (594,), expected_figures=(expected,))
    model = FakeModel(asks_for(SEARCH), Reply(f"See [figure {TIRE_LIGHT.figure_id}]."))

    [saved] = answer(tmp_path, model, [light], ToolResult("x", figures=(TIRE_LIGHT,)))

    assert saved.showed_figure is right


def test_an_answer_that_got_too_long_is_marked(tmp_path):
    model = FakeModel(asks_for(SEARCH), Reply("And then", cut_off=True))

    assert answer(tmp_path, model, [OIL], ToolResult("x"))[0].cut_off


def test_a_question_the_model_fails_on_is_recorded_and_the_rest_goes_on(tmp_path):
    model = FakeModel(
        *(asks_for(SEARCH), Reply("3 quarts.")),
        ModelError("too slow"),
        *(asks_for(("get_recalls", {})), Reply("One.")),
    )

    answers = answer(tmp_path, model, [OIL, FUSE, RECALL], ToolResult("a"), ToolResult("b"))

    assert [a.error for a in answers] == ["", "too slow", ""]
    assert answers[1].seconds == 10
    assert load_answers(tmp_path / "answers.jsonl", [OIL, FUSE, RECALL]) == answers


def test_a_failure_on_the_first_question_stops_the_run(tmp_path):
    with pytest.raises(ModelError, match="Ollama"):
        answer(tmp_path, FakeModel(ModelError("is Ollama running?")), [OIL])


def test_each_answer_is_on_disk_before_the_next_is_asked_for(tmp_path):
    path = tmp_path / "answers.jsonl"
    lines = []
    model = FakeModel(*(asks_for(SEARCH), Reply("3 quarts.")) * 2)
    toolboxes = {CRV: (CAR, FakeToolbox(ToolResult("a"), ToolResult("b")))}

    answer_all(
        model,
        toolboxes,
        [OIL, FUSE],
        path,
        on_answer=lambda a: lines.append(len(path.read_text().splitlines())),
    )

    assert lines == [1, 2]


def test_saved_answers_come_back_in_the_order_of_the_questions(tmp_path):
    model = FakeModel(*(asks_for(SEARCH), Reply("3 quarts.")) * 2)
    answer(tmp_path, model, [OIL, FUSE], ToolResult("a"), ToolResult("b"))

    again = load_answers(tmp_path / "answers.jsonl", [FUSE])

    assert [a.id for a in again] == ["crv-002"]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (None, "not found"),
        ("nonsense", "isn't a file of saved answers"),
        ('{"id": "crv-001"}', "isn't a file of saved answers"),
        ("", "has no answer to crv-001"),
    ],
)
def test_a_file_that_does_not_fit_is_refused(tmp_path, text, problem):
    path = tmp_path / "answers.jsonl"
    if text is not None:
        path.write_text(text)

    with pytest.raises(GoldError, match=problem):
        load_answers(path, [OIL])


def test_an_answer_to_an_older_wording_is_refused(tmp_path):
    answer(tmp_path, FakeModel(asks_for(SEARCH), Reply("3.")), [OIL], ToolResult("a"))
    path = tmp_path / "answers.jsonl"
    path.write_text(path.read_text().replace("How much oil?", "How many quarts?"))
    assert json.loads(path.read_text())["question"] == "How many quarts?"

    with pytest.raises(GoldError, match="worded differently"):
        load_answers(path, [OIL])
