import json

import pytest
from conftest import TIRE_LIGHT
from fakes import FakeModel, asks_for

from pitstop.core.models import Chunk, ScoredChunk, Vehicle
from pitstop.core.tools import NoDataError, ToolError, ToolResult
from pitstop.llm import agent
from pitstop.llm.agent import ANSWER, FIND, Answer, Step, Turn, answer_question, system_prompt
from pitstop.llm.client import ModelError, Reply

CAR = Vehicle("2022-honda-cr-v", 2022, "Honda", "CR-V")
SEARCH = ("search_manual", {"question": "oil"})


def passage(page: int | None, end: int | None = None, number: str = "") -> ScoredChunk:
    chunk_id = number or f"c{page}"
    return ScoredChunk(
        Chunk(chunk_id, CAR.vehicle_id, "d", "Oil", page, end, "m.pdf", 2, "text", "Oil.", 2), 1.0
    )


class FakeToolbox:
    schemas = [{"function": {"name": "search_manual"}}]

    def __init__(self, *results: ToolResult | ToolError) -> None:
        self.results = list(results)
        self.calls = []
        self.owners_words = []

    def names_another_year(self, question):
        return "2019 CR-V" if "2019" in question else ""

    def run(self, name, arguments, owners_words=""):
        self.calls.append((name, json.loads(arguments)))
        self.owners_words.append(owners_words)
        result = self.results.pop(0) if self.results else ToolResult("more")
        if isinstance(result, ToolError):
            raise result
        return result


FOUND = ToolResult("[p. 12] Use 3 quarts.", chunks=(passage(12, 14),), records=("R1",))


def ask(model, toolbox=None, earlier=(), **options) -> Answer:
    toolbox = toolbox or FakeToolbox(FOUND)
    return answer_question(model, toolbox, CAR, "How much oil?", earlier, **options)


def test_the_model_looks_something_up_and_then_answers():
    model = FakeModel(asks_for(SEARCH), Reply("3 quarts (owner's manual p. 12)."))
    seen = []

    answer = ask(model, on_step=seen.append)

    assert answer.text == "3 quarts (owner's manual p. 12)."
    assert answer.steps == (Step("search_manual", '{"question": "oil"}', FOUND.text, FOUND),)
    assert seen == list(answer.steps)
    assert (answer.chunks, answer.records) == (FOUND.chunks, ("R1",))
    call, result, check = model.seen[1][-3:]
    assert call["tool_calls"][0]["function"] == {
        "name": "search_manual",
        "arguments": '{"question": "oil"}',
    }
    assert result == {"role": "tool", "tool_call_id": "call-0", "content": FOUND.text}
    # The results are long, so the question is repeated after them.
    assert check["role"] == "user" and 'The owner asked: "How much oil?"' in check["content"]


def test_the_question_is_repeated_only_after_the_latest_results():
    again = ("search_manual", {"question": "engine oil amount"})
    model = FakeModel(asks_for(SEARCH), asks_for(again), Reply("3 quarts."))

    ask(model)

    asked = [sum("The owner asked" in str(m["content"]) for m in seen) for seen in model.seen]
    assert asked == [0, 1, 1]


def test_the_owners_own_words_go_with_the_first_search_only():
    again = ("search_manual", {"question": "engine oil amount"})
    toolbox = FakeToolbox(ToolResult("none", records=("R1",)), FOUND)
    model = FakeModel(asks_for(("get_recalls", {})), asks_for(SEARCH), asks_for(again), Reply("3."))

    ask(model, toolbox)

    assert toolbox.owners_words == ["How much oil?", "How much oil?", ""]


def test_this_model_in_another_year_is_refused_without_asking_the_model():
    model = FakeModel(Reply("I only have the 2022."))
    toolbox = FakeToolbox(ToolResult("Not here."))

    answer = answer_question(model, toolbox, CAR, "How much oil does a 2019 CR-V take?")

    assert toolbox.calls == [("another_car", {"car": "2019 CR-V"})]
    assert answer.text == "I only have the 2022."


def test_taking_this_car_for_another_is_not_a_lookup():
    model = FakeModel(
        asks_for(("another_car", {"car": "2022 Honda CR-V AWD"})),
        Reply("I can't help."),
        asks_for(SEARCH),
        Reply("3 quarts."),
    )

    answer = ask(model, FakeToolbox(ToolError("That is the owner's car."), FOUND))

    assert answer.text == "3 quarts."
    assert model.seen[1][0]["content"] == system_prompt(CAR, FIND)
    assert model.seen[1][-1]["role"] == "tool"  # nothing to check an answer against yet


def test_the_rules_for_writing_come_only_after_a_lookup():
    """With both at once, a real model skipped the lookup and made up an answer."""
    model = FakeModel(asks_for(SEARCH), Reply("3 quarts."))

    ask(model)

    prompts = [messages[0]["content"] for messages in model.seen]
    assert prompts == [system_prompt(CAR, FIND), system_prompt(CAR, ANSWER)]
    for prompt in prompts:
        assert "2022 Honda CR-V" in prompt
        assert "{" not in prompt


def test_an_answer_from_memory_is_not_accepted():
    model = FakeModel(Reply("5 quarts, I think."), asks_for(SEARCH), Reply("3 quarts."))

    assert ask(model).text == "3 quarts."
    assert model.seen[1][-1] == {"role": "user", "content": agent.LOOK_IT_UP}
    # The made-up answer mustn't find its way into the real one.
    assert not any("5 quarts" in str(messages) for messages in model.seen)


def test_the_manual_is_searched_for_a_model_that_will_not():
    model = FakeModel(Reply("5 quarts."), Reply("Still 5."), Reply("3 quarts."))
    toolbox = FakeToolbox(FOUND)

    answer = ask(model, toolbox)

    assert toolbox.calls == [("search_manual", {"question": "How much oil?"})]
    assert answer.text == "3 quarts."


def test_several_lookups_in_one_round():
    model = FakeModel(asks_for(SEARCH, ("get_recalls", {})), Reply("Done."))

    answer = ask(model, FakeToolbox(FOUND, ToolResult("none", records=("R2", "R1"))))

    assert [step.tool for step in answer.steps] == ["search_manual", "get_recalls"]
    assert answer.records == ("R1", "R2")
    assert [m["tool_call_id"] for m in model.seen[1] if m["role"] == "tool"] == ["call-0", "call-1"]


NOT_THERE = "The manual doesn't cover that."


def test_one_more_search_before_giving_up():
    again = ("search_manual", {"question": "engine oil amount"})
    model = FakeModel(asks_for(SEARCH), Reply(NOT_THERE), asks_for(again), Reply("3 quarts."))

    answer = ask(model, FakeToolbox(FOUND, FOUND))

    assert answer.text == "3 quarts."
    # The order has to come last: with the usual check after it, a real model ignored it.
    assert model.seen[2][-1]["content"] == agent.TRY_AGAIN


def test_giving_up_twice_is_accepted():
    again = ("search_manual", {"question": "engine oil amount"})
    model = FakeModel(asks_for(SEARCH), Reply(NOT_THERE), asks_for(again), Reply(NOT_THERE))

    assert ask(model, FakeToolbox(FOUND, FOUND)).text == NOT_THERE


def test_a_model_that_will_not_search_again_keeps_its_first_answer():
    """A real one filled the second answer with the torque of another part."""
    model = FakeModel(asks_for(SEARCH), Reply(NOT_THERE), Reply("30 lbf-ft for the drain bolt."))

    assert ask(model).text == NOT_THERE


def test_giving_up_after_two_kinds_of_lookups_is_accepted():
    model = FakeModel(asks_for(("get_known_issues", {})), asks_for(SEARCH), Reply(NOT_THERE))

    assert ask(model, FakeToolbox(FOUND, FOUND)).text == NOT_THERE


def test_only_the_manual_is_searched_again():
    model = FakeModel(asks_for(("get_specs", {})), Reply("The results don't mention horsepower."))

    assert ask(model).text == "The results don't mention horsepower."


@pytest.mark.parametrize(
    ("text", "gives_up"),
    [
        ("The owner's manual does not provide the part number.", True),
        ("The manual doesn’t cover how to bleed the brakes.", True),
        ("That isn't it. The results do not mention a price.", True),
        ("I couldn't find anything about the paint code.", True),
        ("I can't find it.", True),
        ("No, don't drive with the tailgate open (owner's manual p. 79).", False),
        ("The screen does not return to normal until you press the button.", False),
        ("See the manual. The light isn't a problem.", False),
    ],
)
def test_answers_that_nothing_was_found(text, gives_up):
    assert bool(agent.NOT_FOUND.search(text)) == gives_up


def test_a_lookup_that_fails_is_explained_to_the_model():
    model = FakeModel(asks_for(SEARCH), asks_for(("get_recalls", {})), Reply("Done."))

    answer = ask(model, FakeToolbox(ToolError("The question is empty."), FOUND))

    assert model.seen[1][-1]["content"] == "Error: The question is empty."
    assert answer.steps[0].result is None
    assert answer.chunks == FOUND.chunks


def test_after_a_failed_lookup_an_answer_from_memory_is_not_accepted():
    model = FakeModel(asks_for(SEARCH), Reply("5 quarts."), Reply("5 quarts!"), Reply("3 quarts."))
    toolbox = FakeToolbox(ToolError("There is no argument 'q'."), FOUND)

    assert ask(model, toolbox).text == "3 quarts."
    assert toolbox.calls[-1] == ("search_manual", {"question": "How much oil?"})


def test_after_only_failed_lookups_the_manual_is_searched():
    calls = [asks_for(("search_manual", {"q": str(number)})) for number in range(agent.MAX_ROUNDS)]
    model = FakeModel(*calls, Reply("3 quarts."))
    toolbox = FakeToolbox(*[ToolError("There is no argument 'q'.")] * agent.MAX_ROUNDS, FOUND)

    answer = ask(model, toolbox)

    assert answer.text == "3 quarts."
    assert answer.chunks == FOUND.chunks
    assert model.seen[-1][0]["content"] == system_prompt(CAR, ANSWER)


def test_data_that_was_never_loaded_can_be_answered_from():
    model = FakeModel(asks_for(("get_recalls", {})), Reply("I can't check recalls."))

    answer = ask(model, FakeToolbox(NoDataError("Pitstop has no data on recalls.")))

    assert answer.text == "I can't check recalls."
    assert model.seen[1][-2]["content"] == "Error: Pitstop has no data on recalls."


@pytest.mark.parametrize(
    "text", ["once a year/decade", "https://a.gov/recalls/123456", "235/65R17"]
)
def test_only_figure_ids_are_taken_out_of_an_answer(text):
    assert Answer(text, ()).text == text


def test_the_same_lookup_is_not_run_twice():
    model = FakeModel(asks_for(SEARCH), asks_for(SEARCH), Reply("Done."))
    toolbox = FakeToolbox(FOUND)

    ask(model, toolbox)

    assert len(toolbox.calls) == 1
    assert model.seen[2][-2]["content"] == agent.NOTHING_NEW


def test_a_model_that_keeps_looking_has_to_answer_in_the_end():
    calls = [asks_for(("search_manual", {"question": str(n)})).tool_calls for n in range(5)]
    rounds = [Reply("Let me look.", call) for call in calls]
    model = FakeModel(*rounds, Reply("Here's what I found."))

    answer = ask(model, FakeToolbox())

    assert answer.text == "Here's what I found."
    assert len(answer.steps) == 5
    assert [bool(tools) for tools in model.offered] == [True] * 5 + [False]
    assert model.seen[-1][-1]["content"] == agent.ANSWER_NOW


def test_the_results_stay_within_what_the_model_can_read(monkeypatch):
    """Too much, and Ollama drops the start of the conversation without a word."""
    monkeypatch.setattr(agent, "MAX_CHARS", 100)
    calls = [("search_manual", {"question": str(n)}) for n in range(3)]
    model = FakeModel(asks_for(*calls), Reply("Done."))
    toolbox = FakeToolbox(ToolResult("x" * 60), ToolResult("y" * 60), ToolResult("z" * 60))

    answer = ask(model, toolbox)

    assert len(toolbox.calls) == 2
    assert answer.steps[2].text == agent.ANSWER_NOW
    assert model.offered[-1] == []


def test_a_model_without_an_answer_is_an_error():
    with pytest.raises(ModelError, match="didn't write an answer"):
        ask(FakeModel(asks_for(SEARCH), Reply(""), Reply("")))
    assert ask(FakeModel(asks_for(SEARCH), Reply(""), Reply("3 quarts."))).text == "3 quarts."


def test_the_latest_questions_and_answers_are_remembered():
    earlier = [Turn(f"Question {n}?", f"Answer {n}.") for n in range(6)]
    model = FakeModel(asks_for(SEARCH), Reply("Done."))

    ask(model, earlier=earlier)

    contents = [m["content"] for m in model.seen[0]]
    assert contents[1:] == [
        text for n in range(2, 6) for text in (f"Question {n}?", f"Answer {n}.")
    ] + ["How much oil?"]


# --- citations ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "pages"),
    [
        ("3 quarts (owner's manual p. 12).", (12,)),
        ("See pp. 12-14, or p. 20 and 21.", (12, 14, 20, 21)),
        ("Page 12, pages 13–15.", (12, 13, 15)),
        ("p. 12 and p. 12", (12,)),
        ("It takes 3.7 US qt at 12 months. Step 4.", ()),
        ("(PDF p. 2)", ()),
        ("[figure honda/a1b2c3d4 p. 99]", ()),
    ],
)
def test_cited_pages_are_found(text, pages):
    assert Answer(text, ()).cited_pages == pages


def test_pages_the_model_never_read_are_noticed():
    steps = (
        Step("search_manual", "{}", "", ToolResult("", chunks=(passage(12, 14), passage(None)))),
    )

    assert Answer("p. 12, p. 13, p. 14", steps).unread_pages == ()
    assert Answer("p. 11, p. 13, p. 15", steps).unread_pages == (11, 15)
    assert Answer("p. 2", steps).unread_pages == (2,)
    assert Answer("p. 12", ()).unread_pages == (12,)


def test_made_up_pages_are_sent_back_once():
    model = FakeModel(asks_for(SEARCH), Reply("3 quarts (p. 99)."), Reply("3 quarts (p. 12)."))

    assert ask(model).text == "3 quarts (p. 12)."
    told = model.seen[-1][-1]["content"]
    assert "aren't in the results: 99" in told
    assert "The pages you read are: p. 12-14." in told


@pytest.mark.parametrize("second", ["3 quarts (p. 98).", ""])
def test_pages_that_stay_wrong_are_reported(second):
    model = FakeModel(asks_for(SEARCH), Reply("3 quarts (p. 99)."), Reply(second))

    answer = ask(model)

    assert answer.text == "3 quarts (p. 99)."
    assert answer.unread_pages == (99,)


# --- what goes with the answer --------------------------------------------------------------


def test_a_passage_read_twice_is_listed_once_where_it_came_first():
    first, second = passage(12), passage(20)
    steps = tuple(
        Step("search_manual", str(n), "", ToolResult("", chunks=chunks))
        for n, chunks in enumerate([(first, second), (passage(30), first)])
    )

    assert [r.chunk.page_start for r in Answer("", steps).chunks] == [12, 20, 30]


def test_pictures_are_shown_if_the_answer_marks_them_or_the_model_fetched_them():
    other = agent.Figure("honda/ffffff", *list(TIRE_LIGHT.__dict__.values())[1:])
    searched = Step("search_manual", "", "", ToolResult("", figures=(TIRE_LIGHT, other)))
    fetched = Step("get_figure", "", "", ToolResult("", figures=(other,)))
    marked = "It's the tire light.\n\n[figure honda/a1b2c3]\n\nAdd air."

    assert Answer("It's the tire light.", (searched,)).figures == ()
    assert Answer(marked, (searched,)).figures == (TIRE_LIGHT,)
    assert Answer("Here it is.", (searched, fetched)).figures == (other,)
    assert Answer("[figure honda/123456]", (searched,)).figures == ()  # made up
    assert "figure" not in Answer(marked, (searched,)).text
    assert "Add air." in Answer(marked, (searched,)).text


@pytest.mark.parametrize(
    "mark",
    [
        "[figure honda/a1b2c3]",
        "[figure: honda/a1b2c3]",
        "[honda/a1b2c3]",
        "![Tire light](honda/a1b2c3)",
        "![honda/a1b2c3](honda/a1b2c3)",
        "(figure honda/a1b2c3)",
        "(figure ID: honda/a1b2c3)",
        "honda/a1b2c3",
    ],
)
def test_a_picture_is_recognized_however_the_model_marks_it(mark):
    searched = Step("search_manual", "", "", ToolResult("", figures=(TIRE_LIGHT,)))
    answer = Answer(f"It's this light: {mark}\nSee it (p. 12) [note].", (searched,))

    assert answer.figures == (TIRE_LIGHT,)
    assert answer.text == "It's this light:\nSee it (p. 12) [note]."


def test_the_prompts_do_not_give_away_the_test():
    """Their examples must be made up: a real page or code could be a gold question's answer."""
    text = FIND.read_text() + ANSWER.read_text()

    assert Answer(text, ()).cited_pages == (123,)
    assert "honda/" not in text
