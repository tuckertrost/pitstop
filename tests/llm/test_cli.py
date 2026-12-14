import io

import pytest
from conftest import CAR_DATA, TIRE_LIGHT, TROUBLE_CODES
from fakes import FakeEmbedder, FakeModel, asks_for

from pitstop.config import Settings
from pitstop.core.sqlite_store import SqliteStore
from pitstop.llm.cli import main
from pitstop.llm.client import ModelError, Reply

CRV = "2022-honda-cr-v"
SEARCH = ("search_manual", {"question": "tire pressure"})


@pytest.fixture
def chat(db_path):
    def run(model, *args, typed=()):
        lines = iter(typed)

        def ask(prompt):
            try:
                return next(lines)
            except StopIteration:
                raise EOFError from None  # Ctrl-D

        out = io.StringIO()
        code = main(
            args or [CRV],
            settings=Settings(data_dir=db_path.parent),
            embedder=FakeEmbedder(),
            model=model,
            ask=ask,
            out=out,
        )
        return code, out.getvalue()

    return run


def test_one_question_is_answered_with_its_sources(chat):
    text = f"When it's cold (owner's manual p. 594).\n[figure {TIRE_LIGHT.figure_id}]"
    model = FakeModel(asks_for(SEARCH), Reply(text))

    code, out = chat(model, CRV, "When do I check the tires?")

    assert code == 0
    assert '[search_manual {"question": "tire pressure"}]' in out
    assert "When it's cold (owner's manual p. 594)." in out
    assert "Manual pages read: p. 594, " in out
    assert "figures/honda/a1b2c3.webp" in out
    assert "[figure" not in out
    assert "WARNING" not in out


def test_made_up_pages_are_pointed_out(chat):
    model = FakeModel(asks_for(SEARCH), Reply("See p. 999."), Reply("See p. 999."))

    assert "WARNING: the answer cites pages the model didn't read: 999" in chat(model, CRV, "?")[1]


def test_an_answer_that_was_cut_off_is_pointed_out(chat):
    model = FakeModel(asks_for(SEARCH), Reply("First, park on", cut_off=True))

    assert "cut off" in chat(model, CRV, "?")[1]


def test_a_failed_lookup_is_shown(chat):
    model = FakeModel(asks_for(("get_recalls", {})), Reply("I can't check."))

    _, out = chat(model, CRV, "Any recalls?")

    assert "[get_recalls {}] -> Error: Pitstop has no data on recalls" in out


def test_a_conversation_remembers_and_goes_on_after_a_failure(chat):
    model = FakeModel(
        asks_for(SEARCH),
        Reply("When it's cold."),
        ModelError("Wait a minute and try again."),
        asks_for(SEARCH),
        Reply("Every month."),
    )

    code, out = chat(model, typed=["When?", "How often?", "How often?", ""])

    assert code == 0
    assert "Ask about the 2022 honda cr-v" in out
    assert "Wait a minute" in out and "Every month." in out
    assert [m["content"] for m in model.seen[-1] if m["role"] != "tool"][1:4] == [
        "When?",
        "When it's cold.",
        "How often?",
    ]


def test_waiting_for_an_answer_can_be_stopped(chat):
    class Stopped:
        def reply(self, messages, tools):
            raise KeyboardInterrupt  # Ctrl-C

    code, out = chat(Stopped(), CRV, "When do I check the tires?")

    assert code == 130
    assert out.endswith("Stopped.\n")


def test_the_chat_ends_at_the_end_of_input(chat):
    assert chat(FakeModel(), typed=[])[0] == 0


@pytest.mark.parametrize(
    ("args", "model", "message"),
    [
        (["2020-kia-soul", "?"], FakeModel(), "Unknown vehicle '2020-kia-soul'. In the database"),
        ([CRV, "?"], FakeModel(ModelError("Is Ollama running?")), "Is Ollama running?"),
        ([CRV, "?"], None, "LLM_MODEL is not set"),
    ],
)
def test_problems_are_explained(chat, capsys, args, model, message):
    with pytest.raises(SystemExit):
        chat(model, *args)

    assert message in capsys.readouterr().err


def test_the_data_really_reaches_the_model(tmp_path):
    from pitstop.core.models import Vehicle

    with SqliteStore.build(tmp_path / "pitstop.db", FakeEmbedder().info) as store:
        store.replace_vehicle(Vehicle(CRV, 2022, "Honda", "CR-V"), [], [], [], car_data=CAR_DATA)
        store.replace_trouble_codes(TROUBLE_CODES)
    model = FakeModel(
        asks_for(("get_recalls", {}), ("lookup_trouble_code", {"code": "P0420"})), Reply("Yes.")
    )
    out = io.StringIO()

    main(
        [CRV, "Any recalls?"],
        settings=Settings(data_dir=tmp_path),
        embedder=FakeEmbedder(),
        model=model,
        out=out,
    )

    read = [m["content"] for m in model.seen[-1] if m["role"] == "tool"]
    assert "23V858000" in read[0] and "P0420" in read[1]
    assert "Records read: 23V858000, P0420" in out.getvalue()
