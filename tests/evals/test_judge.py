import json

import pytest
from fakes import FakeModel

from pitstop.config import PROJECT_ROOT
from pitstop.core.models import Vehicle
from pitstop.evals.answers import Lookup, SavedAnswer
from pitstop.evals.gold import GoldError, GoldQuestion
from pitstop.evals.judge import Claim, Judge, load_instructions
from pitstop.llm.client import ModelError, Reply

CRV = "2022-honda-cr-v"
CAR = Vehicle(CRV, 2022, "Honda", "CR-V")
OIL = GoldQuestion("q1", CRV, "fact", "How much oil?", key_facts=("3 quarts", "With the filter"))
TORQUE = GoldQuestion("q2", CRV, "unanswerable", "What's the head bolt torque?")
ANSWER = SavedAnswer(
    "q1", "How much oil?", "3 quarts. {facts}", 1.0, (Lookup("a", "{}", "PAGE 12"),) * 2
)
REAL = PROJECT_ROOT / "evals" / "judge.md"


def facts(*said: bool, declines: bool = False) -> str:
    rows = [
        {"number": n, "words": f"w{n}", "verdict": "said" if s else "not said"}
        for n, s in enumerate(said, start=1)
    ]
    return json.dumps({"facts": rows, "declines": declines})


NO_CLAIMS = '{"claims": []}'


def judge(*replies: str, question=OIL, answer=ANSWER):
    model = FakeModel(*(Reply(reply) for reply in replies))
    return Judge(model, REAL).judge(question, answer, CAR), model


def test_the_judge_says_which_facts_are_there_and_which_claims_are_not():
    claims = json.dumps(
        {
            "claims": [
                {"claim": "Every week", "source": "Yearly", "verdict": "different"},
                {"claim": "3 quarts", "source": "Use 3 quarts", "verdict": "supported"},
                {"claim": "The manual doesn't say", "source": "", "verdict": "other"},
                {"claim": "It's blue", "source": None, "verdict": "Absent"},
            ]
        }
    )

    result, _ = judge(facts(True, False), claims)

    assert result.facts == (True, False)
    assert result.words == ("w1", "w2")
    assert result.declines is False
    assert result.unsupported == (
        Claim("Every week", "different", "Yearly"),
        Claim("It's blue", "absent", ""),
    )
    assert result.error == ""


def test_the_judge_reads_the_facts_first_and_the_sources_separately():
    _, model = judge(facts(True, True), NO_CLAIMS)

    first, second = (messages[0]["content"] for messages in model.seen)
    assert "1. 3 quarts\n2. With the filter" in first
    assert "(2 in all)" in first and "with 2 entries" in first
    assert "PAGE 12" not in first  # so it can't count a fact that only the manual says
    assert "PAGE 12\n\nPAGE 12" in second
    assert "With the filter" not in second
    assert "The owner has a 2022 Honda CR-V." in second
    for prompt in (first, second):
        assert "The owner asked: How much oil?" in prompt
        assert "3 quarts. {facts}" in prompt  # the answer's own braces aren't filled in
    assert model.offered == [[], []]


def test_the_judge_sees_which_other_car_was_asked_about():
    lookups = (
        Lookup("another_car", '{"car":"2021 RAV4"}', "Nothing here."),
        Lookup("a", "{}", "x"),
    )
    _, model = judge(
        facts(), NO_CLAIMS, question=TORQUE, answer=SavedAnswer("q2", "?", "No.", 1.0, lookups)
    )

    sources = model.seen[1][0]["content"]
    assert 'The question is about another car: {"car":"2021 RAV4"}\nNothing here.\n\nx' in sources


def test_a_question_to_decline_has_no_facts_to_look_for():
    result, model = judge(facts(declines=True), NO_CLAIMS, question=TORQUE)

    assert result.declines and result.facts == ()
    assert "there is no right answer" in model.seen[0][0]["content"]
    assert "with 0 entries" in model.seen[0][0]["content"]


def test_a_question_to_decline_needs_no_list_of_facts():
    result, _ = judge('{"declines": false}', NO_CLAIMS, question=TORQUE)

    assert result.error == "" and result.declines is False


def test_small_slips_in_the_json_are_fine():
    reply = facts(True, True).replace('"w1"', "null").replace("w2", "two\nlines")

    assert judge(reply, NO_CLAIMS)[0].words == ("", "two\nlines")


@pytest.mark.parametrize("around", ["```json\n{}\n```", "Here it is: {}"])
def test_text_around_the_json_is_ignored(around):
    result, _ = judge(around.replace("{}", facts(True, True)), NO_CLAIMS)

    assert result.facts == (True, True)


def test_facts_are_matched_by_their_number():
    reply = (
        '{"facts": [{"number": "2", "verdict": "different"}, {"number": 1, "verdict": "said"}], '
        '"declines": false}'
    )

    assert judge(reply, NO_CLAIMS)[0].facts == (True, False)


@pytest.mark.parametrize(
    ("bad", "problem"),
    [
        ("Looks fine to me.", "isn't valid JSON"),
        (facts(True), "each number from 1 to 2"),
        (facts(True, True, True), "each number from 1 to 2"),
        (facts(False, True, True).replace('"number": 3', '"number": 1'), "from 1 to 2"),
        ('{"facts": "all", "declines": false}', "'facts' must be a list"),
        ('{"facts": ["all"], "declines": false}', "'facts' must be a list"),
        (facts(True, True).replace('"said"', '"yes"'), "'verdict' must be one of said, different"),
        (facts(True, True).replace("declines", "refuses"), "'declines' must be true or false"),
    ],
)
def test_a_reply_in_the_wrong_form_is_asked_for_once_more(bad, problem):
    result, model = judge(bad, facts(True, True), NO_CLAIMS)

    assert result.facts == (True, True)
    assert model.seen[1][-2] == {"role": "assistant", "content": bad}
    assert problem in model.seen[1][-1]["content"]


def test_without_a_usable_reply_there_is_no_judgment():
    assert "isn't valid JSON" in judge("no", "still no")[0].error
    result, _ = judge(facts(True, True), "{}", '{"claims": 3}')
    assert "'claims' must be a list" in result.error
    assert result.facts == ()  # half a judgment would look like a whole one


@pytest.mark.parametrize(("verdict", "counts"), [("absent", 0), ("different", 1)])
def test_saying_that_the_manual_has_nothing_is_fine_unless_it_does(verdict, counts):
    claim = {"claim": "The manual doesn't mention it.", "source": "x", "verdict": verdict}

    result, _ = judge(facts(True, True), json.dumps({"claims": [claim]}))

    assert len(result.unsupported) == counts


@pytest.mark.parametrize(
    ("claim", "counts"),
    [
        ("Press the **OK button** twice (owner's manual p. 12).", 0),
        ("Press the OK button three times.", 1),
        ("the OK button", 1),  # too short to tell
    ],
)
def test_a_sentence_copied_from_the_sources_has_support(claim, counts):
    source = "(owner's manual p. 12) Clock\nTo set it, press the OK\nbutton twice. Then wait."
    answer = SavedAnswer("q1", "How much oil?", "x", 1.0, (Lookup("a", "{}", source),))
    reply = json.dumps({"claims": [{"claim": claim, "source": "", "verdict": "different"}]})

    result, _ = judge(facts(True, True), reply, answer=answer)

    assert len(result.unsupported) == counts


def test_a_claim_needs_a_known_verdict():
    result, _ = judge(facts(True, True), '{"claims": [{"claim": "x"}]}', "{}")

    assert "'claims' must be a list" in result.error


def test_a_missing_answer_is_not_judged():
    result, model = judge(answer=SavedAnswer("q1", "How much oil?", "", 1.0, error="too slow"))

    assert result.error == "there is no answer"
    assert model.seen == []


def test_a_judge_that_cannot_be_reached_stops_the_run():
    with pytest.raises(ModelError):
        Judge(FakeModel(ModelError("gone")), REAL).judge(OIL, ANSWER, CAR)


def test_the_instructions_need_both_parts(tmp_path):
    path = tmp_path / "judge.md"
    with pytest.raises(GoldError, match="not found"):
        load_instructions(path)
    path.write_text("# Facts\n\nLook.\n\n# Claims\n")
    with pytest.raises(GoldError, match="no part called 'Claims'"):
        load_instructions(path)


def test_the_real_instructions_use_every_text():
    parts = load_instructions(REAL)

    assert all(name in parts["Facts"] for name in ("{question}", "{answer}", "{facts}"))
    assert all(name in parts["Claims"] for name in ("{question}", "{answer}", "{sources}", "{car}"))
