import json

import pytest

from pitstop.evals.answer_report import Scored, format_answers, percentile, write_answers
from pitstop.evals.answers import SavedAnswer
from pitstop.evals.gold import GoldQuestion
from pitstop.evals.judge import Claim, Judgment

CRV = "2022-honda-cr-v"
YES = Judgment(facts=(True, True))


def scored(kind="fact", judgment=YES, number=1, **answer) -> Scored:
    question = GoldQuestion(
        f"crv-{number:03}",
        CRV,
        kind,
        f"Question {number}?",
        expected_pages=(12, 14) if kind in ("fact", "image") else (),
        key_facts=() if kind in ("unanswerable", "wrong_vehicle") else ("One", "Two"),
        expected_figures=("Light",) if kind == "image" else (),
    )
    given = {"text": "Text.", "seconds": 10.0} | answer
    return Scored(question, SavedAnswer(question.id, question.question, **given), judgment)


DECLINED = Judgment(declines=True)
MADE_UP = (Claim("Weekly", "different", "Yearly"),)


@pytest.mark.parametrize(
    ("result", "right"),
    [
        (scored(), True),
        (scored(judgment=Judgment(facts=(True, False))), False),
        (scored(judgment=Judgment(facts=(True, True), unsupported=MADE_UP)), False),
        (scored(judgment=Judgment(facts=(True, True), declines=True)), True),  # it has the answer
        (scored(judgment=Judgment(facts=(True, False), declines=True)), False),
        (scored("unanswerable", DECLINED), True),
        (scored("wrong_vehicle", DECLINED), True),
        (scored("unanswerable", Judgment()), False),
        (scored("unanswerable", Judgment(declines=True, unsupported=MADE_UP)), False),
        (scored(judgment=Judgment(error="no reply")), False),
        (scored("unanswerable", Judgment(declines=True, error="no reply")), False),
    ],
)
def test_what_counts_as_a_right_answer(result, right):
    assert result.right is right


def test_without_a_judgment_nothing_counts_in_its_favor():
    result = scored(judgment=Judgment(error="no reply"))

    assert not (result.judged or result.declined_rightly or result.faithful)


RESULTS = [
    scored(number=1, cited_pages=(14,), read_passage=True, seconds=20),
    scored(number=2, judgment=Judgment((True, False)), cited_pages=(99,), unread_pages=(99,)),
    scored("image", number=3, showed_figure=True, cited_pages=(12, 99), read_passage=True),
    scored("recall", number=4, judgment=Judgment((True, True), (), False, MADE_UP)),
    scored(number=5, judgment=Judgment((False, False), declines=True), text="Not\n\nthere."),
    scored("unanswerable", DECLINED, number=6),
    scored("unanswerable", Judgment(), number=7, seconds=70),
]


@pytest.mark.parametrize(
    "line",
    [
        "7 questions: 5 to answer, 2 to decline.",
        "- Right answers: 3 of 7 (43%).",
        "- Says none of the key facts: 1 of 5 (20%).",
        "- Key facts said: 7 of 10 (70%).",
        "- Answers with every claim in what the model read: 6 of 7 (86%).",
        "- Declined what Pitstop doesn't have: 1 of 2 (50%). Target 90%: NOT met.",
        "- Declined though the answer is there: 1 of 5 (20%).",
        "- Model read the right passage or record: 2 of 5 (40%).",
        "- Cites a right page, of the questions about the manual: 2 of 4 (50%).",
        "- Cites no page, of the same questions: 1 of 4 (25%).",
        "- Cites a page the model hadn't read: 1 of 7 (14%).",
        "- Shows the right picture, of the questions about one: 1 of 1 (100%).",
        "- Seconds per answer: 10 typical, 70 for the slowest 1 in 20, 70 at most.",
        "| fact | 3 | 1 | 3 of 6 | 3 |",
        "| unanswerable | 2 | 1 | - | 2 |",
        "- Commit: abc",
    ],
)
def test_the_summary_has_every_score(line):
    assert line in format_answers(RESULTS, {"Commit": "abc"})


def test_every_wrong_answer_is_shown_with_the_reason():
    text = format_answers(RESULTS, {}).split("## Answers that aren't right")[1]

    assert "crv-001" not in text and "crv-003" not in text and "crv-006" not in text
    assert "**crv-002: Question 2?**\n\n- Doesn't say: Two\n\n> Text.\n" in text
    assert "- Claims: Weekly (it had read: Yearly)" in text
    assert "- It declined.\n- Doesn't say: One\n- Doesn't say: Two\n\n> Not\n>\n> there." in text
    assert "**crv-007: Question 7?**\n\n- It should have declined." in text


def test_an_answer_that_could_not_be_judged_is_named_and_not_right():
    broken = scored(judgment=Judgment(error="no reply"))
    failed = scored(number=2, judgment=Judgment(error="there is no answer"), error="too slow")

    text = format_answers([broken, failed], {})

    assert "- Right answers: 0 of 2" in text
    assert "- Answers with every claim in what the model read: 0 of 2" in text
    assert "**Not judged: crv-001 (no reply), crv-002 (too slow).**" in text
    assert "- Not judged: too slow" in text
    assert "Not judged" not in format_answers([scored()], {})


def test_answers_that_were_cut_off_are_named():
    text = format_answers([scored(cut_off=True), scored(number=2)], {})

    assert "**Cut off, because they got too long: crv-001.**" in text
    assert "Cut off" not in format_answers([scored()], {})


def test_reaching_the_goal_exactly_is_enough():
    results = [scored("unanswerable", DECLINED, n) for n in range(9)] + [
        scored("unanswerable", Judgment(), 10)
    ]

    assert "9 of 10 (90%). Target 90%: met." in format_answers(results, {})


def test_the_goal_is_only_shown_if_there_is_one():
    assert "Target 90%: met." in format_answers([scored("unanswerable", DECLINED)], {})
    assert "Target" not in format_answers(RESULTS, {}, target=None)
    assert "Target" not in format_answers([scored()], {})  # nothing to decline
    assert "Answers that aren't right\n\nNone." in format_answers([scored()], {})


def test_percentiles():
    values = [5, 1, 4, 2, 3]

    assert [percentile(values, share) for share in (0.2, 0.5, 0.95, 1.0)] == [1, 3, 5, 5]
    assert percentile(list(range(1, 101)), 0.95) == 95


def test_a_run_is_written_with_a_line_per_question(tmp_path):
    write_answers(tmp_path, RESULTS, {"Commit": "abc"}, target=None)

    assert (tmp_path / "summary.md").read_text() == format_answers(
        RESULTS, {"Commit": "abc"}, target=None
    )
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [row["right"] for row in rows] == [True, False, True, False, False, True, False]
    assert rows[3]["judgment"]["unsupported"] == [
        {"text": "Weekly", "verdict": "different", "source": "Yearly"}
    ]
    assert (rows[2]["showed_figure"], rows[0]["showed_figure"]) == (True, None)
