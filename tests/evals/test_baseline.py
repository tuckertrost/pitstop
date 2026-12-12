import pytest

from pitstop.evals.baseline import (
    BaselineError,
    compare,
    load_baseline,
    make_baseline,
    save_baseline,
)
from pitstop.evals.gold import GoldQuestion
from pitstop.evals.metrics import Hit
from pitstop.evals.report import format_summary
from pitstop.evals.retrieval import QuestionResult, RetrievalRun

CRV = "2022-honda-cr-v"
RAV4 = "2021-toyota-rav4"
DETAILS = {"Run": "2026-12-11 09:00:00", "Database": "aaa", "Code": "one"}


def question(number: int, vehicle_id: str = CRV, **changes) -> GoldQuestion:
    values = dict(
        id=f"q-{number}",
        vehicle_id=vehicle_id,
        type="fact",
        question=f"Question {number}?",
        expected_pages=(640,),
        answer_text=("x",),
        key_facts=("x",),
    )
    return GoldQuestion(**(values | changes))


def run(ranks: dict[int, tuple[int | None, int | None]], **changes) -> RetrievalRun:
    """A run where question 1 had its right page and passage at ranks[1], and so on."""
    return RetrievalRun(
        "combined",
        tuple(QuestionResult(question(n, **changes), (), Hit(*r), 0.01) for n, r in ranks.items()),
    )


def ids(changes) -> list[str]:
    return [change.question.id for change in changes]


def test_a_baseline_survives_saving_and_loading(tmp_path):
    path = tmp_path / "baselines" / f"{CRV}.json"
    baseline = make_baseline(CRV, run({1: (1, 2), 2: (None, None)}), DETAILS)

    save_baseline(path, baseline)

    assert load_baseline(path) == baseline


def test_no_baseline_yet(tmp_path):
    assert load_baseline(tmp_path / "nope.json") is None


RANKS_AS_TEXT = (
    '{"vehicle_id": "car", "details": {}, "questions": '
    '{"q-1": {"fingerprint": "a", "page_rank": "1", "passage_rank": null}}}'
)


@pytest.mark.parametrize(
    "text", ["", "[]", "{}", '{"vehicle_id": "car", "details": {}}', RANKS_AS_TEXT]
)
def test_a_damaged_baseline_is_reported(tmp_path, text):
    path = tmp_path / "car.json"
    path.write_text(text)

    with pytest.raises(BaselineError, match="isn't a usable baseline"):
        load_baseline(path)


def test_a_baseline_for_another_car_is_not_used(tmp_path):
    path = tmp_path / "car.json"
    save_baseline(path, make_baseline(CRV, run({1: (1, 1)}), DETAILS))

    with pytest.raises(BaselineError, match=f"it's for {CRV}"):
        load_baseline(path)


def test_the_same_run_has_no_changes():
    same = run({1: (1, 1), 2: (None, None)})

    comparison = compare(make_baseline(CRV, same, DETAILS), same)

    assert comparison.count == 2
    assert comparison.page_recall == comparison.passage_recall == (0.5, 0.5)
    assert comparison.dropped == comparison.gained == comparison.not_compared == ()


def test_pages_and_passages_are_compared_separately():
    before = make_baseline(CRV, run({1: (2, None)}), DETAILS)

    comparison = compare(before, run({1: (2, 4)}))

    assert comparison.page_recall == (1, 1)
    assert comparison.passage_recall == (0, 1)
    assert comparison.passage_mrr == (0, 0.25)
    assert ids(comparison.gained) == ["q-1"]


def test_questions_that_left_or_entered_the_top_5_are_named():
    before = run({1: (1, 1), 2: (5, 5), 3: (None, None), 4: (1, 1), 5: (6, 6), 6: (2, 3)})
    after = run({1: (3, 5), 2: (6, 6), 3: (4, 4), 4: (1, None), 5: (20, 20), 6: (2, 1)})

    comparison = compare(make_baseline(CRV, before, DETAILS), after)

    # 1 and 6 only moved inside the top 5, and 5 only outside it.
    assert ids(comparison.dropped) == ["q-2", "q-4"]
    assert ids(comparison.gained) == ["q-3"]


def test_one_fixed_and_one_broken_do_not_cancel_out():
    before = make_baseline(CRV, run({1: (1, 1), 2: (None, None)}), DETAILS)

    comparison = compare(before, run({1: (None, None), 2: (1, 1)}))

    assert comparison.page_recall == (0.5, 0.5)  # the score alone shows nothing
    assert (ids(comparison.dropped), ids(comparison.gained)) == (["q-1"], ["q-2"])


def test_a_question_that_drops_one_way_and_gains_the_other_counts_as_dropped():
    before = make_baseline(CRV, run({1: (1, None)}), DETAILS)

    comparison = compare(before, run({1: (None, 1)}))

    assert (ids(comparison.dropped), comparison.gained) == (["q-1"], ())


@pytest.mark.parametrize(
    "changes", [{"question": "Other?"}, {"expected_pages": (1,)}, {"answer_text": ("y",)}]
)
def test_changed_questions_are_not_compared(changes):
    before = make_baseline(CRV, run({1: (1, 1)}), DETAILS)

    comparison = compare(before, run({1: (None, None)}, **changes))

    assert comparison.count == 0
    assert comparison.dropped == ()
    assert comparison.not_compared == ("q-1",)


def test_changing_only_the_key_facts_still_compares():
    before = make_baseline(CRV, run({1: (1, 1)}), DETAILS)

    assert compare(before, run({1: (1, 1)}, key_facts=("better",))).count == 1


def test_added_and_removed_questions_are_listed():
    before = make_baseline(CRV, run({1: (1, 1), 2: (1, 1)}), DETAILS)

    assert compare(before, run({2: (1, 1), 3: (1, 1)})).not_compared == ("q-1", "q-3")


def test_each_vehicle_has_its_own_baseline_without_questions_to_decline():
    decline = QuestionResult(
        question(9, type="unanswerable", expected_pages=(), answer_text=()), (), None, 0.01
    )
    both_cars = RetrievalRun(
        "combined",
        (*run({1: (1, 1)}).results, *run({2: (2, 2)}, vehicle_id=RAV4).results, decline),
    )

    baseline = make_baseline(CRV, both_cars, DETAILS)

    assert list(baseline.entries) == ["q-1"]
    assert compare(baseline, both_cars).not_compared == ()


def test_the_report_shows_what_changed():
    before = make_baseline(CRV, run({1: (1, 1), 2: (None, None), 3: (1, 1)}), DETAILS)
    after = run({1: (7, None), 2: (2, 2), 4: (1, 1)})

    text = format_summary([after], DETAILS | {"Database": "bbb"}, [compare(before, after)])

    assert "Baseline from 2026-12-11 09:00:00. Changed since: database." in text
    assert "- Right page in the top 5: 1 -> 1 of 2" in text
    assert "- MRR by passage: 0.50 -> 0.25" in text
    assert "- Dropped out of the top 5: 1\n  - q-1: Question 1? Page: 1 -> 7." in text
    assert "Passage: 1 -> >20." in text
    assert "- Came into the top 5: 1\n  - q-2:" in text
    assert "- Not compared (added, changed or removed): q-3, q-4" in text


def test_a_comparison_with_nothing_in_common_has_no_scores():
    before = make_baseline(CRV, run({1: (1, 1)}), DETAILS)
    after = run({2: (1, 1)})
    comparison = compare(before, after)

    text = format_summary([after], DETAILS, [comparison])

    assert "->" not in text
    assert "- Not compared (added, changed or removed): q-1, q-2" in text
