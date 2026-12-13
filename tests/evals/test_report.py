import json
from dataclasses import replace

import pytest

from pitstop.core.models import Chunk, ScoredChunk
from pitstop.evals.gold import GoldQuestion
from pitstop.evals.metrics import Hit
from pitstop.evals.report import format_summary, summarize, write_run
from pitstop.evals.retrieval import QuestionResult, RetrievalRun

CRV = "2022-honda-cr-v"


def result(number: int, type_: str, page, passage, *, seconds=0.01, vehicle_id=CRV):
    question = GoldQuestion(
        f"crv-{number:03}", CRV, type_, f"Question {number}?", (640,), ("x",), ("x",)
    )
    chunk = Chunk(
        "c1", vehicle_id, "d", "Car > Fuses > Box A", 641, 642, "m.pdf", 1, "text", "Text.", 1
    )
    hit = None if question.must_decline else Hit(page, passage)
    return QuestionResult(question, (ScoredChunk(chunk, 0.5),), hit, seconds)


RUN = RetrievalRun(
    "combined",
    (
        result(1, "fact", 1, 1),
        result(2, "fact", 2, 6, seconds=0.05),
        result(3, "image", None, None),
        result(4, "procedure", 1, 2),
        result(5, "unanswerable", None, None),
    ),
)


def test_scores_leave_out_questions_to_decline():
    summary = summarize(RUN)

    assert summary.overall.count == 4
    assert summary.overall.page_recall == 0.75
    assert summary.overall.passage_recall == 0.5
    assert summary.overall.page_mrr == pytest.approx((1 + 1 / 2 + 0 + 1) / 4)
    assert summary.overall.passage_mrr == pytest.approx((1 + 1 / 6 + 0 + 1 / 2) / 4)
    assert (summary.median_seconds, summary.slowest_seconds) == (0.01, 0.05)


def test_scores_by_type():
    by_type = summarize(RUN).by_type

    assert list(by_type) == ["fact", "image", "procedure"]
    assert (by_type["fact"].count, by_type["fact"].passage_recall) == (2, 0.5)


def test_a_miss_is_a_passage_outside_the_top_5_even_if_the_page_is_in_it():
    assert [miss.question.id for miss in summarize(RUN).misses] == ["crv-002", "crv-003"]


def test_leaks_count_for_every_question_also_ones_to_decline():
    leaky = RetrievalRun(
        "combined",
        (result(1, "fact", 1, 1), result(2, "unanswerable", None, None, vehicle_id="other")),
    )

    assert summarize(leaky).leaked == 1


def test_a_leak_in_any_search_is_reported():
    """Merging the two searches can push a leaked result out of the combined top 20."""
    words = RetrievalRun("words", (result(1, "fact", 1, 1, vehicle_id="other"),))

    text = format_summary([RUN, words], {})

    assert "- Results from another car, in all searches: 1." in text
    assert "**Results from another car in the words search: 1.**" in text
    assert "in the combined search" not in text


def test_a_run_with_nothing_to_score_is_refused():
    with pytest.raises(ValueError, match="none of the questions has an answer"):
        summarize(RetrievalRun("combined", (result(1, "unanswerable", None, None),)))


def test_the_summary_shows_scores_and_names_the_misses():
    words = RetrievalRun("words", tuple(result(n, "fact", None, None) for n in (1, 2)))

    text = format_summary([RUN, words], {"Database": "abc123"})

    assert "5 questions: 4 scored, 1 to decline" in text
    assert "- Right page in the top 5: 3 of 4 (75%). Target 85%: NOT met." in text
    assert "- Right passage in the top 5: 2 of 4 (50%)." in text
    assert "- MRR: 0.62 by page, 0.42 by passage" in text
    assert "- Results from another car, in all searches: 0." in text
    assert "| fact | 2 | 2 | 1 | 0.58 |" in text
    assert "| words | 2 | 0 | 0 | 0.00 |" in text
    assert "**crv-002: Question 2?**" in text
    assert "- Right page: number 2. Right passage: number 6." in text
    assert "- Right page: not in the top 20. Right passage: not in the top 20." in text
    assert "- Came back 1: p. 641-642 | Fuses > Box A" in text
    assert "- Database: abc123" in text
    assert "crv-001" not in text


def test_pictures_are_scored_for_the_questions_that_expect_one():
    def about_a_picture(number, rank, pictures):
        r = result(number, "image", 1, 1)
        question = replace(r.question, expected_figures=("Horn",))
        return replace(r, question=question, figure=rank, pictures=pictures)

    results = [about_a_picture(1, 5, 4), about_a_picture(2, 6, 8), about_a_picture(3, None, 3)]
    run = RetrievalRun("combined", (*results, replace(result(4, "fact", 1, 1), pictures=99)))

    assert (
        "- Right picture with the top 5: 1 of 3 (33%) of the questions about one, among 5 "
        "pictures on average. Missed: crv-002, crv-003."
    ) in format_summary([run], {})
    assert "Right picture" not in format_summary([RUN], {})


def test_the_target_is_reported_as_met():
    text = format_summary([RetrievalRun("combined", (result(1, "fact", 1, 1),))], {})

    assert "Target 85%: met." in text
    assert "## Misses: no right passage in the top 5\n\nNone.\n" in text


def test_leaks_are_saved(tmp_path):
    leaky = RetrievalRun("words", (result(1, "fact", 1, 1, vehicle_id="other"),))

    _, results = write_run(tmp_path / "1", [leaky], {})

    assert json.loads(results.read_text())["leaked"] == 1


def test_a_run_is_saved_with_every_question(tmp_path):
    summary, results = write_run(tmp_path / "runs" / "1", [RUN], {})

    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert summary.read_text() == format_summary([RUN], {})
    assert [row["id"] for row in rows] == [f"crv-{n:03}" for n in range(1, 6)]
    assert (rows[1]["method"], rows[1]["page_rank"], rows[1]["passage_rank"]) == ("combined", 2, 6)
    assert rows[1]["results"] == [{"chunk_id": "c1", "pages": "p. 641-642", "score": 0.5}]
    assert (rows[1]["vehicle_id"], rows[1]["leaked"]) == (CRV, 0)
    assert rows[4]["page_rank"] is None
    # Manual text is copyrighted, and a run may be shared.
    assert "Text." not in results.read_text() + summary.read_text()
