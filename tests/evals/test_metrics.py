import pytest

from pitstop.core.models import Chunk, ScoredChunk
from pitstop.evals.gold import GoldQuestion
from pitstop.evals.metrics import Hit, first_hit, mean_reciprocal_rank, recall_at

HORN = GoldQuestion("q", "car", "fact", "Horn fuse?", (640,), ("Horn | 10 A",), ("24",))


def result(page: int, text: str) -> ScoredChunk:
    return ScoredChunk(Chunk("c", "car", "d", "Fuses", page, page, "m.pdf", 1, "text", text, 1), 1)


def test_first_hit_ranks_the_page_and_the_passage_separately():
    results = [result(12, "Horn | 10 A"), result(640, "Fog lights"), result(640, "Horn | 10 A")]

    assert first_hit(HORN, results) == Hit(page=2, passage=3)


def test_first_hit_when_nothing_is_right():
    assert first_hit(HORN, [result(12, "Horn | 10 A")]) == Hit(page=None, passage=None)
    assert first_hit(HORN, []) == Hit(page=None, passage=None)


def test_recall_counts_ranks_up_to_k():
    assert recall_at(5, [1, 5, 6, None]) == 0.5
    assert recall_at(5, [None]) == 0


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([1, 2, 4, None]) == pytest.approx((1 + 0.5 + 0.25 + 0) / 4)
