import itertools
from dataclasses import replace

import pytest
from fakes import FakeEmbedder

from pitstop.evals.gold import GoldQuestion
from pitstop.evals.metrics import Hit
from pitstop.evals.retrieval import METHODS, run_retrieval

CRV = "2022-honda-cr-v"
RAV4 = "2021-toyota-rav4"

PRESSURE = GoldQuestion(
    "crv-001", CRV, "procedure", "tire pressure?", (594,), ("when the tire is cold",), ("cold",)
)
BATTERY = GoldQuestion("crv-002", CRV, "fact", "CR2032", (606,), ("CR2032",), ("CR2032",))
TORQUE = GoldQuestion("crv-003", CRV, "unanswerable", "tire bolt torque?")


@pytest.mark.parametrize("method", METHODS)
def test_every_question_is_searched_and_ranked(store, method):
    run = run_retrieval(store, FakeEmbedder(), [PRESSURE, TORQUE], method)

    pressure, torque = run.results
    assert run.method == method
    assert pressure.hit == Hit(page=1, passage=1)
    assert torque.results and torque.hit is None


def test_the_picture_that_comes_with_a_result_is_ranked_and_counted(store):
    light = replace(PRESSURE, expected_figures=("Tire Pressure Indicator",))

    second = replace(light, question="CR2032 CR2032 battery remote type tire")  # its chunk is 2nd
    questions = [light, BATTERY, second]

    first, none, second = run_retrieval(store, FakeEmbedder(), questions, "words").results

    assert (first.figure, first.pictures) == (1, 2)
    assert (none.figure, none.pictures) == (None, 0)
    assert (second.figure, second.pictures) == (2, 2)


def test_only_pictures_in_the_top_5_are_counted(store, monkeypatch):
    """The person sees those. Counting more would make the score look harder to get."""
    monkeypatch.setattr("pitstop.evals.retrieval.TOP", 1)
    second = replace(PRESSURE, question="CR2032 CR2032 battery remote type tire")

    [result] = run_retrieval(store, FakeEmbedder(), [second], "words").results

    assert len(result.results) > 1
    assert result.pictures == 0


def test_the_methods_really_search_differently(store):
    # The fake model knows nothing about battery codes, so only the word search is sure of it.
    words, meaning = (
        run_retrieval(store, FakeEmbedder(), [BATTERY], method).results[0]
        for method in ("words", "meaning")
    )

    assert [r.chunk.page_start for r in words.results] == [606]
    assert len(meaning.results) == 4


@pytest.mark.parametrize("method", METHODS)
def test_each_method_returns_results_down_to_the_depth(store, monkeypatch, method):
    every_chunk = replace(PRESSURE, question="tire fuse oil battery")
    monkeypatch.setattr("pitstop.evals.retrieval.DEPTH", 3)

    [result] = run_retrieval(store, FakeEmbedder(), [every_chunk], method).results

    assert len(result.results) == 3


def test_an_unknown_method_is_refused(store):
    with pytest.raises(ValueError, match="method must be one of"):
        run_retrieval(store, FakeEmbedder(), [PRESSURE], "magic")


@pytest.mark.parametrize("method", METHODS)
def test_the_other_cars_manual_never_comes_back(store, method):
    # The RAV4's page says "tire pressure" twice, so it would win if cars weren't kept apart.
    run = run_retrieval(store, FakeEmbedder(), [PRESSURE, BATTERY, TORQUE], method)

    assert [r.leaked for r in run.results] == [0, 0, 0]


def test_leaks_are_counted_if_they_happen(store):
    class LeakyStore:
        """A store with the bug that the leakage score is there to catch."""

        def __getattr__(self, name):
            return getattr(store, name)

        def keyword_search(self, vehicle_id, query, k):
            return store.keyword_search(vehicle_id, query, k) + store.keyword_search(RAV4, query, k)

    for method in ("words", "combined"):
        [result] = run_retrieval(LeakyStore(), FakeEmbedder(), [PRESSURE], method).results
        assert result.leaked == 1


def test_loading_the_model_is_not_timed(store):
    embedder = FakeEmbedder()
    ticks = itertools.count()

    def clock():
        assert embedder.texts, "the model must be used once before timing starts"
        return next(ticks)

    run = run_retrieval(store, embedder, [PRESSURE, BATTERY], clock=clock)

    assert [r.seconds for r in run.results] == [1, 1]
