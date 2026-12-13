import pytest
from fakes import FakeEmbedder

from pitstop.core.models import Chunk, ScoredChunk
from pitstop.core.search import RRF_K, UnknownVehicleError, merge_by_rank, search_manual
from pitstop.core.store import StoreError

CRV = "2022-honda-cr-v"


def scored(*names: str) -> list[ScoredChunk]:
    """A ranked list. The scores are nonsense, because merging must not use them."""
    return [
        ScoredChunk(Chunk(name, CRV, "d", "H", 1, 1, "m.pdf", 1, "text", "t", 1), score=99.0)
        for name in names
    ]


def names(results) -> list[str]:
    return [r.chunk.chunk_id for r in results]


# --- merging --------------------------------------------------------------------------------


def test_chunks_found_by_both_searches_come_first():
    merged = merge_by_rank([scored("a", "b", "c"), scored("d", "c")])

    assert names(merged) == ["c", "a", "d", "b"]
    assert merged[0].score == pytest.approx(1 / (RRF_K + 3) + 1 / (RRF_K + 2))


def test_merging_nothing():
    assert merge_by_rank([[], []]) == []


# --- searching ------------------------------------------------------------------------------


def test_the_answer_comes_first(store):
    results = search_manual(store, FakeEmbedder(), CRV, "what tire pressure?")

    assert results[0].chunk.page_start == 594


def test_keyword_search_finds_codes_the_embeddings_know_nothing_about(store):
    results = search_manual(store, FakeEmbedder(), CRV, "CR2032", k=2)

    assert 606 in [r.chunk.page_start for r in results]


def test_the_owners_own_words_are_searched_too(store):
    """A model that rewords a question can lose the word that mattered."""

    def score_of_606(other_words: str) -> float:
        embedder = FakeEmbedder()
        found = search_manual(store, embedder, CRV, "tire", k=20, other_words=other_words)
        assert embedder.texts == ["tire", other_words]
        return next(r.score for r in found if r.chunk.page_start == 606)

    # The fake embedder sees no difference between these two, so only the keyword search does.
    assert score_of_606("CR2032") > score_of_606("XY9999")


@pytest.mark.parametrize("other", ["", "  ", "tire pressure"])
def test_the_same_words_again_change_nothing(store, other):
    alone = search_manual(store, FakeEmbedder(), CRV, "tire pressure")

    assert search_manual(store, FakeEmbedder(), CRV, "tire pressure", other_words=other) == alone


def test_k_limits_the_results(store):
    assert len(search_manual(store, FakeEmbedder(), CRV, "tire", k=1)) == 1


@pytest.mark.parametrize("question", ["tire pressure", "CR2032"])
def test_another_vehicle_never_appears(store, question):
    """The RAV4's only chunk matches both questions better than anything in the CR-V's."""
    results = search_manual(store, FakeEmbedder(), CRV, question, k=20)

    assert {r.chunk.vehicle_id for r in results} == {CRV}


def test_an_unknown_vehicle_is_an_error_that_lists_the_known_ones(store):
    with pytest.raises(UnknownVehicleError, match="2021-toyota-rav4, 2022-honda-cr-v"):
        search_manual(store, FakeEmbedder(), "1999-nope", "tire")


def test_a_different_embedding_model_is_refused(store):
    with pytest.raises(StoreError, match="Set EMBED_MODEL to match"):
        search_manual(store, FakeEmbedder("other-model"), CRV, "tire")


def test_an_empty_question_is_refused(store):
    with pytest.raises(ValueError, match="question is empty"):
        search_manual(store, FakeEmbedder(), CRV, "  ")


# --- how pages are cited --------------------------------------------------------------------


@pytest.mark.parametrize(
    "start, end, expected",
    [(594, 594, "p. 594"), (594, 596, "p. 594-596"), (None, None, "PDF p. 7")],
)
def test_pages(start, end, expected):
    chunk = Chunk("c", CRV, "d", "H", start, end, "m.pdf", 7, "text", "t", 1)

    assert chunk.pages == expected
