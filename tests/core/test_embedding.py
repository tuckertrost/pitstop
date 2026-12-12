import pytest

from pitstop.config import PROJECT_ROOT, Settings
from pitstop.core.embedding import BATCH_SIZE, FastEmbedder
from pitstop.ingest.chunking import bge_token_counter


class FakeModel:
    """Embeds a text as its length, and remembers the order it was given."""

    def embed(self, texts, batch_size):
        assert batch_size == BATCH_SIZE
        self.seen = list(texts)
        for text in texts:
            yield FakeVector([float(len(text))])


class FakeVector(list):
    def tolist(self):
        return list(self)


def test_embeddings_come_back_in_the_order_of_the_texts(tmp_path):
    embedder = FastEmbedder("any", tmp_path)
    embedder._model = model = FakeModel()

    assert embedder.embed(["ccc", "a", "bb"]) == [[3.0], [1.0], [2.0]]
    assert model.seen == ["a", "bb", "ccc"]  # similar lengths go together
    assert embedder.embed([]) == []


@pytest.mark.integration
def test_the_real_model():
    """Downloads bge-small (about 65 MB) the first time."""
    embedder = FastEmbedder(Settings().embed_model, PROJECT_ROOT / "data/models")
    tire, pressure, radio = embedder.embed(
        ["How do I check my tire pressure?", "Inflating the tires", "Pairing a phone"]
    )

    assert embedder.info.dims == len(tire) == 384
    assert _dot(tire, tire) == pytest.approx(1, abs=1e-5)
    assert _dot(tire, pressure) > _dot(tire, radio)
    # Chunks are measured with the same tokenizer the model uses, or the 480 limit is no use.
    text = "Maintenance > Tires\nCheck the TPMS at 33 psi (230 kPa)."
    assert bge_token_counter()(text) == len(embedder._model.model.tokenizer.encode(text).ids)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))
