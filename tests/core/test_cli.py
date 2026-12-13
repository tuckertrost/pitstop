import io
import shutil

import pytest
from fakes import FakeEmbedder

from pitstop.config import PROJECT_ROOT, Settings
from pitstop.core.cli import PREVIEW_CHARS, main

CRV = "2022-honda-cr-v"
REAL = Settings()


@pytest.fixture
def settings(tmp_path, db_path) -> Settings:
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(db_path, data / "pitstop.db")
    return Settings(data_dir=data)


def search(settings, *args, embedder=None) -> str:
    out = io.StringIO()
    assert main([*args], settings=settings, embedder=embedder or FakeEmbedder(), out=out) == 0
    return out.getvalue()


def test_prints_pages_headings_and_text(settings):
    text = search(settings, CRV, "tire pressure", "-k", "1")

    assert text == (
        "1. p. 594 | Tires > Checking\n   Measure the tire pressure when the tire is cold.\n\n"
    )


def test_pictures_are_listed_under_their_chunk_if_asked_for(settings):
    text = search(settings, CRV, "tire pressure", "-k", "2", "--pictures")

    folder = settings.data_dir / "figures" / "honda"
    first, second = text.strip().split("\n\n")
    assert first.endswith(
        f"is cold.\n   [Low Tire Pressure Indicator] {folder / 'a1b2c3.webp'}\n"
        f"   [Low Tire Pressure Message] {folder / 'd4e5f6.webp'}"
    )
    assert ".webp" not in second
    assert ".webp" not in search(settings, CRV, "tire pressure")


def test_long_text_is_shortened_unless_full(settings, monkeypatch):
    monkeypatch.setattr("pitstop.core.cli.PREVIEW_CHARS", 20)
    assert PREVIEW_CHARS > 20

    assert "   Measure the tire ...\n" in search(settings, CRV, "tire", "-k", "1")
    assert "is cold." in search(settings, CRV, "tire", "-k", "1", "--full")


@pytest.mark.parametrize(
    "args, message",
    [
        (["1999-nope", "tire"], "Unknown vehicle '1999-nope'"),
        ([CRV, " "], "the question is empty"),
        ([CRV, "tire", "-k", "0"], "must be at least 1"),
    ],
)
def test_mistakes_get_a_message(settings, capsys, args, message):
    with pytest.raises(SystemExit) as exit_info:
        main(args, settings=settings, embedder=FakeEmbedder())

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_a_missing_database_says_how_to_build_it(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([CRV, "tire"], settings=Settings(data_dir=tmp_path), embedder=FakeEmbedder())

    assert "pitstop-ingest build" in capsys.readouterr().err


# --- M2's done-when check, on the real database ---------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(not REAL.db_path.exists(), reason="run `pitstop-ingest build` first")
@pytest.mark.parametrize(
    "question, page",
    [
        ("tire pressure", "p. 594"),
        ("how do I reset the maintenance minder", "p. 572"),
        ("which fuse is the horn", "p. 640"),
        ("CR2032", "p. 606"),
        ("oil light came on while driving", "p. 633"),
    ],
)
def test_real_questions_find_their_page(question, page):
    out = io.StringIO()

    main([CRV, question], settings=REAL, out=out)

    results = [line for line in out.getvalue().splitlines() if line[:1].isdigit()]
    assert len(results) == 8
    assert any(f". {page} |" in line for line in results)


# --- M4's done-when check ---


@pytest.mark.integration
@pytest.mark.skipif(not REAL.db_path.exists(), reason="run `pitstop-ingest build` first")
@pytest.mark.parametrize(
    "question",
    [
        "There's an orange light shaped like a horseshoe with an exclamation point. What is it?",
        "what is the tire pressure light",
    ],
)
def test_asking_about_the_tire_pressure_light_returns_its_picture(question):
    out = io.StringIO()

    main([CRV, question, "--pictures"], settings=REAL, out=out)

    names = {
        line.split("]")[0].strip(" [")
        for line in out.getvalue().splitlines()
        if "honda/b2d929eae4db.webp" in line
    }
    assert names == {"Low Tire Pressure/TPMS Indicator"}


@pytest.mark.integration
@pytest.mark.skipif(not REAL.db_path.exists(), reason="run `pitstop-ingest build` first")
def test_contents_and_index_pages_are_not_in_the_database():
    import sqlite3

    assert REAL.data_dir == PROJECT_ROOT / "data"
    with sqlite3.connect(REAL.db_path) as db:
        pages = {p for (p,) in db.execute("SELECT source_page FROM chunks")}
    assert pages
    assert not pages & {6, 7, *range(663, 673)}
