import io
from textwrap import dedent

import pytest
from fakes import FakeEmbedder
from pdf_builder import Image, Text, build_pdf, manual_page

from pitstop.config import Settings
from pitstop.core.sqlite_store import SqliteStore
from pitstop.ingest.cli import main

VEHICLES = """
- vehicle_id: 2022-honda-cr-v
  year: 2022
  make: Honda
  model: CR-V
  sample_vin: 5J6RW2H8*NA
  source_names:
    nhtsa: {make: HONDA, model: CR-V}
    vpic: {make: HONDA, model: CR-V}
    epa: {make: Honda, models: [CR-V AWD]}
  manual:
    format: pdf_single
    files: [honda-2022-cr-v/owners-manual.pdf]
    skip_pages: [3]
"""


@pytest.fixture
def settings(tmp_path) -> Settings:
    """A data folder holding one small manual, and a vehicles file pointing at it."""
    folder = tmp_path / "data" / "manuals" / "honda-2022-cr-v"
    folder.mkdir(parents=True)
    body = "Check the tire pressure once a month when the tires are cold."
    build_pdf(
        folder / "owners-manual.pdf",
        [manual_page(n, Text(37, 60, body)) for n in range(1, 5)],
    )
    vehicles = tmp_path / "vehicles.yaml"
    vehicles.write_text(dedent(VEHICLES))
    return Settings(data_dir=tmp_path / "data", vehicles_file=vehicles)


def test_inspect_prints_the_report(make_pdf):
    path = make_pdf([manual_page(1, Text(37, 60, "Hello")), manual_page(2)])
    out = io.StringIO()

    assert main(["inspect", str(path)], out=out) == 0
    assert "Pages: 2" in out.getvalue()


def test_inspect_of_a_missing_file_fails_with_a_message(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["inspect", str(tmp_path / "nope.pdf")])

    assert exit_info.value.code == 2
    assert "not found" in capsys.readouterr().err


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 2


def test_clean_writes_the_cleaning_report(settings):
    out = io.StringIO()

    assert main(["clean", "--vehicles", "2022-honda-cr-v"], settings=settings, out=out) == 0

    report = settings.data_dir / "reports" / "2022-honda-cr-v-cleaning.md"
    assert "2022-honda-cr-v: 4 pages, 3 kept, 1 skipped." in out.getvalue()
    assert "| listed in skip_pages | 3 | 1 | 3 |" in report.read_text()


def test_clean_of_an_unknown_vehicle_fails_with_a_message(settings, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["clean", "--vehicles", "1999-nope"], settings=settings)

    assert exit_info.value.code == 2
    assert "unknown vehicle ID '1999-nope'" in capsys.readouterr().err


def test_clean_with_a_missing_manual_fails_with_a_message(settings, capsys):
    (settings.data_dir / "manuals" / "honda-2022-cr-v" / "owners-manual.pdf").unlink()

    with pytest.raises(SystemExit) as exit_info:
        main(["clean"], settings=settings)

    assert exit_info.value.code == 2
    assert "Manual file not found" in capsys.readouterr().err


def test_chunks_writes_both_reports(settings):
    out = io.StringIO()

    code = main(
        ["chunks"], settings=settings, out=out, make_counter=lambda: lambda text: len(text.split())
    )

    assert code == 0
    report = settings.data_dir / "reports" / "2022-honda-cr-v-chunks.md"
    assert "2022-honda-cr-v: 1 chunks." in out.getvalue()
    assert "Check the tire pressure once a month" in report.read_text()
    assert (settings.data_dir / "reports" / "2022-honda-cr-v-cleaning.md").exists()


def test_figures_writes_the_picture_report(settings):
    build_pdf(
        settings.data_dir / "manuals" / "honda-2022-cr-v" / "owners-manual.pdf",
        [manual_page(n, Text(37, 60, f"Page {n}"), Image((60, 90, 160, 165))) for n in (1, 2, 3)],
    )
    out = io.StringIO()

    assert main(["figures"], settings=settings, out=out) == 0

    report = settings.data_dir / "reports" / "2022-honda-cr-v-figures.html"
    assert "2022-honda-cr-v: 0 symbols and 2 pictures." in out.getvalue()  # page 3 is skipped
    assert "p. 2<" in report.read_text()


def build(settings, embedder, out=None) -> int:
    return main(
        ["build"],
        settings=settings,
        out=out or io.StringIO(),
        make_counter=lambda: lambda text: len(text.split()),
        embedder=embedder,
    )


def test_build_stores_the_manual_and_can_be_run_again(settings):
    out = io.StringIO()
    embedder = FakeEmbedder()

    assert build(settings, embedder, out) == 0
    assert build(settings, embedder) == 0  # replaces, doesn't add

    assert "2022-honda-cr-v: embedded and stored" in out.getvalue()
    with SqliteStore.open(settings.db_path) as store:
        [vehicle] = store.list_vehicles()
        [result] = store.keyword_search("2022-honda-cr-v", "tire pressure", 5)
    assert (vehicle.year, vehicle.make, vehicle.model) == (2022, "Honda", "CR-V")
    assert result.chunk.page_start == 1
    assert result.chunk.source_file == "honda-2022-cr-v/owners-manual.pdf"
    # What's embedded starts with the heading path.
    assert embedder.texts[0].startswith(result.chunk.heading_path)


def test_build_stores_the_pictures_and_drops_old_ones(settings):
    manual = settings.data_dir / "manuals" / "honda-2022-cr-v" / "owners-manual.pdf"
    text = Text(37, 60, "Check the tire pressure.")
    picture = Image((60, 90, 160, 165))
    build_pdf(manual, [manual_page(1, text, picture), manual_page(2, text, picture)])
    left_over = settings.data_dir / "figures" / "honda" / "000000000000.webp"
    left_over.parent.mkdir(parents=True)
    left_over.write_bytes(b"old")

    out = io.StringIO()

    assert build(settings, FakeEmbedder(), out) == 0

    assert "with 2 pictures in 1 files" in out.getvalue()
    with SqliteStore.open(settings.db_path) as store:
        [first] = store.figures_on_page("2022-honda-cr-v", 1)
        [second] = store.figures_on_page("2022-honda-cr-v", 2)
        assert first.figure_id == second.figure_id
        assert store.figure_bytes(first.figure_id).startswith(b"RIFF")
        assert "Check the tire pressure." in store.get_chunk(first.chunk_id).text
        assert store.figures_for_chunks([first.chunk_id])[0] == first
    assert (first.source_page, second.source_page) == (1, 2)
    assert [path.stem for path in left_over.parent.iterdir()] == [first.figure_id.split("/")[1]]


def test_build_with_another_model_fails_before_the_slow_work(settings, capsys):
    build(settings, FakeEmbedder())
    other = FakeEmbedder(model="other-model")

    with pytest.raises(SystemExit) as exit_info:
        build(settings, other)

    assert exit_info.value.code == 2
    assert "Delete it and build every vehicle again" in capsys.readouterr().err
    assert other.texts == []
