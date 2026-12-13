import io
from datetime import date
from textwrap import dedent

import PIL.Image
import pymupdf
import pytest
from conftest import FAKE_TODAY
from fakes import FakeEmbedder
from pdf_builder import Image, Text, build_pdf, manual_page

from pitstop.config import Settings
from pitstop.core.models import Figure, Vehicle
from pitstop.core.sqlite_store import SqliteStore
from pitstop.ingest.car_data import load_car_data, load_trouble_codes
from pitstop.ingest.cli import main
from pitstop.vehicles import load_vehicles

VEHICLES = """
- vehicle_id: 2022-honda-cr-v
  year: 2022
  make: Honda
  model: CR-V
  power: [gas, diesel]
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
def settings(tmp_path, fake_http, crv_routes) -> Settings:
    """A data folder with one small manual and the car's data, and a vehicles file."""
    folder = tmp_path / "data" / "manuals" / "honda-2022-cr-v"
    folder.mkdir(parents=True)
    body = "Check the tire pressure once a month when the tires are cold."
    build_pdf(
        folder / "owners-manual.pdf",
        [manual_page(n, Text(37, 60, body)) for n in range(1, 5)],
    )
    vehicles = tmp_path / "vehicles.yaml"
    vehicles.write_text(dedent(VEHICLES))
    # Saved the way `pitstop-fetch` does it. `build` then reads it back without going online.
    http, _ = fake_http(crv_routes)
    [vehicle] = load_vehicles(vehicles)
    load_car_data(http, vehicle, today=lambda: FAKE_TODAY)
    load_trouble_codes(http)
    http.cache_dir.rename(tmp_path / "data" / "raw")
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


def test_figures_warns_when_warning_lights_may_be_missing(settings):
    """No lights at all, and a table whose rows can't be told apart."""
    doc = pymupdf.open(settings.data_dir / "manuals" / "honda-2022-cr-v" / "owners-manual.pdf")
    page = doc[1]
    for row, name in enumerate(["Name", "Low Fuel", "Low Oil"]):
        y = 100 + row * 50
        page.insert_text((95, y + 14), name, fontsize=9)
        page.insert_text((200, y + 14), "Explanation", fontsize=9)
        if row:
            page.draw_oval(pymupdf.Rect(55, y + 10, 75, y + 30), color=None, fill=(0, 0, 0))
    for y in (100, 150, 200, 250):
        page.draw_line((40, y), (300, y), width=0.7)
    for x in (40, 90, 190, 300):
        page.draw_line((x, 100), (x, 250), width=0.7)
    doc.saveIncr()
    out = io.StringIO()

    assert main(["figures"], settings=settings, out=out) == 0

    assert "WARNING: warning lights may be missing or have no name on p. 2:" in out.getvalue()
    assert "WARNING: no warning lights were found" in out.getvalue()


def build(settings, embedder, out=None, today=FAKE_TODAY) -> int:
    return main(
        ["build"],
        settings=settings,
        out=out or io.StringIO(),
        make_counter=lambda: lambda text: len(text.split()),
        embedder=embedder,
        today=lambda: today,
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


def test_build_stores_the_cars_data(settings):
    out = io.StringIO()

    assert build(settings, FakeEmbedder(), out) == 0

    assert "all vehicles: 2 trouble codes" in out.getvalue()
    assert (
        "2022-honda-cr-v: 3 recalls, 4 complaints, 2 service bulletins, 2 safety ratings and "
        "1 EPA variants, retrieved 2026-12-05"
    ) in out.getvalue()
    with SqliteStore.open(settings.db_path) as store:
        assert len(store.recalls("2022-honda-cr-v")) == 3
        assert store.trouble_code("P0420").title
        assert store.get_vehicle("2022-honda-cr-v").power == ("gas", "diesel")


@pytest.mark.parametrize(
    "missing", ["nhtsa/recalls*", "tsb/*2020*", "fueleconomy/4443*", "obdex/*P0*"]
)
def test_build_without_all_the_data_fails_before_the_slow_work(settings, capsys, missing):
    """Left out, a car with recalls would look like one nobody has checked."""
    for path in (settings.data_dir / "raw").glob(missing):
        path.unlink()
    embedder = FakeEmbedder()

    with pytest.raises(SystemExit):
        build(settings, embedder)

    error = capsys.readouterr().err
    assert "hasn't been downloaded" in error
    assert "Run `pitstop-fetch" in error
    assert embedder.texts == []
    assert not settings.db_path.exists()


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


def test_build_names_checked_descriptions_that_lost_their_picture(settings):
    folder = settings.vehicles_file.parent / "descriptions"
    folder.mkdir()
    (folder / "honda.yaml").write_text(
        "- {figure: honda/a1, printed: 2022-honda-cr-v p. 89, words: HOLD, checked: true}"
    )
    out = io.StringIO()

    assert build(settings, FakeEmbedder(), out) == 0

    assert "WARNING: 1 checked descriptions aren't used" in out.getvalue()
    assert "honda/a1 (2022-honda-cr-v p. 89)" in out.getvalue()


def test_building_one_car_keeps_the_pictures_of_the_brands_other_cars(settings):
    """They share a folder, and old files in it are deleted."""
    civic, embedder = "2022-honda-civic", FakeEmbedder()
    light = Figure("honda/a1", civic, None, "symbol", "Low Fuel Indicator", 89, "m.pdf", 91, 9, 9)
    with SqliteStore.build(settings.db_path, embedder.info) as store:
        store.replace_vehicle(Vehicle(civic, 2022, "Honda", "Civic"), [], [], [], [light])
        picture = store.figures_dir / "honda" / "a1.webp"
    picture.parent.mkdir(parents=True)
    PIL.Image.new("RGB", (9, 9)).save(picture)

    assert build(settings, embedder) == 0

    assert picture.exists()


def test_build_with_another_model_fails_before_the_slow_work(settings, capsys):
    build(settings, FakeEmbedder())
    other = FakeEmbedder(model="other-model")

    with pytest.raises(SystemExit) as exit_info:
        build(settings, other)

    assert exit_info.value.code == 2
    assert "Delete it and build every vehicle again" in capsys.readouterr().err
    assert other.texts == []


# --- describe -------------------------------------------------------------------------------


@pytest.fixture
def stored_light(settings) -> Settings:
    """A database with one warning light, and its picture."""
    crv, embedder = "2022-honda-cr-v", FakeEmbedder()
    light = Figure("honda/a1", crv, None, "symbol", "Low Fuel Indicator", 89, "m.pdf", 91, 9, 9)
    with SqliteStore.build(settings.db_path, embedder.info) as store:
        store.replace_vehicle(Vehicle(crv, 2022, "Honda", "CR-V"), [], [], [], [light])
        folder = store.figures_dir / "honda"
    folder.mkdir(parents=True)
    PIL.Image.new("RGB", (9, 9)).save(folder / "a1.webp")
    return settings


def test_describe_adds_drafts_once_and_shows_them(settings, stored_light):
    asked = []

    def vision(image, name):
        asked.append(name)
        return "", "A gas pump."

    out = io.StringIO()
    assert main(["describe"], settings=settings, out=out, vision=vision) == 0
    file = settings.vehicles_file.parent / "descriptions" / "honda.yaml"
    assert f"1 new drafts in {file}" in out.getvalue()
    assert "0 of 1 descriptions checked" in out.getvalue()
    report = settings.data_dir / "reports" / "2022-honda-cr-v-descriptions.html"
    assert "A gas pump." in report.read_text()

    file.write_text(file.read_text().replace("checked: false", "checked: true"))
    out = io.StringIO()
    assert main(["describe"], settings=settings, out=out, vision=vision) == 0
    assert "new drafts" not in out.getvalue()
    assert "1 of 1 descriptions checked" in out.getvalue()
    assert asked == ["Low Fuel Indicator"]


def test_describe_needs_a_model_to_be_chosen(settings, stored_light, capsys):
    with pytest.raises(SystemExit):
        main(["describe"], settings=settings)

    assert "VISION_MODEL is not set" in capsys.readouterr().err


def test_a_mistake_in_the_descriptions_stops_the_build_early(settings, capsys):
    folder = settings.vehicles_file.parent / "descriptions"
    folder.mkdir()
    (folder / "honda.yaml").write_text("- {figure: a}")
    embedder = FakeEmbedder()

    with pytest.raises(SystemExit):
        build(settings, embedder)

    assert "honda.yaml entry 1" in capsys.readouterr().err
    assert embedder.texts == []


def test_a_build_in_a_new_year_still_finds_last_years_bulletins(settings):
    """NHTSA's newest file is named after the year, so in January its name changes."""
    assert build(settings, FakeEmbedder(), today=date(2027, 1, 2)) == 0

    with SqliteStore.open(settings.db_path) as store:
        assert len(store.tsbs("2022-honda-cr-v")) == 2


def test_a_build_asks_for_bulletin_files_that_came_out_since(settings, capsys):
    """By 2032 there are newer files, and the bulletins in them would be missing."""
    with pytest.raises(SystemExit):
        build(settings, FakeEmbedder(), today=date(2032, 1, 2))

    assert "TSBS_RECEIVED_2025-2029.zip hasn't been downloaded" in capsys.readouterr().err
