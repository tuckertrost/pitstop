import io
from textwrap import dedent

import pytest
from pdf_builder import Text, build_pdf, manual_page

from pitstop.config import Settings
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
