"""Checks against the real 2022 CR-V manual, when it has been downloaded.

The manual is copyrighted and never in Git, so these are integration tests: run them with
`uv run pytest -m integration` after downloading it (see vehicles.yaml for the URL).
"""

import pytest

from pitstop.config import PROJECT_ROOT
from pitstop.ingest.inspect import PrintedRun, inspect_pdf
from pitstop.ingest.loaders import load_manual
from pitstop.ingest.normalize import clean_manual
from pitstop.vehicles import load_vehicles

MANUAL = PROJECT_ROOT / "data/manuals/honda-2022-cr-v/owners-manual.pdf"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not MANUAL.exists(), reason="CR-V manual not downloaded"),
]


def test_crv_manual_layout():
    report = inspect_pdf(MANUAL)

    assert report.page_count == 672
    assert report.pages_without_text == ()
    assert report.printed_runs == (PrintedRun(8, 671, -2),)
    assert report.non_english_pages == ()
    assert ("Index", 663, 672) in report.skip_sections
    assert ("Contents", 6, 7) in report.skip_sections


def test_crv_manual_cleaning():
    [crv] = [v for v in load_vehicles(PROJECT_ROOT / "vehicles.yaml") if v.year == 2022]
    result = clean_manual(load_manual(crv.manual, PROJECT_ROOT / "data/manuals"))
    kept = {page.position: page for page in result.pages}

    assert not set(range(663, 673)) & kept.keys()  # the index
    assert not {6, 7} & kept.keys()  # contents
    assert "HONDACommon" in result.icon_fonts
    tires = kept[597].text  # printed page 595
    assert tires.startswith("Tire and Loading Information Label")
    assert "P235/60 R18 102T" in tires
    assert "uu" not in tires and "Continued" not in tires
