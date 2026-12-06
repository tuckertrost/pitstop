"""Checks against the real 2022 CR-V manual, when it has been downloaded.

The manual is copyrighted and never in Git, so these are integration tests: run them with
`uv run pytest -m integration` after downloading it (see vehicles.yaml for the URL).
"""

import pytest

from pitstop.config import PROJECT_ROOT
from pitstop.ingest.inspect import PrintedRun, inspect_pdf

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
