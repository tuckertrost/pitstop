"""Live checks against the real APIs. Skipped by default; run with: uv run pytest -m integration

These confirm the saved fixtures still look like what the APIs return today. They check
shapes and the presence of data, not exact counts, which change as NHTSA adds records.
"""

import pytest

from pitstop.sources import fueleconomy, nhtsa, obdex, tsb_files, vpic
from pitstop.sources.http import HttpClient

pytestmark = pytest.mark.integration


@pytest.fixture
def live_http(tmp_path):
    with HttpClient(tmp_path / "raw") as http:
        yield http


def test_vpic_decodes_the_crv_sample_vin(live_http, crv_names):
    decoded = vpic.decode_vin(live_http, "5J6RW2H8*NA", model_year=2022)

    assert decoded.matches(2022, crv_names.vpic_make, crv_names.vpic_model)


def test_nhtsa_recalls(live_http, crv_names):
    snapshot = nhtsa.get_recalls(live_http, crv_names, 2022)

    assert len(snapshot) >= 1
    assert all(r.campaign_id and r.report_date for r in snapshot.items)


def test_nhtsa_complaints(live_http, crv_names):
    snapshot = nhtsa.get_complaints(live_http, crv_names, 2022)

    assert len(snapshot) >= 1
    assert all(c.components for c in snapshot.items)


def test_nhtsa_safety_ratings(live_http, crv_names):
    snapshot = nhtsa.get_safety_ratings(live_http, crv_names, 2022)

    assert len(snapshot) >= 1
    assert all(r.overall for r in snapshot.items)


def test_fueleconomy_variants(live_http, crv_names):
    snapshot = fueleconomy.get_variants(live_http, crv_names, 2022)

    assert len(snapshot) >= len(crv_names.epa_models)
    assert all(v.combined_mpg and v.drive for v in snapshot.items)


def test_obdex_trouble_codes(live_http):
    snapshot = obdex.get_trouble_codes(live_http)

    codes = {c.code: c for c in snapshot.items}
    assert len(codes) > 9000
    assert codes["P0420"].title.startswith("Catalyst System Efficiency")


def test_tsb_bulk_files(live_http, crv_names):
    snapshot = tsb_files.get_tsbs(live_http, crv_names, 2022)

    assert len(snapshot) >= 50
    assert all(t.summary and t.components for t in snapshot.items)
