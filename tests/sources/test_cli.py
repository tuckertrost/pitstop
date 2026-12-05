import io
import zipfile
from datetime import date
from pathlib import Path

import pytest

from pitstop.sources import cli, obdex
from pitstop.vehicles import load_vehicles

REPO_ROOT = Path(__file__).resolve().parents[2]
VEHICLES_FILE = REPO_ROOT / "vehicles.yaml"
OBDEX_SAMPLE = REPO_ROOT / "tests" / "fixtures" / "obdex" / "sample.yaml"
TODAY = date(2026, 12, 5)


def tsb_zip(nhtsa_id: str) -> bytes:
    row = [nhtsa_id, "", "20211102", "A21-081", "20211026", "", "Other", "HONDA", "CR-V", "2022",
           "ELECTRICAL SYSTEM", "", "", "Summary text."]  # fmt: skip
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("TSBS.txt", "\t".join(row) + "\r\n")
    return buffer.getvalue()


@pytest.fixture
def crv_routes(load_fixture):
    """Every URL a CR-V fetch calls, answered with saved real responses."""
    epa_options = {
        "CR-V AWD": load_fixture("fueleconomy/options_crv_awd.json"),
        "CR-V FWD": load_fixture("fueleconomy/options_crv_fwd.json"),
    }
    obdex_prefix = f"/foerbsnavi/OBDex/{obdex.OBDEX_COMMIT}/data/generic/"
    routes = {
        "/api/vehicles/DecodeVinValues/5J6RW2H8*NA": load_fixture("vpic/decode_crv_partial.json"),
        "/recalls/recallsByVehicle": load_fixture("nhtsa/recalls_crv.json"),
        "/complaints/complaintsByVehicle": load_fixture("nhtsa/complaints_crv.json"),
        "/SafetyRatings/modelyear/2022/make/HONDA/model/CR-V": load_fixture(
            "nhtsa/ratings_list_crv.json"
        ),
        "/SafetyRatings/VehicleId/16485": load_fixture("nhtsa/rating_16485.json"),
        "/SafetyRatings/VehicleId/16479": load_fixture("nhtsa/rating_16479.json"),
        "/ws/rest/vehicle/menu/options": lambda request: epa_options.get(
            request.url.params["model"]
        ),
        "/ws/rest/vehicle/44434": load_fixture("fueleconomy/vehicle_44434.json"),
        "/ws/rest/vehicle/44432": load_fixture("fueleconomy/vehicle_44432.json"),
        "/odi/ffdd/tsbs/TSBS_RECEIVED_2020-2024.zip": tsb_zip("1"),
        "/odi/ffdd/tsbs/TSBS_RECEIVED_2025-2026.zip": tsb_zip("2"),
    }
    for name in obdex.FILES:
        routes[obdex_prefix + name] = b"[]\n"
    routes[obdex_prefix + "P0xxx_enriched.yaml"] = OBDEX_SAMPLE.read_bytes()
    return routes


@pytest.fixture
def run(fake_http, tmp_path, monkeypatch):
    """Run pitstop-fetch against a fake network, caching under tmp_path/raw."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    def run_cli(routes, *args):
        http, api = fake_http(routes)
        out = io.StringIO()
        code = cli.main(
            ["--vehicles-file", str(VEHICLES_FILE), *args],
            make_http=lambda cache_dir: http,
            today=lambda: TODAY,
            out=out,
        )
        return code, out.getvalue(), api

    return run_cli


def test_fetches_everything_for_the_crv(run, crv_routes, tmp_path):
    code, output, api = run(crv_routes, "--vehicles", "2022-honda-cr-v")

    assert code == 0
    assert "5J6RW2H8*NA -> 2022 HONDA CR-V EX-L" in output
    for line in [
        "recalls                3",
        "complaints             4",
        "safety ratings         2       variants",
        "fuel economy           2       variants",
        "TSBs                   2",
        "OBDex trouble codes    2       codes",
    ]:
        assert line in output
    assert "FAILED" not in output
    cached = {p.parent.name for p in (tmp_path / "raw").rglob("*") if p.is_file()}
    assert cached == {"vpic", "nhtsa", "fueleconomy", "tsb", "obdex"}


def test_second_run_uses_the_cache(run, crv_routes):
    _, _, first = run(crv_routes, "--vehicles", "2022-honda-cr-v")
    code, _, second = run(crv_routes, "--vehicles", "2022-honda-cr-v")

    assert code == 0
    assert len(first.requests) > 0
    assert second.requests == []


def test_a_failing_source_is_reported_and_the_rest_still_run(run, crv_routes):
    del crv_routes["/complaints/complaintsByVehicle"]  # the fake API now answers 404

    code, output, _ = run(crv_routes, "--vehicles", "2022-honda-cr-v")

    assert code == 1
    assert "complaints             FAILED" in output
    assert "recalls                3" in output
    assert "OBDex trouble codes    2" in output
    assert "Some sources failed" in output


def test_a_sample_vin_that_decodes_to_another_vehicle_fails(run, crv_routes, load_fixture):
    other = load_fixture("vpic/decode_crv_partial.json")
    other["Results"][0]["Model"] = "HR-V"
    crv_routes["/api/vehicles/DecodeVinValues/5J6RW2H8*NA"] = other

    code, output, _ = run(crv_routes, "--vehicles", "2022-honda-cr-v")

    assert code == 1
    assert "decodes as 2022 HONDA HR-V, but vehicles.yaml expects 2022 HONDA CR-V" in output


def test_unknown_vehicle_id_is_a_usage_error(run, crv_routes, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run(crv_routes, "--vehicles", "2022-honda-crv")

    assert exit_info.value.code == 2
    assert "unknown vehicle ID '2022-honda-crv'" in capsys.readouterr().err


def test_select_vehicles():
    vehicles = load_vehicles(VEHICLES_FILE)

    assert cli.select_vehicles(vehicles, "all") == vehicles
    assert [v.vehicle_id for v in cli.select_vehicles(vehicles, " 2022-honda-cr-v ")] == [
        "2022-honda-cr-v"
    ]
    with pytest.raises(KeyError):
        cli.select_vehicles(vehicles, "2022-honda-cr-v,nope")
    with pytest.raises(KeyError):
        cli.select_vehicles(vehicles, " , ")
