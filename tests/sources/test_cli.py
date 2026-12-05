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
        "/products/vehicle/models": load_fixture("nhtsa/models_honda_2022.json"),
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
    assert "2022 HONDA CR-V is in NHTSA's model list" in output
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


# --- failures found in review ------------------------------------------------


def test_an_unexpected_error_in_one_source_does_not_stop_the_rest(run, crv_routes, load_fixture):
    broken = load_fixture("nhtsa/rating_16485.json")
    del broken["Results"][0]["VehicleId"]  # a changed API format: KeyError, not FetchError
    crv_routes["/SafetyRatings/VehicleId/16485"] = broken

    code, output, _ = run(crv_routes, "--vehicles", "2022-honda-cr-v")

    assert code == 1
    assert "safety ratings         FAILED  KeyError: 'VehicleId'" in output
    assert "TSBs                   2" in output
    assert "OBDex trouble codes    2" in output


def test_an_html_page_instead_of_a_tsb_zip_fails_only_that_source(run, crv_routes, tmp_path):
    crv_routes["/odi/ffdd/tsbs/TSBS_RECEIVED_2025-2026.zip"] = b"<html>Service unavailable</html>"

    code, output, _ = run(crv_routes, "--vehicles", "2022-honda-cr-v")

    assert code == 1
    assert "TSBs                   FAILED" in output and "content check" in output
    assert "OBDex trouble codes    2" in output
    assert not (tmp_path / "raw" / "tsb" / "TSBS_RECEIVED_2025-2026.zip").exists()


def test_a_misspelled_nhtsa_model_is_caught(run, crv_routes, tmp_path):
    misspelled = tmp_path / "vehicles.yaml"
    misspelled.write_text(
        VEHICLES_FILE.read_text().replace(
            "nhtsa: {make: HONDA, model: CR-V}", "nhtsa: {make: HONDA, model: CRV}"
        )
    )

    # A second --vehicles-file overrides the default one the fixture passes.
    code, output, _ = run(
        crv_routes, "--vehicles", "2022-honda-cr-v", "--vehicles-file", str(misspelled)
    )

    assert code == 1
    assert "NHTSA has no 2022 HONDA 'CRV'" in output
    assert "CR-V HYBRID" in output  # lists what NHTSA does know


def test_a_vin_vpic_cannot_decode_cleanly_fails(run, crv_routes, load_fixture):
    typo = load_fixture("vpic/decode_crv_partial.json")
    typo["Results"][0]["ErrorCode"] = "1"
    typo["Results"][0]["ErrorText"] = "1 - Check Digit (9th position) does not calculate properly"
    crv_routes["/api/vehicles/DecodeVinValues/5J6RW2H8*NA"] = typo

    code, output, _ = run(crv_routes, "--vehicles", "2022-honda-cr-v")

    assert code == 1
    assert "can't decode 5J6RW2H8*NA cleanly: 1 - Check Digit" in output


def test_empty_results_are_flagged(run, crv_routes):
    crv_routes["/recalls/recallsByVehicle"] = {"Count": 0, "results": []}

    code, output, _ = run(crv_routes, "--vehicles", "2022-honda-cr-v")

    assert code == 0  # no recalls is possible, so it's flagged, not failed
    assert "recalls                0       (retrieved 2026-12-05)  <- none found" in output


# --- paths and settings -------------------------------------------------------


def test_runs_from_another_folder_using_the_projects_vehicles_file(
    fake_http, crv_routes, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)  # not the repo root
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("VEHICLES_FILE", raising=False)
    http, _ = fake_http(crv_routes)
    out = io.StringIO()

    code = cli.main(
        ["--vehicles", "2022-honda-cr-v"],
        make_http=lambda settings: http,
        today=lambda: TODAY,
        out=out,
    )

    assert code == 0
    assert "2022-honda-cr-v" in out.getvalue()


def test_missing_vehicles_file_is_a_usage_error(run, crv_routes, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run(crv_routes, "--vehicles-file", str(tmp_path / "nope.yaml"))

    assert exit_info.value.code == 2
    assert "can't read vehicles file" in capsys.readouterr().err


def test_broken_vehicles_file_is_a_usage_error(run, crv_routes, tmp_path, capsys):
    broken = tmp_path / "vehicles.yaml"
    broken.write_text("- vehicle_id: [unclosed\n")

    with pytest.raises(SystemExit) as exit_info:
        run(crv_routes, "--vehicles-file", str(broken))

    assert exit_info.value.code == 2
    assert "not valid YAML" in capsys.readouterr().err


def test_bad_setting_is_a_usage_error(run, crv_routes, monkeypatch, capsys):
    monkeypatch.setenv("FETCH_TIMEOUT", "soon")

    with pytest.raises(SystemExit) as exit_info:
        run(crv_routes)

    assert exit_info.value.code == 2
    assert "FETCH_TIMEOUT" in capsys.readouterr().err


def test_build_http_uses_the_settings(tmp_path):
    from pitstop.config import Settings

    settings = Settings(data_dir=tmp_path, fetch_min_interval=0.1, fetch_max_retries=7)

    with cli.build_http(settings) as http:
        assert http.cache_dir == tmp_path / "raw"
        assert (http.min_interval, http.max_retries) == (0.1, 7)
