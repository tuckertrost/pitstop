from pathlib import Path
from textwrap import dedent

import pytest

from pitstop.vehicles import VehicleConfigError, load_vehicles

REPO_ROOT = Path(__file__).resolve().parents[1]

VALID = """
- vehicle_id: 2022-honda-cr-v
  year: 2022
  make: Honda
  model: CR-V
  power: [gas]
  sample_vin: 5J6RW2H8*NA
  source_names:
    nhtsa: {make: HONDA, model: CR-V}
    vpic: {make: HONDA, model: CR-V}
    epa: {make: Honda, models: [CR-V AWD, CR-V FWD]}
  manual:
    format: pdf_single
    files: [honda-2022-cr-v/owners-manual.pdf]
"""


def write(tmp_path, text) -> Path:
    path = tmp_path / "vehicles.yaml"
    path.write_text(dedent(text))
    return path


def test_valid_file_loads(tmp_path):
    [crv] = load_vehicles(write(tmp_path, VALID))

    assert crv.vehicle_id == "2022-honda-cr-v"
    assert crv.year == 2022
    assert crv.source_names.nhtsa_model == "CR-V"
    assert crv.source_names.epa_models == ("CR-V AWD", "CR-V FWD")
    assert crv.power == ("gas",)
    assert crv.manual.format == "pdf_single"
    assert crv.manual.files == ("honda-2022-cr-v/owners-manual.pdf",)
    assert crv.manual.source_url is None


def test_the_repo_vehicles_file_loads():
    vehicles = load_vehicles(REPO_ROOT / "vehicles.yaml")

    assert "2022-honda-cr-v" in {v.vehicle_id for v in vehicles}


def test_missing_field_names_the_entry_and_field(tmp_path):
    text = VALID.replace("  sample_vin: 5J6RW2H8*NA\n", "")

    with pytest.raises(VehicleConfigError, match=r"entry 1 \(2022-honda-cr-v\).*'sample_vin'"):
        load_vehicles(write(tmp_path, text))


def test_duplicate_vehicle_ids_are_rejected(tmp_path):
    with pytest.raises(VehicleConfigError, match="more than once"):
        load_vehicles(write(tmp_path, VALID + VALID))


def test_year_must_be_a_number(tmp_path):
    with pytest.raises(VehicleConfigError, match="'year'"):
        load_vehicles(write(tmp_path, VALID.replace("year: 2022", "year: twenty-two")))


def test_vehicle_id_must_start_with_the_year(tmp_path):
    text = VALID.replace("vehicle_id: 2022-honda-cr-v", "vehicle_id: 2021-honda-cr-v")

    with pytest.raises(VehicleConfigError, match="'vehicle_id'"):
        load_vehicles(write(tmp_path, text))


def test_epa_models_must_be_a_non_empty_list(tmp_path):
    text = VALID.replace("models: [CR-V AWD, CR-V FWD]", "models: CR-V AWD")

    with pytest.raises(VehicleConfigError, match="epa.models"):
        load_vehicles(write(tmp_path, text))


def test_missing_source_is_reported(tmp_path):
    text = VALID.replace("    vpic: {make: HONDA, model: CR-V}\n", "")

    with pytest.raises(VehicleConfigError, match="source_names.vpic"):
        load_vehicles(write(tmp_path, text))


def test_file_must_be_a_list(tmp_path):
    with pytest.raises(VehicleConfigError, match="non-empty list"):
        load_vehicles(write(tmp_path, "vehicle_id: 2022-honda-cr-v\n"))


def test_manual_format_must_be_known(tmp_path):
    text = VALID.replace("format: pdf_single", "format: pdf")

    with pytest.raises(VehicleConfigError, match="'manual.format' must be one of: pdf_single"):
        load_vehicles(write(tmp_path, text))


def test_manual_files_must_be_a_non_empty_list(tmp_path):
    text = VALID.replace("files: [honda-2022-cr-v/owners-manual.pdf]", "files: []")

    with pytest.raises(VehicleConfigError, match="'manual.files'"):
        load_vehicles(write(tmp_path, text))


@pytest.mark.parametrize("bad", ["/Users/me/manual.pdf", "../secrets.pdf", "a/../../b.pdf"])
def test_manual_files_must_stay_under_the_manuals_folder(tmp_path, bad):
    text = VALID.replace("[honda-2022-cr-v/owners-manual.pdf]", f"['{bad}']")

    with pytest.raises(VehicleConfigError, match="must be a path under data/manuals/"):
        load_vehicles(write(tmp_path, text))


def test_the_repo_manual_has_its_source_url():
    [crv] = [
        v for v in load_vehicles(REPO_ROOT / "vehicles.yaml") if v.vehicle_id == "2022-honda-cr-v"
    ]

    assert crv.manual.source_url.startswith("https://content.services.honda.com/")


def test_skip_pages_default_to_none(tmp_path):
    [crv] = load_vehicles(write(tmp_path, VALID))

    assert crv.manual.skip_pages == ()


def test_skip_pages_take_a_page_number_for_a_one_file_manual(tmp_path):
    text = VALID + "    skip_pages: [12, 'honda-2022-cr-v/owners-manual.pdf:40']\n"

    [crv] = load_vehicles(write(tmp_path, text))

    file = "honda-2022-cr-v/owners-manual.pdf"
    assert crv.manual.skip_pages == ((file, 12), (file, 40))


@pytest.mark.parametrize("bad", ["0", "other.pdf:3", "x", "'honda-2022-cr-v/owners-manual.pdf:'"])
def test_bad_skip_pages_are_reported(tmp_path, bad):
    text = VALID + f"    skip_pages: [{bad}]\n"

    with pytest.raises(VehicleConfigError, match="'manual.skip_pages' entry"):
        load_vehicles(write(tmp_path, text))


def test_a_bare_page_number_needs_a_one_file_manual(tmp_path):
    text = (
        VALID.replace("files: [honda-2022-cr-v/owners-manual.pdf]", "files: [a.pdf, b.pdf]")
        + "    skip_pages: [12]\n"
    )

    with pytest.raises(VehicleConfigError, match="'manual.skip_pages' entry 12"):
        load_vehicles(write(tmp_path, text))


@pytest.mark.parametrize("power", ["", "  power: []\n", "  power: gas\n", "  power: [petrol]\n"])
def test_what_the_manual_covers_must_be_stated(tmp_path, power):
    text = VALID.replace("  power: [gas]\n", power)

    with pytest.raises(VehicleConfigError, match="'power' must list what the manual covers"):
        load_vehicles(write(tmp_path, text))
