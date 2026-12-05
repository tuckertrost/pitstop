import logging
from dataclasses import replace

import pytest

from pitstop.sources.fueleconomy import (
    describe_engine,
    get_variants,
    parse_options,
    parse_vehicle,
)

OPTIONS_PATH = "/ws/rest/vehicle/menu/options"


@pytest.fixture
def crv_routes(load_fixture):
    """Fake fueleconomy.gov: options depend on the `model` query parameter."""
    options = {
        "CR-V AWD": load_fixture("fueleconomy/options_crv_awd.json"),
        "CR-V FWD": load_fixture("fueleconomy/options_crv_fwd.json"),
    }
    return {
        OPTIONS_PATH: lambda request: options.get(request.url.params["model"]),
        "/ws/rest/vehicle/44434": load_fixture("fueleconomy/vehicle_44434.json"),
        "/ws/rest/vehicle/44432": load_fixture("fueleconomy/vehicle_44432.json"),
    }


# --- the options menu's three shapes ---------------------------------------


def test_options_as_a_list():
    body = {
        "menuItem": [
            {"text": "Auto (AV-S7), 4 cyl, 1.5 L, Turbo", "value": "44132"},
            {"text": "Man 6-spd, 4 cyl, 1.5 L, Turbo", "value": "44846"},
        ]
    }

    assert [o.epa_id for o in parse_options(body)] == ["44132", "44846"]


def test_a_single_option_comes_as_an_object(load_fixture):
    [option] = parse_options(load_fixture("fueleconomy/options_crv_awd.json"))

    assert option.epa_id == "44434"
    assert option.description == "Auto (variable gear ratios), 4 cyl, 1.5 L, Turbo"


def test_unknown_model_comes_as_null():
    assert parse_options(None) == ()


# --- vehicle records -------------------------------------------------------


def test_vehicle_record_parses(load_fixture):
    variant = parse_vehicle(load_fixture("fueleconomy/vehicle_44434.json"), "CR-V AWD", "menu text")

    assert variant.epa_id == "44434"
    assert variant.drive == "All-Wheel Drive"
    assert variant.engine == "1.5L 4-cyl turbo"
    assert variant.transmission == "Automatic (variable gear ratios)"
    assert variant.fuel_type == "Regular Gasoline"
    assert (variant.city_mpg, variant.highway_mpg, variant.combined_mpg) == (27, 32, 29)
    assert variant.record["VClass"] == "Small Sport Utility Vehicle 4WD"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"displ": "1.5", "cylinders": "4", "tCharger": "T", "sCharger": ""}, "1.5L 4-cyl turbo"),
        (
            {"displ": "6.2", "cylinders": "8", "tCharger": "", "sCharger": "S"},
            "6.2L 8-cyl supercharged",
        ),
        ({"displ": "", "cylinders": ""}, None),  # electric
    ],
)
def test_describe_engine(fields, expected):
    assert describe_engine(fields) == expected


# --- the full two-step fetch -----------------------------------------------


def test_get_variants_covers_every_epa_model_name(fake_http, crv_routes, crv_names):
    http, api = fake_http(crv_routes)

    snapshot = get_variants(http, crv_names, 2022)

    assert {(v.epa_model, v.drive) for v in snapshot.items} == {
        ("CR-V AWD", "All-Wheel Drive"),
        ("CR-V FWD", "Front-Wheel Drive"),
    }
    assert len(api.requests) == 4  # 2 option lists + 2 vehicle records
    assert all(r.headers["Accept"] == "application/json" for r in api.requests)
    assert api.requests[0].url.params["make"] == "Honda"


def test_unknown_epa_model_name_warns(fake_http, crv_routes, crv_names, caplog):
    names = replace(crv_names, epa_models=("CR-V AWD", "CRV 4WD"))
    http, _ = fake_http(crv_routes)

    with caplog.at_level(logging.WARNING):
        snapshot = get_variants(http, names, 2022)

    assert len(snapshot) == 1
    assert "'CRV 4WD'" in caplog.text
    assert "source_names.epa" in caplog.text


def test_a_variant_listed_under_two_names_is_fetched_once(fake_http, load_fixture, crv_names):
    same = load_fixture("fueleconomy/options_crv_awd.json")
    http, api = fake_http(
        {
            OPTIONS_PATH: same,
            "/ws/rest/vehicle/44434": load_fixture("fueleconomy/vehicle_44434.json"),
        }
    )

    snapshot = get_variants(http, crv_names, 2022)

    assert len(snapshot) == 1
    assert len(api.requests) == 3
