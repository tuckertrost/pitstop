import pytest

from pitstop.core.vin import InvalidVinError
from pitstop.sources.vpic import decode_vin, describe_engine, parse_decoded_vin

DECODE_PATH = "/api/vehicles/DecodeVinValues/5J6RW2H8*NA"


def test_partial_crv_vin_decodes(load_fixture):
    decoded = parse_decoded_vin(load_fixture("vpic/decode_crv_partial.json")["Results"][0])

    assert decoded.vin == "5J6RW2H8*NA"
    assert decoded.year == 2022
    assert (decoded.make, decoded.model, decoded.trim) == ("HONDA", "CR-V", "EX-L")
    assert decoded.engine == "1.5L I4 turbo"
    assert decoded.drive_type == "4WD/4-Wheel Drive/4x4"
    assert decoded.fuel_type == "Gasoline"
    assert decoded.error_codes == ("6",)  # 6 = incomplete VIN, expected for a partial one
    assert decoded.series is None  # vPIC sends '' for unknown fields


def test_decoded_vin_matches_the_crv_names(load_fixture, crv_names):
    decoded = parse_decoded_vin(load_fixture("vpic/decode_crv_partial.json")["Results"][0])

    assert decoded.matches(2022, crv_names.vpic_make, crv_names.vpic_model)
    assert not decoded.matches(2021, crv_names.vpic_make, crv_names.vpic_model)


def test_vin_without_detail_data_does_not_match(load_fixture, crv_names):
    decoded = parse_decoded_vin(load_fixture("vpic/decode_no_detail.json")["Results"][0])

    assert decoded.model is None
    assert "8" in decoded.error_codes
    assert not decoded.matches(1991, crv_names.vpic_make, crv_names.vpic_model)


def test_decode_vin_calls_vpic_with_the_model_year(fake_http, load_fixture):
    http, api = fake_http({DECODE_PATH: load_fixture("vpic/decode_crv_partial.json")})

    decoded = decode_vin(http, " 5j6rw2h8*na ", model_year=2022)

    assert decoded.model == "CR-V"
    [request] = api.requests
    assert request.url.params["format"] == "json"
    assert request.url.params["modelyear"] == "2022"


@pytest.mark.parametrize(
    "vin",
    [
        "",
        "5J6RW",  # too short
        "5J6RW2H8ONA123456",  # contains O
        "5J6RW2H8XNA1234567",  # 18 characters
        "5J6RW-H8XNA123456",  # punctuation
    ],
)
def test_malformed_vin_is_rejected_without_a_network_call(fake_http, vin):
    http, api = fake_http({})

    with pytest.raises(InvalidVinError):
        decode_vin(http, vin)
    assert api.requests == []


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {
                "DisplacementL": "1.5",
                "EngineCylinders": "4",
                "EngineConfiguration": "In-Line",
                "Turbo": "Yes",
            },
            "1.5L I4 turbo",
        ),
        (
            {
                "DisplacementL": "5.300000",
                "EngineCylinders": "8",
                "EngineConfiguration": "V-Shaped",
            },
            "5.3L V8",
        ),
        (
            {"DisplacementL": "2.0", "EngineCylinders": "4", "EngineConfiguration": ""},
            "2L 4-cylinder",
        ),
        ({"DisplacementL": "", "EngineCylinders": ""}, None),  # electric: no engine data
    ],
)
def test_describe_engine(fields, expected):
    assert describe_engine(fields) == expected


@pytest.mark.parametrize(
    ("codes", "clean"),
    [
        ("0", True),
        ("6", True),
        ("0,6", True),
        ("1", False),
        ("6,1", False),
        ("8", False),
        ("", False),
    ],
)
def test_is_clean_accepts_only_a_clean_or_incomplete_decode(codes, clean):
    decoded = parse_decoded_vin({"ErrorCode": codes})

    assert decoded.is_clean is clean
