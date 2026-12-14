import pytest

from pitstop.core.vin import InvalidVinError, check_digit, normalize_vin, without_serial
from pitstop.sources.vpic import parse_decoded_vin


def test_normalize_vin_uppercases_and_strips():
    assert normalize_vin("  1hgbh41jxmn109186\n") == "1HGBH41JXMN109186"


def test_short_vin_without_a_star_is_rejected():
    """A 16-character VIN is a typo (one character dropped), not a partial VIN."""
    with pytest.raises(InvalidVinError):
        normalize_vin("5J6RW2H8XNA12345")


@pytest.mark.parametrize("vin", ["5J6RW2H8*NA", "5J6RW2H8*NA*****", "1HGBH41JXMN109186"])
def test_full_and_partial_vins_are_accepted(vin):
    assert normalize_vin(vin) == vin


# A well-known example VIN, published to explain the check digit. Not a car we know.
EXAMPLE = "1M8GDM9AXKP042788"


def test_the_check_digit_is_worked_out_from_the_other_characters():
    assert check_digit(EXAMPLE) == "X"
    assert check_digit("11111111111111111") == "1"


def test_the_serial_number_is_dropped():
    """It singles out one car, so it must never be sent to a website or saved."""
    assert without_serial(EXAMPLE.lower()) == "1M8GDM9A*KP"
    assert without_serial("5J6RW2H8*NA*****") == "5J6RW2H8*NA"


def test_a_typo_is_caught_before_anything_is_looked_up():
    with pytest.raises(InvalidVinError, match="typo"):
        without_serial(EXAMPLE.replace("042788", "042789"))


@pytest.mark.parametrize(
    ("electrification", "fuel", "power"),
    [
        (None, "Gasoline", "gas"),
        (None, None, "gas"),
        (None, "Diesel", "diesel"),
        (None, "Electric", "electric"),
        ("Mild HEV (Hybrid Electric Vehicle)", "Gasoline", "gas"),
        ("Strong HEV (Hybrid Electric Vehicle)", "Gasoline", "hybrid"),
        ("HEV (Hybrid Electric Vehicle) - Level Unknown", "Gasoline", "hybrid"),
        ("PHEV (Plug-in Hybrid Electric Vehicle)", "Gasoline", "plug-in hybrid"),
        ("BEV (Battery Electric Vehicle)", "Electric", "electric"),
        ("FCEV (Fuel Cell Electric Vehicle)", "Compressed Hydrogen/Hydrogen", "fuel cell"),
    ],
)
def test_what_drives_the_car(electrification, fuel, power):
    decoded = parse_decoded_vin({"ElectrificationLevel": electrification, "FuelTypePrimary": fuel})

    assert decoded.power == power
