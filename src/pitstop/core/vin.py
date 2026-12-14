"""VINs: checking what an owner typed, and what a VIN says about the car.

A VIN's last six characters are the car's serial number, which singles out one car and, through
other records, its owner. The rest says what kind of car it is, and that's all Pitstop needs.
`without_serial` drops the serial number, so it's never sent anywhere or saved.

Looking a VIN up is in `pitstop.sources.vpic`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# VINs never use I, O or Q. '*' marks an unknown character in a partial VIN.
VIN_PATTERN = re.compile(r"^[A-HJ-NPR-Z0-9*]{11,17}$")
FULL_VIN_LENGTH = 17
MIN_PARTIAL_LENGTH = 11  # a partial VIN must reach position 10, the model year

# How the check digit, the ninth character, is worked out from the others.
LETTER_VALUES = dict(
    zip("ABCDEFGHJKLMNPRSTUVWXYZ", map(int, "12345678123457923456789"), strict=True)
)
WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)

# vPIC error codes that still mean a usable decode: 0 = clean, 6 = incomplete (partial) VIN.
# Anything else (1 = check digit wrong, 8 = no detailed data, ...) usually means a typo.
CLEAN_ERROR_CODES = frozenset({"0", "6"})

# What can drive a car. One model can come in several, and its gas and hybrid cars often have
# separate manuals, though vPIC calls both by the same model name.
POWER_TYPES = ("gas", "diesel", "hybrid", "plug-in hybrid", "electric", "fuel cell")


class InvalidVinError(ValueError):
    """The VIN is not well formed, or has a typo, so it isn't looked up."""


@dataclass(frozen=True)
class DecodedVin:
    """What vPIC knows about a VIN. Fields vPIC leaves blank are None."""

    vin: str
    year: int | None
    make: str | None
    model: str | None
    trim: str | None
    series: str | None
    body_class: str | None
    drive_type: str | None
    engine: str | None  # for example '1.5L I4 turbo'
    fuel_type: str | None
    electrification: str | None  # 'Strong HEV (Hybrid Electric Vehicle)'; None for a gas car
    transmission: str | None
    error_codes: tuple[str, ...]  # '0' means a clean decode; '6' means an incomplete VIN
    error_text: str | None

    @property
    def is_clean(self) -> bool:
        """True if vPIC decoded the VIN without errors (an incomplete partial VIN is fine)."""
        return bool(self.error_codes) and set(self.error_codes) <= CLEAN_ERROR_CODES

    @property
    def power(self) -> str:
        """One of POWER_TYPES. A mild hybrid can't drive on its motor, so it counts as a gas car."""
        kind = (self.electrification or "").upper()
        for start, power in (
            ("PHEV", "plug-in hybrid"),
            ("BEV", "electric"),
            ("FCEV", "fuel cell"),
            ("STRONG HEV", "hybrid"),
            ("HEV", "hybrid"),
        ):
            if kind.startswith(start):
                return power
        fuel = (self.fuel_type or "").casefold()
        return fuel if fuel in ("diesel", "electric") else "gas"

    def matches(self, year: int, make: str, model: str) -> bool:
        """True if this VIN decodes to this vehicle, by its vPIC names. Doesn't look at `power`."""
        return (
            self.year == year
            and (self.make or "").casefold() == make.casefold()
            and (self.model or "").casefold() == model.casefold()
        )


def normalize_vin(vin: str) -> str:
    """Uppercase and strip a VIN, and check its form. Raises InvalidVinError."""
    cleaned = vin.strip().upper()
    full = len(cleaned) == FULL_VIN_LENGTH
    partial = "*" in cleaned and len(cleaned) >= MIN_PARTIAL_LENGTH
    if not VIN_PATTERN.match(cleaned) or not (full or partial):
        raise InvalidVinError(
            f"{vin!r} is not a valid VIN: expected 17 characters (or a partial VIN of at "
            "least 11 with '*' for unknowns), using letters and digits but not I, O or Q."
        )
    return cleaned


def without_serial(vin: str) -> str:
    """The part of a VIN that says what kind of car it is: '5J6RW2H8*NA' of '5J6RW2H83NA012345'.

    The check digit goes too, because it's worked out from the serial number. It's checked
    here first: North American cars must have a right one, so a wrong one means a typo.
    """
    vin = normalize_vin(vin)
    if "*" not in vin and vin[8] != check_digit(vin):
        raise InvalidVinError("That VIN has a typo: its check digit, the 9th character, is wrong.")
    return f"{vin[:8]}*{vin[9:11]}"


def check_digit(vin: str) -> str:
    """What the ninth character of a full VIN should be."""
    values = (int(char) if char.isdigit() else LETTER_VALUES[char] for char in vin)
    rest = sum(value * weight for value, weight in zip(values, WEIGHTS, strict=True)) % 11
    return "X" if rest == 10 else str(rest)
