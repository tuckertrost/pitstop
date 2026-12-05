"""NHTSA vPIC client: decode a VIN into year, make, model, trim and engine.

Used to map a VIN to a supported vehicle, and at registration to check that a vehicle's
names in vehicles.yaml match what vPIC returns for its sample VIN.

vPIC also decodes partial VINs: `*` stands for an unknown character, so `5J6RW2H8*NA`
decodes as a 2022 Honda CR-V without identifying any one car.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pitstop.sources.http import FetchError, HttpClient
from pitstop.vehicles import SourceNames

logger = logging.getLogger(__name__)

SOURCE = "vpic"
DECODE_URL = "https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues/{vin}"

# VINs never use I, O or Q. '*' marks an unknown character in a partial VIN.
VIN_PATTERN = re.compile(r"^[A-HJ-NPR-Z0-9*]{11,17}$")
FULL_VIN_LENGTH = 17
MIN_PARTIAL_LENGTH = 11  # a partial VIN must reach position 10, the model year

# vPIC error codes that still mean a usable decode: 0 = clean, 6 = incomplete (partial) VIN.
# Anything else (1 = check digit wrong, 8 = no detailed data, ...) usually means a typo.
CLEAN_ERROR_CODES = frozenset({"0", "6"})

ENGINE_LAYOUTS = {"In-Line": "I", "V-Shaped": "V", "Horizontally opposed (boxer)": "H"}
MISSING_VALUES = {"", "Not Applicable", "null"}


class InvalidVinError(ValueError):
    """The VIN is not well formed, so it isn't sent to vPIC."""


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
    transmission: str | None
    error_codes: tuple[str, ...]  # '0' means a clean decode; '6' means an incomplete VIN
    error_text: str | None

    @property
    def is_clean(self) -> bool:
        """True if vPIC decoded the VIN without errors (an incomplete partial VIN is fine)."""
        return bool(self.error_codes) and set(self.error_codes) <= CLEAN_ERROR_CODES

    def matches(self, names: SourceNames, year: int) -> bool:
        """True if this VIN decodes to the vehicle with these vPIC names and year."""
        return (
            self.year == year
            and (self.make or "").casefold() == names.vpic_make.casefold()
            and (self.model or "").casefold() == names.vpic_model.casefold()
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


def decode_vin(
    http: HttpClient, vin: str, model_year: int | None = None, *, refresh: bool = False
) -> DecodedVin:
    """Decode a VIN with vPIC. A known model year helps vPIC with older or partial VINs."""
    vin = normalize_vin(vin)
    params: dict[str, str | int] = {"format": "json"}
    if model_year is not None:
        params["modelyear"] = model_year

    response = http.get_json(SOURCE, DECODE_URL.format(vin=vin), params, refresh=refresh)
    results = response.body.get("Results") if isinstance(response.body, dict) else None
    if not results:
        raise FetchError(f"vPIC returned no results for VIN {vin}")
    return parse_decoded_vin(results[0])


def parse_decoded_vin(result: Mapping[str, Any]) -> DecodedVin:
    """Turn one vPIC `DecodeVinValues` result into a DecodedVin."""
    error_code = _value(result, "ErrorCode") or ""
    return DecodedVin(
        vin=_value(result, "VIN") or "",
        year=_int(_value(result, "ModelYear")),
        make=_value(result, "Make"),
        model=_value(result, "Model"),
        trim=_value(result, "Trim"),
        series=_value(result, "Series"),
        body_class=_value(result, "BodyClass"),
        drive_type=_value(result, "DriveType"),
        engine=describe_engine(result),
        fuel_type=_value(result, "FuelTypePrimary"),
        transmission=_value(result, "TransmissionStyle"),
        error_codes=tuple(code.strip() for code in error_code.split(",") if code.strip()),
        error_text=_value(result, "ErrorText"),
    )


def describe_engine(result: Mapping[str, Any]) -> str | None:
    """A short engine description such as '1.5L I4 turbo', or None if vPIC has no engine data."""
    litres = _value(result, "DisplacementL")
    cylinders = _value(result, "EngineCylinders")
    if litres is None and cylinders is None:
        return None

    parts = []
    if litres is not None:
        try:
            parts.append(f"{float(litres):g}L")
        except ValueError:
            logger.warning("unexpected DisplacementL %r", litres)
    if cylinders is not None:
        layout = ENGINE_LAYOUTS.get(_value(result, "EngineConfiguration") or "")
        parts.append(f"{layout}{cylinders}" if layout else f"{cylinders}-cylinder")
    if (_value(result, "Turbo") or "").lower() == "yes":
        parts.append("turbo")
    return " ".join(parts) or None


def _value(result: Mapping[str, Any], key: str) -> str | None:
    value = result.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return None if text in MISSING_VALUES else text


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None
