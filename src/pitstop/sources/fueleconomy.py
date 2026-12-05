"""fueleconomy.gov client: MPG, engine, transmission and drive for each variant of a vehicle.

fueleconomy.gov splits one model into several names by drive or body (the 2022 CR-V is
'CR-V AWD' and 'CR-V FWD'), so vehicles.yaml lists all of them. For each name, two calls:

1. `menu/options` lists the variants (engine and transmission choices), each with an ID.
2. `vehicle/{id}` returns the full record for one variant.

The site converts XML to JSON, which makes `menuItem` a list when there are several options,
a single object when there is one, and the whole body `null` when the model name is unknown.
`parse_options` handles all three.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from pitstop.sources.http import HttpClient
from pitstop.sources.snapshot import Snapshot
from pitstop.vehicles import SourceNames

logger = logging.getLogger(__name__)

SOURCE = "fueleconomy"
OPTIONS_URL = "https://www.fueleconomy.gov/ws/rest/vehicle/menu/options"
VEHICLE_URL = "https://www.fueleconomy.gov/ws/rest/vehicle/{id}"
JSON_HEADERS = {"Accept": "application/json"}  # the service sends XML unless asked for JSON


@dataclass(frozen=True)
class MenuOption:
    """One variant in the options menu, e.g. 'Auto (variable gear ratios), 4 cyl, 1.5 L, Turbo'."""

    epa_id: str
    description: str


@dataclass(frozen=True)
class FuelEconomyVariant:
    """One fueleconomy.gov variant. For electric vehicles the MPG fields hold MPGe."""

    epa_id: str
    epa_model: str  # e.g. 'CR-V AWD'
    description: str  # the options-menu text
    transmission: str | None
    drive: str | None
    engine: str | None  # e.g. '1.5L 4-cyl turbo'
    fuel_type: str | None
    city_mpg: int | None
    highway_mpg: int | None
    combined_mpg: int | None
    vehicle_class: str | None
    record: Mapping[str, Any]  # the full record, stored as JSON in the bundle


def get_variants(
    http: HttpClient, names: SourceNames, year: int, *, refresh: bool = False
) -> Snapshot[FuelEconomyVariant]:
    """Every variant across all of the vehicle's fueleconomy.gov model names."""
    variants: list[FuelEconomyVariant] = []
    seen: set[str] = set()
    retrieved_on: date | None = None

    for epa_model in names.epa_models:
        params = {"year": year, "make": names.epa_make, "model": epa_model}
        listing = http.get_json(SOURCE, OPTIONS_URL, params, headers=JSON_HEADERS, refresh=refresh)
        retrieved_on = _earliest(retrieved_on, listing.retrieved_on)

        options = parse_options(listing.body)
        if not options:
            logger.warning(
                "fueleconomy.gov has no variants for %s %s %r; check source_names.epa in "
                "vehicles.yaml",
                year,
                names.epa_make,
                epa_model,
            )
        for option in options:
            if option.epa_id in seen:
                continue
            seen.add(option.epa_id)
            detail = http.get_json(
                SOURCE, VEHICLE_URL.format(id=option.epa_id), headers=JSON_HEADERS, refresh=refresh
            )
            retrieved_on = _earliest(retrieved_on, detail.retrieved_on)
            if isinstance(detail.body, Mapping):
                variants.append(parse_vehicle(detail.body, epa_model, option.description))
            else:
                logger.warning("fueleconomy.gov returned no record for vehicle %s", option.epa_id)

    if retrieved_on is None:  # only possible if epa_models is empty, which vehicles.py forbids
        raise ValueError("no fueleconomy.gov model names to fetch")
    return Snapshot(retrieved_on, tuple(variants))


def parse_options(body: Any) -> tuple[MenuOption, ...]:
    """Options from a `menu/options` response, whichever of its three shapes it has."""
    if not isinstance(body, Mapping):
        return ()  # `null`: unknown model name
    items = body.get("menuItem")
    if isinstance(items, Mapping):
        items = [items]  # one option comes back as a single object
    options = []
    for item in items or []:
        if isinstance(item, Mapping) and item.get("value"):
            options.append(MenuOption(str(item["value"]), str(item.get("text") or "").strip()))
    return tuple(options)


def parse_vehicle(
    record: Mapping[str, Any], epa_model: str, description: str
) -> FuelEconomyVariant:
    """Turn one `vehicle/{id}` record into a FuelEconomyVariant."""
    return FuelEconomyVariant(
        epa_id=str(record.get("id", "")),
        epa_model=epa_model,
        description=description,
        transmission=_text(record.get("trany")),
        drive=_text(record.get("drive")),
        engine=describe_engine(record),
        fuel_type=_text(record.get("fuelType1")) or _text(record.get("fuelType")),
        city_mpg=_int(record.get("city08")),
        highway_mpg=_int(record.get("highway08")),
        combined_mpg=_int(record.get("comb08")),
        vehicle_class=_text(record.get("VClass")),
        record=dict(record),
    )


def describe_engine(record: Mapping[str, Any]) -> str | None:
    """'1.5L 4-cyl turbo' from displacement, cylinders and charger flags; None for electric."""
    litres = _text(record.get("displ"))
    cylinders = _text(record.get("cylinders"))
    if litres is None and cylinders is None:
        return None
    parts = []
    if litres is not None:
        try:
            parts.append(f"{float(litres):g}L")
        except ValueError:
            logger.warning("unexpected displ %r", litres)
    if cylinders is not None:
        parts.append(f"{cylinders}-cyl")
    if _text(record.get("tCharger")):
        parts.append("turbo")
    if _text(record.get("sCharger")):
        parts.append("supercharged")
    return " ".join(parts) or None


def _earliest(current: date | None, new: date) -> date:
    return new if current is None else min(current, new)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None
