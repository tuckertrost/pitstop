"""Loads and checks `vehicles.yaml`, the hand-written list of supported vehicles.

Each entry says how every data source spells the vehicle (NHTSA, vPIC and fueleconomy.gov
often disagree), gives a sample VIN to check that mapping, and describes the owner's manual.
Problems in the file are reported with the entry and field, so they're easy to fix.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from pitstop.core.vin import POWER_TYPES

VEHICLE_ID_PATTERN = re.compile(r"^\d{4}-[a-z0-9]+(-[a-z0-9]+)*$")
MANUAL_FORMATS = ("pdf_single", "pdf_multi", "html")


class VehicleConfigError(ValueError):
    """vehicles.yaml is missing something or has a wrong value."""


@dataclass(frozen=True)
class SourceNames:
    """How each data source spells this vehicle."""

    nhtsa_make: str
    nhtsa_model: str
    vpic_make: str
    vpic_model: str
    epa_make: str
    epa_models: tuple[str, ...]  # fueleconomy.gov splits one model by drive or body


@dataclass(frozen=True)
class ManualConfig:
    """Where a vehicle's owner's manual is and which loader reads it."""

    format: str  # one of MANUAL_FORMATS
    files: tuple[str, ...]  # paths under data/manuals/, in reading order
    source_url: str | None = None  # where the manual was downloaded from
    # Pages to drop by hand, as (file, PDF page counted from 1), for cases the cleaning
    # rules miss. Written in vehicles.yaml as "file:page", or just the page number when
    # the manual is one file.
    skip_pages: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class VehicleConfig:
    """One supported vehicle, as written in vehicles.yaml."""

    vehicle_id: str
    year: int
    make: str
    model: str
    power: tuple[str, ...]  # what the manual covers, from POWER_TYPES; often not the hybrid
    sample_vin: str
    source_names: SourceNames
    manual: ManualConfig


def load_vehicles(path: Path) -> list[VehicleConfig]:
    """Read vehicles.yaml and return its vehicles, in file order."""
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise VehicleConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise VehicleConfigError(f"{path} must be a non-empty list of vehicles")

    vehicles = [_parse_vehicle(entry, index) for index, entry in enumerate(data, start=1)]

    seen: set[str] = set()
    for vehicle in vehicles:
        if vehicle.vehicle_id in seen:
            raise VehicleConfigError(f"vehicle_id {vehicle.vehicle_id!r} appears more than once")
        seen.add(vehicle.vehicle_id)
    return vehicles


def select_vehicles(vehicles: Sequence[VehicleConfig], spec: str) -> list[VehicleConfig]:
    """'all', or a comma-separated list of vehicle IDs. Raises KeyError for an unknown ID."""
    if spec.strip() == "all":
        return list(vehicles)
    by_id = {v.vehicle_id: v for v in vehicles}
    wanted = [part.strip() for part in spec.split(",") if part.strip()]
    unknown = [vid for vid in wanted if vid not in by_id]
    if unknown or not wanted:
        raise KeyError(", ".join(unknown) or spec)
    return [by_id[vid] for vid in wanted]


def _parse_vehicle(entry: object, index: int) -> VehicleConfig:
    where = f"vehicles.yaml entry {index}"
    entry = _mapping(entry, where)
    if isinstance(entry.get("vehicle_id"), str):
        where = f"{where} ({entry['vehicle_id']})"

    vehicle_id = _text(entry, "vehicle_id", where)
    year = entry.get("year")
    if not isinstance(year, int) or isinstance(year, bool) or not 1980 <= year <= 2100:
        raise VehicleConfigError(f"{where}: 'year' must be a year such as 2022")
    if not VEHICLE_ID_PATTERN.match(vehicle_id) or not vehicle_id.startswith(f"{year}-"):
        raise VehicleConfigError(
            f"{where}: 'vehicle_id' must look like '{year}-make-model' (lowercase, dashes)"
        )

    names = _mapping(entry.get("source_names"), f"{where}: 'source_names'")
    nhtsa = _mapping(names.get("nhtsa"), f"{where}: 'source_names.nhtsa'")
    vpic = _mapping(names.get("vpic"), f"{where}: 'source_names.vpic'")
    epa = _mapping(names.get("epa"), f"{where}: 'source_names.epa'")
    epa_models = epa.get("models")
    if (
        not isinstance(epa_models, list)
        or not epa_models
        or not all(isinstance(m, str) and m.strip() for m in epa_models)
    ):
        raise VehicleConfigError(
            f"{where}: 'source_names.epa.models' must be a non-empty list of names"
        )

    return VehicleConfig(
        vehicle_id=vehicle_id,
        year=year,
        make=_text(entry, "make", where),
        model=_text(entry, "model", where),
        power=_power(entry.get("power"), where),
        sample_vin=_text(entry, "sample_vin", where),
        source_names=SourceNames(
            nhtsa_make=_text(nhtsa, "make", f"{where}: 'source_names.nhtsa'"),
            nhtsa_model=_text(nhtsa, "model", f"{where}: 'source_names.nhtsa'"),
            vpic_make=_text(vpic, "make", f"{where}: 'source_names.vpic'"),
            vpic_model=_text(vpic, "model", f"{where}: 'source_names.vpic'"),
            epa_make=_text(epa, "make", f"{where}: 'source_names.epa'"),
            epa_models=tuple(epa_models),
        ),
        manual=_parse_manual(entry.get("manual"), where),
    )


def _power(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(kind in POWER_TYPES for kind in value):
        raise VehicleConfigError(
            f"{where}: 'power' must list what the manual covers, such as [gas]. "
            f"Choose from: {', '.join(POWER_TYPES)}"
        )
    return tuple(value)


def _parse_manual(value: object, where: str) -> ManualConfig:
    manual = _mapping(value, f"{where}: 'manual'")
    format_ = manual.get("format")
    if format_ not in MANUAL_FORMATS:
        raise VehicleConfigError(
            f"{where}: 'manual.format' must be one of: {', '.join(MANUAL_FORMATS)}"
        )
    files = manual.get("files")
    if not isinstance(files, list) or not files:
        raise VehicleConfigError(f"{where}: 'manual.files' must be a non-empty list of paths")
    for file in files:
        path = PurePosixPath(file) if isinstance(file, str) else None
        if path is None or not file.strip() or path.is_absolute() or ".." in path.parts:
            raise VehicleConfigError(
                f"{where}: 'manual.files' entry {file!r} must be a path under data/manuals/, "
                "such as honda-2022-cr-v/owners-manual.pdf"
            )
    source_url = manual.get("source_url")
    if source_url is not None and not isinstance(source_url, str):
        raise VehicleConfigError(f"{where}: 'manual.source_url' must be a URL")
    return ManualConfig(
        format=format_,
        files=tuple(files),
        source_url=source_url,
        skip_pages=_parse_skip_pages(manual.get("skip_pages", []), files, where),
    )


def _parse_skip_pages(value: object, files: list[str], where: str) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, list):
        raise VehicleConfigError(f"{where}: 'manual.skip_pages' must be a list")
    pages = []
    for item in value:
        file, _, page = str(item).rpartition(":")
        if not file and len(files) == 1:
            file = files[0]
        if file not in files or not page.isdigit() or int(page) < 1:
            one_file = (
                " (or just the page number, for a one-file manual)" if len(files) == 1 else ""
            )
            raise VehicleConfigError(
                f"{where}: 'manual.skip_pages' entry {item!r} must be 'file:page', with a file "
                f"from 'manual.files' and its PDF page counted from 1{one_file}"
            )
        pages.append((file, int(page)))
    return tuple(pages)


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise VehicleConfigError(f"{where} must be a mapping of fields (key: value)")
    return value


def _text(entry: Mapping[str, Any], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise VehicleConfigError(f"{where}: missing or empty '{key}'")
    return value
