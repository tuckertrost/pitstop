"""Reads the recalls, complaints and other data that `pitstop-fetch` downloaded.

Only the saved copies are read, so a build needs no internet and gives the same result each
time. Run `pitstop-fetch --refresh` to get newer ones.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from pitstop.core.car_data import CarData, Snapshot, TroubleCode
from pitstop.sources import fueleconomy, nhtsa, obdex, tsb_files
from pitstop.sources.http import FetchError, HttpClient
from pitstop.vehicles import VehicleConfig


class MissingDataError(Exception):
    """Something hasn't been downloaded yet."""


def saved_downloads(raw_dir: Path) -> HttpClient:
    """A client that reads what `pitstop-fetch` saved, and never goes online."""
    return HttpClient(raw_dir, offline=True)


def load_car_data(
    http: HttpClient, vehicle: VehicleConfig, *, today: Callable[[], date] = date.today
) -> CarData:
    """Everything fetched for a vehicle. Raises MissingDataError if any of it is missing.

    Storing the rest would make a car with recalls look like one whose recalls weren't checked,
    and nobody would notice.
    """
    names, year = vehicle.source_names, vehicle.year
    try:
        return CarData(
            recalls=nhtsa.get_recalls(http, names, year),
            complaints=nhtsa.get_complaints(http, names, year),
            tsbs=tsb_files.get_tsbs(http, names, year, today=today),
            safety_ratings=nhtsa.get_safety_ratings(http, names, year),
            variants=fueleconomy.get_variants(http, names, year),
        )
    except FetchError as exc:
        raise MissingDataError(
            f"{exc}. Run `pitstop-fetch --vehicles {vehicle.vehicle_id}` first"
        ) from exc


def load_trouble_codes(http: HttpClient) -> Snapshot[TroubleCode]:
    try:
        return obdex.get_trouble_codes(http)
    except FetchError as exc:
        raise MissingDataError(f"{exc}. Run `pitstop-fetch` first") from exc
