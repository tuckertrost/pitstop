"""`pitstop-fetch`: fetch and cache all structured data for the chosen vehicles.

    uv run pitstop-fetch --vehicles 2022-honda-cr-v
    uv run pitstop-fetch --vehicles all --refresh

For each vehicle it first decodes the sample VIN with vPIC to confirm the names in
vehicles.yaml, then fetches recalls, complaints, safety ratings, fuel economy and TSBs.
OBDex trouble codes are fetched once. Everything lands in `{DATA_DIR}/raw/`, so later runs
read the cache and the ingestion step can rebuild the bundle offline.

A source that fails is reported and the others still run; the exit code is 1 if anything
failed. The summary is printed to stdout because it is the command's output; diagnostics
go through `logging`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, TextIO

from pitstop.config import ConfigError, Settings, load_settings
from pitstop.sources import fueleconomy, nhtsa, obdex, tsb_files, vpic
from pitstop.sources.http import FetchError, HttpClient
from pitstop.sources.snapshot import Snapshot
from pitstop.vehicles import VehicleConfig, VehicleConfigError, load_vehicles

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceResult:
    """The outcome of fetching one source: a count and detail, or an error."""

    source: str
    count: int | None = None
    detail: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def fetch_vehicle(
    http: HttpClient,
    vehicle: VehicleConfig,
    *,
    refresh: bool = False,
    today: Callable[[], date] = date.today,
) -> list[SourceResult]:
    """Fetch every per-vehicle source. A failing source is recorded, not raised."""
    names, year = vehicle.source_names, vehicle.year
    results = [
        _attempt("vPIC sample VIN", lambda: _check_sample_vin(http, vehicle, refresh)),
        _attempt("NHTSA names", lambda: _check_nhtsa_names(http, vehicle, refresh)),
    ]

    fetchers: list[tuple[str, str, Callable[[], Snapshot[Any]]]] = [
        ("recalls", "", lambda: nhtsa.get_recalls(http, names, year, refresh=refresh)),
        ("complaints", "", lambda: nhtsa.get_complaints(http, names, year, refresh=refresh)),
        (
            "safety ratings",
            "variants",
            lambda: nhtsa.get_safety_ratings(http, names, year, refresh=refresh),
        ),
        (
            "fuel economy",
            "variants",
            lambda: fueleconomy.get_variants(http, names, year, refresh=refresh),
        ),
        (
            "TSBs",
            "",
            lambda: tsb_files.get_tsbs(http, names, year, today=today, refresh=refresh),
        ),
    ]
    for source, unit, fetch in fetchers:
        results.append(_run(source, unit, fetch))
    return results


def fetch_trouble_codes(http: HttpClient, *, refresh: bool = False) -> SourceResult:
    return _run(
        "OBDex trouble codes", "codes", lambda: obdex.get_trouble_codes(http, refresh=refresh)
    )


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


def build_http(settings: Settings) -> HttpClient:
    """The HTTP client for data sources, set up from Settings (cache folder, throttle, retries)."""
    return HttpClient(
        settings.data_dir / "raw",
        min_interval=settings.fetch_min_interval,
        max_retries=settings.fetch_max_retries,
        timeout=settings.fetch_timeout,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    make_http: Callable[[Settings], HttpClient] = build_http,
    today: Callable[[], date] = date.today,
    out: TextIO | None = None,
) -> int:
    """Entry point for `pitstop-fetch`. Returns the exit code."""
    out = out or sys.stdout
    parser = argparse.ArgumentParser(
        prog="pitstop-fetch", description="Fetch and cache structured data for vehicles."
    )
    parser.add_argument(
        "--vehicles", default="all", help="'all' (default) or comma-separated vehicle IDs"
    )
    parser.add_argument("--refresh", action="store_true", help="download again, ignoring the cache")
    parser.add_argument(
        "--vehicles-file", type=Path, help="default: VEHICLES_FILE, or vehicles.yaml in the project"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log every request")
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)
    try:
        settings = load_settings()
    except ConfigError as exc:
        parser.error(str(exc))
    vehicles_file = args.vehicles_file or settings.vehicles_file
    try:
        vehicles = load_vehicles(vehicles_file)
    except (OSError, VehicleConfigError) as exc:
        parser.error(f"can't read vehicles file {vehicles_file}: {exc}")
    try:
        selected = select_vehicles(vehicles, args.vehicles)
    except KeyError as exc:
        known = ", ".join(v.vehicle_id for v in vehicles)
        parser.error(f"unknown vehicle ID {exc.args[0]!r}; known: {known}")

    cache_dir = settings.data_dir / "raw"
    all_ok = True
    with make_http(settings) as http:
        for vehicle in selected:
            results = fetch_vehicle(http, vehicle, refresh=args.refresh, today=today)
            _print_results(out, vehicle.vehicle_id, results)
            all_ok &= all(r.ok for r in results)

        codes = fetch_trouble_codes(http, refresh=args.refresh)
        _print_results(out, "all vehicles", [codes])
        all_ok &= codes.ok

    print(f"\nCache: {cache_dir}", file=out)
    if not all_ok:
        print(
            "Some sources failed; see above. Re-run to retry (cached ones are skipped).", file=out
        )
    return 0 if all_ok else 1


def _check_sample_vin(http: HttpClient, vehicle: VehicleConfig, refresh: bool) -> SourceResult:
    """Confirm the vPIC names: the sample VIN must decode cleanly to this vehicle."""
    source = "vPIC sample VIN"
    try:
        decoded = vpic.decode_vin(http, vehicle.sample_vin, vehicle.year, refresh=refresh)
    except vpic.InvalidVinError as exc:
        return SourceResult(source, error=str(exc))
    if not decoded.is_clean:
        return SourceResult(
            source, error=f"vPIC can't decode {vehicle.sample_vin} cleanly: {decoded.error_text}"
        )
    found = f"{decoded.year} {decoded.make} {decoded.model}"
    if not decoded.matches(vehicle.source_names, vehicle.year):
        expected = (
            f"{vehicle.year} {vehicle.source_names.vpic_make} {vehicle.source_names.vpic_model}"
        )
        return SourceResult(
            source,
            error=f"{vehicle.sample_vin} decodes as {found}, but vehicles.yaml expects {expected}",
        )
    trim = f" {decoded.trim}" if decoded.trim else ""
    return SourceResult(source, detail=f"{vehicle.sample_vin} -> {found}{trim}")


def _check_nhtsa_names(http: HttpClient, vehicle: VehicleConfig, refresh: bool) -> SourceResult:
    """Confirm the NHTSA names: the model must be in NHTSA's model list for the make and year.

    Without this, a misspelled name gives empty recalls, complaints, ratings and TSBs that
    look like a vehicle with no problems.
    """
    source = "NHTSA names"
    names = vehicle.source_names
    known = nhtsa.get_model_names(http, names.nhtsa_make, vehicle.year, refresh=refresh)
    label = f"{vehicle.year} {names.nhtsa_make}"
    if not known:
        return SourceResult(
            source,
            error=f"NHTSA lists no models for {label}; check source_names.nhtsa.make",
        )
    if names.nhtsa_model.casefold() not in {m.casefold() for m in known}:
        return SourceResult(
            source,
            error=(
                f"NHTSA has no {label} {names.nhtsa_model!r}; check source_names.nhtsa.model "
                f"(NHTSA knows: {', '.join(known)})"
            ),
        )
    return SourceResult(source, detail=f"{label} {names.nhtsa_model} is in NHTSA's model list")


def _run(source: str, unit: str, fetch: Callable[[], Snapshot[Any]]) -> SourceResult:
    def fetch_and_count() -> SourceResult:
        snapshot = fetch()
        detail = f"{unit} (retrieved {snapshot.retrieved_on.isoformat()})".strip()
        if len(snapshot) == 0:
            detail += "  <- none found"
        return SourceResult(source, count=len(snapshot), detail=detail)

    return _attempt(source, fetch_and_count)


def _attempt(source: str, action: Callable[[], SourceResult]) -> SourceResult:
    """Run one source or check, turning any error into a FAILED result.

    One broken source (a network failure, or a file in an unexpected format) must not stop
    the others, so every exception is caught here. Unexpected ones are logged with their
    traceback, since they usually mean a bug or a changed data format.
    """
    try:
        return action()
    except FetchError as exc:
        logger.debug("%s failed", source, exc_info=True)
        return SourceResult(source, error=str(exc))
    except Exception as exc:
        logger.error("%s failed unexpectedly", source, exc_info=True)
        return SourceResult(source, error=f"{type(exc).__name__}: {exc}")


def _print_results(out: TextIO, heading: str, results: Sequence[SourceResult]) -> None:
    print(f"\n{heading}", file=out)
    for r in results:
        if not r.ok:
            print(f"  {r.source:<22} FAILED  {r.error}", file=out)
        elif r.count is None:
            print(f"  {r.source:<22} ok      {r.detail}", file=out)
        else:
            print(f"  {r.source:<22} {r.count:<7} {r.detail}", file=out)


def _configure_logging(verbose: bool) -> None:
    # INFO shows one line per real download, so a slow first fetch shows progress;
    # cache hits are DEBUG and only appear with --verbose.
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # httpx logs every request at INFO; show those only with --verbose.
    logging.getLogger("httpx").setLevel(logging.INFO if verbose else logging.WARNING)


if __name__ == "__main__":
    sys.exit(main())
