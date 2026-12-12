"""`pitstop-ingest`: builds the data bundle from manuals and cached source data.

    uv run pitstop-ingest inspect data/manuals/honda-2022-cr-v/owners-manual.pdf
    uv run pitstop-ingest clean --vehicles 2022-honda-cr-v

`inspect` prints a short report on a manual PDF before it's added to vehicles.yaml.
`clean` loads each vehicle's manual, applies the cleaning rules and writes the cleaning
report to `{DATA_DIR}/reports/{vehicle_id}-cleaning.md`.

Ingestion needs PyMuPDF, which is in the `ingest` dependency group (installed by a plain
`uv sync`); the apps never install it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pitstop.config import ConfigError, Settings, load_settings
from pitstop.vehicles import VehicleConfigError, load_vehicles, select_vehicles


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    out: TextIO | None = None,
) -> int:
    """Entry point for `pitstop-ingest`. Returns the exit code."""
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="pitstop-ingest", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="report on a manual PDF before adding it")
    inspect.add_argument("path", type=Path, help="the manual's PDF file")
    clean = commands.add_parser("clean", help="clean manuals and write the cleaning reports")
    clean.add_argument(
        "--vehicles", default="all", help="'all' (default) or comma-separated vehicle IDs"
    )
    clean.add_argument(
        "--vehicles-file", type=Path, help="default: VEHICLES_FILE, or vehicles.yaml in the project"
    )
    args = parser.parse_args(argv)

    try:
        from pitstop.ingest.loaders import ManualLoadError
    except ImportError as exc:
        parser.error(f"{exc}. Ingestion needs the ingest dependencies: run `uv sync`.")

    try:
        if args.command == "inspect":
            return _inspect(args.path, out)
        return _clean(parser, args, settings, out)
    except ManualLoadError as exc:
        parser.error(str(exc))


def _inspect(path: Path, out: TextIO) -> int:
    from pitstop.ingest.inspect import format_report, inspect_pdf

    out.write(format_report(inspect_pdf(path)))
    return 0


def _clean(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    settings: Settings | None,
    out: TextIO,
) -> int:
    from pitstop.ingest.cleaning_report import cleaning_report
    from pitstop.ingest.loaders import load_manual
    from pitstop.ingest.normalize import clean_manual

    try:
        settings = settings or load_settings()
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

    reports_dir = settings.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for vehicle in selected:
        manual = load_manual(vehicle.manual, settings.data_dir / "manuals")
        result = clean_manual(manual, vehicle.manual.skip_pages)
        path = reports_dir / f"{vehicle.vehicle_id}-cleaning.md"
        path.write_text(cleaning_report(result, vehicle.vehicle_id, vehicle.manual.files))
        out.write(
            f"{vehicle.vehicle_id}: {result.total_pages} pages, {len(result.pages)} kept, "
            f"{len(result.skipped)} skipped. Report: {path}\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
