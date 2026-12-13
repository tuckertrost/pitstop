"""`pitstop-ingest`: builds the data bundle from manuals and cached source data.

    uv run pitstop-ingest inspect data/manuals/honda-2022-cr-v/owners-manual.pdf
    uv run pitstop-ingest clean --vehicles 2022-honda-cr-v
    uv run pitstop-ingest chunks --vehicles 2022-honda-cr-v
    uv run pitstop-ingest figures --vehicles 2022-honda-cr-v
    uv run pitstop-ingest build --vehicles 2022-honda-cr-v

`inspect` prints a short report on a manual PDF before it's added to vehicles.yaml.
`clean` loads each vehicle's manual, applies the cleaning rules and writes the cleaning
report to `{DATA_DIR}/reports/{vehicle_id}-cleaning.md`.
`chunks` does the same, then splits the manual into chunks and lists them all in
`{DATA_DIR}/reports/{vehicle_id}-chunks.md`, to read before they're embedded.
`figures` finds the manual's pictures and shows them all in
`{DATA_DIR}/reports/{vehicle_id}-figures.html`, to look through. Nothing is stored.
`build` cleans and splits the manual, then embeds the chunks and stores them in
`{DATA_DIR}/pitstop.db`, replacing what was there for that vehicle. Its pictures go in the
`figures` folder beside it. The embedding model is downloaded to `{DATA_DIR}/models` the first
time.

Ingestion needs PyMuPDF, which is in the `ingest` dependency group (installed by a plain
`uv sync`); the apps never install it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TextIO

from pitstop.config import ConfigError, Settings, load_settings
from pitstop.core.embedding import Embedder, FastEmbedder
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError
from pitstop.vehicles import VehicleConfigError, load_vehicles, select_vehicles


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    out: TextIO | None = None,
    make_counter: Callable[[], Callable[[str], int]] | None = None,
    embedder: Embedder | None = None,
) -> int:
    """Entry point for `pitstop-ingest`. Returns the exit code.

    Tests pass their own `make_counter` and `embedder`, so they need no model.
    """
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="pitstop-ingest", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="report on a manual PDF before adding it")
    inspect.add_argument("path", type=Path, help="the manual's PDF file")
    clean = commands.add_parser("clean", help="clean manuals and write the cleaning reports")
    chunks = commands.add_parser("chunks", help="also split manuals into chunks and list them")
    figures = commands.add_parser("figures", help="find the manuals' pictures and show them")
    build = commands.add_parser("build", help="also embed the chunks and store them in pitstop.db")
    for command in (clean, chunks, figures, build):
        command.add_argument(
            "--vehicles", default="all", help="'all' (default) or comma-separated vehicle IDs"
        )
        command.add_argument(
            "--vehicles-file",
            type=Path,
            help="default: VEHICLES_FILE, or vehicles.yaml in the project",
        )
    args = parser.parse_args(argv)

    try:
        from pitstop.ingest.loaders import ManualLoadError
    except ImportError as exc:
        parser.error(f"{exc}. Ingestion needs the ingest dependencies: run `uv sync`.")

    try:
        if args.command == "inspect":
            return _inspect(args.path, out)
        return _ingest(parser, args, settings, out, make_counter, embedder)
    except (ManualLoadError, StoreError) as exc:
        parser.error(str(exc))


def _inspect(path: Path, out: TextIO) -> int:
    from pitstop.ingest.inspect import format_report, inspect_pdf

    out.write(format_report(inspect_pdf(path)))
    return 0


def _ingest(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    settings: Settings | None,
    out: TextIO,
    make_counter: Callable[[], Callable[[str], int]] | None,
    embedder: Embedder | None,
) -> int:
    from pitstop.ingest.build import store_manual
    from pitstop.ingest.chunk_report import chunk_report
    from pitstop.ingest.chunking import bge_token_counter, chunk_sections
    from pitstop.ingest.cleaning_report import cleaning_report
    from pitstop.ingest.figures import crop_figures, figure_report
    from pitstop.ingest.loaders import load_manual
    from pitstop.ingest.normalize import clean_manual
    from pitstop.ingest.structure import build_sections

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
    count_tokens = (
        (make_counter or bge_token_counter)() if args.command in ("chunks", "build") else None
    )
    store: SqliteStore | None = None
    if args.command == "build":
        embedder = embedder or FastEmbedder(settings.embed_model, settings.data_dir / "models")
        # Opened first, so a database it can't add to fails before the slow work.
        store = SqliteStore.build(settings.db_path, embedder.info)

    with store or nullcontext():
        for vehicle in selected:
            manual = load_manual(vehicle.manual, settings.data_dir / "manuals")
            result = clean_manual(manual, vehicle.manual.skip_pages)
            path = reports_dir / f"{vehicle.vehicle_id}-cleaning.md"
            path.write_text(cleaning_report(result, vehicle.vehicle_id, vehicle.manual.files))
            out.write(
                f"{vehicle.vehicle_id}: {result.total_pages} pages, {len(result.pages)} kept, "
                f"{len(result.skipped)} skipped. Report: {path}\n"
            )
            if args.command == "figures":
                crops = list(crop_figures(result.pages, settings.data_dir / "manuals"))
                path = reports_dir / f"{vehicle.vehicle_id}-figures.html"
                path.write_text(figure_report(crops, vehicle.vehicle_id), encoding="utf-8")
                symbols = sum(crop.figure.kind == "symbol" for crop in crops)
                out.write(
                    f"{vehicle.vehicle_id}: {symbols} symbols and {len(crops) - symbols} "
                    f"pictures. Open {path}\n"
                )
            if count_tokens is None:
                continue
            found = chunk_sections(build_sections(result.pages, manual.bookmarks), count_tokens)
            path = reports_dir / f"{vehicle.vehicle_id}-chunks.md"
            path.write_text(chunk_report(found, vehicle.vehicle_id))
            out.write(f"{vehicle.vehicle_id}: {len(found)} chunks. Report: {path}\n")
            if store is None or embedder is None:
                continue
            crops = crop_figures(result.pages, settings.data_dir / "manuals")
            figures = store_manual(vehicle, result, found, crops, store, embedder)
            files = len({figure.figure_id for figure in figures})
            out.write(
                f"{vehicle.vehicle_id}: embedded and stored in {settings.db_path}, "
                f"with {len(figures)} pictures in {files} files\n"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
