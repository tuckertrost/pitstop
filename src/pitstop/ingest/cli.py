"""`pitstop-ingest`: builds the data bundle from manuals and cached source data.

    uv run pitstop-ingest inspect data/manuals/honda-2022-cr-v/owners-manual.pdf
    uv run pitstop-ingest clean --vehicles 2022-honda-cr-v
    uv run pitstop-ingest chunks --vehicles 2022-honda-cr-v
    uv run pitstop-ingest figures --vehicles 2022-honda-cr-v
    uv run pitstop-ingest build --vehicles 2022-honda-cr-v
    VISION_MODEL=gemma3:27b uv run pitstop-ingest describe --vehicles 2022-honda-cr-v

`inspect` prints a short report on a manual PDF before it's added to vehicles.yaml.
`clean` loads each vehicle's manual, applies the cleaning rules and writes the cleaning
report to `{DATA_DIR}/reports/{vehicle_id}-cleaning.md`.
`chunks` does the same, then splits the manual into chunks and lists them all in
`{DATA_DIR}/reports/{vehicle_id}-chunks.md`, to read before they're embedded.
`figures` finds the manual's pictures and shows them all in
`{DATA_DIR}/reports/{vehicle_id}-figures.html`, to look through. Nothing is stored.
`build` cleans and splits the manual, then embeds the chunks and stores them in
`{DATA_DIR}/pitstop.db`, replacing what was there for that vehicle. Its pictures go in the
`figures` folder beside it. It also stores the recalls, complaints, service bulletins, safety
ratings, MPG and trouble codes that `pitstop-fetch` downloaded; run that first. The embedding
model is downloaded to `{DATA_DIR}/models` the first time.
`describe` asks a vision model what the warning lights and messages in the database look like.
It adds its drafts to `descriptions/{brand}.yaml`, beside vehicles.yaml, and shows them in
`{DATA_DIR}/reports/{vehicle_id}-descriptions.html`. Check and correct them, then `build` again.

Ingestion needs PyMuPDF, which is in the `ingest` dependency group (installed by a plain
`uv sync`); the apps never install it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from pitstop.config import ConfigError, Settings, load_settings
from pitstop.core.car_data import CarData
from pitstop.core.embedding import Embedder, FastEmbedder
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError
from pitstop.vehicles import VehicleConfig, VehicleConfigError, load_vehicles, select_vehicles

if TYPE_CHECKING:
    from pitstop.ingest.descriptions import Describe
    from pitstop.ingest.pages import Page


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    out: TextIO | None = None,
    make_counter: Callable[[], Callable[[str], int]] | None = None,
    embedder: Embedder | None = None,
    vision: Describe | None = None,
    today: Callable[[], date] = date.today,
) -> int:
    """Entry point for `pitstop-ingest`. Returns the exit code.

    Tests pass their own `make_counter`, `embedder` and `vision`, so they need no model, and a
    fixed `today`.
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
    describe = commands.add_parser("describe", help="draft what the stored symbols look like")
    for command in (clean, chunks, figures, build, describe):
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
        from pitstop.ingest.car_data import MissingDataError
        from pitstop.ingest.descriptions import DescriptionError
        from pitstop.ingest.loaders import ManualLoadError
    except ImportError as exc:
        parser.error(f"{exc}. Ingestion needs the ingest dependencies: run `uv sync`.")

    try:
        if args.command == "inspect":
            return _inspect(args.path, out)
        settings, vehicles_file, selected = _select(parser, args, settings)
        descriptions_dir = vehicles_file.parent / "descriptions"
        if args.command == "describe":
            return _describe(selected, descriptions_dir, settings, out, vision)
        return _ingest(
            args.command, selected, descriptions_dir, settings, out, make_counter, embedder, today
        )
    except (ConfigError, DescriptionError, ManualLoadError, MissingDataError, StoreError) as exc:
        parser.error(str(exc))


def _inspect(path: Path, out: TextIO) -> int:
    from pitstop.ingest.inspect import format_report, inspect_pdf

    out.write(format_report(inspect_pdf(path)))
    return 0


def _select(
    parser: argparse.ArgumentParser, args: argparse.Namespace, settings: Settings | None
) -> tuple[Settings, Path, list[VehicleConfig]]:
    """The settings, the vehicles file and the vehicles to work on."""
    settings = settings or load_settings()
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
    return settings, vehicles_file, selected


def _describe(
    vehicles: Sequence[VehicleConfig],
    descriptions_dir: Path,
    settings: Settings,
    out: TextIO,
    vision: Describe | None,
) -> int:
    from pitstop.ingest.descriptions import (
        add_drafts,
        description_report,
        load_descriptions,
        to_describe,
        vision_model,
    )
    from pitstop.ingest.picture_files import brand_folder

    reports_dir = settings.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with SqliteStore.open(settings.db_path) as store:
        for vehicle in vehicles:
            figures = to_describe(store.figures(vehicle.vehicle_id))
            path = descriptions_dir / f"{brand_folder(vehicle.make)}.yaml"
            known = load_descriptions(path)
            # The model is only needed, and only has to be set, when there's something to draft.
            if any(figure.figure_id not in known for figure in figures):
                vision = vision or vision_model(
                    settings.vision_base_url, settings.require("vision_model")
                )
                added = add_drafts(path, figures, store.figure_bytes, vision)
                out.write(f"{vehicle.vehicle_id}: {added} new drafts in {path}\n")
                known = load_descriptions(path)
            checked = sum(known[figure.figure_id].checked for figure in figures)
            report = reports_dir / f"{vehicle.vehicle_id}-descriptions.html"
            report.write_text(
                description_report(figures, known, store.figure_bytes, vehicle.vehicle_id),
                encoding="utf-8",
            )
            out.write(
                f"{vehicle.vehicle_id}: {checked} of {len(figures)} descriptions checked. "
                f"Open {report}\n"
            )
    return 0


def _ingest(
    command: str,
    selected: Sequence[VehicleConfig],
    descriptions_dir: Path,
    settings: Settings,
    out: TextIO,
    make_counter: Callable[[], Callable[[str], int]] | None,
    embedder: Embedder | None,
    today: Callable[[], date],
) -> int:
    from pitstop.ingest.build import store_manual
    from pitstop.ingest.car_data import load_car_data, load_trouble_codes, saved_downloads
    from pitstop.ingest.chunk_report import chunk_report
    from pitstop.ingest.chunking import bge_token_counter, chunk_sections
    from pitstop.ingest.cleaning_report import cleaning_report
    from pitstop.ingest.descriptions import load_descriptions, lost_descriptions, to_describe
    from pitstop.ingest.figures import crop_figures, figure_report
    from pitstop.ingest.loaders import load_manual
    from pitstop.ingest.normalize import clean_manual
    from pitstop.ingest.picture_files import brand_folder
    from pitstop.ingest.structure import build_sections

    reports_dir = settings.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    count_tokens = (make_counter or bge_token_counter)() if command in ("chunks", "build") else None
    store: SqliteStore | None = None
    car_data: dict[str, CarData] = {}
    if command == "build":
        # Both read first, so missing data or a database it can't add to fails before the slow work.
        with saved_downloads(settings.data_dir / "raw") as saved:
            car_data = {v.vehicle_id: load_car_data(saved, v, today=today) for v in selected}
            codes = load_trouble_codes(saved)
        embedder = embedder or FastEmbedder(settings.embed_model, settings.data_dir / "models")
        store = SqliteStore.build(settings.db_path, embedder.info)

    with store or nullcontext():
        if store:
            store.replace_trouble_codes(codes)
            out.write(f"all vehicles: {len(codes)} trouble codes\n")
        for vehicle in selected:
            # Read first, so a mistake in the file shows up before the slow work.
            descriptions = load_descriptions(
                descriptions_dir / f"{brand_folder(vehicle.make)}.yaml"
            )
            manual = load_manual(vehicle.manual, settings.data_dir / "manuals")
            result = clean_manual(manual, vehicle.manual.skip_pages)
            path = reports_dir / f"{vehicle.vehicle_id}-cleaning.md"
            path.write_text(cleaning_report(result, vehicle.vehicle_id, vehicle.manual.files))
            out.write(
                f"{vehicle.vehicle_id}: {result.total_pages} pages, {len(result.pages)} kept, "
                f"{len(result.skipped)} skipped. Report: {path}\n"
            )
            if command == "figures":
                crops = list(crop_figures(result.pages, settings.data_dir / "manuals"))
                path = reports_dir / f"{vehicle.vehicle_id}-figures.html"
                path.write_text(figure_report(crops, vehicle.vehicle_id), encoding="utf-8")
                symbols = sum(crop.figure.kind == "symbol" for crop in crops)
                out.write(
                    f"{vehicle.vehicle_id}: {symbols} symbols and {len(crops) - symbols} "
                    f"pictures. Open {path}\n"
                )
                _warn_about_symbols(vehicle.vehicle_id, result.pages, symbols, out)
            if count_tokens is None:
                continue
            found = chunk_sections(build_sections(result.pages, manual.bookmarks), count_tokens)
            path = reports_dir / f"{vehicle.vehicle_id}-chunks.md"
            path.write_text(chunk_report(found, vehicle.vehicle_id))
            out.write(f"{vehicle.vehicle_id}: {len(found)} chunks. Report: {path}\n")
            if store is None or embedder is None:
                continue
            crops = crop_figures(result.pages, settings.data_dir / "manuals")
            data = car_data[vehicle.vehicle_id]
            figures = store_manual(
                vehicle, result, found, crops, descriptions, store, embedder, data
            )
            files = len({figure.figure_id for figure in figures})
            signs = to_describe(figures)
            described = sum(bool(figure.words or figure.looks) for figure in signs)
            out.write(
                f"{vehicle.vehicle_id}: embedded and stored in {settings.db_path}, "
                f"with {len(figures)} pictures in {files} files\n"
                f"{vehicle.vehicle_id}: {described} of {len(signs)} lights and messages have a "
                "checked description\n"
                f"{vehicle.vehicle_id}: {len(data.recalls)} recalls, {len(data.complaints)} "
                f"complaints, {len(data.tsbs)} service bulletins, {len(data.safety_ratings)} "
                f"safety ratings and {len(data.variants)} EPA variants, retrieved "
                f"{data.recalls.retrieved_on}\n"
            )
            if lost := lost_descriptions(descriptions.values(), figures, vehicle.vehicle_id):
                names = "; ".join(f"{entry.figure} ({entry.printed})" for entry in lost)
                out.write(
                    f"{vehicle.vehicle_id}: WARNING: {len(lost)} checked descriptions aren't used, "
                    "because their picture has another ID now. Run `describe`, then move each one "
                    f"to the new ID: {names}\n"
                )
            symbols = sum(figure.kind == "symbol" for figure in figures)
            _warn_about_symbols(vehicle.vehicle_id, result.pages, symbols, out)
    return 0


def _warn_about_symbols(vehicle_id: str, pages: Sequence[Page], symbols: int, out: TextIO) -> None:
    """Say so when a manual's warning lights may be missing, or nobody would notice."""
    loose = [
        page.printed_page or f"PDF {page.source_index + 1}" for page in pages if page.loose_symbols
    ]
    if loose:
        out.write(
            f"{vehicle_id}: WARNING: warning lights may be missing or have no name on p. "
            f"{', '.join(loose)}: tables there have pictures that aren't in a box, so their row "
            "isn't known\n"
        )
    if not symbols:
        out.write(
            f"{vehicle_id}: WARNING: no warning lights were found. If the manual has a table of "
            "them, Pitstop can't read how it's drawn yet\n"
        )


if __name__ == "__main__":
    sys.exit(main())
