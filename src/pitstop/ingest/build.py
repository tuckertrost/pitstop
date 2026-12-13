"""The last step of ingestion: embeds a manual's chunks, and stores them and its pictures."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, replace

from pitstop.core.car_data import CarData
from pitstop.core.embedding import Embedder
from pitstop.core.models import Chunk, Document, Figure, Vehicle
from pitstop.core.sqlite_store import SqliteStore
from pitstop.ingest.chunking import DraftChunk
from pitstop.ingest.descriptions import Description
from pitstop.ingest.figure_links import link_figure
from pitstop.ingest.figures import Crop
from pitstop.ingest.loaders import ManualLoadError
from pitstop.ingest.normalize import CleaningResult
from pitstop.ingest.pages import Page
from pitstop.ingest.picture_files import PictureFolder
from pitstop.vehicles import VehicleConfig


def store_manual(
    vehicle: VehicleConfig,
    cleaning: CleaningResult,
    drafts: Sequence[DraftChunk],
    crops: Iterable[Crop],
    descriptions: Mapping[str, Description],
    store: SqliteStore,
    embedder: Embedder,
    car_data: CarData | None = None,
) -> list[Figure]:
    """Embed a manual's chunks and store them, replacing what was stored for the vehicle.

    `car_data`, its recalls and so on, is stored with them.

    Its pictures are stored too, with the descriptions that someone has checked, and returned.
    They are saved first and old ones deleted last, so the database never points to a
    file that isn't there, even if this fails halfway.

    A manual with no chunks is refused, so a bad file can't wipe out a good one.
    """
    if not drafts:
        raise ManualLoadError(
            f"no text was found in the manual for {vehicle.vehicle_id}, so nothing was stored; "
            "run `pitstop-ingest clean` to see why its pages were skipped"
        )
    document = Document(
        document_id=f"{vehicle.vehicle_id}/owners-manual",
        vehicle_id=vehicle.vehicle_id,
        kind="owners_manual",
        title=f"{vehicle.year} {vehicle.make} {vehicle.model} Owner's Manual",
        source_url=vehicle.manual.source_url,
        page_count=cleaning.total_pages,
    )
    chunks = final_chunks(drafts, cleaning.pages, document)
    embeddings = embedder.embed([chunk.embed_text for chunk in drafts])
    others = store.figure_ids(except_vehicle=vehicle.vehicle_id)
    folder = PictureFolder(store.figures_dir, vehicle.make, others)
    figures = [_described(_stored(crop, folder, drafts, chunks), descriptions) for crop in crops]
    described = {f.figure_id: f.search_text for f in figures if f.search_text}
    figure_embeddings = dict(zip(described, embedder.embed(list(described.values())), strict=True))
    store.replace_vehicle(
        Vehicle(
            vehicle_id=vehicle.vehicle_id,
            year=vehicle.year,
            make=vehicle.make,
            model=vehicle.model,
            power=vehicle.power,
            source_names=asdict(vehicle.source_names),
        ),
        [document],
        chunks,
        embeddings,
        figures,
        figure_embeddings,
        car_data,
    )
    folder.remove_unused(store.figure_ids())
    return figures


def _stored(
    crop: Crop, folder: PictureFolder, drafts: Sequence[DraftChunk], chunks: Sequence[Chunk]
) -> Figure:
    """Save a picture, and say where it's printed and which chunk it belongs to."""
    link = link_figure(crop.figure, crop.page, drafts)
    return Figure(
        figure_id=folder.add(crop.image),
        vehicle_id=chunks[0].vehicle_id,
        chunk_id=None if link is None else chunks[link].chunk_id,
        kind=crop.figure.kind,
        name=crop.figure.name,
        page=_number(crop.page.printed_page),
        source_file=crop.page.source_file,
        source_page=crop.page.source_index + 1,
        width=crop.image.width,
        height=crop.image.height,
    )


def _described(figure: Figure, descriptions: Mapping[str, Description]) -> Figure:
    found = descriptions.get(figure.figure_id)
    if not found or not found.checked:
        return figure
    return replace(figure, words=found.words, looks=found.looks)


def final_chunks(
    drafts: Sequence[DraftChunk], pages: Sequence[Page], document: Document
) -> list[Chunk]:
    """Give chunks their IDs, numbered in reading order, and the PDF page they start on."""
    by_position = {page.position: page for page in pages}
    chunks = []
    for number, draft in enumerate(drafts, start=1):
        first = by_position[draft.position_start]
        chunks.append(
            Chunk(
                chunk_id=f"{document.document_id}/{number:04}",
                vehicle_id=document.vehicle_id,
                document_id=document.document_id,
                heading_path=" > ".join(draft.heading_path),
                page_start=_number(draft.printed_start),
                page_end=_number(draft.printed_end),
                source_file=first.source_file,
                source_page=first.source_index + 1,
                kind=draft.kind,
                text=draft.text,
                token_count=draft.token_count,
            )
        )
    return chunks


def _number(printed: str | None) -> int | None:
    return int(printed) if printed is not None else None
