"""The last step of ingestion: embeds a manual's chunks and stores them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

from pitstop.core.embedding import Embedder
from pitstop.core.models import Chunk, Document, Vehicle
from pitstop.core.sqlite_store import SqliteStore
from pitstop.ingest.chunking import DraftChunk
from pitstop.ingest.loaders import ManualLoadError
from pitstop.ingest.normalize import CleaningResult
from pitstop.ingest.pages import Page
from pitstop.vehicles import VehicleConfig


def store_manual(
    vehicle: VehicleConfig,
    cleaning: CleaningResult,
    drafts: Sequence[DraftChunk],
    store: SqliteStore,
    embedder: Embedder,
) -> None:
    """Embed a manual's chunks and store them, replacing what was stored for the vehicle.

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
    embeddings = embedder.embed([chunk.embed_text for chunk in drafts])
    store.replace_vehicle(
        Vehicle(
            vehicle_id=vehicle.vehicle_id,
            year=vehicle.year,
            make=vehicle.make,
            model=vehicle.model,
            source_names=asdict(vehicle.source_names),
        ),
        [document],
        final_chunks(drafts, cleaning.pages, document),
        embeddings,
    )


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
