"""A small two-vehicle database for search tests."""

import pytest
from fakes import FakeEmbedder

from pitstop.core.models import Chunk, Document, Vehicle
from pitstop.core.sqlite_store import SqliteStore

MANUALS = {
    "2022-honda-cr-v": [
        ("Tires > Checking", "Measure the tire pressure when the tire is cold.", 594),
        ("Fuses > Engine Compartment", "24 | Horn | 10 A fuse", 640),
        ("Maintenance > Oil", "Use 0W-20 oil.", 575),
        ("Remote > Battery", "Battery type: CR2032", 606),
    ],
    "2021-toyota-rav4": [
        ("Tires > Pressure", "tire pressure tire pressure CR2032", 10),
    ],
}


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "pitstop.db"
    embedder = FakeEmbedder()
    with SqliteStore.build(path, embedder.info) as store:
        for vehicle_id, rows in MANUALS.items():
            year, make, model = vehicle_id.split("-", 2)
            document = Document(f"{vehicle_id}/owners-manual", vehicle_id, "owners_manual")
            chunks = [
                Chunk(
                    chunk_id=f"{document.document_id}/{number:04}",
                    vehicle_id=vehicle_id,
                    document_id=document.document_id,
                    heading_path=heading,
                    page_start=page,
                    page_end=page,
                    source_file="m.pdf",
                    source_page=page + 2,
                    kind="text",
                    text=text,
                    token_count=10,
                )
                for number, (heading, text, page) in enumerate(rows, start=1)
            ]
            store.replace_vehicle(
                Vehicle(vehicle_id, int(year), make, model),
                [document],
                chunks,
                embedder.embed([c.text for c in chunks]),
            )
    return path


@pytest.fixture
def store(db_path):
    with SqliteStore.open(db_path) as store:
        yield store
