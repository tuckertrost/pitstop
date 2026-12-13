"""Shared test helpers, available to every test as pytest fixtures."""

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from fakes import FakeEmbedder

from pitstop.core.models import Chunk, Document, Figure, Vehicle
from pitstop.core.sqlite_store import SqliteStore
from pitstop.sources.http import HttpClient
from pitstop.vehicles import SourceNames

FIXTURES = Path(__file__).parent / "fixtures"
FAKE_TODAY = date(2026, 12, 5)  # fixed, so tests don't depend on the real date


class RoutedApi:
    """A fake API that answers each URL path with a saved response, and records requests.

    A route's value is the JSON body to return, or a function of the request that returns it
    (for endpoints whose answer depends on query parameters). Paths it doesn't know get a
    404, so a test fails loudly if the code calls a wrong URL.
    """

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path not in self.routes:
            return httpx.Response(404, json={"error": f"no fake route for {request.url.path}"})
        body = self.routes[request.url.path]
        if callable(body):
            body = body(request)
        if isinstance(body, bytes):  # a file download, sent as is
            return httpx.Response(200, content=body)
        # json.dumps, not httpx's json=, so None is sent as the text 'null' like real APIs do.
        return httpx.Response(
            200, content=json.dumps(body), headers={"Content-Type": "application/json"}
        )


@pytest.fixture
def load_fixture() -> Callable[[str], Any]:
    """Load a saved API response, e.g. load_fixture('nhtsa/recalls_crv.json')."""

    def load(name: str) -> Any:
        return json.loads((FIXTURES / name).read_text())

    return load


@pytest.fixture
def fake_http(tmp_path) -> Callable[[dict[str, Any]], tuple[HttpClient, RoutedApi]]:
    """Build an HttpClient whose network is a RoutedApi, with no throttling or real waits."""

    def build(routes: dict[str, Any]) -> tuple[HttpClient, RoutedApi]:
        api = RoutedApi(routes)
        client = HttpClient(
            tmp_path / "raw",
            transport=httpx.MockTransport(api),
            min_interval=0,
            sleep=lambda seconds: None,
            today=lambda: FAKE_TODAY,
        )
        return client, api

    return build


@pytest.fixture
def crv_names() -> SourceNames:
    return SourceNames(
        nhtsa_make="HONDA",
        nhtsa_model="CR-V",
        vpic_make="HONDA",
        vpic_model="CR-V",
        epa_make="Honda",
        epa_models=("CR-V AWD", "CR-V FWD"),
    )


# --- a small two-vehicle database, for search and eval tests ---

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

# The CR-V's first chunk has this light, and a message that can come with it. They aren't
# described, so search can't find them by themselves.
TIRE_LIGHT = Figure(
    "honda/a1b2c3",
    "2022-honda-cr-v",
    "2022-honda-cr-v/owners-manual/0001",
    "symbol",
    "Low Tire Pressure Indicator",
    594,
    "m.pdf",
    596,
    120,
    80,
)
TIRE_MESSAGE = replace(
    TIRE_LIGHT, figure_id="honda/d4e5f6", kind="picture", name="Low Tire Pressure Message"
)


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
                [TIRE_LIGHT, TIRE_MESSAGE] if vehicle_id == TIRE_LIGHT.vehicle_id else [],
            )
    return path


@pytest.fixture
def store(db_path):
    with SqliteStore.open(db_path) as store:
        yield store
