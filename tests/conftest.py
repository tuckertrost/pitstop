"""Shared test helpers, available to every test as pytest fixtures."""

import io
import json
import zipfile
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from fakes import FakeEmbedder

from pitstop.core.car_data import (
    CarData,
    Cause,
    Complaint,
    Recall,
    SafetyRating,
    Snapshot,
    TroubleCode,
    Tsb,
    Variant,
)
from pitstop.core.models import Chunk, Document, Figure, Vehicle
from pitstop.core.sqlite_store import SqliteStore
from pitstop.sources import obdex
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


def tsb_zip(nhtsa_id: str) -> bytes:
    row = [nhtsa_id, "", "20211102", "A21-081", "20211026", "", "Other", "HONDA", "CR-V", "2022",
           "ELECTRICAL SYSTEM", "", "", "Summary text."]  # fmt: skip
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("TSBS.txt", "\t".join(row) + "\r\n")
    return buffer.getvalue()


@pytest.fixture
def crv_routes(load_fixture):
    """Every URL a CR-V fetch calls, answered with saved real responses."""
    epa_options = {
        "CR-V AWD": load_fixture("fueleconomy/options_crv_awd.json"),
        "CR-V FWD": load_fixture("fueleconomy/options_crv_fwd.json"),
    }
    obdex_prefix = f"/foerbsnavi/OBDex/{obdex.OBDEX_COMMIT}/data/generic/"
    routes = {
        "/api/vehicles/DecodeVinValues/5J6RW2H8*NA": load_fixture("vpic/decode_crv_partial.json"),
        "/products/vehicle/models": load_fixture("nhtsa/models_honda_2022.json"),
        "/recalls/recallsByVehicle": load_fixture("nhtsa/recalls_crv.json"),
        "/complaints/complaintsByVehicle": load_fixture("nhtsa/complaints_crv.json"),
        "/SafetyRatings/modelyear/2022/make/HONDA/model/CR-V": load_fixture(
            "nhtsa/ratings_list_crv.json"
        ),
        "/SafetyRatings/VehicleId/16485": load_fixture("nhtsa/rating_16485.json"),
        "/SafetyRatings/VehicleId/16479": load_fixture("nhtsa/rating_16479.json"),
        "/ws/rest/vehicle/menu/options": lambda request: epa_options.get(
            request.url.params["model"]
        ),
        "/ws/rest/vehicle/44434": load_fixture("fueleconomy/vehicle_44434.json"),
        "/ws/rest/vehicle/44432": load_fixture("fueleconomy/vehicle_44432.json"),
        "/odi/ffdd/tsbs/TSBS_RECEIVED_2020-2024.zip": tsb_zip("1"),
        "/odi/ffdd/tsbs/TSBS_RECEIVED_2025-2026.zip": tsb_zip("2"),
    }
    for name in obdex.FILES:
        routes[obdex_prefix + name] = b"[]\n"
    routes[obdex_prefix + "P0xxx_enriched.yaml"] = (FIXTURES / "obdex" / "sample.yaml").read_bytes()
    return routes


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


# One record of each kind, with every field filled in somewhere and an empty one where allowed.
CAR_DATA = CarData(
    recalls=Snapshot(
        date(2026, 12, 5),
        (
            Recall(
                campaign_id="23V858000",
                component="FUEL SYSTEM, GASOLINE:DELIVERY:FUEL PUMP",
                summary="The fuel pump may fail.",
                consequence="The engine can stall.",
                remedy="Dealers will replace it, free of charge.",
                notes=None,
                report_date=date(2023, 12, 18),
                park_it=False,
                park_outside=True,
                over_the_air=False,
            ),
        ),
    ),
    complaints=Snapshot(
        date(2026, 12, 4),
        (
            Complaint(
                odi_id="11781674",
                components=("STEERING", "FUEL SYSTEM, GASOLINE"),
                summary="Sticky steering at 70 mph – scary.",
                crash=True,
                fire=False,
                injuries=2,
                deaths=0,
                date_filed=date(2026, 12, 2),
                incident_date=None,
            ),
        ),
    ),
    tsbs=Snapshot(
        date(2026, 12, 3),
        (
            Tsb("2", "A24-011", "Service Bulletin", date(2024, 3, 1), ("STEERING",), "Newer."),
            Tsb("1", None, None, None, (), "Older."),
        ),
    ),
    safety_ratings=Snapshot(
        date(2026, 12, 2),
        (SafetyRating(16485, "2022 Honda CR-V SUV AWD", "5", "5", "5", "4", 0.164),),
    ),
    variants=Snapshot(
        date(2026, 12, 1),
        (
            Variant(
                epa_id="44434",
                epa_model="CR-V AWD",
                description="Auto (AV-S7), 4 cyl, 1.5 L, Turbo",
                transmission="Automatic (AV-S7)",
                drive="All-Wheel Drive",
                engine="1.5L 4-cyl turbo",
                fuel_type="Regular Gasoline",
                city_mpg=27,
                highway_mpg=32,
                combined_mpg=29,
                vehicle_class=None,
            ),
        ),
    ),
)
TROUBLE_CODES = Snapshot(
    date(2026, 12, 5),
    (
        TroubleCode(
            code="P0420",
            category="powertrain",
            title="Catalyst System Efficiency Below Threshold",
            description="The catalytic converter isn't cleaning well enough.",
            causes=(Cause("Worn converter", "high"), Cause("Exhaust leak", None)),
            symptoms=("Check engine light",),
            related_codes=("P0430",),
            check_engine_light=True,
        ),
        TroubleCode("U0100", "network", "Lost Communication", "", (), (), (), None),
    ),
)


@pytest.fixture
def data_path(tmp_path):
    """A database with one car that has data, and no manual."""
    path = tmp_path / "with-data.db"
    with SqliteStore.build(path, FakeEmbedder().info) as store:
        car = Vehicle("2022-honda-cr-v", 2022, "Honda", "CR-V")
        store.replace_vehicle(car, [], [], [], [], car_data=CAR_DATA)
        store.replace_trouble_codes(TROUBLE_CODES)
    return path


@pytest.fixture
def store(db_path):
    with SqliteStore.open(db_path) as store:
        yield store
