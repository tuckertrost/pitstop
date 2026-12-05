"""NHTSA client: recalls, owner complaints and NCAP safety ratings for one vehicle.

All three APIs work by year, make and model (NHTSA's spelling, from vehicles.yaml), not by
VIN. So recall data says which campaigns cover the model, not whether one car was repaired;
answers must tell owners to check their VIN at nhtsa.gov/recalls.

Each `get_*` function fetches (through the cache) and returns a Snapshot. The `parse_*`
functions only turn API JSON into records, so tests can check them with saved responses.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from urllib.parse import quote

from pitstop.sources.http import HttpClient
from pitstop.sources.snapshot import Snapshot
from pitstop.vehicles import SourceNames

logger = logging.getLogger(__name__)

SOURCE = "nhtsa"
API = "https://api.nhtsa.gov"
RECALLS_URL = f"{API}/recalls/recallsByVehicle"
COMPLAINTS_URL = f"{API}/complaints/complaintsByVehicle"
RATINGS_LIST_URL = f"{API}/SafetyRatings/modelyear/{{year}}/make/{{make}}/model/{{model}}"
RATING_URL = f"{API}/SafetyRatings/VehicleId/{{id}}"
MODELS_URL = f"{API}/products/vehicle/models"

# The two APIs write dates differently (checked 2026-12-05):
RECALL_DATE_FORMAT = "%d/%m/%Y"  # '27/07/2023' is 27 July 2023
COMPLAINT_DATE_FORMAT = "%m/%d/%Y"  # '12/02/2026' is 2 December 2026

# Complaints join several components with a bare comma ('STEERING,WHEELS'), but some component
# names contain ', ' themselves ('FUEL SYSTEM, GASOLINE'). Split only on a comma with no space.
COMPONENT_SEPARATOR = re.compile(r",(?! )")


@dataclass(frozen=True)
class Recall:
    campaign_id: str  # NHTSA campaign number, e.g. '23V524000'
    component: str
    summary: str
    consequence: str
    remedy: str
    notes: str | None
    report_date: date | None
    park_it: bool  # NHTSA says: don't drive until repaired
    park_outside: bool  # NHTSA says: park outside, fire risk
    over_the_air: bool  # fixed by a software update


@dataclass(frozen=True)
class Complaint:
    """One owner complaint. The partial VIN NHTSA includes is deliberately not kept."""

    odi_id: str
    components: tuple[str, ...]
    summary: str
    crash: bool
    fire: bool
    injuries: int
    deaths: int
    date_filed: date | None
    incident_date: date | None


@dataclass(frozen=True)
class SafetyRating:
    """NCAP ratings for one variant, e.g. '2022 Honda CR-V SUV AWD'. Stars are '1' to '5'."""

    nhtsa_vehicle_id: int
    variant: str
    overall: str | None
    front_crash: str | None
    side_crash: str | None
    rollover: str | None
    rollover_risk: float | None  # chance of rollover in a single-vehicle crash, 0 to 1
    ratings: Mapping[str, Any]  # the full NHTSA record, stored as JSON in the bundle


def get_model_names(
    http: HttpClient, make: str, year: int, *, refresh: bool = False
) -> tuple[str, ...]:
    """Every model name NHTSA knows for a make and model year, e.g. ('ACCORD', 'CR-V', ...).

    Used to check the NHTSA spelling in vehicles.yaml before trusting empty results.
    """
    params: dict[str, str | int] = {"modelYear": year, "make": make, "issueType": "c"}
    response = http.get_json(SOURCE, MODELS_URL, params, refresh=refresh)
    models = {_text(item.get("model")) for item in _results(response.body, "results")}
    return tuple(sorted(m for m in models if m))


def get_recalls(
    http: HttpClient, names: SourceNames, year: int, *, refresh: bool = False
) -> Snapshot[Recall]:
    response = http.get_json(SOURCE, RECALLS_URL, _vehicle_params(names, year), refresh=refresh)
    return Snapshot(response.retrieved_on, parse_recalls(response.body))


def get_complaints(
    http: HttpClient, names: SourceNames, year: int, *, refresh: bool = False
) -> Snapshot[Complaint]:
    response = http.get_json(SOURCE, COMPLAINTS_URL, _vehicle_params(names, year), refresh=refresh)
    return Snapshot(response.retrieved_on, parse_complaints(response.body))


def get_safety_ratings(
    http: HttpClient, names: SourceNames, year: int, *, refresh: bool = False
) -> Snapshot[SafetyRating]:
    """Two steps: list the rated variants (e.g. AWD and FWD), then fetch each one's ratings."""
    list_url = RATINGS_LIST_URL.format(
        year=year, make=quote(names.nhtsa_make, safe=""), model=quote(names.nhtsa_model, safe="")
    )
    listing = http.get_json(SOURCE, list_url, refresh=refresh)

    ratings: list[SafetyRating] = []
    retrieved_on = listing.retrieved_on
    for variant in _results(listing.body, "Results"):
        vehicle_id = variant.get("VehicleId")
        if vehicle_id is None:
            logger.warning("safety ratings list entry without VehicleId: %r", variant)
            continue
        detail = http.get_json(SOURCE, RATING_URL.format(id=vehicle_id), refresh=refresh)
        retrieved_on = min(retrieved_on, detail.retrieved_on)
        for record in _results(detail.body, "Results"):
            ratings.append(parse_safety_rating(record))
    return Snapshot(retrieved_on, tuple(ratings))


def parse_recalls(body: Any) -> tuple[Recall, ...]:
    recalls = []
    for item in _results(body, "results"):
        campaign_id = _text(item.get("NHTSACampaignNumber"))
        if campaign_id is None:
            logger.warning("skipping recall without a campaign number")
            continue
        recalls.append(
            Recall(
                campaign_id=campaign_id,
                component=_text(item.get("Component")) or "",
                summary=_text(item.get("Summary")) or "",
                consequence=_text(item.get("Consequence")) or "",
                remedy=_text(item.get("Remedy")) or "",
                notes=_text(item.get("Notes")),
                report_date=_date(item.get("ReportReceivedDate"), RECALL_DATE_FORMAT),
                park_it=bool(item.get("parkIt")),
                park_outside=bool(item.get("parkOutSide")),
                over_the_air=bool(item.get("overTheAirUpdate")),
            )
        )
    return tuple(recalls)


def parse_complaints(body: Any) -> tuple[Complaint, ...]:
    complaints = []
    for item in _results(body, "results"):
        odi_id = _text(item.get("odiNumber"))
        if odi_id is None:
            logger.warning("skipping complaint without an ODI number")
            continue
        complaints.append(
            Complaint(
                odi_id=odi_id,
                components=split_components(_text(item.get("components")) or ""),
                summary=_text(item.get("summary")) or "",
                crash=bool(item.get("crash")),
                fire=bool(item.get("fire")),
                injuries=_int(item.get("numberOfInjuries")),
                deaths=_int(item.get("numberOfDeaths")),
                date_filed=_date(item.get("dateComplaintFiled"), COMPLAINT_DATE_FORMAT),
                incident_date=_date(item.get("dateOfIncident"), COMPLAINT_DATE_FORMAT),
            )
        )
    return tuple(complaints)


def parse_safety_rating(record: Mapping[str, Any]) -> SafetyRating:
    risk = record.get("RolloverPossibility")
    return SafetyRating(
        nhtsa_vehicle_id=int(record["VehicleId"]),
        variant=_text(record.get("VehicleDescription")) or "",
        overall=_text(record.get("OverallRating")),
        front_crash=_text(record.get("OverallFrontCrashRating")),
        side_crash=_text(record.get("OverallSideCrashRating")),
        rollover=_text(record.get("RolloverRating")),
        rollover_risk=float(risk) if isinstance(risk, int | float) else None,
        ratings=dict(record),
    )


def split_components(text: str) -> tuple[str, ...]:
    """Split NHTSA's comma-joined component list, keeping names like 'FUEL SYSTEM, GASOLINE'."""
    return tuple(part.strip() for part in COMPONENT_SEPARATOR.split(text) if part.strip())


def _vehicle_params(names: SourceNames, year: int) -> dict[str, str | int]:
    return {"make": names.nhtsa_make, "model": names.nhtsa_model, "modelYear": year}


def _results(body: Any, key: str) -> list[Mapping[str, Any]]:
    """The list of records in a response, or [] if the response has none."""
    items = body.get(key) if isinstance(body, Mapping) else None
    return [item for item in items or [] if isinstance(item, Mapping)]


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _date(value: Any, fmt: str) -> date | None:
    text = _text(value)
    if text is None:
        return None
    try:
        return datetime.strptime(text, fmt).date()
    except ValueError:
        logger.warning("unreadable date %r (expected %s)", text, fmt)
        return None
