"""What Pitstop knows about a car besides its manual: recalls, complaints, MPG and so on.

The clients in `pitstop.sources` make these records from what each website sends, and the store
keeps them. Plain data: no SQL or web requests here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Snapshot[T]:
    """Records from one source for one vehicle, and when they were retrieved.

    The apps show `retrieved_on` next to recall data, because NHTSA data changes over time.
    """

    retrieved_on: date
    items: tuple[T, ...]

    def __len__(self) -> int:
        return len(self.items)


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
class Tsb:
    """A service bulletin or other message from the maker to its dealers, summarized by NHTSA."""

    nhtsa_id: str  # NHTSA's ID, e.g. '10202869'
    document_id: str | None  # the maker's bulletin number, e.g. 'A21-081'. Reissues share it.
    communication_type: str | None  # e.g. 'Service Bulletin/Repair Instructions'
    communication_date: date | None
    components: tuple[str, ...]  # NHTSA components, merged across the bulletin's rows
    summary: str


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


@dataclass(frozen=True)
class Variant:
    """One fueleconomy.gov variant. For electric vehicles the MPG fields hold MPGe."""

    epa_id: str
    epa_model: str  # e.g. 'CR-V AWD'
    description: str  # the options-menu text
    transmission: str | None
    drive: str | None
    engine: str | None  # e.g. '1.5L 4-cyl turbo'
    fuel_type: str | None
    city_mpg: int | None
    highway_mpg: int | None
    combined_mpg: int | None
    vehicle_class: str | None


@dataclass(frozen=True)
class Cause:
    label: str
    likelihood: str | None  # 'high', 'medium' or 'low'


@dataclass(frozen=True)
class TroubleCode:
    """A generic OBD-II code, the same for every make. Codes such as P1456 are each maker's own."""

    code: str  # e.g. 'P0420'
    category: str  # 'powertrain', 'body', 'chassis' or 'network'
    title: str
    description: str
    causes: tuple[Cause, ...]
    symptoms: tuple[str, ...]
    related_codes: tuple[str, ...]
    check_engine_light: bool | None  # whether the code turns on the check-engine light


@dataclass(frozen=True)
class CarData:
    """Everything fetched for one vehicle."""

    recalls: Snapshot[Recall]
    complaints: Snapshot[Complaint]
    tsbs: Snapshot[Tsb]
    safety_ratings: Snapshot[SafetyRating]
    variants: Snapshot[Variant]
