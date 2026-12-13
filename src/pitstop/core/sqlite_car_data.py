"""The tables for recalls, complaints and the rest of `car_data.py`, used by `SqliteStore`.

Each kind of record has a table with one column per field, named like the field. Lists are kept
as JSON and dates as "2026-12-05". `snapshots` says when each kind was retrieved. Without its
row there, a kind was never loaded, which isn't the same as a car with no recalls.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import asdict, fields
from datetime import date
from typing import Any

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

TABLES = """
CREATE TABLE snapshots (            -- when each kind of data was retrieved, shown with answers
  vehicle_id   TEXT NOT NULL,       -- '' for trouble codes, which are the same for every car
  source       TEXT NOT NULL,       -- the table it's in
  retrieved_on TEXT NOT NULL,
  PRIMARY KEY (vehicle_id, source)
);

CREATE TABLE recalls (
  vehicle_id TEXT NOT NULL REFERENCES vehicles, campaign_id TEXT NOT NULL,
  component TEXT, summary TEXT, consequence TEXT, remedy TEXT, notes TEXT, report_date TEXT,
  park_it INTEGER, park_outside INTEGER, over_the_air INTEGER
);

CREATE TABLE complaints (
  vehicle_id TEXT NOT NULL REFERENCES vehicles, odi_id TEXT NOT NULL,
  components TEXT, summary TEXT, crash INTEGER, fire INTEGER, injuries INTEGER, deaths INTEGER,
  date_filed TEXT, incident_date TEXT
);

CREATE TABLE tsbs (
  vehicle_id TEXT NOT NULL REFERENCES vehicles, nhtsa_id TEXT NOT NULL, document_id TEXT,
  communication_type TEXT, communication_date TEXT, components TEXT, summary TEXT
);

CREATE TABLE safety_ratings (
  vehicle_id TEXT NOT NULL REFERENCES vehicles, nhtsa_vehicle_id INTEGER NOT NULL,
  variant TEXT, overall TEXT, front_crash TEXT, side_crash TEXT, rollover TEXT,
  rollover_risk REAL
);

CREATE TABLE variants (
  vehicle_id TEXT NOT NULL REFERENCES vehicles, epa_id TEXT NOT NULL, epa_model TEXT,
  description TEXT, transmission TEXT, drive TEXT, engine TEXT, fuel_type TEXT,
  city_mpg INTEGER, highway_mpg INTEGER, combined_mpg INTEGER, vehicle_class TEXT
);

CREATE TABLE trouble_codes (
  code TEXT PRIMARY KEY, category TEXT, title TEXT, description TEXT, causes TEXT, symptoms TEXT,
  related_codes TEXT, check_engine_light INTEGER
);
"""

# The table of each field of CarData, and the records in it.
RECORDS: dict[str, type] = {
    "recalls": Recall,
    "complaints": Complaint,
    "tsbs": Tsb,
    "safety_ratings": SafetyRating,
    "variants": Variant,
}
EVERY_CAR = ""  # the `vehicle_id` that trouble codes have in `snapshots`


def delete_car_data(db: sqlite3.Connection, vehicle_id: str) -> None:
    for table in (*RECORDS, "snapshots"):
        db.execute(f"DELETE FROM {table} WHERE vehicle_id = ?", (vehicle_id,))


def insert_car_data(db: sqlite3.Connection, vehicle_id: str, data: CarData) -> None:
    for table, kind in RECORDS.items():
        snapshot: Snapshot = getattr(data, table)
        _insert(db, table, kind, snapshot.items, {"vehicle_id": vehicle_id})
        _insert_date(db, vehicle_id, table, snapshot.retrieved_on)


def read_snapshot(db: sqlite3.Connection, vehicle_id: str, table: str) -> Snapshot | None:
    """A vehicle's records from one table, in the order they were stored."""
    retrieved_on = _read_date(db, vehicle_id, table)
    if retrieved_on is None:
        return None
    kind = RECORDS[table]
    rows = db.execute(
        f"SELECT {_columns(kind)} FROM {table} WHERE vehicle_id = ? ORDER BY rowid", (vehicle_id,)
    )
    return Snapshot(retrieved_on, tuple(_record(kind, row) for row in rows))


def replace_codes(db: sqlite3.Connection, codes: Snapshot[TroubleCode]) -> None:
    db.execute("DELETE FROM trouble_codes")
    db.execute("DELETE FROM snapshots WHERE vehicle_id = ?", (EVERY_CAR,))
    _insert(db, "trouble_codes", TroubleCode, codes.items, {})
    _insert_date(db, EVERY_CAR, "trouble_codes", codes.retrieved_on)


def has_codes(db: sqlite3.Connection) -> bool:
    return _read_date(db, EVERY_CAR, "trouble_codes") is not None


def read_code(db: sqlite3.Connection, code: str) -> TroubleCode | None:
    row = db.execute(
        f"SELECT {_columns(TroubleCode)} FROM trouble_codes WHERE code = ?", (code,)
    ).fetchone()
    return row and _record(TroubleCode, row)


# --- records as rows ------------------------------------------------------------------------


def _columns(kind: type) -> str:
    return ", ".join(field.name for field in fields(kind))


def _insert(
    db: sqlite3.Connection, table: str, kind: type, items: Iterable[Any], extra: dict[str, str]
) -> None:
    names = [*extra, *(field.name for field in fields(kind))]
    db.executemany(
        f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
        [(*extra.values(), *map(_to_column, asdict(item).values())) for item in items],
    )


def _to_column(value: Any) -> Any:
    if isinstance(value, tuple):
        return json.dumps(value, ensure_ascii=False)
    return value.isoformat() if isinstance(value, date) else value


# How to read a column back, by the field's type. The other types come back as they were.
FROM_COLUMN: dict[str, Callable[[Any], Any]] = {
    "bool": bool,
    "bool | None": bool,
    "date | None": date.fromisoformat,
    "tuple[str, ...]": lambda text: tuple(json.loads(text)),
    "tuple[Cause, ...]": lambda text: tuple(Cause(**cause) for cause in json.loads(text)),
}


def _record(kind: type, row: tuple) -> Any:
    def value(type_name: str, column: Any) -> Any:
        read = FROM_COLUMN.get(type_name)
        return column if column is None or read is None else read(column)

    # `from __future__ import annotations` in car_data.py makes each field's type a string.
    pairs = zip(fields(kind), row, strict=True)
    return kind(*(value(str(field.type), column) for field, column in pairs))


def _insert_date(db: sqlite3.Connection, vehicle_id: str, table: str, day: date) -> None:
    db.execute("INSERT INTO snapshots VALUES (?, ?, ?)", (vehicle_id, table, day.isoformat()))


def _read_date(db: sqlite3.Connection, vehicle_id: str, table: str) -> date | None:
    row = db.execute(
        "SELECT retrieved_on FROM snapshots WHERE vehicle_id = ? AND source = ?",
        (vehicle_id, table),
    ).fetchone()
    return row and date.fromisoformat(row[0])
