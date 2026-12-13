"""NHTSA manufacturer communications (TSBs): summaries from NHTSA's bulk files.

NHTSA publishes every manufacturer communication it receives in zip files, one per 5-year
period of the date received (TSBS_RECEIVED_2020-2024.zip, ...). The latest file covers the
current period so far, so its name changes every year (TSBS_RECEIVED_2025-2026.zip in 2026).
Field layout: https://static.nhtsa.gov/odi/ffdd/tsbs/TSBS.txt

Each zip holds one tab-separated file with 14 fields and no header. A bulletin appears once
per model year and component it covers, so one bulletin can be many rows; we merge them.
The 2020-2024 file is 859 MB unzipped, so it's read straight from the zip, line by line.
"""

from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Callable, Iterable
from datetime import date, datetime
from pathlib import Path

from pitstop.core.car_data import Snapshot, Tsb
from pitstop.sources.http import CachedFile, FetchError, HttpClient
from pitstop.sources.nhtsa import split_components
from pitstop.vehicles import SourceNames

logger = logging.getLogger(__name__)

SOURCE = "tsb"
FILE_NAME = "TSBS_RECEIVED_{start}-{end}.zip"
FILE_URL = "https://static.nhtsa.gov/odi/ffdd/tsbs/" + FILE_NAME
FIRST_YEAR = 1995  # NHTSA's files start in 1995 and step in 5-year periods
PERIOD_YEARS = 5

# Field positions in the tab-separated file (TSBS.txt, field numbers minus one).
NHTSA_ID = 0
DOCUMENT_ID = 3
COMMUNICATION_DATE = 4
COMMUNICATION_TYPE = 6
MAKE = 7
MODEL = 8
MODEL_YEAR = 9
COMPONENTS = 10
SUMMARY = 13
FIELD_COUNT = 14


def file_periods(model_year: int, today: date) -> list[tuple[int, int]]:
    """The (start, end) years of every file that can hold bulletins for this model year.

    Bulletins for a model year can arrive from the year before it, so start there.
    """
    first_needed = model_year - 1
    start = FIRST_YEAR + max(0, (first_needed - FIRST_YEAR) // PERIOD_YEARS) * PERIOD_YEARS
    return [
        (year, min(year + PERIOD_YEARS - 1, today.year))
        for year in range(start, today.year + 1, PERIOD_YEARS)
    ]


def get_tsbs(
    http: HttpClient,
    names: SourceNames,
    year: int,
    *,
    today: Callable[[], date] = date.today,
    refresh: bool = False,
) -> Snapshot[Tsb]:
    """Download (or reuse) the bulk files for this model year and return its bulletins."""
    periods = file_periods(year, today())
    files = [_download(http, start, end, refresh) for start, end in periods[:-1]]
    latest = _download_latest(http, *periods[-1], refresh=refresh)
    if latest is not None:
        files.append(latest)
    tsbs = load_tsbs((f.path for f in files), names, year)
    return Snapshot(min((f.retrieved_on for f in files), default=today()), tsbs)


def _download(http: HttpClient, start: int, end: int, refresh: bool) -> CachedFile:
    return http.download(
        SOURCE,
        FILE_URL.format(start=start, end=end),
        FILE_NAME.format(start=start, end=end),
        looks_valid=zipfile.is_zipfile,
        refresh=refresh,
    )


def _download_latest(http: HttpClient, start: int, end: int, *, refresh: bool) -> CachedFile | None:
    """The current period's file, whose name ends in this year.

    Early in a year NHTSA may not have renamed it yet (2025-2026 to 2025-2027), so on a 404
    fall back to last year's name. If the period only starts this year, there may be no file
    yet at all; then there are no bulletins to add and None is returned.
    """
    try:
        return _download(http, start, end, refresh)
    except FetchError as exc:
        if exc.status_code != 404:
            raise
    if end - 1 < start:
        logger.warning("no TSB file for %s yet (%s-%s); skipping it", start, start, end)
        return None
    logger.warning(
        "TSB file %s not found; using last year's name %s instead",
        FILE_NAME.format(start=start, end=end),
        FILE_NAME.format(start=start, end=end - 1),
    )
    return _download(http, start, end - 1, refresh)


def load_tsbs(paths: Iterable[Path], names: SourceNames, year: int) -> tuple[Tsb, ...]:
    """Read bulletins for one vehicle from NHTSA's zip files, newest first."""
    make = names.nhtsa_make.strip().casefold()
    model = names.nhtsa_model.strip().casefold()
    model_year = str(year)
    merged: dict[str, Tsb] = {}

    for path in paths:
        malformed = 0
        for fields in _rows(path):
            if len(fields) != FIELD_COUNT:
                malformed += 1
                continue
            if (
                fields[MAKE].strip().casefold() != make
                or fields[MODEL].strip().casefold() != model
                or fields[MODEL_YEAR].strip() != model_year
            ):
                continue
            row = _parse_row(fields)
            if row is None:
                continue
            existing = merged.get(row.nhtsa_id)
            merged[row.nhtsa_id] = row if existing is None else _merge(existing, row)
        if malformed:
            logger.warning(
                "%s: skipped %d rows without %d fields", path.name, malformed, FIELD_COUNT
            )

    return tuple(
        sorted(
            merged.values(),
            key=lambda t: (t.communication_date or date.min, t.nhtsa_id),
            reverse=True,
        )
    )


def _rows(path: Path) -> Iterable[list[str]]:
    """Yield the fields of each line of the single file inside an NHTSA zip."""
    with zipfile.ZipFile(path) as archive:
        [name] = archive.namelist()
        with archive.open(name) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
            for line in text:
                yield line.rstrip("\r\n").split("\t")


def _parse_row(fields: list[str]) -> Tsb | None:
    nhtsa_id = fields[NHTSA_ID].strip()
    if not nhtsa_id:
        return None
    return Tsb(
        nhtsa_id=nhtsa_id,
        document_id=fields[DOCUMENT_ID].strip() or None,
        communication_type=fields[COMMUNICATION_TYPE].strip() or None,
        communication_date=_date(fields[COMMUNICATION_DATE]),
        components=split_components(fields[COMPONENTS]),
        summary=_clean(fields[SUMMARY]),
    )


def _clean(text: str) -> str:
    """Undo two faults in NHTSA's files: quotes around a whole summary, and garbled apostrophes.

    The apostrophe in "passenger’s" was saved as UTF-8 twice, which turns it into three
    characters. Saving those as Latin-1 gives back the right bytes.
    """
    try:
        text = text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        pass  # it wasn't saved twice
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] == '"':
        text = text[1:-1].replace('""', '"')
    return text.strip()


def _merge(first: Tsb, other: Tsb) -> Tsb:
    """Combine two rows of the same bulletin: union of components, the longer summary."""
    components = first.components + tuple(c for c in other.components if c not in first.components)
    summary = max(first.summary, other.summary, key=len)
    return Tsb(
        nhtsa_id=first.nhtsa_id,
        document_id=first.document_id or other.document_id,
        communication_type=first.communication_type or other.communication_type,
        communication_date=first.communication_date or other.communication_date,
        components=components,
        summary=summary,
    )


def _date(value: str) -> date | None:
    text = value.strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y%m%d").date()
    except ValueError:
        logger.warning("unreadable TSB date %r", text)
        return None
