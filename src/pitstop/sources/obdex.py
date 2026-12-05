"""OBDex client: generic OBD-II trouble codes (P0420 and so on) with causes and symptoms.

OBDex (https://github.com/foerbsnavi/OBDex, data under CC0) publishes one YAML file per code
family. We download them from a pinned commit, so the data only changes when we choose to
update `OBDEX_COMMIT`, and keep only the English text.

OBDex also has repair cost estimates (in euros) and repair difficulty. Those are left out:
Pitstop doesn't give repair advice beyond the owner's manual.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from pitstop.sources.http import CachedFile, HttpClient
from pitstop.sources.snapshot import Snapshot

logger = logging.getLogger(__name__)

SOURCE = "obdex"
OBDEX_COMMIT = "9ba1ffa095f3140d9e21b985b322ddea3134bb60"  # main on 2026-11-07
RAW_URL = "https://raw.githubusercontent.com/foerbsnavi/OBDex/{commit}/data/generic/{name}"
FILES = (
    "B0xxx_enriched.yaml",
    "C0xxx_enriched.yaml",
    "P0xxx_enriched.yaml",
    "P2xxx_enriched.yaml",
    "P3xxx_enriched.yaml",
    "U0xxx_enriched.yaml",
    "U3xxx_enriched.yaml",
)
CODE_PATTERN = re.compile(r"^[PBCU][0-3][0-9A-F]{3}$")

# libyaml's C loader reads the 13 MB P0 file in about a second; the pure-Python one is far slower.
_YamlLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


@dataclass(frozen=True)
class Cause:
    label: str
    likelihood: str | None  # 'high', 'medium' or 'low'


@dataclass(frozen=True)
class TroubleCode:
    code: str  # e.g. 'P0420'
    category: str  # 'powertrain', 'body', 'chassis' or 'network'
    title: str
    description: str
    causes: tuple[Cause, ...]
    symptoms: tuple[str, ...]
    related_codes: tuple[str, ...]
    check_engine_light: bool | None  # whether the code turns on the check-engine light


def get_trouble_codes(http: HttpClient, *, refresh: bool = False) -> Snapshot[TroubleCode]:
    """Download (or reuse) every OBDex file and load all codes."""
    files = download_trouble_codes(http, refresh=refresh)
    codes = load_trouble_codes(f.path for f in files)
    retrieved_on: date = min(f.retrieved_on for f in files)
    return Snapshot(retrieved_on, codes)


def download_trouble_codes(http: HttpClient, *, refresh: bool = False) -> list[CachedFile]:
    return [
        http.download(
            SOURCE,
            RAW_URL.format(commit=OBDEX_COMMIT, name=name),
            f"{OBDEX_COMMIT[:8]}-{name}",
            looks_valid=looks_like_yaml_list,
            refresh=refresh,
        )
        for name in FILES
    ]


def looks_like_yaml_list(path: Path) -> bool:
    """Quick check that a file is a YAML list (an OBDex file), not, say, an HTML error page.

    Reads only up to the first line that isn't blank or a comment.
    """
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            text = line.strip()
            if text and not text.startswith("#"):
                return text.startswith(("-", "["))
    return True  # an empty file is an empty list


def load_trouble_codes(paths: Iterable[Path]) -> tuple[TroubleCode, ...]:
    """Load codes from OBDex YAML files, sorted by code. A code seen twice keeps its first entry."""
    codes: dict[str, TroubleCode] = {}
    for path in paths:
        with path.open(encoding="utf-8") as f:
            entries = yaml.load(f, Loader=_YamlLoader) or []
        for entry in entries:
            code = parse_code(entry)
            if code is None:
                continue
            if code.code in codes:
                logger.warning("%s: duplicate code %s ignored", path.name, code.code)
                continue
            codes[code.code] = code
    return tuple(codes[key] for key in sorted(codes))


def parse_code(entry: Any) -> TroubleCode | None:
    """One OBDex entry, English text only. Returns None (with a warning) for a malformed entry."""
    if not isinstance(entry, Mapping):
        logger.warning("skipping OBDex entry that is not a mapping: %r", entry)
        return None
    code = str(entry.get("code", "")).strip().upper()
    title = _english(entry.get("title"))
    if not CODE_PATTERN.match(code) or not title:
        logger.warning("skipping OBDex entry with a bad code or no English title: %r", code)
        return None

    causes = []
    for cause in entry.get("common_causes") or []:
        label = _english(cause.get("label")) if isinstance(cause, Mapping) else None
        if label:
            causes.append(Cause(label, cause.get("likelihood")))

    flags = entry.get("flags")
    mil = flags.get("mil") if isinstance(flags, Mapping) else None
    return TroubleCode(
        code=code,
        category=str(entry.get("category") or ""),
        title=title,
        description=_english(entry.get("description")) or "",
        causes=tuple(causes),
        symptoms=tuple(s for s in (_english(x) for x in entry.get("symptoms") or []) if s),
        related_codes=tuple(str(c) for c in entry.get("related_codes") or []),
        check_engine_light=mil if isinstance(mil, bool) else None,
    )


def _english(value: Any) -> str | None:
    """The English text of an OBDex field, which is either {en: ..., de: ...} or plain text."""
    if isinstance(value, Mapping):
        value = value.get("en")
    if value is None:
        return None
    text = str(value).strip()
    return text or None
