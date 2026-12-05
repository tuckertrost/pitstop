"""The return type shared by source clients: some records plus the date they were retrieved."""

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
