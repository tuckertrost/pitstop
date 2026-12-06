"""Manual loaders: one module per manual format, each returning the clean page record.

The format is chosen by hand in vehicles.yaml (`manual.format`). Loaders are added only
when a vehicle needs one, so some formats in `MANUAL_FORMATS` have none yet.
"""

from __future__ import annotations

from pathlib import Path

from pitstop.ingest.pages import Page
from pitstop.vehicles import ManualConfig


class ManualLoadError(Exception):
    """A manual is missing, unreadable, or doesn't match its vehicles.yaml entry."""


def load_manual(manual: ManualConfig, manuals_dir: Path) -> list[Page]:
    """Read a vehicle's manual with the loader its format names."""
    if manual.format == "pdf_single":
        from pitstop.ingest.loaders import pdf_single

        return pdf_single.load(manual, manuals_dir)
    raise ManualLoadError(f"No loader for manual format {manual.format!r} yet")
