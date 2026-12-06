"""`pitstop-ingest`: builds the data bundle from manuals and cached source data.

    uv run pitstop-ingest inspect data/manuals/honda-2022-cr-v/owners-manual.pdf

`inspect` prints a short report on a manual PDF before it's added to vehicles.yaml.
Ingestion needs PyMuPDF, which is in the `ingest` dependency group (installed by a plain
`uv sync`); the apps never install it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="pitstop-ingest", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="report on a manual PDF before adding it")
    inspect.add_argument("path", type=Path, help="the manual's PDF file")
    args = parser.parse_args(argv)

    try:
        from pitstop.ingest.inspect import format_report, inspect_pdf
        from pitstop.ingest.loaders import ManualLoadError
    except ImportError as exc:
        parser.error(f"{exc}. Ingestion needs the ingest dependencies: run `uv sync`.")

    try:
        report = inspect_pdf(args.path)
    except ManualLoadError as exc:
        parser.error(str(exc))
    out.write(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
