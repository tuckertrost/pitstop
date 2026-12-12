"""`pitstop-search`: search one vehicle's manual from the command line.

    uv run pitstop-search 2022-honda-cr-v "tire pressure"

It prints the chunks an answer would be written from, with their pages and headings. Build the
database first with `pitstop-ingest build`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import TextIO

from pitstop.config import ConfigError, Settings, load_settings
from pitstop.core.embedding import Embedder, FastEmbedder
from pitstop.core.models import ScoredChunk
from pitstop.core.search import search_manual
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError

PREVIEW_CHARS = 300


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    out: TextIO | None = None,
) -> int:
    """Entry point for `pitstop-search`. Returns the exit code."""
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="pitstop-search", description=__doc__.split("\n")[0])
    parser.add_argument("vehicle_id", help="for example 2022-honda-cr-v")
    parser.add_argument("question", help="a question or a few words, in quotes")
    parser.add_argument("-k", type=_positive, default=8, help="how many chunks (default 8)")
    parser.add_argument("--full", action="store_true", help="print each chunk's whole text")
    args = parser.parse_args(argv)

    try:
        settings = settings or load_settings()
        embedder = embedder or FastEmbedder(settings.embed_model, settings.data_dir / "models")
        with SqliteStore.open(settings.db_path) as store:
            results = search_manual(store, embedder, args.vehicle_id, args.question, args.k)
    except (ConfigError, StoreError, ValueError) as exc:
        parser.error(str(exc))

    for number, result in enumerate(results, start=1):
        out.write(_format(number, result, full=args.full))
    return 0


def _format(number: int, result: ScoredChunk, *, full: bool) -> str:
    chunk = result.chunk
    text = chunk.text
    if not full:
        text = " / ".join(text.splitlines())
        if len(text) > PREVIEW_CHARS:
            text = text[:PREVIEW_CHARS].rsplit(" ", 1)[0] + " ..."
    body = "".join(f"   {line}\n" for line in text.splitlines())
    return f"{number}. {chunk.pages} | {chunk.heading_path}\n{body}\n"


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


if __name__ == "__main__":
    sys.exit(main())
