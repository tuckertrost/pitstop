"""`pitstop-tool`: run one of the model's lookups by hand, to see exactly what the model sees.

    uv run pitstop-tool search_manual 2022-honda-cr-v "low tire pressure"
    uv run pitstop-tool get_known_issues 2022-honda-cr-v --problem "steering sticky"
    uv run pitstop-tool identify_vehicle --year 2022 --make Honda --model CR-V

The tools are the methods of `Tools` in `pitstop/core/tools.py`. `open_tools` sets them up, for
this command and the apps. Only `identify_vehicle` with a VIN goes online.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TextIO

from pitstop.config import ConfigError, Settings, load_settings
from pitstop.core.embedding import Embedder, FastEmbedder
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError
from pitstop.core.tools import TOOLS, ToolError, Tools
from pitstop.core.vin import DecodedVin
from pitstop.sources.cli import build_http
from pitstop.sources.http import FetchError, HttpClient
from pitstop.sources.vpic import decode_vin


@contextmanager
def open_tools(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    make_http: Callable[[Settings], HttpClient] = build_http,
) -> Iterator[Tools]:
    """The tools, ready to use. Raises StoreError if the database isn't there."""
    embedder = embedder or FastEmbedder(settings.embed_model, settings.data_dir / "models")
    with SqliteStore.open(settings.db_path) as store, make_http(settings) as http:

        def decode(vin: str) -> DecodedVin:
            try:
                return decode_vin(http, vin)
            except FetchError as exc:
                raise ToolError(
                    "The VIN service can't be reached. Ask for the year, make and model instead."
                ) from exc

        yield Tools(store, embedder, decode)


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    make_http: Callable[[Settings], HttpClient] = build_http,
    out: TextIO | None = None,
) -> int:
    """Entry point for `pitstop-tool`. Returns the exit code."""
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="pitstop-tool", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="tool", required=True, metavar="TOOL")
    for name in TOOLS:
        method = getattr(Tools, name)
        command = commands.add_parser(
            name, help=inspect.getdoc(method).split("\n")[0], description=inspect.getdoc(method)
        )
        for option in list(inspect.signature(method).parameters.values())[1:]:  # not self
            required = option.default is inspect.Parameter.empty
            kind = int if option.name == "year" else str
            command.add_argument(option.name if required else f"--{option.name}", type=kind)
    args = vars(parser.parse_args(argv))

    try:
        with open_tools(
            settings or load_settings(), embedder=embedder, make_http=make_http
        ) as tools:
            result = getattr(tools, args.pop("tool"))(**args)
    except (ConfigError, StoreError, ToolError, ValueError) as exc:
        parser.error(str(exc))
    out.write(f"{result.text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
