"""`pitstop-eval`: scores Pitstop on questions whose answers are known.

    uv run pitstop-eval --suite retrieval

The retrieval suite searches for every question in `evals/gold/` and reports how often the
right page and passage come back near the top. It needs no language model. Each run is saved
in `evals/runs/{time}/`. Build the database first with `pitstop-ingest build`.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

from pitstop.config import PROJECT_ROOT, ConfigError, Settings, load_settings
from pitstop.core.embedding import Embedder, FastEmbedder
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError
from pitstop.evals.gold import GoldError, check_gold, load_gold
from pitstop.evals.report import format_summary, write_run
from pitstop.evals.retrieval import DEPTH, METHODS, run_retrieval


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    evals_dir: Path = PROJECT_ROOT / "evals",
    now: Callable[[], datetime] = datetime.now,
    out: TextIO | None = None,
) -> int:
    """Entry point for `pitstop-eval`. Returns the exit code."""
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="pitstop-eval", description=__doc__.split("\n")[0])
    parser.add_argument("--suite", choices=["retrieval"], required=True)
    parser.add_argument(
        "--vehicles", default="all", help="'all' with questions (default), or comma-separated IDs"
    )
    args = parser.parse_args(argv)

    try:
        settings = settings or load_settings()
        embedder = embedder or FastEmbedder(settings.embed_model, settings.data_dir / "models")
        paths = _gold_files(evals_dir / "gold", args.vehicles)
        questions = [question for path in paths for question in load_gold(path)]
        with SqliteStore.open(settings.db_path) as store:
            if problems := check_gold(questions, store):
                raise GoldError("the questions don't match the database:\n" + "\n".join(problems))
            runs = [run_retrieval(store, embedder, questions, method) for method in METHODS]
    except (ConfigError, GoldError, StoreError) as exc:
        parser.error(str(exc))

    started = now()
    details = {
        "Run": f"{started:%Y-%m-%d %H:%M:%S}",
        "Vehicles": ", ".join(path.stem for path in paths),
        "Embedding model": embedder.info.describe(),
        "Results checked per question": str(DEPTH),
        "Database": _fingerprint(settings.db_path),
        "Questions": _fingerprint(*paths),
        "Code": _commit(),
    }
    summary, _ = write_run(evals_dir / "runs" / f"{started:%Y%m%d-%H%M%S}", runs, details)
    out.write(format_summary(runs, details))
    out.write(f"\nSaved in {summary.parent}\n")
    return 0


def _gold_files(folder: Path, vehicles: str) -> list[Path]:
    """The gold files of the vehicles asked for."""
    if vehicles.strip() == "all":
        paths = sorted(folder.glob("*.yaml"))
        if not paths:
            raise GoldError(f"no questions found in {folder}")
        return paths
    return [folder / f"{vehicle_id.strip()}.yaml" for vehicle_id in vehicles.split(",")]


def _fingerprint(*paths: Path) -> str:
    """A short code that changes whenever the files do, to tell whether two runs compare."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _commit() -> str:
    """The Git commit of this code, noting uncommitted changes to it."""

    def git(*args: str) -> str:
        command = ["git", "-C", str(PROJECT_ROOT), *args]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    try:
        changed = git("status", "--porcelain", "--", "src")
        return git("rev-parse", "--short", "HEAD") + (" with uncommitted changes" * bool(changed))
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
