"""`pitstop-eval`: scores Pitstop on questions whose answers are known.

    uv run pitstop-eval --suite retrieval
    uv run pitstop-eval --suite retrieval --save-baseline
    uv run pitstop-eval --suite retrieval --questions practice

The retrieval suite searches for every question in a set and reports how often the right page
and passage come back near the top. It needs no language model. It leaves out questions about
recalls, specs and trouble codes, which search can't answer. Each run is saved in
`evals/runs/{time}/`, and compared with that set's baseline, if there is one. `--save-baseline`
makes this run the new baseline.

There are two sets of questions. The gold set (`evals/gold/`, baselines in `evals/baselines/`) is
the real test: run it only to score a finished change, or search ends up fitted to those
questions. Try out changes on the practice set (`evals/practice/`, baselines in
`evals/baselines/practice/`), as often as you like.

Build the database first with `pitstop-ingest build`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

from pitstop.config import PROJECT_ROOT, Settings, load_settings
from pitstop.core.embedding import Embedder, FastEmbedder
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError
from pitstop.evals.baseline import (
    compare,
    load_baseline,
    make_baseline,
    save_baseline,
)
from pitstop.evals.gold import GoldError, check_gold, load_gold
from pitstop.evals.report import TARGET, format_summary, write_run
from pitstop.evals.retrieval import DEPTH, METHODS, run_retrieval

CODE = PROJECT_ROOT / "src"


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
        "--questions", choices=["gold", "practice"], default="gold", help="which set (default gold)"
    )
    parser.add_argument(
        "--vehicles", default="all", help="'all' with questions (default), or comma-separated IDs"
    )
    parser.add_argument(
        "--save-baseline", action="store_true", help="compare later runs with this one"
    )
    args = parser.parse_args(argv)

    try:
        settings = settings or load_settings()
        embedder = embedder or FastEmbedder(settings.embed_model, settings.data_dir / "models")
        paths = _question_files(evals_dir / args.questions, args.vehicles)
        questions = [question for path in paths for question in load_gold(path)]
        if all(question.must_decline or question.needs_data for question in questions):
            raise GoldError("no question is answered by the manual, so there's nothing to score")
        # The goal is for gold questions. Search does better on the practice ones.
        is_gold = args.questions == "gold"
        target = TARGET if is_gold else None
        saved = evals_dir / "baselines" / ("" if is_gold else args.questions)
        baselines = {path.stem: saved / f"{path.stem}.json" for path in paths}
        earlier = [b for path in baselines.values() if (b := load_baseline(path))]
        with SqliteStore.open(settings.db_path) as store:
            if problems := check_gold(questions, store):
                raise GoldError("the questions don't match the database:\n" + "\n".join(problems))
            searched = [question for question in questions if not question.needs_data]
            runs = [run_retrieval(store, embedder, searched, method) for method in METHODS]
    except (StoreError, ValueError) as exc:  # bad settings, questions and baselines: ValueError
        parser.error(str(exc))

    main_run = runs[0]  # combined: the search the apps use
    comparisons = [compare(baseline, main_run) for baseline in earlier]
    started = now()
    details = {
        "Run": f"{started:%Y-%m-%d %H:%M:%S}",
        "Question set": args.questions,
        "Vehicles": ", ".join(path.stem for path in paths),
        "Embedding model": embedder.info.describe(),
        "Results checked per question": str(DEPTH),
        "Database": _fingerprint(settings.db_path),
        "Questions": _fingerprint(*paths),
        "Code": _fingerprint(*sorted(CODE.rglob("*.py")), PROJECT_ROOT / "uv.lock"),
        "Commit": _commit(),
    }
    folder = _new_folder(evals_dir / "runs", f"{started:%Y%m%d-%H%M%S}")
    write_run(folder, runs, details, comparisons, target=target)
    out.write(format_summary(runs, details, comparisons, target=target))
    out.write(f"\nSaved in {folder}\n")
    for vehicle_id, path in baselines.items():
        if args.save_baseline:
            save_baseline(path, make_baseline(vehicle_id, main_run, details))
            out.write(f"New baseline: {path}\n")
        elif not path.exists():
            option = (
                "--save-baseline" if is_gold else f"--questions {args.questions} --save-baseline"
            )
            out.write(f"{vehicle_id} has no baseline yet. Save one with {option}.\n")
    return 0


def _question_files(folder: Path, vehicles: str) -> list[Path]:
    """The question files of the vehicles asked for."""
    if vehicles.strip() == "all":
        paths = sorted(folder.glob("*.yaml"))
        if not paths:
            raise GoldError(f"no questions found in {folder}")
        return paths
    ids = dict.fromkeys(vehicle_id.strip() for vehicle_id in vehicles.split(","))  # no repeats
    ids.pop("", None)
    if not ids:
        raise GoldError("--vehicles has no vehicle ID in it")
    if paths := [vehicle_id for vehicle_id in ids if Path(vehicle_id).name != vehicle_id]:
        # "../practice/x" would save one set's scores over the other's baseline.
        raise GoldError(f"--vehicles takes vehicle IDs, not paths: {', '.join(paths)}")
    return [folder / f"{vehicle_id}.yaml" for vehicle_id in ids]


def _new_folder(parent: Path, name: str) -> Path:
    """A folder that doesn't exist yet, for two runs in the same second: name, name-2, ..."""
    names = itertools.chain([name], (f"{name}-{n}" for n in itertools.count(2)))
    return next(folder for n in names if not (folder := parent / n).exists())


def _fingerprint(*paths: Path) -> str:
    """A short code that changes whenever the files do, to tell whether two runs compare."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        if path.exists():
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
