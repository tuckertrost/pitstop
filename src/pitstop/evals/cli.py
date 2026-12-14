"""`pitstop-eval`: scores Pitstop on questions whose answers are known.

    uv run pitstop-eval --suite retrieval
    uv run pitstop-eval --suite retrieval --save-baseline
    uv run pitstop-eval --suite retrieval --questions practice
    uv run pitstop-eval --suite answers --questions practice

The retrieval suite searches for every question in a set and reports how often the right page
and passage come back near the top. It needs no language model. It leaves out questions about
recalls, specs and trouble codes, which search can't answer. Each run is saved in
`evals/runs/{time}/`, and compared with that set's baseline, if there is one. `--save-baseline`
makes this run the new baseline.

The answers suite has the model in LLM_MODEL write an answer to every question, and the one in
JUDGE_MODEL judge them all. That takes about a minute and a half per question on a laptop. `--only`
runs a few of them. The answers are saved as they're written, so `--answers-from` can judge an
earlier run's answers again, or finish a run that stopped while judging.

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
import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

from pitstop.config import PROJECT_ROOT, Settings, load_settings
from pitstop.core.embedding import Embedder, FastEmbedder
from pitstop.core.models import Vehicle
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError
from pitstop.evals.answer_report import DECLINE_TARGET, Scored, format_answers, write_answers
from pitstop.evals.answers import SavedAnswer, answer_all, load_answers
from pitstop.evals.baseline import (
    compare,
    load_baseline,
    make_baseline,
    save_baseline,
)
from pitstop.evals.gold import GoldError, GoldQuestion, check_gold, load_gold
from pitstop.evals.judge import Judge, Judgment
from pitstop.evals.report import TARGET, format_summary, write_run
from pitstop.evals.retrieval import DEPTH, METHODS, run_retrieval
from pitstop.llm.agent import PROMPTS
from pitstop.llm.client import ChatModel, ModelError, OpenAIChat
from pitstop.llm.toolbox import Toolbox
from pitstop.tool_cli import open_tools

CODE = PROJECT_ROOT / "src"
ANSWERS, WRITTEN_BY = "answers.jsonl", "written_by.json"  # in a run's folder


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    model: ChatModel | None = None,
    judge: ChatModel | None = None,
    evals_dir: Path = PROJECT_ROOT / "evals",
    now: Callable[[], datetime] = datetime.now,
    out: TextIO | None = None,
) -> int:
    """Entry point for `pitstop-eval`. Returns the exit code."""
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="pitstop-eval", description=__doc__.split("\n")[0])
    parser.add_argument("--suite", choices=["retrieval", "answers"], required=True)
    parser.add_argument(
        "--questions", choices=["gold", "practice"], default="gold", help="which set (default gold)"
    )
    parser.add_argument(
        "--vehicles", default="all", help="'all' with questions (default), or comma-separated IDs"
    )
    parser.add_argument(
        "--save-baseline", action="store_true", help="retrieval: compare later runs with this one"
    )
    parser.add_argument("--only", help="answers: just these questions, as comma-separated IDs")
    parser.add_argument(
        "--answers-from", type=Path, metavar="FOLDER", help="answers: judge this earlier run's"
    )
    args = parser.parse_args(argv)
    if args.suite == "answers" and args.save_baseline:
        parser.error("--save-baseline is only for --suite retrieval")
    if args.suite == "retrieval" and (args.only or args.answers_from):
        parser.error("--only and --answers-from are only for --suite answers")

    try:
        settings = settings or load_settings()
        embedder = embedder or FastEmbedder(settings.embed_model, settings.data_dir / "models")
        paths = _question_files(evals_dir / args.questions, args.vehicles)
        if args.suite == "answers":
            _answers(args, settings, embedder, model, judge, paths, evals_dir, now(), out)
        else:
            _retrieval(args, settings, embedder, paths, evals_dir, now, out)
    except (
        ModelError,
        OSError,
        StoreError,
        ValueError,
    ) as exc:  # ValueError: bad settings, questions
        parser.error(str(exc))
    return 0


def _retrieval(
    args: argparse.Namespace,
    settings: Settings,
    embedder: Embedder,
    paths: Sequence[Path],
    evals_dir: Path,
    now: Callable[[], datetime],
    out: TextIO,
) -> None:
    """Search for every question, and compare the scores with the baselines."""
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
        _check(questions, store)
        searched = [question for question in questions if not question.needs_data]
        runs = [run_retrieval(store, embedder, searched, method) for method in METHODS]

    main_run = runs[0]  # combined: the search the apps use
    comparisons = [compare(baseline, main_run) for baseline in earlier]
    started = now()
    details = _details(args, settings, embedder, paths, started) | {
        "Results checked per question": str(DEPTH)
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


def _answers(
    args: argparse.Namespace,
    settings: Settings,
    embedder: Embedder,
    model: ChatModel | None,
    judge_model: ChatModel | None,
    paths: Sequence[Path],
    evals_dir: Path,
    started: datetime,
    out: TextIO,
) -> None:
    """Have every question answered, then every answer judged."""
    questions = _chosen([q for path in paths for q in load_gold(path)], args.only)
    instructions = evals_dir / "judge.md"
    # Both are set up before the first answer, so a missing setting shows now, not in an hour.
    judge = Judge(judge_model or OpenAIChat.judge_from_settings(settings), instructions)
    details = _details(args, settings, embedder, paths, started)
    if args.answers_from:
        answers = load_answers(args.answers_from / ANSWERS, questions)
        details["Answers from"] = str(args.answers_from)
        written_by = json.loads((args.answers_from / WRITTEN_BY).read_text(encoding="utf-8"))
    else:
        model = model or OpenAIChat.from_settings(settings)
        written_by = {
            "Answers written": details["Run"],
            "Answer model": f"{settings.llm_model}, thinking: {settings.llm_reasoning}",
            "Answer prompts": _fingerprint(*sorted(PROMPTS.glob("*.md"))),
            "Answer code": details["Code"],
        }
    details |= written_by
    details["Judge"] = f"{settings.judge_model}, instructions {_fingerprint(instructions)}"

    with SqliteStore.open(settings.db_path) as store:
        _check(questions, store)
        vehicles = {vehicle.vehicle_id: vehicle for vehicle in store.list_vehicles()}
    folder = _new_folder(evals_dir / "runs", f"{started:%Y%m%d-%H%M%S}")
    folder.mkdir(parents=True)
    (folder / WRITTEN_BY).write_text(json.dumps(written_by, indent=2) + "\n", encoding="utf-8")
    if args.answers_from:
        shutil.copy(args.answers_from / ANSWERS, folder / ANSWERS)
    else:
        used: dict[str, Vehicle] = {q.vehicle_id: vehicles[q.vehicle_id] for q in questions}
        show = _progress(out, "Answered", len(questions))
        with open_tools(settings, embedder=embedder) as tools:
            toolboxes = {name: (vehicle, Toolbox(tools, vehicle)) for name, vehicle in used.items()}
            answers = answer_all(model, toolboxes, questions, folder / ANSWERS, on_answer=show)

    out.write(f"Answers saved in {folder}\n")
    results = []
    show = _progress(out, "Judged", len(questions))
    for question, answer in zip(questions, answers, strict=True):
        try:
            judgment = judge.judge(question, answer, vehicles[question.vehicle_id])
        except ModelError as exc:
            if not results:
                raise  # something is wrong with the setup
            judgment = Judgment(error=str(exc))
        results.append(Scored(question, answer, judgment))
        show(answer)
    target = DECLINE_TARGET if args.questions == "gold" else None
    write_answers(folder, results, details, target=target)
    out.write("\n" + format_answers(results, details, target=target))
    out.write(f"\nSaved in {folder}\n")


def _chosen(questions: Sequence[GoldQuestion], only: str | None) -> list[GoldQuestion]:
    """The questions asked for with --only, or all of them."""
    if only is None:
        return list(questions)
    ids = {name.strip() for name in only.split(",") if name.strip()}
    if unknown := sorted(ids - {question.id for question in questions}):
        raise GoldError(f"--only has no such question: {', '.join(unknown)}")
    if not ids:
        raise GoldError("--only has no question ID in it")
    return [question for question in questions if question.id in ids]


def _progress(out: TextIO, what: str, total: int) -> Callable[[SavedAnswer], None]:
    """Shows how far a long run is, one line per question."""
    numbers = itertools.count(1)

    def show(answer: SavedAnswer) -> None:
        out.write(f"{what} {next(numbers)} of {total}: {answer.id}\n")
        out.flush()

    return show


def _check(questions: Sequence[GoldQuestion], store: SqliteStore) -> None:
    if problems := check_gold(questions, store):
        raise GoldError("the questions don't match the database:\n" + "\n".join(problems))


def _details(
    args: argparse.Namespace,
    settings: Settings,
    embedder: Embedder,
    paths: Sequence[Path],
    started: datetime,
) -> dict[str, str]:
    """What a run was made with, to tell whether two of them compare."""
    return {
        "Run": f"{started:%Y-%m-%d %H:%M:%S}",
        "Question set": args.questions,
        "Vehicles": ", ".join(path.stem for path in paths),
        "Embedding model": embedder.info.describe(),
        "Database": _fingerprint(settings.db_path),
        "Questions": _fingerprint(*paths),
        "Code": _fingerprint(*sorted(CODE.rglob("*.py")), PROJECT_ROOT / "uv.lock"),
        "Commit": _commit(),
    }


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
