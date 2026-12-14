import io
import json
import shutil
from datetime import datetime

import pytest
from fakes import FakeEmbedder, FakeModel, asks_for

from pitstop.config import PROJECT_ROOT, Settings
from pitstop.evals.cli import main
from pitstop.llm.client import ModelError, Reply

CRV = "2022-honda-cr-v"
GOLD = f"""
- id: crv-001
  vehicle_id: {CRV}
  type: fact
  question: Which fuse is the horn?
  expected_pages: [640]
  answer_text: ["Horn | 10 A"]
  key_facts: [Fuse 24]
- id: crv-002
  vehicle_id: {CRV}
  type: unanswerable
  question: What's the head bolt torque?
"""
SEARCH = asks_for(("search_manual", {"question": "horn fuse"}))
FUSE_24 = Reply("Fuse 24 (p. 640).")
NOT_THERE = Reply("Sorry, only a dealer knows.")
SAID = Reply('{"facts": [{"number": 1, "words": "Fuse 24", "verdict": "said"}], "declines": false}')
DECLINES = Reply('{"facts": [], "declines": true}')
SUPPORTED = Reply('{"claims": []}')


@pytest.fixture
def settings(tmp_path, db_path) -> Settings:
    (tmp_path / "data").mkdir()
    shutil.copy(db_path, tmp_path / "data" / "pitstop.db")
    return Settings(data_dir=tmp_path / "data", llm_model="writer", judge_model="grader")


@pytest.fixture
def evals_dir(tmp_path):
    for name in ("gold", "practice"):
        (tmp_path / "evals" / name).mkdir(parents=True)
        (tmp_path / "evals" / name / f"{CRV}.yaml").write_text(GOLD)
    shutil.copy(PROJECT_ROOT / "evals" / "judge.md", tmp_path / "evals" / "judge.md")
    return tmp_path / "evals"


@pytest.fixture
def run(settings, evals_dir):
    def run_suite(*args, model=None, judge=None, settings=settings, suite="answers"):
        out = io.StringIO()
        main(
            ["--suite", suite, *map(str, args)],
            settings=settings,
            embedder=FakeEmbedder(),
            model=model,
            judge=judge,
            evals_dir=evals_dir,
            now=lambda: datetime(2026, 12, 13, 9, 5, 7),
            out=out,
        )
        return out.getvalue()

    return run_suite


def writer() -> FakeModel:
    return FakeModel(SEARCH, FUSE_24, SEARCH, NOT_THERE)


def grader() -> FakeModel:
    return FakeModel(SAID, SUPPORTED, DECLINES, SUPPORTED)


def test_every_question_is_answered_and_then_judged(run, evals_dir):
    text = run(model=writer(), judge=grader())

    folder = evals_dir / "runs" / "20261213-090507"
    steps = ("Answered 1 of 2: crv-001", "Answered 2 of 2", "Judged 1 of 2: crv-001", "Judged 2")
    assert [text.index(step) for step in steps] == sorted(text.index(step) for step in steps)
    assert "- Right answers: 2 of 2 (100%)" in text
    assert "Target 90%: met." in text
    assert "- Answer model: writer, thinking: none" in text
    assert "- Answer prompts: " in text
    assert "- Judge: grader, instructions " in text
    assert (folder / "summary.md").read_text() in text
    for name in ("answers.jsonl", "results.jsonl"):
        assert len((folder / name).read_text().splitlines()) == 2


def test_the_goal_is_not_for_practice_questions(run):
    text = run("--questions", "practice", model=writer(), judge=grader())

    assert "- Question set: practice" in text
    assert "Target" not in text


def test_an_earlier_run_can_be_judged_again_without_the_answer_model(run, evals_dir, settings):
    run(model=writer(), judge=grader())
    first = evals_dir / "runs" / "20261213-090507"
    no_writer = Settings(data_dir=settings.data_dir, judge_model="stricter")
    claim = Reply('{"claims": [{"claim": "24", "source": "25", "verdict": "different"}]}')

    text = run(
        *("--answers-from", first),
        settings=no_writer,
        judge=FakeModel(SAID, claim, DECLINES, SUPPORTED),
    )

    again = evals_dir / "runs" / "20261213-090507-2"
    assert "- Right answers: 1 of 2 (50%)" in text
    assert "Answered" not in text
    assert "- Answer model: writer, thinking: none" in text  # the one that wrote them
    assert "- Judge: stricter" in text
    assert f"- Answers from: {first}" in text
    for name in ("answers.jsonl", "written_by.json"):
        assert (again / name).read_text() == (first / name).read_text()


def test_the_answers_are_kept_if_the_judge_fails(run, evals_dir, capsys):
    with pytest.raises(SystemExit):
        run(model=writer(), judge=FakeModel(ModelError("no judge")))

    assert "no judge" in capsys.readouterr().err
    folder = evals_dir / "runs" / "20261213-090507"
    assert len((folder / "answers.jsonl").read_text().splitlines()) == 2
    assert "Right answers: 2 of 2" in run("--answers-from", folder, judge=grader())


def test_one_failed_judgment_does_not_stop_the_run(run):
    judge = FakeModel(SAID, SUPPORTED, ModelError("It took too long."))

    out = run(model=writer(), judge=judge)

    assert "Right answers: 1 of 2" in out
    assert "**Not judged: crv-002 (It took too long.).**" in out


def test_only_some_questions(run):
    text = run(
        "--only",
        "crv-002, ",
        model=FakeModel(SEARCH, NOT_THERE),
        judge=FakeModel(DECLINES, SUPPORTED),
    )

    assert "1 questions: 0 to answer, 1 to decline." in text


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        (["--only", "crv-009,crv-001"], "no such question: crv-009"),
        (["--only", " ,"], "no question ID"),
        (["--save-baseline"], "only for --suite retrieval"),
        (["--answers-from", "nowhere"], "nowhere"),
    ],
)
def test_options_that_cannot_be_used(run, capsys, args, problem):
    with pytest.raises(SystemExit):
        run(*args, model=writer(), judge=grader())

    assert problem in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--only", "--answers-from"])
def test_options_for_answers_are_refused_for_retrieval(run, capsys, option):
    with pytest.raises(SystemExit):
        run(option, "x", suite="retrieval")

    assert "only for --suite answers" in capsys.readouterr().err


@pytest.mark.parametrize(("missing", "name"), [("judge_model", "JUDGE"), ("llm_model", "LLM")])
def test_a_missing_model_stops_the_run_before_any_answer(
    run, evals_dir, settings, capsys, missing, name
):
    chosen = {"llm_model": "a", "judge_model": "b"} | {missing: None}

    with pytest.raises(SystemExit):
        run(settings=Settings(data_dir=settings.data_dir, **chosen))

    assert f"{name}_MODEL is not set" in capsys.readouterr().err
    assert not (evals_dir / "runs").exists()


def test_the_files_say_what_wrote_the_answers(run, evals_dir):
    run(model=writer(), judge=grader())

    saved = json.loads((evals_dir / "runs" / "20261213-090507" / "written_by.json").read_text())
    assert list(saved) == ["Answers written", "Answer model", "Answer prompts", "Answer code"]
