import io
import shutil
import time
from datetime import datetime

import pytest
from fakes import FakeEmbedder

from pitstop.config import Settings
from pitstop.evals.cli import main

CRV = "2022-honda-cr-v"
REAL = Settings()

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


@pytest.fixture
def settings(tmp_path, db_path) -> Settings:
    (tmp_path / "data").mkdir()
    shutil.copy(db_path, tmp_path / "data" / "pitstop.db")
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def evals_dir(tmp_path):
    gold = tmp_path / "evals" / "gold"
    gold.mkdir(parents=True)
    (gold / f"{CRV}.yaml").write_text(GOLD)
    return tmp_path / "evals"


def run(settings, evals_dir, *args) -> str:
    out = io.StringIO()
    code = main(
        ["--suite", "retrieval", *args],
        settings=settings,
        embedder=FakeEmbedder(),
        evals_dir=evals_dir,
        now=lambda: datetime(2026, 12, 11, 9, 5, 7),
        out=out,
    )
    assert code == 0
    return out.getvalue()


@pytest.mark.parametrize("args", [[], ["--vehicles", CRV]])
def test_prints_and_saves_the_scores(settings, evals_dir, args):
    text = run(settings, evals_dir, *args)

    folder = evals_dir / "runs" / "20261211-090507"
    assert "- Right page in the top 5: 1 of 1 (100%)" in text
    assert all(f"| {method} | 1 |" in text for method in ("combined", "meaning", "words"))
    assert "- Embedding model: fake-model (4 dimensions, fake)" in text
    assert f"Saved in {folder}" in text
    assert text.startswith((folder / "summary.md").read_text())
    assert len((folder / "results.jsonl").read_text().splitlines()) == 2 * 3


def test_the_first_baseline_is_saved_only_when_asked(settings, evals_dir):
    baseline = evals_dir / "baselines" / f"{CRV}.json"

    assert f"{CRV} has no baseline yet. Save one with --save-baseline." in run(settings, evals_dir)
    assert not baseline.exists()

    shutil.rmtree(evals_dir / "runs")
    text = run(settings, evals_dir, "--save-baseline")
    assert f"New baseline: {baseline}" in text
    assert "Compared with the baseline" not in text
    assert baseline.exists()


def test_later_runs_are_compared_with_the_baseline(settings, evals_dir):
    run(settings, evals_dir, "--save-baseline")
    baseline = evals_dir / "baselines" / f"{CRV}.json"
    saved = baseline.read_text()
    shutil.rmtree(evals_dir / "runs")

    text = run(settings, evals_dir)

    assert f"## Compared with the baseline: {CRV}" in text
    assert "Changed since: nothing." in text
    assert "- Dropped out of the top 5: none" in text
    assert baseline.read_text() == saved


def test_a_damaged_baseline_stops_the_run(settings, evals_dir, capsys):
    (evals_dir / "baselines").mkdir()
    (evals_dir / "baselines" / f"{CRV}.json").write_text("{}")

    assert "isn't a usable baseline" in fails(settings, evals_dir, capsys)


def fails(settings, evals_dir, capsys, *args) -> str:
    with pytest.raises(SystemExit) as exit_info:
        run(settings, evals_dir, *args)
    assert exit_info.value.code == 2
    assert not (evals_dir / "runs").exists()
    return capsys.readouterr().err


def test_questions_that_do_not_match_the_database_stop_the_run(settings, evals_dir, capsys):
    path = evals_dir / "gold" / f"{CRV}.yaml"
    path.write_text(GOLD.replace("[640]", "[594]"))

    assert "crv-001: page 594 has none of its answer_text" in fails(settings, evals_dir, capsys)


def test_missing_questions_or_database_are_explained(settings, evals_dir, tmp_path, capsys):
    assert "1999-nope.yaml not found" in fails(
        settings, evals_dir, capsys, "--vehicles", "1999-nope"
    )
    no_db = Settings(data_dir=tmp_path / "empty")
    assert "pitstop-ingest build" in fails(no_db, evals_dir, capsys)
    (evals_dir / "gold" / f"{CRV}.yaml").unlink()
    assert "no questions found" in fails(settings, evals_dir, capsys)


# --- M3's done-when check, on the real questions and database --------------------------------


@pytest.mark.integration
@pytest.mark.skipif(not REAL.db_path.exists(), reason="run `pitstop-ingest build` first")
def test_the_real_suite_runs_in_under_a_minute(tmp_path):
    shutil.copytree(REAL.vehicles_file.parent / "evals" / "gold", tmp_path / "gold")
    out = io.StringIO()
    start = time.perf_counter()

    assert main(["--suite", "retrieval"], settings=REAL, evals_dir=tmp_path, out=out) == 0

    assert time.perf_counter() - start < 60
    text = out.getvalue()
    assert "Right page in the top 5" in text and "MRR" in text
    assert "- Results from another car: 0." in text
