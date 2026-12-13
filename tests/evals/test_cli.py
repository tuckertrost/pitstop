import io
import json
import shutil
import time
from dataclasses import replace
from datetime import datetime

import pytest
from conftest import TROUBLE_CODES
from fakes import FakeEmbedder

from pitstop.config import Settings
from pitstop.core.sqlite_store import SqliteStore
from pitstop.evals.cli import main

CRV = "2022-honda-cr-v"
RAV4 = "2021-toyota-rav4"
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


# Ranked differently by each search, in the small test database.
SENSOR = f"""
- id: crv-001
  vehicle_id: {CRV}
  type: fact
  question: Which battery is in the remote, and which tire or fuse?
  expected_pages: [606]
  answer_text: ["CR2032"]
  key_facts: [CR2032]
"""
RAV4_GOLD = f"""
- id: rav4-001
  vehicle_id: {RAV4}
  type: fact
  question: What tire pressure?
  expected_pages: [10]
  answer_text: ["tire pressure"]
  key_facts: [Cold]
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

    text = run(settings, evals_dir, "--save-baseline")
    assert f"New baseline: {baseline}" in text
    assert "Compared with the baseline" not in text
    assert baseline.exists()


def test_later_runs_are_compared_with_the_baseline(settings, evals_dir):
    run(settings, evals_dir, "--save-baseline")
    baseline = evals_dir / "baselines" / f"{CRV}.json"
    saved = baseline.read_text()

    text = run(settings, evals_dir)

    assert f"## Compared with the baseline: {CRV}" in text
    assert "Changed since: nothing." in text
    assert "- Dropped out of the top 5: none" in text
    assert baseline.read_text() == saved


def test_the_baseline_is_about_the_search_the_apps_use(settings, evals_dir):
    gold = evals_dir / "gold" / f"{CRV}.yaml"
    gold.write_text(SENSOR)

    run(settings, evals_dir, "--save-baseline")

    results = evals_dir / "runs" / "20261211-090507" / "results.jsonl"
    ranks = {r["method"]: r["page_rank"] for r in map(json.loads, results.read_text().splitlines())}
    baseline = json.loads((evals_dir / "baselines" / f"{CRV}.json").read_text())
    assert ranks["combined"] != ranks["meaning"], "or this test can't tell them apart"
    assert baseline["questions"]["crv-001"]["page_rank"] == ranks["combined"]


def test_saving_again_replaces_the_baseline(settings, evals_dir):
    run(settings, evals_dir, "--save-baseline")
    gold = evals_dir / "gold" / f"{CRV}.yaml"
    gold.write_text(SENSOR)

    assert "Not compared (added, changed or removed): crv-001" in run(
        settings, evals_dir, "--save-baseline"
    )
    assert "Not compared" not in run(settings, evals_dir)


def test_any_change_to_the_code_is_noticed(settings, evals_dir, tmp_path, monkeypatch):
    """Also when it isn't committed, which is how search is usually tuned."""
    code = tmp_path / "src"
    code.mkdir()
    (code / "search.py").write_text("K = 60")
    monkeypatch.setattr("pitstop.evals.cli.CODE", code)
    run(settings, evals_dir, "--save-baseline")
    (code / "search.py").write_text("K = 10")

    assert "Changed since: code." in run(settings, evals_dir)


def test_two_vehicles(settings, evals_dir):
    (evals_dir / "gold" / f"{RAV4}.yaml").write_text(RAV4_GOLD)

    text = run(settings, evals_dir, "--save-baseline")
    assert "3 questions: 2 scored, 1 to decline" in text

    both = run(settings, evals_dir, "--vehicles", f"{CRV}, {RAV4},{CRV},")
    assert "3 questions: 2 scored, 1 to decline" in both
    assert all(f"## Compared with the baseline: {car}" in both for car in (CRV, RAV4))

    # Leaving out the other car isn't a change to this one.
    one = run(settings, evals_dir, "--vehicles", RAV4)
    assert "1 questions: 1 scored" in one
    assert "Changed since: nothing." in one
    assert CRV not in one


def test_practice_questions_have_their_own_baseline(settings, evals_dir):
    practice = evals_dir / "practice" / f"{CRV}.yaml"
    practice.parent.mkdir()
    practice.write_text(SENSOR)
    run(settings, evals_dir, "--save-baseline")
    gold_baseline = evals_dir / "baselines" / f"{CRV}.json"
    saved = gold_baseline.read_text()

    hint = "Save one with --questions practice --save-baseline."
    assert hint in run(settings, evals_dir, "--questions", "practice")
    first = run(settings, evals_dir, "--questions", "practice", "--save-baseline")
    again = run(settings, evals_dir, "--questions", "practice")

    assert "1 questions: 1 scored" in first
    assert "- Question set: practice" in first
    assert "Target" not in first
    assert all("Target" not in f.read_text() for f in evals_dir.glob("runs/*-[23]/summary.md"))
    assert "Compared with the baseline" not in first
    assert "Compared with the baseline" in again and "Not compared" not in again
    assert gold_baseline.read_text() == saved


def test_a_path_is_not_a_vehicle_id(settings, evals_dir, capsys):
    """It could save practice scores over the gold baseline."""
    practice = evals_dir / "practice" / f"{CRV}.yaml"
    practice.parent.mkdir()
    practice.write_text(SENSOR)

    with pytest.raises(SystemExit):
        run(settings, evals_dir, "--vehicles", f"../practice/{CRV}", "--save-baseline")

    assert f"takes vehicle IDs, not paths: ../practice/{CRV}" in capsys.readouterr().err
    assert not (evals_dir / "baselines").exists()


def test_runs_in_the_same_second_are_both_kept(settings, evals_dir):
    for _ in range(3):
        run(settings, evals_dir)

    names = sorted(folder.name for folder in (evals_dir / "runs").iterdir())
    assert names == ["20261211-090507", "20261211-090507-2", "20261211-090507-3"]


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
    path.write_text(GOLD + SENSOR.replace("crv-001", "crv-003").replace("[606]", "[594]"))

    assert "crv-003: page 594 has none of its answer_text" in fails(settings, evals_dir, capsys)


CODE = f"""
- id: crv-038
  vehicle_id: {CRV}
  type: trouble_code
  question: What does P0420 mean?
  expected_records: [P0420]
  key_facts: [Worn converter]
"""


def test_questions_the_manual_cannot_answer_are_not_searched(settings, evals_dir, capsys):
    """Search only looks in the manual, so it isn't scored on recalls, specs and codes."""
    gold = evals_dir / "gold" / f"{CRV}.yaml"
    gold.write_text(GOLD + CODE)
    assert "no trouble codes" in fails(settings, evals_dir, capsys)  # it's still checked
    with SqliteStore.build(settings.db_path, FakeEmbedder().info) as store:
        store.replace_trouble_codes(TROUBLE_CODES)

    run(settings, evals_dir)

    saved = evals_dir / "runs" / "20261211-090507" / "results.jsonl"
    assert "crv-001" in saved.read_text()
    assert "crv-038" not in saved.read_text()


def test_nothing_to_score_is_explained(settings, evals_dir, capsys):
    decline = GOLD[GOLD.index("- id: crv-002") :]
    (evals_dir / "gold" / f"{CRV}.yaml").write_text(decline)

    assert "nothing to score" in fails(settings, evals_dir, capsys)
    (evals_dir / "gold" / f"{CRV}.yaml").write_text(CODE)
    assert "nothing to score" in fails(settings, evals_dir, capsys)
    assert "no vehicle ID" in fails(settings, evals_dir, capsys, "--vehicles", " ,")


def test_an_unknown_embedding_model_is_explained(settings, evals_dir, capsys):
    with pytest.raises(SystemExit):
        main(
            ["--suite", "retrieval"],
            settings=replace(settings, embed_model="nope"),
            evals_dir=evals_dir,
        )

    assert "nope" in capsys.readouterr().err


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
    assert "- Results from another car, in all searches: 0." in text
