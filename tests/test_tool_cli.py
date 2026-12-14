import io

import pytest
from conftest import CAR_DATA
from fakes import FakeEmbedder

from pitstop.config import Settings
from pitstop.core.models import Vehicle
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.tools import TOOLS
from pitstop.tool_cli import main

CRV = "2022-honda-cr-v"
DECODE_PATH = "/api/vehicles/DecodeVinValues/1M8GDM9A*KP"


@pytest.fixture
def run(tmp_path, fake_http):
    settings = Settings(data_dir=tmp_path)
    with SqliteStore.build(settings.db_path, FakeEmbedder().info) as store:
        car = Vehicle(CRV, 2022, "Honda", "CR-V")
        store.replace_vehicle(car, [], [], [], car_data=CAR_DATA)

    def run_tool(*args, routes=None):
        http, api = fake_http(routes or {})
        out = io.StringIO()
        code = main(
            args,
            settings=settings,
            embedder=FakeEmbedder(),
            make_http=lambda settings: http,
            out=out,
        )
        return code, out.getvalue(), api

    return run_tool


def test_a_tool_runs_and_prints_what_the_model_would_read(run):
    code, text, api = run("get_recalls", CRV)

    assert code == 0
    assert "[recall 23V858000]" in text
    assert api.requests == []


def test_optional_values_are_given_by_name(run):
    _, text, _ = run("identify_vehicle", "--year", "2022", "--make", "Honda", "--model", "CR-V")

    assert "vehicle_id: 2022-honda-cr-v" in text


def test_a_vins_serial_number_is_never_sent_or_saved(run, load_fixture, tmp_path, caplog):
    caplog.set_level("DEBUG")
    routes = {DECODE_PATH: load_fixture("vpic/decode_crv_partial.json")}

    _, text, api = run("identify_vehicle", "--vin", "1M8GDM9AXKP042788", routes=routes)

    assert "vehicle_id: 2022-honda-cr-v" in text
    assert len(api.requests) == 1
    saved = [path for path in (tmp_path / "raw").rglob("*") if path.is_file()]
    assert saved
    everything = [str(r.url) for r in api.requests] + [caplog.text, text]
    everything += [f"{path} {path.read_text()}" for path in saved]
    assert not any("042788" in part for part in everything)


def test_a_vin_service_that_is_down_is_explained(run, capsys):
    with pytest.raises(SystemExit):
        run("identify_vehicle", "--vin", "1M8GDM9AXKP042788")

    assert "Ask for the year, make and model instead" in capsys.readouterr().err


def test_a_wrong_call_is_explained(run, capsys):
    with pytest.raises(SystemExit):
        run("get_recalls", "2020-kia-soul")

    assert "There is no vehicle_id '2020-kia-soul'" in capsys.readouterr().err


@pytest.mark.parametrize("tool", TOOLS)
def test_every_tool_has_a_command(run, capsys, tool):
    with pytest.raises(SystemExit) as exit_info:
        run(tool, "--help")

    assert exit_info.value.code == 0
