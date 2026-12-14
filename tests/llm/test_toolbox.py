import json

import pytest

from pitstop.core.models import Vehicle
from pitstop.core.tools import ToolError, ToolResult
from pitstop.llm.toolbox import Toolbox

CRV = "2022-honda-cr-v"
CAR = Vehicle(CRV, 2022, "Honda", "CR-V")


class RecordingTools:
    """Stands in for `Tools`, with the same methods, and records how they were called."""

    def __init__(self) -> None:
        self.calls = []

    def search_manual(self, vehicle_id, question, owners_words=None):
        return self._record(vehicle_id, question, owners_words)

    def get_recalls(self, vehicle_id):
        return self._record(vehicle_id)

    def get_known_issues(self, vehicle_id, problem=None):
        return self._record(vehicle_id, problem)

    def lookup_trouble_code(self, code):
        return self._record(code)

    def identify_vehicle(self):
        return self._record("a tool that isn't offered")

    def _record(self, *values):
        self.calls.append(values)
        return ToolResult("found")


@pytest.fixture
def tools():
    return RecordingTools()


@pytest.fixture
def toolbox(tools):
    return Toolbox(tools, CAR)


def test_the_tools_are_described_for_the_model(toolbox):
    described = {schema["function"]["name"]: schema["function"] for schema in toolbox.schemas}

    assert list(described) == [
        "search_manual",
        "get_figure",
        "get_recalls",
        "get_known_issues",
        "get_specs",
        "lookup_trouble_code",
        "another_car",
    ]
    assert described["search_manual"]["parameters"] == {
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": ["question"],
    }
    assert described["get_known_issues"]["parameters"]["required"] == []
    assert "problem" in described["get_known_issues"]["parameters"]["properties"]
    assert "Cite the pages" in described["search_manual"]["description"]


def test_the_model_is_never_asked_for_the_car(toolbox):
    for schema in toolbox.schemas:
        assert not {"vehicle_id", "owners_words"} & set(
            schema["function"]["parameters"]["properties"]
        )


@pytest.mark.parametrize(
    ("name", "arguments", "called"),
    [
        ("search_manual", {"question": "oil"}, (CRV, "oil", "Mine?")),
        (
            "search_manual",
            {"question": "oil", "vehicle_id": "2021-toyota-rav4", "owners_words": "x"},
            (CRV, "oil", "Mine?"),
        ),
        ("search_manual", {"question": 12}, (CRV, "12", "Mine?")),
        ("get_recalls", {}, (CRV,)),
        ("get_recalls", {"question": "Any recalls?"}, (CRV,)),
        ("get_known_issues", {}, (CRV, None)),
        ("get_known_issues", {"problem": ""}, (CRV, None)),
        ("get_known_issues", {"problem": None}, (CRV, None)),
        ("get_known_issues", {"problem": "noise"}, (CRV, "noise")),
        ("lookup_trouble_code", {"code": "P0500"}, ("P0500",)),
    ],
)
def test_a_tool_runs_for_the_chosen_car_only(toolbox, tools, name, arguments, called):
    assert toolbox.run(name, json.dumps(arguments), "Mine?").text == "found"
    assert tools.calls == [called]


def test_no_arguments_at_all_is_fine_where_none_are_needed(toolbox, tools):
    toolbox.run("get_recalls", "")

    assert tools.calls == [(CRV,)]


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("identify_vehicle", "{}", "no tool 'identify_vehicle'. The tools are: search_manual"),
        ("_vehicle", "{}", "no tool '_vehicle'"),
        ("search_manual", "{oops", "must be a JSON object"),
        ("search_manual", '["oil"]', "must be a JSON object"),
        ("search_manual", "{}", "search_manual needs 'question'"),
        ("search_manual", '{"query": "oil"}', "no argument 'query'. Its arguments: question"),
    ],
)
def test_a_wrong_call_is_explained_to_the_model(toolbox, tools, name, arguments, message):
    with pytest.raises(ToolError, match=message):
        toolbox.run(name, arguments)
    assert tools.calls == []


# --- another car ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "car",
    [
        "2021 Toyota RAV4",
        "2023 Honda CR-V",
        "2022 Honda CR-V Hybrid",
        "Honda Accord",
        "PHEV",
        "2022 HR-V",
        "CRV 2019",
    ],
)
def test_a_question_about_another_car_is_not_answered(toolbox, car):
    result = toolbox.run("another_car", json.dumps({"car": car}))

    assert "only about the 2022 Honda CR-V (gas version)" in result.text
    assert result.chunks == ()


@pytest.mark.parametrize(
    "car",
    [
        "2022 Honda CR-V",
        "2022 honda cr-v (gas, AWD, EX-L)",
        "2022 CR-V",
        "Honda CRV",
        "my cr v",
    ],
)
def test_another_version_of_the_same_car_is_not_another_car(toolbox, car):
    with pytest.raises(ToolError, match="That is the owner's car"):
        toolbox.run("another_car", json.dumps({"car": car}))


def test_for_a_hybrid_the_gas_version_is_no_different(tools):
    hybrid = Toolbox(tools, Vehicle("x", 2022, "Toyota", "Prius", power=("hybrid",)))

    with pytest.raises(ToolError, match="owner's car"):
        hybrid.run("another_car", '{"car": "2022 Toyota Prius Hybrid"}')
    assert hybrid.run("another_car", '{"car": "2022 Toyota Prius plug-in hybrid"}').text


@pytest.mark.parametrize(
    ("question", "car"),
    [
        ("How do I fold the seats in a 2023 CR-V?", "2023 CR-V"),
        ("what oil does my 2019 honda crv take", "2019 honda crv"),
        ("How much oil does my 2022 CR-V take?", ""),
        ("I bought this CR-V in 2023.", ""),
        ("How much oil does it take?", ""),
        ("Is it like the 2022 CR-V or the 2021 CR-V?", "2021 CR-V"),
        ("What about the 2019 CR-Vs?", "2019 CR-V"),
    ],
)
def test_this_model_in_another_year_is_noticed(toolbox, question, car):
    assert toolbox.names_another_year(question) == car
