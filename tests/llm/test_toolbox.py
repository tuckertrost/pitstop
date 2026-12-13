import json

import pytest

from pitstop.core.tools import ToolError, ToolResult
from pitstop.llm.toolbox import Toolbox

CRV = "2022-honda-cr-v"


class RecordingTools:
    """Stands in for `Tools`, with the same methods, and records how they were called."""

    def __init__(self) -> None:
        self.calls = []

    def search_manual(self, vehicle_id, question):
        return self._record(vehicle_id, question)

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
    return Toolbox(tools, CRV)


def test_the_tools_are_described_for_the_model(toolbox):
    described = {schema["function"]["name"]: schema["function"] for schema in toolbox.schemas}

    assert list(described) == [
        "search_manual",
        "get_figure",
        "get_recalls",
        "get_known_issues",
        "get_specs",
        "lookup_trouble_code",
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
        assert "vehicle_id" not in schema["function"]["parameters"]["properties"]


@pytest.mark.parametrize(
    ("name", "arguments", "called"),
    [
        ("search_manual", {"question": "oil"}, (CRV, "oil")),
        ("search_manual", {"question": "oil", "vehicle_id": "2021-toyota-rav4"}, (CRV, "oil")),
        ("search_manual", {"question": 12}, (CRV, "12")),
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
    assert toolbox.run(name, json.dumps(arguments)).text == "found"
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
