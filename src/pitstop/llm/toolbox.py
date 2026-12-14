"""Offers the tools of `pitstop.core.tools` to a model, for one car.

The car is chosen before the chat starts. The model isn't told the tools need a `vehicle_id`: it's
filled in here. So the model can't misspell it, and can't look in another car's manual.

There's one tool more, `another_car`, for a question about a car that isn't this one. A small model
picks the right tool more reliably than it follows a rule about which questions to refuse.
"""

from __future__ import annotations

import inspect
import json
import re
from types import NoneType
from typing import Any, get_args, get_type_hints

from pitstop.core.models import Vehicle
from pitstop.core.tools import TOOLS, ToolError, ToolResult, Tools

FILLED_IN = ("self", "vehicle_id", "owners_words")  # not for the model to choose
# The car is already chosen, so the tools that find one aren't offered.
OFFERED = tuple(n for n in TOOLS if n not in ("list_supported_vehicles", "identify_vehicle"))
ANOTHER_CAR = "another_car"
OTHER_POWER = re.compile(r"hybrid|plug-?in|electric|diesel|hydrogen|\b[ph]?ev\b")
JSON_TYPES = {str: "string", int: "integer"}


class Toolbox:
    """The tools, for one car."""

    def __init__(self, tools: Tools, vehicle: Vehicle) -> None:
        self._tools = tools
        self._vehicle = vehicle
        # "CR-V" as people write it: "crv", "CR V", "CR-Vs".
        parts = re.findall(r"\w+", vehicle.model)
        self._model = r"[\W_]*".join(re.escape(part) for part in parts)
        self._car = f"{vehicle.name} ({' and '.join(vehicle.power)} version)"
        self.schemas = [*(_schema(name) for name in OFFERED), _another_car_schema(self._car)]

    def run(self, name: str, arguments: str, owners_words: str = "") -> ToolResult:
        """Run a tool as the model asked. Raises ToolError, with a message for the model.

        `owners_words` is the owner's question, for the manual to be searched for that too.
        """
        if name == ANOTHER_CAR:
            return self._another_car(arguments)
        if name not in OFFERED:
            raise ToolError(f"There is no tool {name!r}. The tools are: {', '.join(OFFERED)}.")
        given = _read(name, arguments)
        method = getattr(self._tools, name)
        filled_in = {"vehicle_id": self._vehicle.vehicle_id, "owners_words": owners_words}
        given |= {
            key: filled_in[key] for key in inspect.signature(method).parameters if key in filled_in
        }
        return method(**given)

    def names_another_year(self, question: str) -> str:
        """This model in another year, such as "2019 CR-V", if the question names one, else "".

        The model often misses these: the rest of the question fits this car so well.
        """
        make = re.escape(self._vehicle.make)
        named = re.findall(
            rf"\b((?:19|20)\d\d\s+(?:{make}\s+)?{self._model})s?\b", question, re.IGNORECASE
        )
        return next((car for car in named if not car.startswith(str(self._vehicle.year))), "")

    def _another_car(self, arguments: str) -> ToolResult:
        vehicle = self._vehicle
        asked = arguments.casefold()
        # The model often leaves out the make or the year. Only another year makes it another car.
        same = re.search(rf"\b{self._model}s?\b", asked, re.IGNORECASE) and all(
            int(year) == vehicle.year for year in re.findall(r"\b(?:19|20)\d\d\b", asked)
        )
        for power in vehicle.power:
            asked = asked.replace(power.casefold(), "")
        if same and not OTHER_POWER.search(asked):
            raise ToolError(
                f"That is the owner's car: the {self._car}, with any engine, drive type or trim. "
                "Use another tool to answer."
            )
        return ToolResult(
            f"There is nothing here about that car, only about the {self._car}. So the answer is "
            "that you can't look up the other car here. Don't give this car's answer instead, and "
            "don't say whether the other car exists. But if the question is about the owner's "
            "car, and the other one is only mentioned, use another tool to answer it."
        )


def _another_car_schema(car: str) -> dict[str, Any]:
    description = (
        f"Use this when the question is about a car other than the {car}: another make or model, "
        "another model year, or a hybrid, plug-in or electric version."
    )
    which = {"type": "string", "description": "the car the question is about"}
    return {
        "type": "function",
        "function": {
            "name": ANOTHER_CAR,
            "description": description,
            "parameters": {"type": "object", "properties": {"car": which}, "required": ["car"]},
        },
    }


def _options(name: str) -> dict[str, tuple[type, bool]]:
    """What the model can fill in: each option's type, and whether it's required."""
    method = getattr(Tools, name)
    hints = get_type_hints(method)
    return {
        option.name: (
            next(t for t in get_args(hints[option.name]) or (hints[option.name],) if t != NoneType),
            option.default is inspect.Parameter.empty,
        )
        for option in inspect.signature(method).parameters.values()
        if option.name not in FILLED_IN
    }


def _schema(name: str) -> dict[str, Any]:
    """Describes a tool the way models expect it. Its docstring tells the model how to use it."""
    options = _options(name)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": inspect.getdoc(getattr(Tools, name)),
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": JSON_TYPES[kind]} for key, (kind, _) in options.items()
                },
                "required": [key for key, (_, required) in options.items() if required],
            },
        },
    }


def _read(name: str, arguments: str) -> dict[str, Any]:
    """The model's arguments, checked. Models get the details wrong, so small slips are fixed."""
    options = _options(name)
    try:
        given = json.loads(arguments or "{}")
    except ValueError:
        given = None
    if not isinstance(given, dict):
        raise ToolError(f"The arguments of {name} must be a JSON object.")

    if not options:
        return {}  # models like to repeat the question here, which does no harm
    given = {key: value for key, value in given.items() if key not in FILLED_IN}
    if unknown := [key for key in given if key not in options]:
        known = ", ".join(options) or "none"
        raise ToolError(f"{name} has no argument {unknown[0]!r}. Its arguments: {known}.")
    given = {key: value for key, value in given.items() if value not in (None, "")}
    if missing := [key for key, (_, required) in options.items() if required and key not in given]:
        raise ToolError(f"{name} needs {missing[0]!r}.")
    try:
        return {key: options[key][0](value) for key, value in given.items()}
    except (TypeError, ValueError):
        raise ToolError(f"An argument of {name} has the wrong type.") from None
