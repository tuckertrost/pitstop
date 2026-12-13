"""Offers the tools of `pitstop.core.tools` to a model, for one car.

The car is chosen before the chat starts. The model isn't told the tools need a `vehicle_id`: it's
filled in here. So the model can't misspell it, and can't look in another car's manual.
"""

from __future__ import annotations

import inspect
import json
from types import NoneType
from typing import Any, get_args, get_type_hints

from pitstop.core.tools import TOOLS, ToolError, ToolResult, Tools

# The car is already chosen, so the tools that find one aren't offered.
OFFERED = tuple(n for n in TOOLS if n not in ("list_supported_vehicles", "identify_vehicle"))
JSON_TYPES = {str: "string", int: "integer"}


class Toolbox:
    """The tools, for one car."""

    def __init__(self, tools: Tools, vehicle_id: str) -> None:
        self._tools = tools
        self.vehicle_id = vehicle_id
        self.schemas = [_schema(name) for name in OFFERED]

    def run(self, name: str, arguments: str) -> ToolResult:
        """Run a tool as the model asked. Raises ToolError, with a message for the model."""
        if name not in OFFERED:
            raise ToolError(f"There is no tool {name!r}. The tools are: {', '.join(OFFERED)}.")
        given = _read(name, arguments)
        method = getattr(self._tools, name)
        if "vehicle_id" in inspect.signature(method).parameters:
            given["vehicle_id"] = self.vehicle_id
        return method(**given)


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
        if option.name not in ("self", "vehicle_id")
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
    given.pop("vehicle_id", None)  # it isn't the model's to choose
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
