"""Shared test helpers, available to every test as pytest fixtures."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from pitstop.sources.http import HttpClient
from pitstop.vehicles import SourceNames

FIXTURES = Path(__file__).parent / "fixtures"


class RoutedApi:
    """A fake API that answers each URL path with a saved response, and records requests.

    Paths it doesn't know get a 404, so a test fails loudly if the code calls a wrong URL.
    """

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path not in self.routes:
            return httpx.Response(404, json={"error": f"no fake route for {request.url.path}"})
        return httpx.Response(200, json=self.routes[request.url.path])


@pytest.fixture
def load_fixture() -> Callable[[str], Any]:
    """Load a saved API response, e.g. load_fixture('nhtsa/recalls_crv.json')."""

    def load(name: str) -> Any:
        return json.loads((FIXTURES / name).read_text())

    return load


@pytest.fixture
def fake_http(tmp_path) -> Callable[[dict[str, Any]], tuple[HttpClient, RoutedApi]]:
    """Build an HttpClient whose network is a RoutedApi, with no throttling or real waits."""

    def build(routes: dict[str, Any]) -> tuple[HttpClient, RoutedApi]:
        api = RoutedApi(routes)
        client = HttpClient(
            tmp_path / "raw",
            transport=httpx.MockTransport(api),
            min_interval=0,
            sleep=lambda seconds: None,
        )
        return client, api

    return build


@pytest.fixture
def crv_names() -> SourceNames:
    return SourceNames(
        nhtsa_make="HONDA",
        nhtsa_model="CR-V",
        vpic_make="HONDA",
        vpic_model="CR-V",
        epa_make="Honda",
        epa_models=("CR-V AWD", "CR-V FWD"),
    )
