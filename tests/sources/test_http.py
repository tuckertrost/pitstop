import io
import zipfile
from datetime import date

import httpx
import pytest

from pitstop.sources.http import CachedResponse, FetchError, HttpClient, cache_key

RECALLS_URL = "https://api.nhtsa.gov/recalls/recallsByVehicle"
CRV = {"make": "honda", "model": "cr-v", "modelYear": "2022"}


class FakeTime:
    """A clock that only moves when the code under test sleeps, and records every sleep."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeApi:
    """An httpx transport that replays a list of responses and records each request."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item


def make_client(tmp_path, api, fake_time=None, today=date(2026, 12, 5), **kwargs) -> HttpClient:
    fake_time = fake_time or FakeTime()
    return HttpClient(
        tmp_path / "raw",
        transport=httpx.MockTransport(api),
        sleep=fake_time.sleep,
        clock=fake_time.clock,
        today=lambda: today,
        **kwargs,
    )


def ok(body=None) -> httpx.Response:
    return httpx.Response(200, json=body if body is not None else {"Count": 0, "results": []})


# --- caching ---------------------------------------------------------------


def test_second_call_reads_the_cache(tmp_path):
    api = FakeApi(ok({"Count": 3}))
    client = make_client(tmp_path, api)

    first = client.get_json("nhtsa", RECALLS_URL, CRV)
    second = client.get_json("nhtsa", RECALLS_URL, CRV)

    assert len(api.requests) == 1
    assert first.body == second.body == {"Count": 3}
    assert first.retrieved_on == date(2026, 12, 5)
    assert len(list((tmp_path / "raw" / "nhtsa").glob("*.json"))) == 1


def test_cache_keeps_the_original_retrieval_date(tmp_path):
    make_client(tmp_path, FakeApi(ok()), today=date(2026, 12, 1)).get_json(
        "nhtsa", RECALLS_URL, CRV
    )

    later = make_client(tmp_path, FakeApi(ok()), today=date(2026, 12, 5))
    cached = later.get_json("nhtsa", RECALLS_URL, CRV)

    assert cached.retrieved_on == date(2026, 12, 1)


def test_refresh_downloads_again(tmp_path):
    api = FakeApi(ok({"Count": 3}), ok({"Count": 4}))
    client = make_client(tmp_path, api)

    client.get_json("nhtsa", RECALLS_URL, CRV)
    refreshed = client.get_json("nhtsa", RECALLS_URL, CRV, refresh=True)

    assert len(api.requests) == 2
    assert refreshed.body == {"Count": 4}


def test_different_params_are_cached_separately(tmp_path):
    api = FakeApi(ok())
    client = make_client(tmp_path, api)

    client.get_json("nhtsa", RECALLS_URL, CRV)
    client.get_json("nhtsa", RECALLS_URL, {**CRV, "modelYear": "2021"})

    assert len(api.requests) == 2


def test_cache_key_is_readable_and_ignores_param_order():
    key = cache_key(RECALLS_URL, CRV)
    same = cache_key(RECALLS_URL, dict(reversed(list(CRV.items()))))

    assert key == same
    assert key.startswith("recallsByVehicle-make-honda-model-cr-v-modelYear-2022-")


def test_response_that_is_not_json_raises(tmp_path):
    api = FakeApi(httpx.Response(200, text="<html>maintenance</html>"))
    client = make_client(tmp_path, api)

    with pytest.raises(FetchError, match="did not return JSON"):
        client.get_json("nhtsa", RECALLS_URL, CRV)


# --- retries ---------------------------------------------------------------


def test_server_error_is_retried_then_succeeds(tmp_path):
    fake_time = FakeTime()
    api = FakeApi(httpx.Response(503), ok({"Count": 3}))
    client = make_client(tmp_path, api, fake_time)

    result = client.get_json("nhtsa", RECALLS_URL, CRV)

    assert isinstance(result, CachedResponse)
    assert result.body == {"Count": 3}
    assert len(api.requests) == 2
    assert fake_time.sleeps == [1.0]


def test_backoff_doubles_each_retry(tmp_path):
    fake_time = FakeTime()
    api = FakeApi(httpx.Response(500), httpx.Response(502), httpx.Response(504), ok())
    client = make_client(tmp_path, api, fake_time)

    client.get_json("nhtsa", RECALLS_URL, CRV)

    assert fake_time.sleeps == [1.0, 2.0, 4.0]


def test_gives_up_after_max_retries(tmp_path):
    api = FakeApi(httpx.Response(503))
    client = make_client(tmp_path, api, max_retries=3)

    with pytest.raises(FetchError, match="failed after 4 attempts: HTTP 503"):
        client.get_json("nhtsa", RECALLS_URL, CRV)
    assert len(api.requests) == 4
    assert not (tmp_path / "raw" / "nhtsa").exists()


def test_not_found_is_not_retried(tmp_path):
    api = FakeApi(httpx.Response(404))
    client = make_client(tmp_path, api)

    with pytest.raises(FetchError, match="HTTP 404"):
        client.get_json("nhtsa", RECALLS_URL, CRV)
    assert len(api.requests) == 1


def test_retry_after_header_sets_the_wait(tmp_path):
    fake_time = FakeTime()
    api = FakeApi(httpx.Response(429, headers={"Retry-After": "7"}), ok())
    client = make_client(tmp_path, api, fake_time)

    client.get_json("nhtsa", RECALLS_URL, CRV)

    assert fake_time.sleeps == [7.0]


def test_timeout_is_retried(tmp_path):
    fake_time = FakeTime()
    api = FakeApi(httpx.ConnectTimeout("timed out"), ok({"Count": 3}))
    client = make_client(tmp_path, api, fake_time)

    result = client.get_json("nhtsa", RECALLS_URL, CRV)

    assert result.body == {"Count": 3}
    assert fake_time.sleeps == [1.0]


# --- throttling ------------------------------------------------------------


def test_requests_to_the_same_host_are_spaced_out(tmp_path):
    fake_time = FakeTime()
    client = make_client(tmp_path, FakeApi(ok()), fake_time, min_interval=0.5)

    client.get_json("nhtsa", RECALLS_URL, CRV)
    client.get_json("nhtsa", "https://api.nhtsa.gov/complaints/complaintsByVehicle", CRV)

    assert fake_time.sleeps == [0.5]


def test_requests_to_different_hosts_do_not_wait(tmp_path):
    fake_time = FakeTime()
    client = make_client(tmp_path, FakeApi(ok()), fake_time, min_interval=0.5)

    client.get_json("nhtsa", RECALLS_URL, CRV)
    client.get_json("epa", "https://www.fueleconomy.gov/ws/rest/vehicle/menu/model", {})

    assert fake_time.sleeps == []


def test_cache_hits_do_not_wait(tmp_path):
    fake_time = FakeTime()
    client = make_client(tmp_path, FakeApi(ok()), fake_time, min_interval=0.5)

    client.get_json("nhtsa", RECALLS_URL, CRV)
    client.get_json("nhtsa", RECALLS_URL, CRV)

    assert fake_time.sleeps == []


# --- file downloads --------------------------------------------------------


def test_download_saves_the_file_and_reuses_it(tmp_path):
    api = FakeApi(httpx.Response(200, content=b"code: P0420\n"))
    client = make_client(tmp_path, api)
    url = "https://example.com/P0xxx.yaml"

    first = client.download("obdex", url, "P0xxx.yaml")
    second = client.download("obdex", url, "P0xxx.yaml")

    assert first.path.read_bytes() == b"code: P0420\n"
    assert first.retrieved_on == second.retrieved_on == date(2026, 12, 5)
    assert second.url == url
    assert len(api.requests) == 1


def test_failed_download_leaves_no_partial_file(tmp_path):
    client = make_client(tmp_path, FakeApi(httpx.Response(404)))

    with pytest.raises(FetchError):
        client.download("obdex", "https://example.com/missing.yaml", "missing.yaml")
    assert list((tmp_path / "raw" / "obdex").iterdir()) == []


def test_retry_after_is_capped_at_a_minute(tmp_path):
    fake_time = FakeTime()
    api = FakeApi(httpx.Response(429, headers={"Retry-After": "3600"}), ok())
    client = make_client(tmp_path, api, fake_time)

    client.get_json("nhtsa", RECALLS_URL, CRV)

    assert fake_time.sleeps == [60.0]


def test_retry_after_as_a_date_falls_back_to_backoff(tmp_path):
    fake_time = FakeTime()
    api = FakeApi(
        httpx.Response(503, headers={"Retry-After": "Sat, 05 Dec 2026 12:00:00 GMT"}), ok()
    )
    client = make_client(tmp_path, api, fake_time)

    client.get_json("nhtsa", RECALLS_URL, CRV)

    assert fake_time.sleeps == [1.0]


def test_fetch_error_carries_the_http_status(tmp_path):
    client = make_client(tmp_path, FakeApi(httpx.Response(404)))

    with pytest.raises(FetchError) as error:
        client.get_json("nhtsa", RECALLS_URL, CRV)
    assert error.value.status_code == 404


def test_download_cut_off_midway_is_retried_from_scratch(tmp_path):
    def dropped_connection():
        yield b"half of the fi"
        raise httpx.ReadError("connection reset")

    fake_time = FakeTime()
    api = FakeApi(
        httpx.Response(200, content=dropped_connection()),
        httpx.Response(200, content=b"the whole file"),
    )
    client = make_client(tmp_path, api, fake_time)

    result = client.download("tsb", "https://example.com/f.zip", "f.zip")

    assert result.path.read_bytes() == b"the whole file"
    assert fake_time.sleeps == [1.0]
    assert sorted(p.name for p in result.path.parent.iterdir()) == ["f.zip", "f.zip.meta.json"]


def test_failed_refresh_keeps_the_previous_download(tmp_path):
    url = "https://example.com/f.zip"
    make_client(
        tmp_path, FakeApi(httpx.Response(200, content=b"old")), today=date(2026, 12, 1)
    ).download("tsb", url, "f.zip")
    failing = make_client(tmp_path, FakeApi(httpx.Response(503)))

    with pytest.raises(FetchError):
        failing.download("tsb", url, "f.zip", refresh=True)

    kept = make_client(tmp_path, FakeApi(httpx.Response(500))).download("tsb", url, "f.zip")
    assert kept.path.read_bytes() == b"old"
    assert kept.retrieved_on == date(2026, 12, 1)


def zip_content() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.txt", "rows")
    return buffer.getvalue()


def test_download_that_fails_its_content_check_is_not_cached(tmp_path):
    error_page = httpx.Response(200, content=b"<html>Service unavailable</html>")
    client = make_client(tmp_path, FakeApi(error_page))

    with pytest.raises(FetchError, match="content check"):
        client.download("tsb", "https://example.com/f.zip", "f.zip", looks_valid=zipfile.is_zipfile)
    assert list((tmp_path / "raw" / "tsb").iterdir()) == []


def test_bad_file_already_in_the_cache_is_downloaded_again(tmp_path):
    url = "https://example.com/f.zip"
    # Cached before content checks existed: an HTML page saved as a zip.
    make_client(tmp_path, FakeApi(httpx.Response(200, content=b"<html>oops</html>"))).download(
        "tsb", url, "f.zip"
    )
    api = FakeApi(httpx.Response(200, content=zip_content()))
    client = make_client(tmp_path, api)

    result = client.download("tsb", url, "f.zip", looks_valid=zipfile.is_zipfile)

    assert zipfile.is_zipfile(result.path)
    assert len(api.requests) == 1


def test_offline_reads_the_cache_and_nothing_else(fake_http):
    http, api = fake_http({"/a": {"x": 1}, "/f.zip": b"file"})
    http.get_json("nhtsa", "https://api.test/a")
    http.download("tsb", "https://api.test/f.zip", "f.zip")
    asked = len(api.requests)

    with HttpClient(http.cache_dir, transport=httpx.MockTransport(api), offline=True) as offline:
        assert offline.get_json("nhtsa", "https://api.test/a").body == {"x": 1}
        assert offline.download("tsb", "https://api.test/f.zip", "f.zip").path.exists()
        with pytest.raises(FetchError, match="hasn't been downloaded") as missing:
            offline.get_json("nhtsa", "https://api.test/b")
        with pytest.raises(FetchError, match="hasn't been downloaded"):
            offline.download("tsb", "https://api.test/g.zip", "g.zip")

    assert missing.value.status_code == 404
    assert len(api.requests) == asked
