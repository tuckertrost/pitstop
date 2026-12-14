"""Shared HTTP client for every data source: a raw-response cache, throttling and retries.

Every source client (vPIC, NHTSA, fueleconomy.gov, OBDex, TSB files) makes its network calls
through `HttpClient`, so the spec's rules for data clients live in one place:

- Cache: each response is saved once under `{cache_dir}/{source}/`, with the URL and the date
  it was retrieved. Later calls read the cache, so the bundle can be rebuilt offline and the
  original retrieval date is kept. Pass `refresh=True` to download again.
- Throttle: at most one request per `min_interval` seconds to each host.
- Retries: rate limits (429), server errors (5xx), timeouts and connection errors are retried
  with exponential backoff (1 s, 2 s, 4 s ...), or after the server's `Retry-After` wait.
  Other errors, such as 404, fail at once.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlencode, urlsplit

import httpx

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 60.0
USER_AGENT = "pitstop/0.1"


class FetchError(RuntimeError):
    """A request failed and will not be retried (or ran out of retries).

    `status_code` is the HTTP status when the server answered with an error, else None.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class CachedResponse:
    """A JSON response, as the API sent it, and when it was retrieved."""

    url: str
    retrieved_on: date
    body: Any


@dataclass(frozen=True)
class CachedFile:
    """A downloaded file on disk, and when it was retrieved."""

    path: Path
    url: str
    retrieved_on: date


class _Retryable(Exception):
    """Internal: a failed attempt worth retrying."""

    def __init__(self, reason: str, retry_after: float | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


class HttpClient:
    """GET requests with caching, per-host throttling and retries.

    With `offline`, only the cache is read. Anything that isn't in it is a 404.

    `transport`, `sleep`, `clock` and `today` exist for tests: they let a test fake the API,
    check waits without really waiting, and fix the retrieval date.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        min_interval: float = 0.5,
        max_retries: int = 3,
        backoff_base: float = 1.0,
        timeout: float = 30.0,
        offline: bool = False,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], date] = date.today,
    ) -> None:
        self.cache_dir = cache_dir
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._offline = offline
        self._sleep = sleep
        self._clock = clock
        self._today = today
        self._last_request: dict[str, float] = {}
        self._client = httpx.Client(
            transport=transport,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def get_json(
        self,
        source: str,
        url: str,
        params: Mapping[str, str | int] | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        refresh: bool = False,
    ) -> CachedResponse:
        """GET a JSON endpoint, from the cache when possible.

        `source` names the cache folder, for example "nhtsa" or "vpic".
        """
        params = dict(params or {})
        path = self.cache_dir / source / f"{cache_key(url, params)}.json"
        if path.exists() and not refresh:
            logger.debug("cache hit %s", path)
            return _read_cached_response(path)

        def attempt() -> httpx.Response:
            try:
                response = self._client.get(url, params=params, headers=headers)
            except httpx.TransportError as exc:
                raise _Retryable(f"{type(exc).__name__}: {exc}") from exc
            _check_status(response)
            return response

        response = self._send(url, attempt)
        try:
            body = response.json()
        except ValueError as exc:
            raise FetchError(f"{response.url} did not return JSON") from exc

        cached = CachedResponse(url=str(response.url), retrieved_on=self._today(), body=body)
        envelope = {
            "url": cached.url,
            "retrieved_on": cached.retrieved_on.isoformat(),
            "body": body,
        }
        _write_atomic(path, json.dumps(envelope, indent=1).encode())
        logger.info("fetched %s", cached.url)
        return cached

    def download(
        self,
        source: str,
        url: str,
        filename: str,
        *,
        looks_valid: Callable[[Path], bool] | None = None,
        refresh: bool = False,
    ) -> CachedFile:
        """Download a file to `{cache_dir}/{source}/{filename}`, unless it's already there.

        Streams to disk, so large bulk files don't have to fit in memory.

        `looks_valid` is a quick check of the file's contents (for example "is it a zip?").
        Servers sometimes answer 200 OK with an HTML error page; a file that fails the check
        is never cached, and a cached file that fails it is downloaded again.
        """
        path = self.cache_dir / source / filename
        meta_path = path.with_name(f"{filename}.meta.json")
        if path.exists() and meta_path.exists() and not refresh:
            if looks_valid is None or looks_valid(path):
                meta = json.loads(meta_path.read_text())
                return CachedFile(path, meta["url"], date.fromisoformat(meta["retrieved_on"]))
            logger.warning("cached %s failed its content check; downloading again", path)

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{filename}.part")

        def attempt() -> None:
            try:
                with self._client.stream("GET", url) as response:
                    _check_status(response)
                    with tmp.open("wb") as f:
                        for chunk in response.iter_bytes():
                            f.write(chunk)
            except httpx.TransportError as exc:
                raise _Retryable(f"{type(exc).__name__}: {exc}") from exc

        try:
            self._send(url, attempt)
            if looks_valid is not None and not looks_valid(tmp):
                raise FetchError(f"{url} returned a file that failed its content check")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

        retrieved_on = self._today()
        meta = {"url": url, "retrieved_on": retrieved_on.isoformat()}
        _write_atomic(meta_path, json.dumps(meta).encode())
        logger.info("downloaded %s to %s", url, path)
        return CachedFile(path, url, retrieved_on)

    def _send(self, url: str, attempt: Callable[[], T]) -> T:
        """Run `attempt`, throttled per host, retrying failures marked as retryable."""
        if self._offline:
            raise FetchError(f"{url} hasn't been downloaded to {self.cache_dir}", status_code=404)
        host = urlsplit(url).hostname or ""
        for attempt_number in range(self.max_retries + 1):
            self._wait_for_turn(host)
            try:
                return attempt()
            except _Retryable as exc:
                failure = exc
            finally:
                # Record when this request ended, before any backoff wait.
                self._last_request[host] = self._clock()

            if attempt_number == self.max_retries:
                raise FetchError(
                    f"{url} failed after {attempt_number + 1} attempts: {failure.reason}"
                ) from failure
            delay = failure.retry_after
            if delay is None:
                delay = self.backoff_base * 2**attempt_number
            logger.warning("%s: %s; retrying in %.1f s", url, failure.reason, delay)
            self._sleep(delay)
        raise AssertionError("unreachable")

    def _wait_for_turn(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is None:
            return
        wait = self.min_interval - (self._clock() - last)
        if wait > 0:
            self._sleep(wait)


def cache_key(url: str, params: Mapping[str, str | int]) -> str:
    """A file-safe cache name: readable prefix from the URL and params, plus a short hash.

    For example `recallsByVehicle-make-honda-model-cr-v-modelYear-2022-3f9a1c2b`.
    The hash makes the name unique even when the readable part is cut short.
    """
    query = urlencode(sorted((k, str(v)) for k, v in params.items()))
    full = f"{url}?{query}"
    last_segment = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]
    readable = re.sub(r"[^A-Za-z0-9.]+", "-", f"{last_segment} {query}").strip("-")[:80]
    digest = hashlib.sha256(full.encode()).hexdigest()[:8]
    return f"{readable}-{digest}"


def _check_status(response: httpx.Response) -> None:
    status = response.status_code
    if status in RETRY_STATUSES:
        raise _Retryable(f"HTTP {status}", _parse_retry_after(response.headers.get("Retry-After")))
    if status >= 400:
        raise FetchError(f"{response.url} returned HTTP {status}", status_code=status)


def _parse_retry_after(value: str | None) -> float | None:
    """Seconds from a Retry-After header, capped; None if missing or not a number."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None  # The HTTP-date form is rare for these APIs; fall back to backoff.
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_SECONDS)


def _read_cached_response(path: Path) -> CachedResponse:
    envelope = json.loads(path.read_text())
    return CachedResponse(
        url=envelope["url"],
        retrieved_on=date.fromisoformat(envelope["retrieved_on"]),
        body=envelope["body"],
    )


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a temporary file, so an interrupted run never leaves half a cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
