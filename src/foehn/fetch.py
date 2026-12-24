"""Every HTTP call foehn makes to MeteoSwiss.

Retries, per-thread sessions, URL checks, STAC pagination and atomic streaming to disk are all
behind one port with four operations, :class:`Fetcher`. :class:`HttpFetcher` is the one used in
production, and the tests have one in memory. foehn's functions take a ``Fetcher``; the public
ones use :func:`default_fetcher`.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from foehn import __version__
from foehn._urls import names_a_file, safe_url, validate_download_href, validate_stac_url
from foehn.atomicwrite import staged
from foehn.collections import STAC_API_BASE

logger = logging.getLogger(__name__)

# Concurrent downloads by default, and each session's connection pool. Modest, to be polite to
# MeteoSwiss's servers.
DEFAULT_WORKERS = 8

# How long a cached listing stays valid: about 10x what it took to fetch, within limits. The
# cost varies from one page (radar_precip) to 571 pages and ~170 s (forecast_icon_ch1, one item
# per file), so a short fixed time would expire before the slow one could be reused. The upper limit
# keeps a new forecast run or radar timestep from being hidden for long.
_LISTING_TTL_FACTOR = 10.0
_LISTING_TTL_MIN_SECONDS = 120.0
_LISTING_TTL_MAX_SECONDS = 1800.0

# How many listings the cache holds, oldest dropped first. The windowed forecast walk alone
# stores up to ~400.
_LISTING_CACHE_MAX_ENTRIES = 1024

# So the operators can recognise foehn and know where to report a problem with it.
USER_AGENT = f"foehn/{__version__} (+https://github.com/kayhendriksen/foehn) python-requests/{requests.__version__}"


@contextlib.contextmanager
def worker_pool(max_workers: int) -> Generator[ThreadPoolExecutor]:
    """A thread pool that drops its queued work when the block is left by an exception.

    ``with ThreadPoolExecutor()`` alone would finish the whole queue first, also after a
    Ctrl-C. Transfers already running are waited for, so nothing is still being written when
    the caller sees the exception.
    """
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        yield pool
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)


class FetchError(Exception):
    """A request to MeteoSwiss failed, or its answer could not be used.

    foehn's own type, so that callers need not know it is built on ``requests``.
    """


@dataclass(frozen=True)
class Fetched:
    """One fetched body, plus the cache metadata the caller needs to store.

    ``not_modified`` means a 304: ``body`` is empty and ``etag`` is None.
    """

    body: bytes
    etag: str | None = None
    not_modified: bool = False


class Fetcher(Protocol):
    """The port. Anything foehn needs from the network is one of these four."""

    def get(self, url: str, *, etag: str | None = None, timeout: int = 60) -> Fetched:
        """Fetch a download URL's body, conditionally when ``etag`` is given."""
        ...

    def stream(self, url: str, path: Path, *, timeout: int = 120) -> None:
        """Stream a download URL to ``path``, atomically."""
        ...

    def items(
        self,
        collection_id: str,
        *,
        cache: bool = False,
        datetime_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return every STAC item in a collection, following pagination.

        ``cache`` permits serving a recent listing instead of re-walking; how
        long one stays valid is the fetcher's decision, not the caller's.
        ``datetime_filter`` narrows the listing server-side. A walk that cannot
        be finished raises :class:`FetchError`: callers delete what a listing
        leaves out, so a partial one must never be returned as if it were whole.
        """
        ...

    def collection(self, collection_id: str, *, timeout: int = 30) -> dict[str, Any]:
        """Return a STAC collection's own metadata (title, description, assets)."""
        ...


@contextlib.contextmanager
def _as_fetch_error(url: str) -> Generator[None]:
    """Report a safe network failure while retaining its raw context for a debugger."""
    try:
        yield
    except requests.exceptions.RequestException as exc:
        # urllib3's messages can contain a token, so only the error class and HTTP status are
        # reported. No chained traceback either; __context__ still holds the original.
        status = f" (HTTP {exc.response.status_code})" if exc.response is not None else ""
        raise FetchError(f"{type(exc).__name__} fetching {safe_url(url)}{status}") from None


class _AllowlistedSession(requests.Session):
    """A session that follows a redirect only to somewhere foehn would fetch from directly.

    ``requests`` follows redirects on its own, and one could lead to any host, or off HTTPS.
    It calls this hook before each.
    """

    def get_redirect_target(self, resp: requests.Response) -> str | None:
        target = super().get_redirect_target(resp)
        if target is not None:
            location = urljoin(resp.url, target)
            try:
                validate_download_href(location)
            except ValueError as exc:
                # A requests exception, so that the port reports it as a FetchError.
                raise requests.exceptions.InvalidURL(
                    f"Refusing redirect from {safe_url(resp.url)} to {safe_url(location)!r}"
                ) from exc
        return target


def _names_its_files(item: object) -> bool:
    """Whether *item* says where each of its files is, as STAC requires.

    A file without a usable address would look withdrawn, and a download deletes those.
    """
    assets = item.get("assets") if isinstance(item, dict) else None
    return isinstance(assets, dict) and all(
        isinstance(asset, dict) and names_a_file(asset.get("href")) for asset in assets.values()
    )


def _next_page(page: dict[str, Any], url: str) -> str | None:
    """Where the listing goes on after *page*, found at *url*, or None if it was the last one.

    A page that announces another without saying where is an error: taken for the last one,
    every file after it would look withdrawn.
    """
    links = page.get("links", [])
    if isinstance(links, list) and all(isinstance(link, dict) for link in links):
        following = [link.get("href") for link in links if link.get("rel") == "next"]
        if not following:
            return None
        if isinstance(following[0], str) and following[0]:
            return validate_stac_url(following[0])
    raise FetchError(f"{safe_url(url)} does not say where the listing continues.")


class HttpFetcher:
    """The production adapter: ``requests`` against the swisstopo STAC API and CDNs."""

    def __init__(
        self,
        *,
        retries: int = 3,
        backoff_factor: float = 1.0,
        status_forcelist: tuple[int, ...] = (429, 500, 502, 503, 504),
        pool_maxsize: int = DEFAULT_WORKERS,
    ) -> None:
        self._retries = retries
        self._backoff_factor = backoff_factor
        self._status_forcelist = status_forcelist
        self._pool_maxsize = pool_maxsize
        # A requests.Session is not fully thread-safe, so every worker thread gets its own.
        self._local = threading.local()
        # (collection, datetime filter) -> (stored_at, ttl, items), oldest first. Locked, since
        # the windowed forecast walk lists from sixteen threads at once.
        self._listing_cache: dict[tuple[str, str | None], tuple[float, float, list[dict[str, Any]]]] = {}
        self._cache_lock = threading.Lock()

    # --- session management -------------------------------------------------

    def _build_session(self) -> requests.Session:
        session = _AllowlistedSession()
        session.headers["User-Agent"] = USER_AGENT
        retry = Retry(
            total=self._retries,
            backoff_factor=self._backoff_factor,
            status_forcelist=self._status_forcelist,
            allowed_methods=["GET"],
            raise_on_status=False,
            connect=self._retries,
            read=self._retries,
        )
        adapter = HTTPAdapter(
            max_retries=retry,
            pool_connections=self._pool_maxsize,
            pool_maxsize=self._pool_maxsize,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._build_session()
            self._local.session = session
        return session

    # --- the port -----------------------------------------------------------

    def get(self, url: str, *, etag: str | None = None, timeout: int = 60) -> Fetched:
        validate_download_href(url)
        headers = {"If-None-Match": etag} if etag else {}
        with _as_fetch_error(url):
            resp = self._session().get(url, headers=headers, timeout=timeout)
            if resp.status_code == 304:
                return Fetched(b"", None, not_modified=True)
            resp.raise_for_status()
            return Fetched(resp.content, resp.headers.get("ETag"))

    def stream(self, url: str, path: Path, *, timeout: int = 120) -> None:
        """Stream to a sibling ``.part`` file, then ``Path.replace`` onto ``path``.

        A transfer that breaks off leaves nothing at ``path``, where it would pass for complete.
        """
        validate_download_href(url)
        with (
            staged(path, suffix=".part") as tmp,
            _as_fetch_error(url),
            self._session().get(url, stream=True, timeout=timeout) as resp,
        ):
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    fh.write(chunk)

    def items(
        self,
        collection_id: str,
        *,
        cache: bool = False,
        datetime_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Paginate through a collection's items.

        ``cache`` is for the grid read path, which lists the collection on every open. The
        download paths leave it off, since finding what is new is their job. How long an entry
        stays valid depends on what the walk cost (see ``_LISTING_TTL_FACTOR``), which only the
        fetcher knows.
        """
        key = (collection_id, datetime_filter)
        if cache:
            with self._cache_lock:
                hit = self._listing_cache.get(key)
            if hit is not None and time.monotonic() - hit[0] < hit[1]:
                return hit[2]

        collected: list[dict[str, Any]] = []
        first_page = validate_stac_url(f"{STAC_API_BASE}/collections/{collection_id}/items?limit=100")
        if datetime_filter:
            first_page += f"&datetime={quote(datetime_filter, safe='')}"
        url: str | None = first_page
        session = self._session()
        started = time.monotonic()
        walked: set[str] = set()
        while url:
            if url in walked:
                raise FetchError(f"The listing of {collection_id} loops: {safe_url(url)} came up as its own next page.")
            walked.add(url)
            with _as_fetch_error(url):
                resp = session.get(url, timeout=30)
                resp.raise_for_status()
                data = resp.json()
            features = data.get("features") if isinstance(data, dict) else None
            if not isinstance(features, list):
                # An error served with status 200. As an empty page it would end the walk early,
                # and everything after it would look unpublished.
                raise FetchError(f"{safe_url(url)} did not return a page of items.")
            if unusable := [item for item in features if not _names_its_files(item)]:
                name = unusable[0].get("id") if isinstance(unusable[0], dict) else unusable[0]
                raise FetchError(f"{safe_url(url)} lists {name!r} without a usable address for each of its files.")
            collected.extend(features)
            url = _next_page(data, url)

        if cache:
            elapsed = time.monotonic() - started
            ttl = min(max(elapsed * _LISTING_TTL_FACTOR, _LISTING_TTL_MIN_SECONDS), _LISTING_TTL_MAX_SECONDS)
            self._store_listing(key, time.monotonic(), ttl, collected)
        return collected

    def _store_listing(self, key: tuple[str, str | None], now: float, ttl: float, items: list[dict[str, Any]]) -> None:
        """Cache *items*, dropping what has expired and, past the cap, the oldest.

        Every expired entry, not only the one replaced: the windowed forecast walk's keys move
        with the collection, so a long-running MCP server would keep every listing it made.
        """
        with self._cache_lock:
            cache = self._listing_cache
            for stale in [k for k, (stored, held, _) in cache.items() if now - stored >= held]:
                del cache[stale]
            # Removed first, so that it moves to the back.
            cache.pop(key, None)
            cache[key] = (now, ttl, items)
            while len(cache) > _LISTING_CACHE_MAX_ENTRIES:
                del cache[next(iter(cache))]

    def collection(self, collection_id: str, *, timeout: int = 30) -> dict[str, Any]:
        url = validate_stac_url(f"{STAC_API_BASE}/collections/{collection_id}")
        with _as_fetch_error(url):
            resp = self._session().get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.json()

    def clear_cache(self) -> None:
        """Drop any memoised listings. Used between tests."""
        with self._cache_lock:
            self._listing_cache.clear()


# One for the process, so that connections are reused. Built on first use, so that importing
# foehn opens none.
_default_fetcher: Fetcher | None = None
_default_lock = threading.Lock()


def default_fetcher() -> Fetcher:
    """Return the process-wide fetcher, building it on first use."""
    global _default_fetcher  # noqa: PLW0603 - the process-wide singleton, built lazily under a lock
    if _default_fetcher is None:
        with _default_lock:
            if _default_fetcher is None:
                _default_fetcher = HttpFetcher()
    return _default_fetcher
