"""Tests for the network port and its production adapter.

This is the one module that mocks ``requests``: it is testing the adapter that
wraps it. Everything else in the suite crosses the port with an
``InMemoryFetcher`` instead.
"""

import http.server
import threading
from unittest.mock import MagicMock, patch

import pytest
import requests

from foehn._urls import validate_stac_url
from foehn.fetch import Fetched, FetchError, HttpFetcher, default_fetcher

CSV_URL = "https://data.geo.admin.ch/data.csv"


def _json_response(payload):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    resp.raise_for_status = MagicMock()
    return resp


def _body_response(content=b"a;b\n1;2\n", *, etag=None, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.headers = {"ETag": etag} if etag else {}
    resp.raise_for_status = MagicMock()
    return resp


def _stream_response(chunks=(b"data",)):
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.iter_content.return_value = iter(chunks)
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def _page(features, next_url=None):
    links = [{"rel": "next", "href": next_url}] if next_url else []
    return {"features": features, "links": links}


def _item(item_id="item-1"):
    return {"id": item_id, "assets": {}, "properties": {}}


def _fetcher_with(*responses):
    """An HttpFetcher whose sessions are a mock cycling through *responses*."""
    session = MagicMock()
    if responses:
        session.get.side_effect = list(responses)
    fetcher = HttpFetcher()
    fetcher._build_session = lambda: session
    return fetcher, session


# --- items ---------------------------------------------------------------


def test_items_single_page():
    fetcher, session = _fetcher_with(_json_response(_page([_item()])))

    result = fetcher.items("ch.test.collection")

    assert [i["id"] for i in result] == ["item-1"]
    assert session.get.call_count == 1


def test_items_follows_pagination():
    fetcher, session = _fetcher_with(
        _json_response(_page([_item("a")], next_url="https://data.geo.admin.ch/api/stac/v1/page2")),
        _json_response(_page([_item("b")])),
    )

    result = fetcher.items("ch.test.collection")

    assert [i["id"] for i in result] == ["a", "b"]
    assert session.get.call_count == 2


def test_items_empty_collection():
    fetcher, _ = _fetcher_with(_json_response(_page([])))

    assert fetcher.items("ch.test.collection") == []


def test_items_rejects_untrusted_next_link():
    fetcher, _ = _fetcher_with(_json_response(_page([_item()], next_url="https://evil.test/page2")))

    with pytest.raises(ValueError, match="Untrusted STAC URL"):
        fetcher.items("ch.test.collection")


def test_items_cache_serves_second_call_from_cache():
    fetcher, session = _fetcher_with(_json_response(_page([_item()])))

    first = fetcher.items("ch.test.collection", cache=True)
    second = fetcher.items("ch.test.collection", cache=True)

    assert first == second
    assert session.get.call_count == 1


def test_items_without_cache_always_refetches():
    """The download paths must see upstream changes, so they never read a cache."""
    fetcher, session = _fetcher_with(
        _json_response(_page([_item("old")])),
        _json_response(_page([_item("new")])),
    )

    fetcher.items("ch.test.collection")
    second = fetcher.items("ch.test.collection")

    assert [i["id"] for i in second] == ["new"]
    assert session.get.call_count == 2


def test_items_datetime_filter_is_sent_to_the_api():
    """A run-narrowed listing is what turns a 571-page forecast walk into one page."""
    fetcher, session = _fetcher_with(_json_response(_page([_item()])))

    fetcher.items("ch.test.collection", datetime_filter="2026-05-23T15:00:00Z")

    url = session.get.call_args.args[0]
    assert "datetime=2026-05-23T15%3A00%3A00Z" in url


def test_items_cache_is_keyed_on_the_datetime_filter():
    """A run-narrowed listing is not a substitute for the full one."""
    fetcher, session = _fetcher_with(
        _json_response(_page([_item("narrow")])),
        _json_response(_page([_item("a"), _item("b")])),
    )

    narrowed = fetcher.items("ch.test.collection", cache=True, datetime_filter="2026-05-23T15:00:00Z")
    full = fetcher.items("ch.test.collection", cache=True)

    assert [i["id"] for i in narrowed] == ["narrow"]
    assert [i["id"] for i in full] == ["a", "b"]
    assert session.get.call_count == 2


def test_cached_listing_ttl_scales_with_what_the_walk_cost(monkeypatch):
    """An entry is held ~10x the time it took, so it is never cheaper to re-fetch.

    A fixed TTL got this backwards: the 171s forecast walk expired before any
    follow-up call could reuse it, so the one collection that needed caching
    never got it.
    """
    import foehn.fetch as fetch_mod

    clock = iter([0.0, 30.0, 30.0])  # walk start, walk end (30s elapsed), stored-at
    monkeypatch.setattr(fetch_mod.time, "monotonic", lambda: next(clock))
    fetcher, _ = _fetcher_with(_json_response(_page([_item()])))

    fetcher.items("ch.test.collection", cache=True)

    ((_, (_, ttl, _)),) = fetcher._listing_cache.items()
    assert ttl == 300.0  # 30s walk x _LISTING_TTL_FACTOR


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        (0.01, 120.0),  # a cheap walk still stays cached long enough to be worth having
        (500.0, 1800.0),  # a very slow one is capped, so a new run is not hidden for hours
    ],
)
def test_cached_listing_ttl_is_floored_and_capped(monkeypatch, elapsed, expected):
    import foehn.fetch as fetch_mod

    clock = iter([0.0, elapsed, elapsed])
    monkeypatch.setattr(fetch_mod.time, "monotonic", lambda: next(clock))
    fetcher, _ = _fetcher_with(_json_response(_page([_item()])))

    fetcher.items("ch.test.collection", cache=True)

    ((_, (_, ttl, _)),) = fetcher._listing_cache.items()
    assert ttl == expected


def test_clear_cache_forces_a_refetch():
    fetcher, session = _fetcher_with(_json_response(_page([_item()])), _json_response(_page([_item()])))

    fetcher.items("ch.test.collection", cache=True)
    fetcher.clear_cache()
    fetcher.items("ch.test.collection", cache=True)

    assert session.get.call_count == 2


# --- collection ----------------------------------------------------------


def test_collection_returns_payload():
    fetcher, _ = _fetcher_with(_json_response({"id": "ch.test.collection", "title": "Test", "assets": {}}))

    result = fetcher.collection("ch.test.collection")

    assert result["title"] == "Test"


# --- get -----------------------------------------------------------------


def test_get_returns_body_and_etag():
    fetcher, _ = _fetcher_with(_body_response(b"payload", etag='W/"abc"'))

    fetched = fetcher.get(CSV_URL)

    assert fetched == Fetched(b"payload", 'W/"abc"')
    assert fetched.not_modified is False


def test_get_304_reports_not_modified():
    fetcher, session = _fetcher_with(_body_response(status_code=304))

    fetched = fetcher.get(CSV_URL, etag='W/"abc"')

    assert fetched.not_modified is True
    assert fetched.body == b""
    assert session.get.call_args.kwargs["headers"] == {"If-None-Match": 'W/"abc"'}


def test_get_without_etag_sends_no_conditional_header():
    fetcher, session = _fetcher_with(_body_response())

    fetcher.get(CSV_URL)

    assert session.get.call_args.kwargs["headers"] == {}


def test_get_rejects_untrusted_host():
    fetcher, session = _fetcher_with()

    with pytest.raises(ValueError, match="Untrusted download URL"):
        fetcher.get("https://evil.test/data.csv")
    assert session.get.call_count == 0


# --- stream --------------------------------------------------------------


def test_stream_writes_the_file(tmp_path):
    fetcher, _ = _fetcher_with(_stream_response((b"chunk1", b"chunk2")))
    target = tmp_path / "out.grib2"

    fetcher.stream(CSV_URL, target)

    assert target.read_bytes() == b"chunk1chunk2"


def test_stream_leaves_nothing_behind_when_it_fails(tmp_path):
    """A truncated download must not look like a complete one to the next run."""
    resp = _stream_response()
    resp.iter_content.return_value = iter([b"partial"])
    resp.raise_for_status.side_effect = requests.exceptions.HTTPError("500")
    fetcher, _ = _fetcher_with(resp)
    target = tmp_path / "out.grib2"

    with pytest.raises(FetchError):
        fetcher.stream(CSV_URL, target)

    assert not target.exists()
    assert not (tmp_path / "out.grib2.part").exists()


def test_stream_rejects_untrusted_host(tmp_path):
    fetcher, _ = _fetcher_with()

    with pytest.raises(ValueError, match="Untrusted download URL"):
        fetcher.stream("https://evil.test/x.grib2", tmp_path / "x.grib2")


# --- errors --------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        requests.exceptions.ConnectionError("offline"),
        requests.exceptions.Timeout("slow"),
        requests.exceptions.HTTPError("500"),
    ],
)
def test_requests_failures_surface_as_fetch_error(exc):
    """Callers react to an unreachable API without knowing the adapter is requests."""
    fetcher, session = _fetcher_with()
    session.get.side_effect = exc

    with pytest.raises(FetchError):
        fetcher.get(CSV_URL)
    with pytest.raises(FetchError):
        fetcher.items("ch.test.collection")
    with pytest.raises(FetchError):
        fetcher.collection("ch.test.collection")


def test_fetch_error_keeps_the_context_without_rendering_it():
    cause = requests.exceptions.ConnectionError("offline")
    fetcher, session = _fetcher_with()
    session.get.side_effect = cause

    with pytest.raises(FetchError) as excinfo:
        fetcher.get(CSV_URL)

    assert excinfo.value.__context__ is cause
    assert excinfo.value.__suppress_context__ is True


# --- sessions ------------------------------------------------------------


def test_each_thread_gets_its_own_session():
    """requests.Session is not fully thread-safe, so the pool must not share one."""
    fetcher = HttpFetcher()
    n = 4
    barrier = threading.Barrier(n)
    seen: list[requests.Session] = []
    lock = threading.Lock()

    def grab():
        barrier.wait()  # keep all four alive at once so thread ids stay distinct
        session = fetcher._session()
        with lock:
            seen.append(session)

    threads = [threading.Thread(target=grab) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len({id(s) for s in seen}) == n


def test_same_thread_reuses_its_session():
    fetcher = HttpFetcher()

    assert fetcher._session() is fetcher._session()


def test_session_retries_transient_statuses():
    adapter = HttpFetcher()._session().get_adapter("https://data.geo.admin.ch")
    retry = adapter.max_retries

    assert retry.total == 3
    assert 429 in retry.status_forcelist
    assert 503 in retry.status_forcelist


def test_session_identifies_foehn():
    import foehn

    agent = HttpFetcher()._session().headers["User-Agent"]

    assert agent.startswith(f"foehn/{foehn.__version__} (+https://github.com/kayhendriksen/foehn)")


# --- the process-wide default --------------------------------------------


def test_default_fetcher_is_built_once():
    with patch.object(__import__("foehn.fetch", fromlist=["fetch"]), "_default_fetcher", None):
        first = default_fetcher()
        second = default_fetcher()
    assert first is second
    assert isinstance(first, HttpFetcher)


def test_validate_stac_url_rejects_untrusted_urls():
    url = "https://data.geo.admin.ch/api/stac/v1/page2"
    assert validate_stac_url(url) == url

    for bad in ("https://example.test/api/stac/v1/page2", "http://data.geo.admin.ch/api/stac/v1/page2"):
        with pytest.raises(ValueError, match="Untrusted STAC URL"):
            validate_stac_url(bad)


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example\\@data.geo.admin.ch/x.csv",
        "https://evil.example\n@data.geo.admin.ch/x.csv",
        "https://evil.example\t@data.geo.admin.ch/x.csv",
        "https://data.geo.admin.ch/x y.csv",
    ],
)
def test_urls_the_transport_could_read_differently_are_refused(url):
    from foehn._urls import validate_download_href

    with pytest.raises(ValueError, match="Untrusted STAC URL"):
        validate_stac_url(url)
    with pytest.raises(ValueError, match="Untrusted download URL"):
        validate_download_href(url)


# --- Redirects ---


def _redirect(location, *, from_url=CSV_URL, status=302):
    resp = requests.Response()
    resp.status_code = status
    resp.headers["Location"] = location
    resp.url = from_url
    return resp


@pytest.mark.parametrize(
    "location",
    [
        "https://evil.example/data.csv",
        "http://data.geo.admin.ch/data.csv",  # a downgrade off TLS, to a trusted host
        "//evil.example/data.csv",  # scheme-relative
    ],
)
def test_a_redirect_off_the_allowlist_is_refused(location):
    """Only the first URL was checked: requests followed any redirect after it, to any host."""
    session = HttpFetcher()._build_session()

    with pytest.raises(requests.exceptions.InvalidURL, match="redirect"):
        session.get_redirect_target(_redirect(location))


@pytest.mark.parametrize("location", ["https://rgw.cscs.ch/bucket/data.csv", "/other/data.csv"])
def test_a_redirect_to_a_trusted_host_is_followed(location):
    session = HttpFetcher()._build_session()

    assert session.get_redirect_target(_redirect(location)) == location


def test_a_refused_redirect_surfaces_as_a_fetch_error():
    fetcher = HttpFetcher()
    session = fetcher._build_session()
    session.get = MagicMock(side_effect=requests.exceptions.InvalidURL("Refusing redirect to evil.example"))
    fetcher._build_session = lambda: session

    with pytest.raises(FetchError, match="InvalidURL"):
        fetcher.get(CSV_URL)


# --- The listing cache stays bounded ---


def test_an_expired_listing_is_dropped_rather_than_kept_for_good(monkeypatch):
    """An expired entry used to stay in memory until its own key was fetched again.

    The windowed forecast listing keys on window bounds that move with the
    collection, so most never were: a long-running server kept every listing.
    """
    import foehn.fetch as fetch_mod

    clock = [0.0]
    monkeypatch.setattr(fetch_mod.time, "monotonic", lambda: clock[0])
    fetcher, _ = _fetcher_with(_json_response(_page([_item()])), _json_response(_page([_item()])))

    fetcher.items("ch.test.collection", cache=True, datetime_filter="2026-01-01T00:00:00Z/2026-01-01T01:00:00Z")
    clock[0] = 10_000.0  # past any TTL
    fetcher.items("ch.test.collection", cache=True, datetime_filter="2026-01-01T01:00:00Z/2026-01-01T02:00:00Z")

    assert [key[1] for key in fetcher._listing_cache] == ["2026-01-01T01:00:00Z/2026-01-01T02:00:00Z"]


def test_the_listing_cache_holds_a_bounded_number_of_listings(monkeypatch):
    import foehn.fetch as fetch_mod

    monkeypatch.setattr(fetch_mod, "_LISTING_CACHE_MAX_ENTRIES", 3)
    fetcher, _ = _fetcher_with(*(_json_response(_page([_item()])) for _ in range(5)))

    for hour in range(5):
        fetcher.items("ch.test.collection", cache=True, datetime_filter=f"2026-01-01T0{hour}:00:00Z")

    # The oldest go first.
    assert [key[1] for key in fetcher._listing_cache] == [f"2026-01-01T0{hour}:00:00Z" for hour in (2, 3, 4)]


def test_a_refreshed_listing_counts_as_new_for_eviction(monkeypatch):
    import foehn.fetch as fetch_mod

    clock = [0.0]
    monkeypatch.setattr(fetch_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(fetch_mod, "_LISTING_CACHE_MAX_ENTRIES", 2)
    fetcher, _ = _fetcher_with(*(_json_response(_page([_item()])) for _ in range(4)))

    fetcher.items("ch.a", cache=True)
    fetcher.items("ch.b", cache=True)
    clock[0] = 10_000.0  # both expire; a is fetched again, so it is the newest entry now
    fetcher.items("ch.a", cache=True)
    fetcher.items("ch.c", cache=True)

    assert [key[0] for key in fetcher._listing_cache] == ["ch.a", "ch.c"]


def test_request_errors_redact_urls_and_suppress_the_raw_exception_traceback():
    import traceback

    url = "https://review-user:review-password@data.geo.admin.ch/data.csv?token=review-query#review-fragment"
    cause = requests.exceptions.ConnectionError(f"GET {url} failed; nested url: /data.csv?token=review-query")
    fetcher, session = _fetcher_with()
    session.get.side_effect = cause

    with pytest.raises(FetchError) as caught:
        fetcher.get(url)

    rendered = "".join(traceback.format_exception(caught.value))
    assert "https://data.geo.admin.ch/data.csv" in str(caught.value)
    for secret in ("review-user", "review-password", "review-query", "review-fragment"):
        assert secret not in rendered
    assert caught.value.__context__ is cause  # available to an attached debugger


def test_rejected_urls_and_redirects_redact_credentials():
    import traceback

    from foehn._urls import validate_download_href

    url = "https://review-user:review-password@evil.example/data.csv?token=review-query#review-fragment"
    with pytest.raises(ValueError, match="Untrusted download URL") as rejected:
        validate_download_href(url)
    with pytest.raises(requests.exceptions.InvalidURL) as redirect:
        HttpFetcher()._build_session().get_redirect_target(_redirect(url))
    for failure in (rejected.value, redirect.value):
        rendered = "".join(traceback.format_exception(failure))
        assert "evil.example/data.csv" in str(failure)
        for secret in ("review-user", "review-password", "review-query", "review-fragment"):
            assert secret not in rendered


def test_malformed_urls_are_rejected_without_echoing_credentials():
    from foehn._urls import validate_download_href

    with pytest.raises(ValueError, match="invalid URL") as rejected:
        validate_download_href("https://review-user:review-password@[?token=review-query")
    assert "review-" not in str(rejected.value)


def test_http_errors_keep_the_status_without_the_raw_request_text():
    response = requests.Response()
    response.status_code = 503
    fetcher, session = _fetcher_with()
    session.get.side_effect = requests.exceptions.HTTPError("url: /x?token=review-query", response=response)

    with pytest.raises(FetchError, match=r"HTTP 503") as caught:
        fetcher.get(CSV_URL)
    assert "review-query" not in str(caught.value)


def test_a_worker_pool_drops_its_queued_work_when_the_block_is_interrupted():
    """Ctrl-C used to wait for every queued transfer before it surfaced."""
    from foehn.fetch import worker_pool

    release = threading.Event()
    started = threading.Event()
    ran = []

    def work(i):
        started.set()
        release.wait(5)
        ran.append(i)

    futures = []

    def run_until_interrupted():
        with worker_pool(1) as pool:
            futures.extend(pool.submit(work, i) for i in range(20))
            started.wait(5)
            # Released only after the interrupt has had time to cancel the
            # queue: set before raising, the worker could start the next item
            # in the gap and the count below would depend on scheduling.
            threading.Timer(0.2, release.set).start()
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_until_interrupted()

    # The transfer in flight finished; nothing behind it was started.
    assert ran == [0]
    assert all(f.cancelled() for f in futures[1:])


def test_a_worker_pool_finishes_everything_when_the_block_completes():
    from foehn.fetch import worker_pool

    with worker_pool(2) as pool:
        futures = [pool.submit(lambda i=i: i * 2) for i in range(10)]

    assert [f.result() for f in futures] == [i * 2 for i in range(10)]


# --- a connection that drops part-way ---


@pytest.fixture
def cut_short(monkeypatch):
    """A real server that promises 1000 bytes and closes after 400.

    Not a mocked response: whether a short body is noticed is urllib3's
    behaviour, and 1.26 returned it as if it were whole.
    """

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"x" * 400)
            self.close_connection = True

        def log_message(self, *_args):
            pass

    # The allowlist refuses anything but MeteoSwiss's own hosts.
    monkeypatch.setattr("foehn.fetch.validate_download_href", lambda url: url)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/file.h5"
    server.shutdown()
    server.server_close()
    thread.join()


def test_a_truncated_stream_is_an_error_and_leaves_no_file(cut_short, tmp_path):
    with pytest.raises(FetchError):
        HttpFetcher(retries=0).stream(cut_short, tmp_path / "file.h5")

    assert list(tmp_path.iterdir()) == []


def test_a_truncated_body_is_an_error(cut_short):
    with pytest.raises(FetchError):
        HttpFetcher(retries=0).get(cut_short)


@pytest.mark.parametrize(
    "links",
    [[{"rel": "next", "href": href}] for href in ("", None, 5)]
    + [[{"rel": "next"}], None, {"next": "page2"}, ["next"]],
)
def test_a_next_link_that_leads_nowhere_is_an_error(links):
    """Taken for the last page, it made every file on the following ones look withdrawn, and a download deleted them."""
    fetcher, _session = _fetcher_with(_json_response({"features": [_item()], "links": links}))

    with pytest.raises(FetchError, match="does not say where the listing continues"):
        fetcher.items("ch.test.collection")


@pytest.mark.parametrize("page", [{}, {"links": []}, {"links": [{"rel": "self", "href": "page1"}, {"href": "x"}]}])
def test_a_page_without_a_next_link_is_the_last(page):
    fetcher, _session = _fetcher_with(_json_response({"features": [_item()], **page}))

    assert len(fetcher.items("ch.test.collection")) == 1


_A_FILE = "https://data.geo.admin.ch/c/a.csv"


@pytest.mark.parametrize(
    "item",
    [None, "a", {"id": "a"}]
    + [{**_item("a"), "assets": assets} for assets in (None, [], {"k": None}, {"k": {}})]
    + [
        {**_item("a"), "assets": {"k": {"href": href}, "fine": {"href": _A_FILE}}}
        for href in (
            *("", " ", None, 5, "https://data.geo.admin.ch", "https://data.geo.admin.ch/c/", "https://[bad/a.csv"),
            *("https://data.geo.admin.ch/?f=a.csv", f"{_A_FILE} ", "https://data.geo.admin.ch/c/.a.csv"),
        )
    ],
)
def test_a_file_listed_without_a_usable_address_is_an_error(item):
    """It passed for a withdrawn one, and the copy on disk was deleted."""
    fetcher, _session = _fetcher_with(_json_response(_page([_item(), item])))

    with pytest.raises(FetchError, match="without a usable address"):
        fetcher.items("ch.test.collection")


@pytest.mark.parametrize("href", [_A_FILE, f"{_A_FILE}?token=1", "https://data.geo.admin.ch/c/b%C3%BCr.csv"])
def test_an_address_that_names_a_file_is_accepted(href):
    item = {**_item(), "assets": {"k": {"href": href}}}
    fetcher, _session = _fetcher_with(_json_response(_page([item])))

    assert fetcher.items("ch.test.collection") == [item]


def test_a_page_that_is_not_a_page_of_items_is_an_error():
    """Read as an empty page, an error body ended the walk, and the rest of the listing looked unpublished."""
    fetcher, _session = _fetcher_with(
        _json_response(_page([_item()], "https://data.geo.admin.ch/api/stac/v1/collections/c/items?cursor=1")),
        _json_response({"code": 500, "description": "try again later"}),
    )

    with pytest.raises(FetchError, match="did not return a page of items"):
        fetcher.items("c")


def test_pages_that_link_back_to_one_another_are_an_error():
    pages = [f"https://data.geo.admin.ch/api/stac/v1/collections/c/items?cursor={n}" for n in (1, 2, 1)]
    fetcher, _session = _fetcher_with(*(_json_response(_page([_item()], url)) for url in pages))

    with pytest.raises(FetchError, match="loops"):
        fetcher.items("c")
