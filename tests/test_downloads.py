"""Tests for the download adapters — the STAC engine and the two ZIP paths.

These cross the network port with an :class:`InMemoryFetcher` and assert on what
lands on disk and in ``DownloadResult`` — not on which HTTP calls were made. The
few that do check traffic are the ones where traffic *is* the behaviour: an ETag
skip, a ``since`` filter, first-page-only listing.
"""

import contextlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from conftest import make_zip

from foehn import coherence, registry
from foehn.bronze import MARKER, _lock_path, group_csv_files, read_pending
from foehn.collections import CLIMATE_NORMALS_ZIP_URL, COLLECTIONS
from foehn.downloads import download_indoor_zip, download_normals_zip
from foehn.fetch import FetchError
from foehn.gridfiles import ensure_grid_files
from foehn.state import load_etags, save_etags
from foehn.transfer import DownloadResult
from foehn.workspace import Workspace
from tests.fakes import InMemoryFetcher, stac_collection, stac_item

# --- Helpers ---


def _fake(items=None, *, collection=None, body=b"a;b\n1;2\n"):
    """A fetcher listing *items* (or serving *collection*), with a default body.

    The CSV kinds fetch collection-level metadata in the same pass as their item
    assets, so an empty collection payload is the default — a test that cares
    about the metadata pass passes its own.
    """
    fake = InMemoryFetcher()
    if items is not None:
        fake.any_items = items
    fake.any_collection = collection if collection is not None else {"assets": {}}
    fake.default_body = body
    return fake


def _serve(fake, content=b"a;b\n1;2\n", etag=None, status_code=200):
    """Serve *content* for every URL, optionally with an ETag.

    ``status_code=304`` in the old mocks meant "the server says unchanged"; here
    that is expressed properly — the fetcher answers 304 when the caller sends a
    matching ETag, so the test seeds one.
    """
    fake.default_body = content
    if etag is not None:
        fake.etags["*"] = etag
        fake.default_etag = etag


def _stac_item(asset_url, updated="2026-01-01T00:00:00Z"):
    return {"id": "item-1", "assets": {"data": {"href": asset_url}}, "properties": {"updated": updated}}


# --- the CSV listing path (registry: STANDARD_CSV / PREAMBLE_CSV) ---


def test_csv_download_saves_csv(tmp_path):
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url)])
    _serve(fake, b"station_abbr;value\nTST;1.0\n")

    result = registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert (tmp_path / "bronze" / "smn" / "ogd-smn_tst_d_recent.csv").exists()
    assert isinstance(result, DownloadResult)
    assert result.downloaded == 1
    assert result.skipped == 0
    assert result.filenames == ["ogd-smn_tst_d_recent.csv"]


def test_csv_download_detects_csv_with_query_string(tmp_path):
    # Regression: a CSV href carrying a query string (e.g. ?token=...) must not be
    # skipped by the asset filter, which once gated on raw href.endswith(".csv").
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv?token=abc123"
    fake = _fake([_stac_item(url)])
    _serve(fake, b"station_abbr;value\nTST;1.0\n")

    result = registry.download("smn", Workspace(tmp_path), fetcher=fake)

    # Detected, downloaded, and saved under the query-stripped filename.
    assert (tmp_path / "bronze" / "smn" / "ogd-smn_tst_d_recent.csv").exists()
    assert result.downloaded == 1
    assert result.filenames == ["ogd-smn_tst_d_recent.csv"]
    # The "recent" time slice is still parsed from the query-string URL.
    assert fake.gets[-1] == url


def test_csv_download_re_encodes_to_utf8(tmp_path):
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url)])
    # Windows-1252 encoded content (ä = 0xe4)
    _serve(fake, b"col\n\xe4\n")

    registry.download("smn", Workspace(tmp_path), fetcher=fake)

    content = (tmp_path / "bronze" / "smn" / "ogd-smn_tst_d_recent.csv").read_text(encoding="utf-8")
    assert "ä" in content


def test_csv_download_saves_etag(tmp_path):
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url)])
    _serve(fake, etag='"v1"')

    registry.download("smn", Workspace(tmp_path), fetcher=fake)

    etags = load_etags(Workspace(tmp_path))
    assert etags.get(url) == '"v1"'


def test_csv_download_skips_unchanged_asset(tmp_path):
    """A stored ETag plus a file on disk means a conditional request and a skip."""
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url)])
    _serve(fake, etag='"v1"')
    save_etags(Workspace(tmp_path), {url: '"v1"'})
    out = tmp_path / "bronze" / "smn" / "ogd-smn_tst_d_recent.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("existing")

    result = registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert result.skipped == 1
    assert result.downloaded == 0
    assert out.read_text() == "existing"  # untouched


def test_forced_csv_download_replaces_a_file_its_etag_still_matches(tmp_path):
    """``--full-refresh`` must repair a damaged cache, not get a 304 over it."""
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url)])
    _serve(fake, b"station_abbr;value\nTST;1.0\n", etag='"v1"')
    save_etags(Workspace(tmp_path), {url: '"v1"'})
    out = tmp_path / "bronze" / "smn" / "ogd-smn_tst_d_recent.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("corrupted")

    result = registry.download("smn", Workspace(tmp_path), force=True, fetcher=fake)

    assert result.downloaded == 1
    assert result.skipped == 0
    assert out.read_text() == "station_abbr;value\nTST;1.0\n"
    assert load_etags(Workspace(tmp_path)) == {url: '"v1"'}


def test_a_failed_forced_csv_download_forgets_the_etag(tmp_path):
    """The file on disk is no longer vouched for, so the next run fetches it outright."""
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url)])
    _serve(fake, etag='"v1"')
    save_etags(Workspace(tmp_path), {url: '"v1"'})
    out = tmp_path / "bronze" / "smn" / "ogd-smn_tst_d_recent.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("corrupted")
    fake.fail(url)

    result = registry.download("smn", Workspace(tmp_path), force=True, fetcher=fake)

    assert result.failed == 1
    assert url not in load_etags(Workspace(tmp_path))


def test_forced_binary_download_replaces_an_existing_file(tmp_path):
    href = "https://data.geo.admin.ch/forecast.grib2"
    fake = _fake([_stac_item(href)], body=b"GRIBdata")
    out_dir = tmp_path / "bronze" / "forecast_icon_ch1"
    out_dir.mkdir(parents=True)
    (out_dir / "forecast.grib2").write_bytes(b"existing")

    result = registry.download("forecast_icon_ch1", Workspace(tmp_path), force=True, fetcher=fake)

    assert result.downloaded == 1
    assert (out_dir / "forecast.grib2").read_bytes() == b"GRIBdata"


def test_csv_download_ignores_stored_etag_when_file_is_gone(tmp_path):
    """Otherwise a 304 would report 'skipped' over a file that no longer exists."""
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url)])
    _serve(fake, etag='"v1"')
    save_etags(Workspace(tmp_path), {url: '"v1"'})  # ETag remembered, file deleted

    result = registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert result.downloaded == 1
    assert (tmp_path / "bronze" / "smn" / "ogd-smn_tst_d_recent.csv").exists()


def test_csv_download_drops_etag_when_server_stops_sending_one(tmp_path):
    """A 200 with no ETag header must clear the stored one.

    Keeping it would re-send the stale value as If-None-Match on every later
    run, so the asset would download every time and never once be skipped.
    """
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url)])
    save_etags(Workspace(tmp_path), {url: '"stale-etag"'})

    _serve(fake, b"station_abbr;value\nTST;1.0\n", etag=None)
    registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert url not in load_etags(Workspace(tmp_path))


def test_csv_download_deduplicates_same_destination(tmp_path):
    """Two hrefs resolving to one filename are fetched once, not concurrently.

    Both workers would otherwise stream into the same ``.part`` file.
    """
    base = "https://data.geo.admin.ch"
    fake = _fake(
        [
            _stac_item(f"{base}/a/ogd-smn_tst_d_recent.csv"),
            _stac_item(f"{base}/b/ogd-smn_tst_d_recent.csv"),
        ]
    )
    _serve(fake, b"station_abbr;value\nTST;1.0\n")

    result = registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert result.downloaded == 1
    assert len(fake.gets) == 1


def test_csv_download_prunes_stale_etags(tmp_path):
    """A clean full run drops ETags for assets gone upstream — scoped to this collection."""
    base = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/tst"
    current = f"{base}/ogd-smn_tst_d_recent.csv"
    historical = f"{base}/ogd-smn_tst_d_historical.csv"  # listed, filtered out by data_types
    stale = f"{base}/ogd-smn_tst_d_now.csv"  # no longer listed upstream
    other = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-nime/tst/ogd-nime_tst_d_recent.csv"
    save_etags(Workspace(tmp_path), {stale: '"gone"', historical: '"hist"', other: '"keep"'})

    item = {
        "id": "tst",
        "assets": {"a": {"href": current}, "b": {"href": historical}},
        "properties": {"updated": "2026-01-01T00:00:00Z"},
    }
    fake = _fake([item])
    _serve(fake, etag='"v1"')

    registry.download("smn", Workspace(tmp_path), time_slice=["recent"], fetcher=fake)

    etags = load_etags(Workspace(tmp_path))
    assert stale not in etags  # gone upstream → pruned
    assert etags[historical] == '"hist"'  # still listed (other slice) → kept
    assert etags[other] == '"keep"'  # different collection → untouched
    assert etags[current] == '"v1"'


@pytest.mark.parametrize("failing", [False, True], ids=["clean", "failed"])
def test_an_incremental_run_prunes_etags_only_when_it_is_clean(tmp_path, failing):
    """``since`` narrows what is fetched, not what is listed, so it is the failure that counts."""
    stale = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/tst/ogd-smn_tst_d_now.csv"
    save_etags(Workspace(tmp_path), {stale: '"keep"'})
    url = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/tst/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url, updated="2026-02-01T00:00:00Z")])
    _serve(fake, etag='"v1"')
    if failing:
        fake.fail(url)

    result = registry.download("smn", Workspace(tmp_path), since="2026-01-01T00:00:00Z", fetcher=fake)

    assert result.complete is not failing
    assert (stale in load_etags(Workspace(tmp_path))) is failing


@pytest.mark.parametrize("failing", [False, True], ids=["clean", "failed"])
def test_an_incremental_run_with_nothing_new_prunes_etags_like_any_other(tmp_path, failing):
    """It deleted the file that was no longer listed and kept its ETag."""
    listed, gone = (f"{_SMN}/{name}/ogd-smn_{name}_d_recent.csv" for name in ("tst", "old"))
    save_etags(Workspace(tmp_path), {listed: '"listed"', gone: '"gone"'})
    bronze = _bronze(tmp_path, "smn", "ogd-smn_old_d_recent.csv", "ogd-smn_tst_d_recent.csv")
    metadata = "https://data.geo.admin.ch/ogd-smn_meta_stations.csv"
    fake = _fake([_stac_item(listed)], collection={"assets": {"s": {"href": metadata}}})
    if failing:
        fake.fail(metadata)

    result = registry.download("smn", Workspace(tmp_path), since="2026-02-01T00:00:00Z", fetcher=fake)

    assert result.complete is not failing
    assert ("ogd-smn_old_d_recent.csv" in _files(bronze)) is failing
    assert load_etags(Workspace(tmp_path)) == {listed: '"listed"'} | ({gone: '"gone"'} if failing else {})


def test_csv_download_since_filter(tmp_path):
    """Items older than `since` whose file is on disk are skipped without any HTTP call."""
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url, updated="2025-06-01T00:00:00Z")])
    _serve(
        fake,
    )
    workspace = Workspace(tmp_path)
    workspace.bronze("smn").mkdir(parents=True)
    (workspace.bronze("smn") / "ogd-smn_tst_d_recent.csv").write_text("a;b\n1;2\n")

    result = registry.download("smn", workspace, since="2026-01-01T00:00:00Z", fetcher=fake)

    assert fake.gets == []
    assert fake.streams == []
    assert result.downloaded == 0
    assert result.filenames == []


@pytest.mark.parametrize(
    ("updated", "fetched"),
    [
        # 10:30Z is half an hour after 11:00+01:00; as strings it sorted earlier.
        ("2026-10-25T10:30:00Z", True),
        ("2026-10-25T09:59:59.5Z", False),
        ("2026-10-25T10:00:00.250+00:00", True),
        ("", True),  # unreadable: a redundant fetch beats a silent skip
    ],
)
def test_since_compares_instants_not_strings(tmp_path, updated, fetched):
    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(url, updated=updated)])
    _serve(fake)
    workspace = Workspace(tmp_path)
    workspace.bronze("smn").mkdir(parents=True)
    (workspace.bronze("smn") / "ogd-smn_tst_d_recent.csv").write_text("a;b\n1;2\n")  # cached, so only `updated` decides

    registry.download("smn", workspace, since="2026-10-25T11:00:00+01:00", fetcher=fake)

    assert (url in fake.gets) is fetched


def test_a_deleted_csv_is_fetched_again_despite_the_cursor(tmp_path):
    """Lock and metadata files kept Bronze non-empty, so a deleted CSV stayed deleted."""
    kept = "https://data.geo.admin.ch/ogd-smn_aaa_d_recent.csv"
    deleted = "https://data.geo.admin.ch/ogd-smn_bbb_d_recent.csv"
    older = "https://data.geo.admin.ch/ogd-smn_ccc_d_historical.csv"  # never requested
    fake = _fake([])
    fake.any_items = [
        {"id": "aaa", "assets": {"d": {"href": kept}}, "properties": {"updated": "2026-01-01T00:00:00Z"}},
        {"id": "bbb", "assets": {"d": {"href": deleted}}, "properties": {"updated": "2026-01-01T00:00:00Z"}},
        {"id": "ccc", "assets": {"d": {"href": older}}, "properties": {"updated": "2026-01-01T00:00:00Z"}},
    ]
    _serve(fake)
    workspace = Workspace(tmp_path)
    registry.download("smn", workspace, fetcher=fake)
    (workspace.bronze("smn") / "ogd-smn_bbb_d_recent.csv").unlink()
    (workspace.bronze("smn") / ".foehn-refresh.lock").touch()
    fake.gets.clear()

    registry.download("smn", workspace, since="2026-06-01T00:00:00Z", fetcher=fake)

    assert [url for url in fake.gets if "ogd-smn_" in url] == [deleted]
    assert (workspace.bronze("smn") / "ogd-smn_bbb_d_recent.csv").exists()


def test_a_since_without_a_timezone_is_refused_before_listing(tmp_path):
    fake = _fake([])
    with pytest.raises(ValueError, match="timezone"):
        registry.download("smn", Workspace(tmp_path), since="2026-10-25T11:00:00", fetcher=fake)
    assert fake.listings == []


def test_csv_download_resilient_to_single_failure(tmp_path):
    """One failing asset must not abort the batch or discard the others' ETags."""
    good = "https://data.geo.admin.ch/ogd-smn_aaa_d_recent.csv"
    bad = "https://data.geo.admin.ch/ogd-smn_bbb_d_recent.csv"
    fake = _fake(
        [
            _stac_item(good),
            {"id": "item-2", "assets": {"data": {"href": bad}}, "properties": {"updated": "2026-01-01T00:00:00Z"}},
        ]
    )

    _serve(fake, b"station_abbr;value\nAAA;1.0\n", etag="etag-aaa")
    fake.fail(bad, FetchError("boom"))

    result = registry.download("smn", Workspace(tmp_path), fetcher=fake)

    # The good asset still downloaded; the bad one is counted, not raised.
    assert result.downloaded == 1
    assert result.failed == 1
    assert result.filenames == ["ogd-smn_aaa_d_recent.csv"]
    assert (tmp_path / "bronze" / "smn" / "ogd-smn_aaa_d_recent.csv").exists()
    # ETags for the successful asset are persisted despite the sibling failure.
    etags = load_etags(Workspace(tmp_path))
    assert etags.get(good) == "etag-aaa"
    assert bad not in etags


# --- what Bronze keeps ---

_SMN = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn"


def _bronze(tmp_path, dataset, *names):
    bronze = Workspace(tmp_path).bronze(dataset)
    bronze.mkdir(parents=True)
    for name in names:
        (bronze / name).write_text("a;b\n1;2\n")
    return bronze


def _files(bronze):
    return sorted(path.name for path in bronze.iterdir() if not path.name.startswith("."))


def test_a_station_gone_upstream_leaves_no_rolling_files_behind(tmp_path):
    """Nothing ever deleted from Bronze, so a station MeteoSwiss dropped kept its recent file.

    It fed every later ``*_recent`` table — into the next year, with last year's
    rows. Only the rolling slices go: a historical or unsliced file is still a
    valid record of what was measured.
    """
    bronze = _bronze(
        tmp_path,
        "smn",
        "ogd-smn_old_d_recent.csv",
        "ogd-smn_old_t_now.csv",
        "ogd-smn_old_d_historical.csv",
        "ogd-smn_old_m.csv",
        "ogd-smn_meta_stations.csv",
        "ogd-smn_tst_h_now.csv",  # still listed, in a slice this run did not ask for
    )
    tst = f"{_SMN}/tst"
    item = {
        "id": "tst",
        "assets": {"a": {"href": f"{tst}/ogd-smn_tst_d_recent.csv"}, "b": {"href": f"{tst}/ogd-smn_tst_h_now.csv"}},
        "properties": {"updated": "2026-01-01T00:00:00Z"},
    }

    registry.download("smn", Workspace(tmp_path), fetcher=_fake([item]))

    assert _files(bronze) == [
        "ogd-smn_meta_stations.csv",
        "ogd-smn_old_d_historical.csv",
        "ogd-smn_old_m.csv",
        "ogd-smn_tst_d_recent.csv",
        "ogd-smn_tst_h_now.csv",
    ]


def test_an_incremental_run_with_nothing_new_still_prunes(tmp_path):
    """The listing is always walked in full; ``since`` narrows what is fetched, not what is known."""
    bronze = _bronze(tmp_path, "smn", "ogd-smn_old_d_recent.csv", "ogd-smn_tst_d_recent.csv")
    fake = _fake([_stac_item(f"{_SMN}/tst/ogd-smn_tst_d_recent.csv", updated="2026-01-01T00:00:00Z")])

    result = registry.download("smn", Workspace(tmp_path), since="2026-02-01T00:00:00Z", fetcher=fake)

    assert result.downloaded == 0
    assert _files(bronze) == ["ogd-smn_tst_d_recent.csv"]


def test_a_run_with_failures_deletes_nothing(tmp_path):
    bronze = _bronze(tmp_path, "smn", "ogd-smn_old_d_recent.csv")
    bad = f"{_SMN}/tst/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(bad)])
    fake.fail(bad, FetchError("boom"))

    registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert _files(bronze) == ["ogd-smn_old_d_recent.csv"]


def test_an_empty_listing_deletes_nothing(tmp_path):
    """A collection that lists nothing is a broken listing, not a collection to empty Bronze for."""
    bronze = _bronze(tmp_path, "smn", "ogd-smn_old_d_recent.csv")

    registry.download("smn", Workspace(tmp_path), fetcher=_fake([]))

    assert _files(bronze) == ["ogd-smn_old_d_recent.csv"]


def _forecast_listing(*names):
    assets = {name: {"href": f"https://data.geo.admin.ch/x/{name}"} for name in names}
    return [{"id": "20260721", "assets": assets, "properties": {"updated": "2026-07-21T08:00:00Z"}}]


def test_forecast_runs_older_than_the_newest_complete_one_are_removed(tmp_path):
    """Each run is ~1 GB and only the newest complete one is ever converted or ingested."""
    older = [f"vnut12.lssw.202607200600.{param}.csv" for param in ("aaa", "bbb")]
    newest = [f"vnut12.lssw.202607210600.{param}.csv" for param in ("aaa", "bbb")]
    bronze = _bronze(tmp_path, "forecast_local", *older)

    registry.download("forecast_local", Workspace(tmp_path), fetcher=_fake(_forecast_listing(*newest)))

    assert _files(bronze) == sorted(newest)


@pytest.mark.parametrize("since", [None, "2026-07-21T00:00:00Z"], ids=["full", "incremental"])
def test_a_parameter_renamed_during_a_failed_run_does_not_hold_the_run_back(tmp_path, since):
    """The old name was awaited for good, and the run before it, the only usable one, was deleted."""
    bronze, workspace = tmp_path / "bronze" / "forecast_local", Workspace(tmp_path)

    def run(day, *params):
        return [f"vnut12.lssw.202607{day}0600.{param}.csv" for param in params]

    before = run(20, "temp", "rain")
    registry.download("forecast_local", workspace, fetcher=_fake(_forecast_listing(*before)))
    fake = _fake(_forecast_listing(*before, *run(21, "temp", "rain")))
    fake.fail(f"https://data.geo.admin.ch/x/{run(21, 'rain')[0]}")
    assert registry.download("forecast_local", workspace, fetcher=fake).failed == 1
    assert [path.name for path in group_csv_files(bronze, "forecast_local")[()]] == sorted(before)

    renamed = run(21, "precip", "temp")
    fake = _fake(_forecast_listing(*before, *renamed))
    assert registry.download("forecast_local", workspace, since=since, fetcher=fake).complete

    assert _files(bronze) == renamed
    assert [path.name for path in group_csv_files(bronze, "forecast_local")[()]] == renamed


@pytest.mark.parametrize("now", [("precip", "temp"), ("temp",)], ids=["renamed", "withdrawn"])
@pytest.mark.parametrize("refresh_failed", [True, False], ids=["after-a-failed-refresh", "plain"])
def test_a_file_no_longer_listed_leaves_its_run(tmp_path, refresh_failed, now):
    """It stayed in Bronze, and the tables kept a column ``load`` no longer returned."""
    bronze, workspace = tmp_path / "bronze" / "forecast_local", Workspace(tmp_path)

    def run(*params):
        return [f"vnut12.lssw.202607210600.{param}.csv" for param in params]

    fake = _fake(_forecast_listing(*run("temp", "rain")))
    registry.download("forecast_local", workspace, fetcher=fake)
    if refresh_failed:
        fake.fail(f"https://data.geo.admin.ch/x/{run('rain')[0]}")
        assert registry.download("forecast_local", workspace, force=True, fetcher=fake).failed == 1
        assert _files(bronze) == run("rain", "temp")

    assert registry.download("forecast_local", workspace, fetcher=_fake(_forecast_listing(*run(*now)))).complete

    assert _files(bronze) == run(*now)
    assert read_pending(bronze) == set()


def test_a_newer_run_that_is_not_selected_leaves_bronze(tmp_path):
    """Half downloaded, it is fetched again once it is whole. Left there, it could pass for the usual size."""
    complete = [f"vnut12.lssw.202607210000.{param}.csv" for param in ("aaa", "bbb")]
    partial, missing = "vnut12.lssw.202607210600.aaa.csv", "vnut12.lssw.202607210600.bbb.csv"
    bronze = _bronze(tmp_path, "forecast_local", partial)
    coherence.mark(bronze, [missing])

    registry.download("forecast_local", Workspace(tmp_path), fetcher=_fake(_forecast_listing(*complete, partial)))

    assert _files(bronze) == complete
    assert read_pending(bronze) == set()


@pytest.mark.parametrize("since", [None, "2026-01-01T00:00:00Z"])
def test_a_run_that_lost_a_file_makes_way_for_the_one_before(tmp_path, since):
    """``load`` went back to the older run, and the tables kept the newer one with the withdrawn file in it."""
    earlier, later = (
        [f"vnut12.lssw.20260721{hour}00.{param}.csv" for param in ("rain", "temp")] for hour in ("00", "06")
    )
    bronze, workspace = tmp_path / "bronze" / "forecast_local", Workspace(tmp_path)
    listings = {"all": [*earlier, *later], "withdrawn": [*earlier, later[1]]}

    for listing, expected in (("all", later), ("withdrawn", earlier), ("all", later)):
        fake = _fake(_forecast_listing(*listings[listing]))
        assert registry.download("forecast_local", workspace, since=since, fetcher=fake).complete

        assert _files(bronze) == expected
        assert [path.name for path in group_csv_files(bronze, "forecast_local")[()]] == expected


def test_a_forecast_listing_with_no_runs_prunes_nothing(tmp_path):
    bronze = _bronze(tmp_path, "forecast_local", "vnut12.lssw.202607200600.aaa.csv")

    registry.download("forecast_local", Workspace(tmp_path), fetcher=_fake(_forecast_listing("readme.csv")))

    assert "vnut12.lssw.202607200600.aaa.csv" in _files(bronze)


def test_grid_files_are_never_pruned(tmp_path):
    """Radar Bronze *is* the archive — upstream keeps two weeks, and the radar Delta table indexes these paths."""
    bronze = _bronze(tmp_path, "radar_precip", "cpc2600100000_00060.001.h5")
    name = "cpc2630112000_00060.001.h5"
    fake = _fake([_stac_item(f"https://data.geo.admin.ch/x/{name}")], body=b"h5")

    registry.download("radar_precip", Workspace(tmp_path), fetcher=fake)

    assert _files(bronze) == sorted(["cpc2600100000_00060.001.h5", name])


# --- the metadata files ---


def test_metadata_is_fetched_conditionally_like_the_data(tmp_path):
    """Every run used to download the metadata files in full, with no ETag sent."""
    meta = f"{_SMN}/ogd-smn_meta_stations.csv"
    data = f"{_SMN}/tst/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(data)], collection={"assets": {"stations": {"href": meta}}})
    _serve(fake, etag='"v1"')

    registry.download("smn", Workspace(tmp_path), fetcher=fake)
    second = registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert second.downloaded == 0
    assert second.skipped == 2
    # Kept by the data pass's prune too, which only knew the item assets.
    assert load_etags(Workspace(tmp_path))[meta] == '"v1"'


def test_a_forced_download_fetches_the_metadata_again(tmp_path):
    meta = f"{_SMN}/ogd-smn_meta_stations.csv"
    data = f"{_SMN}/tst/ogd-smn_tst_d_recent.csv"
    fake = _fake([_stac_item(data)], collection={"assets": {"stations": {"href": meta}}})
    _serve(fake, etag='"v1"')
    registry.download("smn", Workspace(tmp_path), fetcher=fake)

    forced = registry.download("smn", Workspace(tmp_path), force=True, fetcher=fake)

    assert forced.downloaded == 2


def test_metadata_that_is_not_a_csv_is_left_alone(tmp_path):
    fake = _fake([], collection={"assets": {"readme": {"href": "https://data.geo.admin.ch/README.pdf"}}})

    registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert fake.gets == []
    assert fake.streams == []


@pytest.mark.parametrize("dataset", ["smn", "forecast_local"])
def test_no_metadata_is_fetched_when_the_data_listing_fails(tmp_path, dataset):
    """It joins the main download, so a run without a listing changes nothing."""
    fake = _fake(collection={"assets": {"stations": {"href": f"{_SMN}/ogd-smn_meta_stations.csv"}}})
    fake.items = Mock(side_effect=FetchError("offline"))

    with pytest.raises(FetchError, match="offline"):
        registry.download(dataset, Workspace(tmp_path), fetcher=fake)

    assert fake.gets == []
    assert not Workspace(tmp_path).bronze(dataset).exists()


@pytest.mark.parametrize("killed_at", ["parameters", "stations"])
def test_metadata_damaged_before_a_killed_repair_is_repaired_by_the_next_run(tmp_path, killed_at):
    """Its old ETag was still stored, so the next run got a 304 for the damaged file and kept it."""
    script = """
import os, sys
from pathlib import Path
from foehn import registry
from foehn.workspace import Workspace
from tests.fakes import InMemoryFetcher, stac_collection, stac_item

root, killed_at, data, *metadata = sys.argv[1:]
fake = InMemoryFetcher()
fake.any_items = [stac_item("ber", data)]
fake.any_collection = stac_collection("smn", *metadata)
fake.default_body, fake.default_etag = b"whole", '"v1"'
registry.download("smn", Workspace(Path(root)), workers=1, fetcher=fake)
for path in Workspace(Path(root)).bronze("smn").glob("*_meta_*"):
    path.write_bytes(b"damaged")
get = fake.get
fake.get = lambda url, **kwargs: os._exit(9) if killed_at in url else get(url, **kwargs)
registry.download("smn", Workspace(Path(root)), workers=1, force=True, fetcher=fake)
"""
    data = f"{_SMN}/ber/ogd-smn_ber_d_recent.csv"
    metadata = [f"{_SMN}/ogd-smn_meta_{name}.csv" for name in ("parameters", "stations")]
    killed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(tmp_path), killed_at, data, *metadata],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert killed.returncode == 9, killed.stderr

    fake = _fake([stac_item("ber", data)], collection=stac_collection("smn", *metadata), body=b"whole")
    fake.default_etag = '"v1"'
    assert registry.download("smn", Workspace(tmp_path), fetcher=fake).failed == 0

    bronze = Workspace(tmp_path).bronze("smn")
    assert {(bronze / url.rsplit("/", 1)[-1]).read_bytes() for url in [data, *metadata]} == {b"whole"}
    assert read_pending(bronze) == set()


@pytest.mark.parametrize("dataset", ["smn", "surface_derived_grid"])
@pytest.mark.parametrize("wrong", [{"workers": 0}, {"workers": -1}, {"since": "yesterday"}], ids=str)
def test_a_wrong_argument_is_refused_before_anything_is_recorded(tmp_path, dataset, wrong):
    """``workers=0`` was refused by the transfer, after the files had been recorded as pending."""
    fake = _fake([stac_item("x", *(f"https://data.geo.admin.ch/x/{name}" for name in ("a.nc", "b.nc", "c.csv")))])

    with pytest.raises(ValueError, match=r"workers|since"):
        registry.download(dataset, Workspace(tmp_path), force=True, fetcher=fake, **wrong)

    assert fake.listings == []
    assert not Workspace(tmp_path).bronze(dataset).exists()


# --- download_climate_normals_zip ---


def test_normals_zip_extracts_files(tmp_path):
    zip_bytes = make_zip({"sample.txt": b"data"})
    fake = _fake(body=zip_bytes)

    download_normals_zip("climate_normals", Workspace(tmp_path), fetcher=fake)

    assert (tmp_path / "bronze" / "climate_normals" / "normwerte.zip").exists()
    assert (tmp_path / "bronze" / "climate_normals" / "sample.txt").exists()


def test_a_zip_download_holds_the_dataset_lock_while_it_publishes(tmp_path):
    """A conversion holds that lock while it reads, and publication replaces the directory it reads."""
    from foehn._locking import is_held

    out_dir = tmp_path / "bronze" / "climate_normals"
    held = []
    fake = _fake()

    def stream(url, path):
        held.append(is_held(_lock_path(out_dir)))
        path.write_bytes(make_zip({"sample.txt": b"data"}))

    fake.stream_hook = stream

    download_normals_zip("climate_normals", Workspace(tmp_path), fetcher=fake)

    assert held == [True]
    assert (out_dir / "sample.txt").exists()


def test_normals_zip_skips_a_completed_materialization(tmp_path):
    first = _fake(body=make_zip({"sample.txt": b"data"}))
    download_normals_zip("climate_normals", Workspace(tmp_path), fetcher=first)

    second = _fake(body=make_zip({"sample.txt": b"changed"}))
    download_normals_zip("climate_normals", Workspace(tmp_path), fetcher=second)

    assert second.gets == []
    assert second.streams == []


def test_normals_zip_redownloads_if_not_extracted(tmp_path):
    """A ZIP left by a run that died before extraction must not be mistaken for done."""
    out_dir = tmp_path / "bronze" / "climate_normals"
    out_dir.mkdir(parents=True)
    (out_dir / "normwerte.zip").write_bytes(b"partial-or-unextracted")

    zip_bytes = make_zip({"sample.txt": b"data"})
    fake = _fake(body=zip_bytes)

    download_normals_zip("climate_normals", Workspace(tmp_path), fetcher=fake)

    assert len(fake.streams) == 1
    assert (out_dir / "sample.txt").exists()


def test_normals_zip_force_redownloads(tmp_path):
    out_dir = tmp_path / "bronze" / "climate_normals"
    out_dir.mkdir(parents=True)
    (out_dir / "old.txt").write_bytes(b"stale")

    zip_bytes = make_zip({"new.txt": b"fresh"})
    fake = _fake(body=zip_bytes)

    download_normals_zip("climate_normals", Workspace(tmp_path), force=True, fetcher=fake)

    assert len(fake.streams) == 1
    assert (out_dir / "new.txt").exists()
    assert not (out_dir / "old.txt").exists()


def test_normals_refresh_keeps_the_previous_complete_directory_on_failure(tmp_path, monkeypatch):
    out_dir = tmp_path / "bronze" / "climate_normals"
    first = _fake(body=make_zip({"old.txt": b"complete"}))
    download_normals_zip("climate_normals", Workspace(tmp_path), fetcher=first)

    def fail_after_one_member(_zip_path, staged_dir):
        (staged_dir / "new.txt").write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr("foehn.transfer.safe_extract", fail_after_one_member)
    second = _fake(body=make_zip({"new.txt": b"fresh"}))
    with pytest.raises(OSError, match="disk full"):
        download_normals_zip("climate_normals", Workspace(tmp_path), force=True, fetcher=second)

    assert (out_dir / "old.txt").read_bytes() == b"complete"
    assert not (out_dir / "new.txt").exists()


# --- the binary listing path (registry: GRIB2_GRID / RADAR_GRID) ---


def test_binary_download_saves_binary(tmp_path):
    href = "https://data.geo.admin.ch/forecast.grib2"
    fake = _fake([_stac_item(href)], body=b"GRIBdata")

    result = registry.download("forecast_icon_ch1", Workspace(tmp_path), fetcher=fake)

    assert (tmp_path / "bronze" / "forecast_icon_ch1" / "forecast.grib2").read_bytes() == b"GRIBdata"
    assert result.downloaded == 1
    assert result.filenames == ["forecast.grib2"]


def test_binary_download_skips_existing_file(tmp_path):
    href = "https://data.geo.admin.ch/forecast.grib2"
    fake = _fake([_stac_item(href)], body=b"GRIBdata")
    out_dir = tmp_path / "bronze" / "forecast_icon_ch1"
    out_dir.mkdir(parents=True)
    (out_dir / "forecast.grib2").write_bytes(b"existing")

    registry.download("forecast_icon_ch1", Workspace(tmp_path), fetcher=fake)

    assert fake.streams == []
    assert (out_dir / "forecast.grib2").read_bytes() == b"existing"


def _one_item_per_file(*names):
    """GRIB2 forecasts are one STAC item per file, listed oldest first like the API."""
    return [
        {
            "id": name.split(".")[0],
            "assets": {"data": {"href": f"https://data.geo.admin.ch/{name}"}},
            "properties": {"updated": "2026-01-01T00:00:00Z"},
        }
        for name in names
    ]


def test_grib2_download_fetches_the_control_member_of_the_newest_run(tmp_path):
    """Stopping at the first page of the oldest-first listing fetched the oldest run, at lead 0."""
    fake = _fake(
        _one_item_per_file(
            "icon-ch1-eps-202610281200-0-t_2m-ctrl.grib2",
            "icon-ch1-eps-202610281200-0-t_2m-perturb.grib2",
            "icon-ch1-eps-202610290900-0-t_2m-ctrl.grib2",
            "icon-ch1-eps-202610290900-0-t_2m-perturb.grib2",
            "icon-ch1-eps-202610290900-1-t_2m-ctrl.grib2",
        ),
        body=b"GRIBdata",
    )

    result = registry.download("forecast_icon_ch1", Workspace(tmp_path), fetcher=fake)

    assert sorted(result.filenames) == [
        "icon-ch1-eps-202610290900-0-t_2m-ctrl.grib2",
        "icon-ch1-eps-202610290900-1-t_2m-ctrl.grib2",
    ]


def test_grib2_download_passes_over_a_run_that_is_still_publishing(tmp_path):
    """A run is published lead by lead over more than an hour, and max() took the stub."""
    fake = _fake(
        _one_item_per_file(
            *(
                f"icon-ch1-eps-{run}-{lead}-t_2m-ctrl.grib2"
                for run in ("202610310900", "202610311200")
                for lead in (0, 1, 2)
            ),
            "icon-ch1-eps-202610311500-0-t_2m-ctrl.grib2",  # the newest run, one lead in
        ),
        body=b"GRIBdata",
    )

    result = registry.download("forecast_icon_ch1", Workspace(tmp_path), fetcher=fake)

    assert sorted(result.filenames) == [f"icon-ch1-eps-202610311200-{lead}-t_2m-ctrl.grib2" for lead in (0, 1, 2)]


@pytest.mark.parametrize(
    ("dataset", "name"),
    [
        ("forecast_icon_ch1", "icon-ch1-eps-202610290900-0-t_2m-ctrl.grib2"),
        ("radar_precip", "cpc2630112000_00060.001.h5"),
    ],
)
def test_ephemeral_downloads_walk_the_whole_listing_uncached(tmp_path, dataset, name):
    """A truncated listing reaches only the oldest items; a cached one can hide the newest."""
    fake = _fake(_one_item_per_file(name), body=b"data")

    registry.download(dataset, Workspace(tmp_path), fetcher=fake)

    assert fake.listings
    assert {cache for _, cache, _ in fake.listings} == {False}


# --- the static listing path (registry: NETCDF_GRID) ---


def test_static_download_saves_nc_file(tmp_path):
    fake = _fake([{"id": "g1", "assets": {"data": {"href": "https://data.geo.admin.ch/grid.nc"}}, "properties": {}}])
    fake.default_body = b"\x89HDF"

    result = registry.download("surface_derived_grid", Workspace(tmp_path), fetcher=fake)

    assert (tmp_path / "bronze" / "surface_derived_grid" / "grid.nc").exists()
    assert result.downloaded == 1
    assert result.filenames == ["grid.nc"]


def test_static_download_skips_existing_file(tmp_path):
    fake = _fake([{"id": "g1", "assets": {"data": {"href": "https://data.geo.admin.ch/grid.nc"}}, "properties": {}}])

    out_dir = tmp_path / "bronze" / "surface_derived_grid"
    out_dir.mkdir(parents=True)
    (out_dir / "grid.nc").write_bytes(b"existing")

    result = registry.download("surface_derived_grid", Workspace(tmp_path), fetcher=fake)

    assert fake.gets == []
    assert fake.streams == []
    assert result.downloaded == 0
    assert result.skipped == 1


def test_static_download_since_filter(tmp_path):
    """Items older than `since` whose file is on disk are skipped without any HTTP call."""
    fake = _fake(
        [
            {
                "id": "g1",
                "assets": {"data": {"href": "https://data.geo.admin.ch/grid.nc"}},
                "properties": {"updated": "2025-06-01T00:00:00Z"},
            }
        ]
    )

    workspace = Workspace(tmp_path)
    workspace.bronze("surface_derived_grid").mkdir(parents=True)
    (workspace.bronze("surface_derived_grid") / "grid.nc").write_bytes(b"x")

    result = registry.download("surface_derived_grid", workspace, since="2026-01-01T00:00:00Z", fetcher=fake)

    assert fake.gets == []
    assert fake.streams == []
    assert result.downloaded == 0
    assert result.filenames == []


# --- The indoor scenarios ZIP ---


def test_indoor_zip_downloads_and_extracts(tmp_path):
    """The collection ships one .csv.zip rather than per-station assets."""
    zip_bytes = make_zip({"ABE_2020_RCP26_a.csv": b"time.yy,x\n2020,1\n"})
    fake = _fake(items=[stac_item("i", "https://data.geo.admin.ch/x/indoor.zip")], body=zip_bytes)

    result = download_indoor_zip("climate_scenarios_indoor", Workspace(tmp_path), fetcher=fake)

    out_dir = tmp_path / "bronze" / "climate_scenarios_indoor"
    assert (out_dir / "indoor.zip").exists()
    assert (out_dir / "ABE_2020_RCP26_a.csv").exists()
    assert (result.total_assets, result.downloaded, result.skipped) == (1, 1, 0)
    assert result.filenames == ["indoor.zip"]


def test_indoor_zip_skips_when_the_materialization_is_current(tmp_path):
    """The listing is checked for freshness, but a current Archive Asset is not fetched."""
    item = stac_item("i", "https://data.geo.admin.ch/x/indoor.zip")
    first = _fake(items=[item], body=make_zip({"ABE_2020_RCP26_a.csv": b"extracted"}))
    download_indoor_zip("climate_scenarios_indoor", Workspace(tmp_path), fetcher=first)

    second = _fake(items=[item])
    result = download_indoor_zip("climate_scenarios_indoor", Workspace(tmp_path), fetcher=second)

    assert second.streams == []
    assert len(second.listings) == 1
    assert (result.total_assets, result.downloaded, result.skipped) == (1, 0, 1)


def test_indoor_zip_refreshes_when_the_archive_asset_is_newer(tmp_path):
    href = "https://data.geo.admin.ch/x/indoor.zip"
    first = _fake(
        items=[stac_item("i", href, updated="2026-01-01T00:00:00Z")],
        body=make_zip({"ABE_2020_RCP26_a.csv": b"old"}),
    )
    download_indoor_zip("climate_scenarios_indoor", Workspace(tmp_path), fetcher=first)

    second = _fake(
        items=[stac_item("i", href, updated="2026-02-01T00:00:00Z")],
        body=make_zip({"ABE_2020_RCP26_a.csv": b"new"}),
    )
    result = download_indoor_zip("climate_scenarios_indoor", Workspace(tmp_path), fetcher=second)

    out = tmp_path / "bronze" / "climate_scenarios_indoor" / "ABE_2020_RCP26_a.csv"
    assert result.downloaded == 1
    assert out.read_bytes() == b"new"


def test_indoor_zip_force_redownloads_over_an_extracted_directory(tmp_path):
    """``force`` is what the CLI's --full-refresh reaches for; it must beat the skip."""
    out_dir = tmp_path / "bronze" / "climate_scenarios_indoor"
    out_dir.mkdir(parents=True)
    (out_dir / "ABE_2020_RCP26_a.csv").write_bytes(b"stale")
    zip_bytes = make_zip({"ABE_2020_RCP26_a.csv": b"fresh"})
    fake = _fake(items=[stac_item("i", "https://data.geo.admin.ch/x/indoor.zip")], body=zip_bytes)

    result = download_indoor_zip("climate_scenarios_indoor", Workspace(tmp_path), force=True, fetcher=fake)

    assert result.downloaded == 1
    assert (out_dir / "ABE_2020_RCP26_a.csv").read_bytes() == b"fresh"


def test_indoor_zip_reports_nothing_when_the_collection_has_no_archive(tmp_path):
    """An empty result rather than an exception: the run reports it and carries on."""
    fake = _fake(items=[stac_item("i", "https://data.geo.admin.ch/x/notes.txt")])

    result = download_indoor_zip("climate_scenarios_indoor", Workspace(tmp_path), fetcher=fake)

    assert result == DownloadResult(listed_nothing=True)
    assert fake.streams == []


def test_a_partial_grid_download_records_the_mix_it_leaves(tmp_path):
    """foehn.download() writes into the directory a grid read opens from.

    It replaces several files one at a time, so it has the same middle a refresh
    for a read has — and while only the read path spoke the coherence protocol,
    a download running beside it produced exactly that mixed set with nothing on
    disk to say so.
    """
    from foehn import coherence, registry

    out_dir = tmp_path / "bronze" / "surface_derived_grid"
    out_dir.mkdir(parents=True)
    first, second = out_dir / "a_rhiresd.nc", out_dir / "b_rhiresd.nc"
    first.write_bytes(b"generation one")
    second.write_bytes(b"generation one")

    hrefs = [f"https://data.geo.admin.ch/x/{p.name}" for p in (first, second)]
    fake = InMemoryFetcher()
    fake.any_items = [
        {"assets": {"d": {"href": h}}, "properties": {"updated": "2100-01-01T00:00:00+00:00"}} for h in hrefs
    ]
    fake.default_body = b"generation two"
    fake.fail(hrefs[1])

    registry.download(
        "surface_derived_grid",
        Workspace(tmp_path),
        time_slice=["recent"],
        since=None,
        workers=1,
        force=False,
        fetcher=fake,
    )

    # The download left a set it cannot vouch for, and said so.
    assert coherence.blocked(out_dir, [first.name, second.name])


def test_a_complete_grid_download_leaves_nothing_marked(tmp_path):
    from foehn import coherence, registry

    out_dir = tmp_path / "bronze" / "surface_derived_grid"
    out_dir.mkdir(parents=True)
    names = ["a_rhiresd.nc", "b_rhiresd.nc"]
    for name in names:
        (out_dir / name).write_bytes(b"generation one")

    hrefs = [f"https://data.geo.admin.ch/x/{n}" for n in names]
    fake = InMemoryFetcher()
    fake.any_items = [
        {"assets": {"d": {"href": h}}, "properties": {"updated": "2100-01-01T00:00:00+00:00"}} for h in hrefs
    ]
    fake.default_body = b"generation two"

    registry.download(
        "surface_derived_grid",
        Workspace(tmp_path),
        time_slice=["recent"],
        since=None,
        workers=1,
        force=False,
        fetcher=fake,
    )

    assert not coherence.blocked(out_dir, names)
    assert not (out_dir / MARKER).exists()


def test_one_failed_file_costs_only_itself_on_the_next_run(tmp_path):
    """Marking the whole set made one 404 cost every file of it on the next run.

    For the 5-minute radar job that was a whole day of composites.
    """
    collection = "ch.meteoschweiz.ogd-radar-hail"
    hrefs = [f"https://data.geo.admin.ch/{collection}/x/bzc26304{hour:02d}00vl.801.h5" for hour in range(5)]

    def listing(restated=None):
        assets = {f"a{i}": {"href": href} for i, href in enumerate(hrefs)}
        if restated:
            assets["a0"]["updated"] = restated
        return [{"id": "2026-10-31", "assets": assets, "properties": {"updated": "2026-01-01T00:00:00Z"}}]

    fake = _fake(listing(), body=b"h5")
    workspace = Workspace(tmp_path)
    registry.download("radar_hail", workspace, fetcher=fake)

    fake.any_items = listing(restated="2100-01-01T00:00:00Z")  # upstream restates one file...
    fake.fail(hrefs[0])  # ...and fetching it fails once
    assert registry.download("radar_hail", workspace, fetcher=fake).failed == 1

    fake.errors.clear()
    fake.streams.clear()
    registry.download("radar_hail", workspace, fetcher=fake)

    assert fake.streams == [hrefs[0]]


def test_download_takes_a_single_time_slice_as_load_does(tmp_path):
    """A bare string was iterated character by character, so "historical" matched no slice at all."""
    base = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ber/"
    names = ["ogd-smn_ber_d_historical.csv", "ogd-smn_ber_d_recent.csv", "ogd-smn_ber_m.csv"]
    fake = _fake([stac_item("ber", *(base + name for name in names))])

    result = registry.download("smn", Workspace(tmp_path), time_slice="historical", fetcher=fake)

    assert sorted(result.filenames) == ["ogd-smn_ber_d_historical.csv", "ogd-smn_ber_m.csv"]


def test_download_refuses_an_unknown_time_slice(tmp_path):
    """A typo selected no slice, and the unsliced files alone came back as the answer."""
    with pytest.raises(ValueError, match="Invalid time_slice"):
        registry.download("smn", Workspace(tmp_path), time_slice=["histroical"], fetcher=_fake([]))


def test_a_retry_does_not_clear_a_cache_it_never_repaired(tmp_path):
    """A retry can find every file "current" and repair nothing.

    The collection may state no ``updated`` at all, or the half-written file's
    mtime may already be newer than it. Skipping the lot then counts as success,
    and clearing the marker on that released a cache still holding two
    generations.
    """
    from foehn import coherence, registry

    out_dir = tmp_path / "bronze" / "surface_derived_grid"
    out_dir.mkdir(parents=True)
    first, second = out_dir / "a_rhiresd.nc", out_dir / "b_rhiresd.nc"
    first.write_bytes(b"generation one")
    second.write_bytes(b"generation one")
    hrefs = [f"https://data.geo.admin.ch/x/{p.name}" for p in (first, second)]

    def download(fetcher):
        registry.download(
            "surface_derived_grid",
            Workspace(tmp_path),
            time_slice=["recent"],
            since=None,
            workers=1,
            force=False,
            fetcher=fetcher,
        )

    # A partial run leaves the set half-replaced and marked.
    partial = InMemoryFetcher()
    partial.any_items = [
        {"assets": {"d": {"href": h}}, "properties": {"updated": "2100-01-01T00:00:00+00:00"}} for h in hrefs
    ]
    partial.default_body = b"generation two"
    partial.fail(hrefs[1])
    download(partial)
    assert coherence.blocked(out_dir, [first.name, second.name])

    # The retry sees a collection with no usable "updated": everything current.
    undated = InMemoryFetcher()
    undated.any_items = [{"assets": {"d": {"href": h}}} for h in hrefs]
    undated.default_body = b"generation two"
    download(undated)

    # Either it actually repaired the set, or it left the marker standing.
    repaired = first.read_bytes() == second.read_bytes() == b"generation two"
    assert repaired, "a retry that cleared the marker must have refetched the marked files"
    assert not coherence.blocked(out_dir, [first.name, second.name])


def test_forcing_a_refresh_works_for_a_kind_with_no_skip_rule():
    """Some kinds fetch everything every time; forcing must still mean forcing."""
    from pathlib import Path

    from foehn.transfer import skip_except

    decide = skip_except(None, {"a.nc"})

    assert decide(None, Path("a.nc")) is False
    assert decide(None, Path("b.nc")) is False


def test_concurrent_csv_refreshes_of_one_dataset_cannot_split_file_and_etag(tmp_path):
    """An older response replaced a newer file, then the newer run committed its ETag.

    Every later refresh then got a 304 and kept the stale bytes. Same-Dataset
    refreshes now run one at a time from ETag snapshot to commit.
    """
    import threading

    from foehn.state import load_etags

    url = "https://data.geo.admin.ch/ogd-smn_tst_d_recent.csv"
    in_first_get, release_first, second_got = threading.Event(), threading.Event(), threading.Event()

    class _Held(InMemoryFetcher):
        def get(self, href, *, etag=None, timeout=60):
            if href == url:
                in_first_get.set()
                assert release_first.wait(5)
            return super().get(href, etag=etag, timeout=timeout)

    class _Watched(InMemoryFetcher):
        def get(self, href, *, etag=None, timeout=60):
            if href == url:
                second_got.set()
            return super().get(href, etag=etag, timeout=timeout)

    first, second = _Held(), _Watched()
    for fake, body, etag in ((first, b"value\nold\n", '"old"'), (second, b"value\nnew\n", '"new"')):
        fake.any_items = [_stac_item(url)]
        fake.any_collection = {"assets": {}}
        fake.add_body(url, body, etag=etag)
    workspace = Workspace(tmp_path)

    runs = [
        threading.Thread(target=registry.download, args=("smn", workspace), kwargs={"fetcher": first}),
        threading.Thread(target=registry.download, args=("smn", workspace), kwargs={"fetcher": second}),
    ]
    runs[0].start()
    assert in_first_get.wait(5)
    runs[1].start()
    assert not second_got.wait(0.3)  # held back until the first run has committed
    release_first.set()
    for run in runs:
        run.join(10)

    body = (workspace.bronze("smn") / "ogd-smn_tst_d_recent.csv").read_bytes()
    assert (body, load_etags(workspace)[url]) == (b"value\nnew\n", '"new"')


def test_asset_revision_after_cursor_refreshes_radar_with_unchanged_parent(tmp_path):
    url = "https://data.geo.admin.ch/rzc26130000000.h5"
    item = _stac_item(url, updated="2026-01-01T00:00:00Z")
    fake = _fake([item], body=b"original")
    workspace = Workspace(tmp_path)
    registry.download("radar_precip", workspace, fetcher=fake)

    item["assets"]["data"]["updated"] = "2026-01-03T00:00:00Z"
    fake.default_body = b"corrected"
    result = registry.download("radar_precip", workspace, since="2026-01-02T00:00:00Z", fetcher=fake)

    assert result.downloaded == 1
    assert (workspace.bronze("radar_precip") / "rzc26130000000.h5").read_bytes() == b"corrected"


def test_older_listing_cannot_prune_a_concurrent_download(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from foehn._locking import is_held

    listed, resume = Event(), Event()
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("smn")
    ber = f"{_SMN}/ogd-smn_ber_d_recent.csv"
    zur = f"{_SMN}/ogd-smn_zur_d_recent.csv"

    class HeldListing(InMemoryFetcher):
        def items(self, *args, **kwargs):
            items = super().items(*args, **kwargs)
            listed.set()
            assert resume.wait(5)
            return items

    older = HeldListing(items={"ch.meteoschweiz.ogd-smn": [stac_item("ber", ber)]})
    older.any_collection = {}
    older.default_body = b"value\n1\n"
    newer = _fake([stac_item("ber", ber), stac_item("zur", zur)])
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(registry.download, "smn", workspace, fetcher=older)
        try:
            assert listed.wait(5)
            # The first run owns the listing it will use to prune.
            assert is_held(_lock_path(bronze))
            second = pool.submit(registry.download, "smn", workspace, fetcher=newer)
        finally:
            resume.set()
        assert first.result().failed == second.result().failed == 0

    assert (bronze / "ogd-smn_zur_d_recent.csv").is_file()


def test_cli_incremental_retry_repairs_a_failed_forced_csv(tmp_path, fetcher):
    from foehn.cli import main
    from foehn.state import load_cursor

    url = "https://data.geo.admin.ch/x/ogd-smn_tst_d_recent.csv"
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [stac_item("tst", url, updated="2020-01-01T00:00:00Z")]
    fetcher.add_body(url, b"value\n1\n", etag="v1")
    args = ["download", "smn", "--no-parquet", "--data-dir", str(tmp_path)]
    main(args)
    workspace = Workspace(tmp_path)
    assert load_cursor(workspace, "smn", ["recent"]) is not None
    cached = workspace.bronze("smn") / "ogd-smn_tst_d_recent.csv"
    cached.write_text("damaged")

    fetcher.fail(url, FetchError("offline"))
    with pytest.raises(SystemExit):
        main([*args, "--full-refresh"])
    fetcher.errors.clear()
    fetcher.gets.clear()

    main(args)

    assert fetcher.gets == [url]
    assert cached.read_bytes() == b"value\n1\n"
    fetcher.gets.clear()
    main(args)
    assert fetcher.gets == []  # a successful repair clears its persistent retry state


def test_incremental_retry_repairs_pending_grid_files_before_filtering(tmp_path):
    from foehn import coherence

    urls = [f"https://data.geo.admin.ch/x/{name}.nc" for name in ("a", "b")]
    fake = _fake([stac_item("grid", *urls, updated="2020-01-01T00:00:00Z")], body=b"old")
    workspace = Workspace(tmp_path)
    registry.download("surface_derived_grid", workspace, fetcher=fake)
    fake.default_body = b"fresh"
    fake.fail(urls[1], FetchError("offline"))
    assert registry.download("surface_derived_grid", workspace, force=True, fetcher=fake).failed == 1
    fake.errors.clear()
    fake.streams.clear()

    result = registry.download("surface_derived_grid", workspace, since="2021-01-01T00:00:00Z", fetcher=fake)

    assert result.failed == 0
    assert fake.streams == [urls[1]]  # the forced refresh had finished the other
    assert not coherence.blocked(workspace.bronze("surface_derived_grid"), ["a.nc", "b.nc"])
    assert (workspace.bronze("surface_derived_grid") / "b.nc").read_bytes() == b"fresh"


def test_forced_download_respects_an_explicit_since(tmp_path):
    url = "https://data.geo.admin.ch/x/ogd-smn_tst_d_recent.csv"
    fake = _fake([stac_item("tst", url)], body=b"old")
    workspace = Workspace(tmp_path)
    registry.download("smn", workspace, fetcher=fake)
    fake.default_body = b"fresh"

    result = registry.download("smn", workspace, since="2027-01-01T00:00:00Z", force=True, fetcher=fake)

    assert result.downloaded == 0
    assert (workspace.bronze("smn") / "ogd-smn_tst_d_recent.csv").read_bytes() == b"old"


@pytest.mark.parametrize("force", [False, True])
def test_archive_crash_recovery_preserves_the_previous_generation_offline(tmp_path, force):
    import subprocess
    import sys

    from foehn.collections import CLIMATE_NORMALS_ZIP_URL

    # Kill a real publication in the gap between its two renames. An ordinary
    # exception would run rollback and would not reproduce process termination.
    script = """
import io
import os
import sys
import zipfile
from pathlib import Path
from foehn.downloads import download_normals_zip
from foehn.workspace import Workspace
from tests.fakes import InMemoryFetcher
workspace = Workspace(Path(sys.argv[1]))
target = workspace.bronze('climate_normals')
body = io.BytesIO()
with zipfile.ZipFile(body, 'w') as archive:
    archive.writestr('sample.txt', 'previous complete data')
fetcher = InMemoryFetcher()
fetcher.default_body = body.getvalue()
download_normals_zip('climate_normals', workspace, fetcher=fetcher)
replace = Path.replace
def interrupted(path, destination):
    result = replace(path, destination)
    if path == target:
        os._exit(73)
    return result
Path.replace = interrupted
download_normals_zip('climate_normals', workspace, force=True, fetcher=fetcher)
"""
    killed = subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=False)  # noqa: S603
    assert killed.returncode == 73
    workspace = Workspace(tmp_path)
    target = workspace.bronze("climate_normals")
    backup = target.with_name(".foehn-previous-climate_normals")
    assert (backup / "sample.txt").read_text() == "previous complete data"

    offline = _fake()
    offline.fail(CLIMATE_NORMALS_ZIP_URL, FetchError("offline"))
    # Forced or not: the killed refresh was a repair, and it is still unfinished.
    with pytest.raises(FetchError, match="offline"):
        download_normals_zip("climate_normals", workspace, force=force, fetcher=offline)

    assert (target / "sample.txt").read_text() == "previous complete data"
    assert not backup.exists()


# --- a grid download that stops part-way ---

_GRIDS = {
    "surface_derived_grid": [f"m{month:02}_rhiresd.nc" for month in range(1, 7)],
    "forecast_icon_ch1": [f"icon-ch1-eps-202612220600-{lead}-t_2m-ctrl.grib2" for lead in range(6)],
    "radar_hail": [f"bzc26356{hour:02}00vl.801.h5" for hour in range(6)],
}


def _grid_listing(dataset, *, updated="2026-12-22T06:00:00Z", names=None):
    urls = [f"https://data.geo.admin.ch/{COLLECTIONS[dataset]}/x/{name}" for name in names or _GRIDS[dataset]]
    dated = {"updated": updated} if updated else {}
    return urls, [{"id": url, "assets": {"d": {"href": url}}, "properties": dated} for url in urls]


def _read_offline(dataset, workspace, match):
    offline = InMemoryFetcher()
    offline.fail(COLLECTIONS[dataset])
    reader = registry.spec(dataset).grid
    return ensure_grid_files(dataset, workspace, suffixes=reader.suffixes, match=match, fetcher=offline)


@pytest.mark.parametrize("stop", [FetchError("timed out"), KeyboardInterrupt()], ids=["failure", "interrupt"])
@pytest.mark.parametrize("held", [False, True], ids=["first download", "restated upstream"])
@pytest.mark.parametrize(("dataset", "match"), zip(_GRIDS, ["rhiresd", "t_2m", "bzc"], strict=True))
def test_a_grid_download_that_stopped_fetches_only_the_rest(tmp_path, dataset, match, held, stop):
    """One failed file cost a forecast run of 3,500 files and 8 GB all over again."""
    workspace = Workspace(tmp_path)
    urls, items = _grid_listing(dataset)
    if held:
        registry.download(dataset, workspace, fetcher=_fake(items, body=b"old"))
        urls, items = _grid_listing(dataset, updated="2026-12-22T09:00:00Z")
    fake = _fake(items, body=b"new")
    fake.fail(urls[3], stop)

    with contextlib.suppress(KeyboardInterrupt):
        registry.download(dataset, workspace, workers=1, fetcher=fake)

    arrived = {url for url in urls if _content(workspace, dataset, url) == b"new"}
    assert arrived
    with pytest.raises(FetchError, match="mixes file generations" if held else "is incomplete"):
        _read_offline(dataset, workspace, match)

    fake.errors.clear()
    fake.streams.clear()
    assert registry.download(dataset, workspace, fetcher=fake).failed == 0
    assert set(fake.streams) == set(urls) - arrived
    with pytest.warns(UserWarning, match="locally cached"):
        assert {path.read_bytes() for path in _read_offline(dataset, workspace, match)} == {b"new"}


def _content(workspace, dataset, url):
    path = workspace.bronze(dataset) / url.rsplit("/", 1)[-1]
    return path.read_bytes() if path.exists() else None


@pytest.mark.parametrize("how", ["download", "read"])
def test_a_killed_grid_refresh_fetches_only_the_rest(tmp_path, how):
    """A killed process reaches no handler, so what finished has to be on record already."""
    script = """
import os, sys, time
from pathlib import Path
from foehn import coherence, registry
from foehn.bronze import read_pending
from foehn.gridfiles import ensure_grid_files
from foehn.workspace import Workspace
from tests.fakes import InMemoryFetcher, stac_item

coherence._SAVE_COST_FACTOR = 0  # record every file as it finishes
workspace, how, urls = Workspace(Path(sys.argv[1])), sys.argv[2], sys.argv[3:]
fake = InMemoryFetcher()
fake.any_items = [stac_item("grids", *urls, updated="2026-12-22T06:00:00Z")]
last = urls[-1].rsplit("/", 1)[-1]

def stream(url, path):
    if url == urls[-1]:
        deadline = time.monotonic() + 20
        while read_pending(workspace.bronze("surface_derived_grid")) != {last}:
            if time.monotonic() > deadline:
                os._exit(3)
            time.sleep(0.01)
        os._exit(9)
    path.write_bytes(b"x")

fake.stream_hook = stream
if how == "read":
    ensure_grid_files("surface_derived_grid", workspace, match="rhiresd", fetcher=fake)
else:
    registry.download("surface_derived_grid", workspace, workers=1, fetcher=fake)
"""
    urls, items = _grid_listing("surface_derived_grid")
    killed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(tmp_path), how, *urls],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert killed.returncode == 9, killed.stderr

    workspace = Workspace(tmp_path)
    with pytest.raises(FetchError, match="is incomplete"):
        _read_offline("surface_derived_grid", workspace, "rhiresd")
    fake = _fake(items)
    registry.download("surface_derived_grid", workspace, fetcher=fake)
    assert fake.streams == [urls[-1]]


def test_undated_grid_files_are_all_fetched_again_after_a_failure(tmp_path):
    """With no date the next run cannot tell a finished file from a later generation."""
    workspace = Workspace(tmp_path)
    urls, items = _grid_listing("surface_derived_grid", updated=None)
    fake = _fake(items)
    fake.fail(urls[-1])
    registry.download("surface_derived_grid", workspace, fetcher=fake)

    fake.errors.clear()
    fake.streams.clear()
    registry.download("surface_derived_grid", workspace, fetcher=fake)
    assert set(fake.streams) == set(urls)


@pytest.mark.parametrize("how", ["download", "read"])
def test_a_file_withdrawn_before_it_arrived_does_not_hold_up_offline_reads(tmp_path, how):
    """Nothing delivers it any more, so waiting for it refused the complete set for good."""
    workspace = Workspace(tmp_path)
    urls, items = _grid_listing("surface_derived_grid")
    fake = _fake(items)
    fake.fail(urls[-1])
    registry.download("surface_derived_grid", workspace, fetcher=fake)

    fake.any_items = items[:-1]
    if how == "download":
        registry.download("surface_derived_grid", workspace, fetcher=fake)
    else:
        ensure_grid_files("surface_derived_grid", workspace, match="rhiresd", fetcher=fake)

    with pytest.warns(UserWarning, match="locally cached"):
        assert len(_read_offline("surface_derived_grid", workspace, "rhiresd")) == len(urls) - 1


def test_an_empty_listing_does_not_forget_what_is_still_missing(tmp_path):
    """An empty Collection says nothing about which files were withdrawn."""
    workspace = Workspace(tmp_path)
    urls, items = _grid_listing("surface_derived_grid")
    fake = _fake(items)
    fake.fail(urls[-1])
    registry.download("surface_derived_grid", workspace, fetcher=fake)

    registry.download("surface_derived_grid", workspace, fetcher=_fake([]))

    with pytest.raises(FetchError, match="is incomplete"):
        _read_offline("surface_derived_grid", workspace, "rhiresd")


# --- an interrupted download ---


def _interruptible(count=6):
    """A listing of *count* CSVs, each with an ETag, whose last one can be interrupted."""
    urls = [f"https://data.geo.admin.ch/ogd-smn_s{i:02}_d_recent.csv" for i in range(count)]
    fake = _fake([_stac_item(url) for url in urls])
    for url in urls:
        fake.etags[url] = f"etag-{url}"
    return fake, urls


def test_an_interrupted_download_resumes_where_it_stopped(tmp_path):
    """ETags were saved only at the end, so the rerun fetched every finished file again."""
    workspace = Workspace(tmp_path)
    fake, urls = _interruptible()
    fake.fail(urls[-1], KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        registry.download("smn", workspace, workers=1, fetcher=fake)

    assert set(load_etags(workspace)) == set(urls[:-1])

    fake.errors.clear()
    result = registry.download("smn", workspace, workers=1, fetcher=fake)
    assert (result.downloaded, result.skipped) == (1, len(urls) - 1)


def test_an_interrupted_forced_refresh_repeats_only_what_it_did_not_reach(tmp_path):
    """A forced file is marked for repair until it is replaced, so finishing one must clear it."""
    workspace = Workspace(tmp_path)
    fake, urls = _interruptible()
    registry.download("smn", workspace, workers=1, fetcher=fake)
    fake.fail(urls[-1], KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        registry.download("smn", workspace, workers=1, force=True, fetcher=fake)

    assert set(load_etags(workspace)) == set(urls[:-1])
    assert read_pending(workspace.bronze("smn")) == {urls[-1].rsplit("/", 1)[-1]}

    fake.errors.clear()
    result = registry.download("smn", workspace, workers=1, fetcher=fake)
    assert result.filenames == [urls[-1].rsplit("/", 1)[-1]]
    assert read_pending(workspace.bronze("smn")) == set()


def test_an_interrupt_outranks_a_failure_to_save_its_progress(tmp_path, caplog):
    """The OSError took the interrupt's place, so the caller saw a failed Dataset, not Ctrl-C."""
    fake, urls = _interruptible(count=2)
    fake.fail(urls[-1], KeyboardInterrupt())

    with (
        patch("foehn.state.write_text", side_effect=OSError("disk full")),
        caplog.at_level("WARNING", logger="foehn"),
        pytest.raises(KeyboardInterrupt),
    ):
        registry.download("smn", Workspace(tmp_path), workers=1, fetcher=fake)

    assert "Could not save the progress of smn: disk full" in caplog.text


def test_a_disk_that_stays_full_is_not_reported_for_every_file(tmp_path, caplog):
    fake, _ = _interruptible(count=30)

    with (
        patch("foehn.state.write_text", side_effect=OSError("disk full")),
        caplog.at_level("WARNING", logger="foehn"),
        pytest.raises(OSError, match="disk full"),
    ):
        registry.download("smn", Workspace(tmp_path), workers=1, fetcher=fake)

    assert caplog.text.count("Could not save the progress") == 2  # the first file, and the end


def test_a_killed_csv_download_resumes_where_it_stopped(tmp_path):
    """Ctrl-C kept the ETags of what had finished, but a killed process reaches no handler."""
    script = """
import os, sys, time
from pathlib import Path
from foehn import coherence, registry
from foehn.state import load_etags
from foehn.workspace import Workspace
from tests.fakes import InMemoryFetcher, stac_item

coherence._SAVE_COST_FACTOR = 0  # record every file as it finishes
workspace, urls = Workspace(Path(sys.argv[1])), sys.argv[2:]
fake = InMemoryFetcher()
fake.any_items, fake.any_collection = [stac_item("s", *urls)], {"assets": {}}
fake.default_body, fake.default_etag = b"a;b", "etag"
get = fake.get

def killed_at_the_last(url, **kwargs):
    if url == urls[-1]:
        deadline = time.monotonic() + 10
        while set(load_etags(workspace)) != set(urls[:-1]):
            if time.monotonic() > deadline:
                os._exit(3)
            time.sleep(0.01)
        os._exit(9)
    return get(url, **kwargs)

fake.get = killed_at_the_last
registry.download("smn", workspace, workers=1, fetcher=fake)
"""
    fake, urls = _interruptible()
    fake.etags, fake.default_etag = {}, "etag"
    killed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(tmp_path), *urls],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert killed.returncode == 9, killed.stderr

    result = registry.download("smn", Workspace(tmp_path), fetcher=fake)
    assert (result.downloaded, result.skipped) == (1, len(urls) - 1)


def test_a_file_is_released_only_once_its_etag_is_saved(tmp_path):
    """Released first, a killed process left a file nothing vouched for."""
    workspace = Workspace(tmp_path)
    fake, urls = _interruptible(count=4)
    clear, unsaved = coherence.clear, []

    def checked(out_dir, names):
        stored = {url.rsplit("/", 1)[-1] for url in load_etags(workspace)}
        unsaved.extend(set(names) - stored)
        clear(out_dir, names)

    with patch("foehn.coherence.clear", checked):
        registry.download("smn", workspace, workers=1, fetcher=fake)

    assert unsaved == []
    assert set(load_etags(workspace)) == set(urls)


def test_a_repair_stays_pending_when_its_etag_could_not_be_saved(tmp_path):
    workspace = Workspace(tmp_path)
    fake, urls = _interruptible(count=2)
    registry.download("smn", workspace, workers=1, fetcher=fake)
    fake.fail(urls[-1], KeyboardInterrupt())

    with patch("foehn.state.write_text", side_effect=OSError("disk full")), pytest.raises(KeyboardInterrupt):
        registry.download("smn", workspace, workers=1, force=True, fetcher=fake)

    assert read_pending(workspace.bronze("smn")) == {url.rsplit("/", 1)[-1] for url in urls}


def test_a_download_that_cannot_save_its_etags_still_fails(tmp_path):
    """Only an interrupted run may shrug the save off; a finished one has to say so."""
    fake, _ = _interruptible(count=2)
    with patch("foehn.state.write_text", side_effect=OSError("disk full")), pytest.raises(OSError, match="disk full"):
        registry.download("smn", Workspace(tmp_path), workers=1, fetcher=fake)


def test_an_interrupted_metadata_pass_keeps_the_etags_it_earned(tmp_path):
    workspace = Workspace(tmp_path)
    first, last = (f"https://data.geo.admin.ch/ogd-smn_meta_{name}.csv" for name in ("parameters", "stations"))
    fake = _fake([], collection={"assets": {"p": {"href": first}, "s": {"href": last}}})
    fake.etags[first] = "etag-1"
    fake.fail(last, KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        registry.download("smn", workspace, workers=1, fetcher=fake)

    assert load_etags(workspace) == {first: "etag-1"}


# --- Forecast runs left incomplete ---


def _publish_run(fake, run, *, previous=()):
    """Add one two-parameter run to the listing, and return its URLs."""
    urls = [f"https://data.geo.admin.ch/vnut12.lssw.{run}.{name}.csv" for name in ("temp", "rain")]
    for url, name in zip(urls, ("temp", "rain"), strict=True):
        fake.add_body(url, f"point_id;point_type_id;Date;{name}\n1;1;202612211200;{int(run[-4:-2])}\n")
    fake.add_items(COLLECTIONS["forecast_local"], [stac_item("day", *previous, *urls)])
    return urls


def test_partial_forecast_runs_do_not_displace_the_complete_one(tmp_path):
    """Two failed downloads in a row outnumbered the complete run, and passed for the usual size."""
    workspace = Workspace(tmp_path)
    fake = _fake([])
    listed = _publish_run(fake, "202612210000")
    assert registry.download("forecast_local", workspace, fetcher=fake).failed == 0

    for run in ("202612210300", "202612210600"):
        urls = _publish_run(fake, run, previous=listed)
        fake.fail(urls[1])
        assert registry.download("forecast_local", workspace, fetcher=fake).failed == 1
        listed += urls

    (files,) = group_csv_files(workspace.bronze("forecast_local"), "forecast_local").values()
    assert [path.name.split(".")[2] for path in files] == ["202612210000"] * 2

    # Fetched at last, the newest run is the one to convert; nothing older is left to wait for.
    fake.errors.clear()
    assert registry.download("forecast_local", workspace, fetcher=fake).failed == 0
    (files,) = group_csv_files(workspace.bronze("forecast_local"), "forecast_local").values()
    assert [path.name.split(".")[2] for path in files] == ["202612210600"] * 2
    assert read_pending(workspace.bronze("forecast_local")) == set()


@pytest.mark.parametrize("known_unfinished", [True, False])
@pytest.mark.parametrize("deleted", [0, 1, 2, 3])
def test_a_pruning_that_was_interrupted_leaves_no_run_to_convert_by_mistake(tmp_path, known_unfinished, deleted):
    """Released before they were deleted, two half-downloaded runs passed for the usual size."""
    workspace, bronze = Workspace(tmp_path), tmp_path / "bronze" / "forecast_local"
    later = ("202612210300", "202612210600")
    _bronze(tmp_path, "forecast_local", *(f"vnut12.lssw.{run}.{name}.csv" for run in later for name in ("a", "b")))
    if known_unfinished:
        coherence.mark(bronze, [f"vnut12.lssw.{run}.c.csv" for run in later])
    fake = _fake([])
    names = ("a", "b", "c")
    urls = [f"https://data.geo.admin.ch/vnut12.lssw.202612210000.{name}.csv" for name in names]
    fake.add_items(COLLECTIONS["forecast_local"], [stac_item("day", *urls)])
    unlink, calls = Path.unlink, iter(range(100))

    def interrupted(path, *args, **kwargs):
        if path.suffix == ".csv" and next(calls) == deleted:
            raise PermissionError("in use")
        unlink(path, *args, **kwargs)

    with patch.object(Path, "unlink", interrupted), pytest.raises(PermissionError):
        registry.download("forecast_local", workspace, fetcher=fake)

    (files,) = group_csv_files(bronze, "forecast_local").values()
    assert [path.name.split(".")[2] for path in files] == ["202612210000"] * 3

    # The next run finishes the job, and nothing is left waiting.
    assert registry.download("forecast_local", workspace, fetcher=fake).complete
    assert len(_files(bronze)) == 3
    assert read_pending(bronze) == set()


@pytest.mark.parametrize("stop", [0, 1, 2])
def test_an_interrupted_run_is_not_complete_on_the_strength_of_old_etags(tmp_path, stop):
    """An ETag outlives its file, and passed for proof that this download had fetched it."""
    workspace, bronze = Workspace(tmp_path), tmp_path / "bronze" / "forecast_local"
    names = [f"vnut12.lssw.202612210600.{name}.csv" for name in ("aaa", "bbb", "ccc")]
    fake = _fake(_forecast_listing(*names))
    fake.default_etag = '"v1"'
    registry.download("forecast_local", workspace, fetcher=fake)
    urls = {url.rsplit("/", 1)[1]: url for url in load_etags(workspace)}
    assert sorted(urls) == names
    for name in names:
        (bronze / name).unlink()

    fake.fail(urls[names[stop]], KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        registry.download("forecast_local", workspace, workers=1, fetcher=fake)
    assert names[stop] in read_pending(bronze) == set(names) - set(_files(bronze))
    assert group_csv_files(bronze, "forecast_local") == {}

    fake.errors.clear()
    assert registry.download("forecast_local", workspace, fetcher=fake).complete
    (files,) = group_csv_files(bronze, "forecast_local").values()
    assert [path.name for path in files] == names


def _csvs_in_use():
    """Deleting a CSV fails, as it does on Windows while a program has it open."""
    unlink = Path.unlink

    def refuse(path, *args, **kwargs):
        if path.suffix == ".csv":
            raise PermissionError("in use")
        unlink(path, *args, **kwargs)

    return patch.object(Path, "unlink", refuse)


@pytest.mark.parametrize("now", [("temp", "precip"), ("temp",)], ids=["renamed", "withdrawn"])
@pytest.mark.parametrize("others", [(), ("vnut12.lssw.202612210000.temp.csv",)], ids=["alone", "beside-another-run"])
def test_a_withdrawn_file_that_could_not_be_deleted_is_not_converted(tmp_path, others, now):
    """The selected run was converted with the old column beside the one it was renamed to."""
    workspace, bronze = Workspace(tmp_path), tmp_path / "bronze" / "forecast_local"

    def run(*names):
        return sorted(f"vnut12.lssw.202612210600.{name}.csv" for name in names)

    registry.download("forecast_local", workspace, fetcher=_fake(_forecast_listing(*run("temp", "rain"))))
    for name in others:
        (bronze / name).write_text("a;b\n1;2\n")
    fake = _fake(_forecast_listing(*run(*now)))
    with _csvs_in_use(), pytest.raises(PermissionError):
        registry.download("forecast_local", workspace, fetcher=fake)
    assert group_csv_files(bronze, "forecast_local") == {}

    assert registry.download("forecast_local", workspace, fetcher=fake).complete
    (files,) = group_csv_files(bronze, "forecast_local").values()
    assert [path.name for path in files] == _files(bronze) == run(*now)
    assert read_pending(bronze) == set()


def test_a_run_whose_pruning_was_interrupted_is_downloaded_whole_once_selected(tmp_path):
    workspace, bronze = Workspace(tmp_path), tmp_path / "bronze" / "forecast_local"
    fake = _fake([])
    first = _publish_run(fake, "202612210000")
    second = _publish_run(fake, "202612210300", previous=first)
    registry.download("forecast_local", workspace, fetcher=fake)
    damaged = bronze / second[0].rsplit("/", 1)[1]
    damaged.write_bytes(b"damaged")

    # One file of it is withdrawn, and deleting what was downloaded is cut short.
    fake.add_items(COLLECTIONS["forecast_local"], [stac_item("day", *first, second[0])])
    with _csvs_in_use(), pytest.raises(PermissionError):
        registry.download("forecast_local", workspace, fetcher=fake)
    fake.add_items(COLLECTIONS["forecast_local"], [stac_item("day", *first, *second)])
    registry.download("forecast_local", workspace, fetcher=fake)

    assert _files(bronze) == sorted(url.rsplit("/", 1)[1] for url in second)
    assert damaged.read_bytes() != b"damaged"
    assert read_pending(bronze) == set()


# --- One filename, several addresses ---


# With and without the Collection in the address: the second says nothing about whose it is.
_MOVED = pytest.mark.parametrize("folder", [f"/{COLLECTIONS['smn']}", ""], ids=["in-collection", "elsewhere"])


@_MOVED
def test_a_file_put_back_at_its_first_address_is_fetched_again(tmp_path, folder):
    """The first address answered 304 for bytes the second one had since replaced."""
    collection = COLLECTIONS["smn"]
    urls = [f"https://data.geo.admin.ch/{host}{folder}/ogd-smn_ber_d_recent.csv" for host in "ab"]
    broken = f"https://data.geo.admin.ch/{collection}/ogd-smn_zur_d_recent.csv"
    fake = _fake([])
    # A file that fails every time keeps the runs from being clean, so none of them
    # drops the ETags of what is no longer listed.
    fake.fail(broken)
    for url in urls:
        fake.add_body(url, f"station_abbr\n{url}\n", etag=f"etag-{url}")

    for day, url in enumerate((urls[0], urls[1], urls[0]), start=1):
        fake.add_items(collection, [stac_item("ber", url, broken, updated=f"2026-03-0{day}T00:00:00Z")])
        registry.download("smn", Workspace(tmp_path), since="2026-01-01T00:00:00Z", fetcher=fake)

    assert urls[0] in (Workspace(tmp_path).bronze("smn") / "ogd-smn_ber_d_recent.csv").read_text()


@_MOVED
def test_metadata_put_back_at_its_first_address_is_fetched_again(tmp_path, folder):
    """The same for the metadata files."""
    collection = COLLECTIONS["smn"]
    data = f"https://data.geo.admin.ch/{collection}/ogd-smn_ber_d_recent.csv"
    urls = [f"https://data.geo.admin.ch/{host}{folder}/ogd-smn_meta_parameters.csv" for host in "ab"]
    fake = _fake([stac_item("ber", data, updated="2026-01-01T00:00:00Z")])
    for url in urls:
        fake.add_body(url, f"parameter_shortname\n{url}\n", etag=f"etag-{url}")

    for url in (urls[0], urls[1], urls[0]):
        fake.add_collection(collection, stac_collection(collection, url))
        # Nothing new, so the run ends before it would drop the ETags of unlisted files.
        registry.download("smn", Workspace(tmp_path), since="2026-02-01T00:00:00Z", fetcher=fake)

    assert urls[0] in (Workspace(tmp_path).bronze("smn") / "ogd-smn_meta_parameters.csv").read_text()


def test_another_collections_file_of_the_same_name_keeps_its_etag(tmp_path):
    """It is saved in another directory, so nothing has replaced it."""
    theirs = f"https://data.geo.admin.ch/{COLLECTIONS['pollen']}/ogd-smn_ber_d_recent.csv"
    save_etags(Workspace(tmp_path), {theirs: '"keep"'})
    ours = f"https://data.geo.admin.ch/{COLLECTIONS['smn']}/ogd-smn_ber_d_recent.csv"
    fake = _fake([_stac_item(ours)])
    _serve(fake, etag='"v1"')

    registry.download("smn", Workspace(tmp_path), fetcher=fake)

    assert load_etags(Workspace(tmp_path)) == {theirs: '"keep"', ours: '"v1"'}


# --- Archives that need repair ---


def _archive(fake, dataset):
    """Serve *dataset*'s ZIP, and return its URL."""
    url = "https://data.geo.admin.ch/indoor.csv.zip"
    if dataset == "climate_normals":
        url = CLIMATE_NORMALS_ZIP_URL
    else:
        fake.add_items(COLLECTIONS[dataset], [stac_item("archive", url)])
    fake.add_body(url, make_zip({"a.txt": b"good", "folder/b.txt": b"good"}))
    return url


@pytest.mark.parametrize("dataset", ["climate_normals", "climate_scenarios_indoor"])
def test_a_forced_archive_refresh_that_failed_is_finished_by_the_next_run(tmp_path, dataset):
    workspace = Workspace(tmp_path)
    fake = _fake([])
    url = _archive(fake, dataset)
    registry.download(dataset, workspace, fetcher=fake)
    damaged = workspace.bronze(dataset) / "a.txt"
    damaged.write_bytes(b"dam")
    fake.fail(url)
    with pytest.raises(FetchError):
        registry.download(dataset, workspace, force=True, fetcher=fake)

    fake.errors.clear()
    assert registry.download(dataset, workspace, fetcher=fake).downloaded == 1
    assert damaged.read_bytes() == b"good"
    assert registry.download(dataset, workspace, fetcher=fake).skipped == 1


@pytest.mark.parametrize("dataset", ["climate_normals", "climate_scenarios_indoor"])
def test_a_missing_archive_member_is_restored_but_a_removed_zip_is_not_missed(tmp_path, dataset):
    workspace = Workspace(tmp_path)
    fake = _fake([])
    url = _archive(fake, dataset)
    registry.download(dataset, workspace, fetcher=fake)

    (workspace.bronze(dataset) / url.rsplit("/", 1)[-1]).unlink(missing_ok=True)
    assert registry.download(dataset, workspace, fetcher=fake).skipped == 1

    (workspace.bronze(dataset) / "folder" / "b.txt").unlink()
    assert registry.download(dataset, workspace, fetcher=fake).downloaded == 1
    assert (workspace.bronze(dataset) / "folder" / "b.txt").read_bytes() == b"good"


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("target", [".", "..", "../../shared", "smn"])
@pytest.mark.parametrize("dataset", ["climate_normals", "climate_scenarios_indoor"])
def test_an_archive_does_not_replace_a_linked_directory_that_holds_anything_else(tmp_path, dataset, target, force):
    """Publishing one replaces the whole directory: through a link to ``.``, all of Bronze."""
    data = tmp_path / "data"
    kept = [_bronze(data, "smn", "history.csv") / "history.csv", tmp_path / "shared" / "thesis.txt"]
    kept[1].parent.mkdir()
    kept[1].write_text("mine")
    link = data / "bronze" / dataset
    link.symlink_to(target, target_is_directory=True)
    before = sorted(tmp_path.rglob("*"))
    fake = _fake([])
    url = _archive(fake, dataset)

    with pytest.raises(ValueError, match="is a link to"):
        registry.download(dataset, Workspace(data), force=force, fetcher=fake)

    assert all(path.is_file() for path in kept)
    assert [path for path in sorted(tmp_path.rglob("*")) if ".foehn" not in path.name] == before
    assert url not in fake.streams


def test_a_linked_directory_that_fills_up_during_the_download_is_kept(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (tmp_path / "bronze").mkdir()
    (tmp_path / "bronze" / "climate_normals").symlink_to(shared)
    fake = _fake([])
    _archive(fake, "climate_normals")
    stream = fake.stream

    def meanwhile(*args, **kwargs):
        (shared / "thesis.txt").write_text("mine")
        return stream(*args, **kwargs)

    with patch.object(fake, "stream", meanwhile), pytest.raises(ValueError, match=r"thesis\.txt"):
        registry.download("climate_normals", Workspace(tmp_path), fetcher=fake)

    assert (shared / "thesis.txt").read_text() == "mine"


def _linked_archive(tmp_path):
    """``climate_normals`` downloaded once, through a link to a directory elsewhere."""
    shared, workspace = tmp_path / "shared", Workspace(tmp_path / "data")
    shared.mkdir()
    workspace.bronze("climate_normals").parent.mkdir(parents=True)
    workspace.bronze("climate_normals").symlink_to(shared, target_is_directory=True)
    fake = _fake([])
    _archive(fake, "climate_normals")
    registry.download("climate_normals", workspace, fetcher=fake)
    return shared, workspace, fake


@pytest.mark.parametrize("name", ["notes.txt", "folder/notes.txt", "notes/today.txt"])
@pytest.mark.parametrize("marker", ["complete", "from 0.5", "{}", "[]", '{"members": "notes.txt"}', "not json", "gone"])
def test_a_file_added_to_a_linked_archive_survives_a_refresh(tmp_path, marker, name):
    """A completed download vouched for the directory, whatever had been put there since."""
    shared, workspace, fake = _linked_archive(tmp_path)
    path = shared / ".foehn-complete.json"
    if marker == "gone":
        path.unlink()
    elif marker == "from 0.5":
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "members"}))
    elif marker != "complete":
        path.write_text(marker)
    added = shared / name
    added.parent.mkdir(exist_ok=True)
    added.write_text("mine")

    with pytest.raises(ValueError, match=name):
        registry.download("climate_normals", workspace, force=True, fetcher=fake)
    assert added.read_text() == "mine"

    # Moved out of the way, it holds nothing up.
    added.unlink()
    assert registry.download("climate_normals", workspace, force=True, fetcher=fake).downloaded == 1


def test_a_file_added_to_a_linked_archive_does_not_stop_a_run_with_nothing_to_replace(tmp_path):
    shared, workspace, fake = _linked_archive(tmp_path)
    (shared / "notes.txt").write_text("mine")

    assert registry.download("climate_normals", workspace, fetcher=fake).skipped == 1

    assert (shared / "notes.txt").read_text() == "mine"


@pytest.mark.parametrize("zip_kept", [True, False])
def test_a_linked_archive_is_replaced_whole_by_the_next_edition(tmp_path, zip_kept):
    """Files of the last edition are foehn's, and so is what a file manager leaves behind."""
    shared, workspace, fake = _linked_archive(tmp_path)
    if not zip_kept:
        (shared / "normwerte.zip").unlink()
    for name in (".DS_Store", "folder/.DS_Store", "Thumbs.db"):
        (shared / name).write_bytes(b"")
    fake.add_body(CLIMATE_NORMALS_ZIP_URL, make_zip({"c.txt": b"new"}))

    assert registry.download("climate_normals", workspace, force=True, fetcher=fake).downloaded == 1

    assert _files(shared) == ["c.txt", "normwerte.zip"]
    assert not (shared / ".DS_Store").exists()


@pytest.mark.parametrize("then", ["linked elsewhere", "removed", "replaced by a folder"])
@pytest.mark.parametrize("added", [True, False])
def test_an_archive_is_not_published_where_its_link_no_longer_leads(tmp_path, added, then):
    """The new place was judged, and the old one replaced along with what had been added to it."""
    old, new, workspace = tmp_path / "old", tmp_path / "new", Workspace(tmp_path / "data")
    old.mkdir()
    new.mkdir()
    link = workspace.bronze("climate_normals")
    link.parent.mkdir(parents=True)
    link.symlink_to(old, target_is_directory=True)
    fake = _fake([])
    _archive(fake, "climate_normals")
    stream = fake.stream

    def meanwhile(*args, **kwargs):
        if added:
            (old / "notes.txt").write_text("mine")
        link.unlink()
        if then == "linked elsewhere":
            link.symlink_to(new, target_is_directory=True)
        elif then == "replaced by a folder":
            link.mkdir()
        return stream(*args, **kwargs)

    with patch.object(fake, "stream", meanwhile), pytest.raises(ValueError, match="now leads to"):
        registry.download("climate_normals", workspace, fetcher=fake)
    assert (_files(old), _files(new)) == (["notes.txt"] if added else [], [])

    assert registry.download("climate_normals", workspace, fetcher=fake).downloaded == 1
    assert (link / "a.txt").read_bytes() == b"good"


@pytest.mark.parametrize("linked", ["bronze", "bronze/climate_normals"])
def test_an_archive_in_a_linked_directory_of_its_own_is_refreshed(tmp_path, linked):
    """Empty, holding only what a failed attempt left, or holding the archive itself."""
    elsewhere, data = tmp_path / "elsewhere", tmp_path / "data"
    elsewhere.mkdir()
    link = data / linked
    link.parent.mkdir(parents=True)
    link.symlink_to(elsewhere, target_is_directory=True)
    fake = _fake([])
    url = _archive(fake, "climate_normals")

    fake.fail(url)
    with pytest.raises(FetchError):
        registry.download("climate_normals", Workspace(data), force=True, fetcher=fake)
    fake.errors.clear()
    for force in (False, True):
        assert registry.download("climate_normals", Workspace(data), force=force, fetcher=fake).downloaded == 1

    assert link.is_symlink()
    assert (Workspace(data).bronze("climate_normals").resolve() / "a.txt").read_bytes() == b"good"
