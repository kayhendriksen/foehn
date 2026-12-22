"""Tests for the order files in Bronze are replaced in (foehn.refresh).

What the next refresh fetches and what a read gets back, for the cases no single
Dataset kind owns. The kinds themselves are in ``test_downloads`` and
``test_gridfiles``.
"""

import json
import threading

import pytest
from conftest import make_zip

from foehn import refresh as refresh_module
from foehn import registry
from foehn.assets import Asset
from foehn.bronze import MARKER, read_pending
from foehn.fetch import FetchError
from foehn.refresh import Listing, refresh, refresh_archive, refresh_to_read
from foehn.workspace import Workspace
from tests.fakes import InMemoryFetcher, mark_pending, stac_item

GRID = "surface_derived_grid"
DATED = "2100-01-01T00:00:00Z"


def _asset(name, updated=DATED):
    return Asset.from_stac("d", {"href": f"https://data.geo.admin.ch/x/{name}", "updated": updated})


def _fetcher(*failing):
    fake = InMemoryFetcher()
    fake.default_body = b"new"
    for asset in failing:
        fake.fail(asset.href, FetchError("offline"))
    return fake


def _read(workspace, fetcher, *assets):
    names = {asset.name for asset in assets}
    return refresh_to_read(GRID, workspace, lambda: list(assets), cached=names.__contains__, fetcher=fetcher)


def _bronze(workspace, *names):
    out_dir = workspace.bronze(GRID)
    out_dir.mkdir(parents=True)
    for name in names:
        (out_dir / name).write_bytes(b"old")
    return out_dir


# --- The record of pending files ---


def test_a_refresh_past_an_unreadable_record_keeps_every_other_file_pending(tmp_path):
    """Left alone, it blocked every set for good and every refresh fetched its whole set again.

    Releasing everything would be a guess; releasing only what this refresh made
    whole still fails closed, and lets each other set be released by its own.
    """
    workspace = Workspace(tmp_path)
    out_dir = _bronze(workspace, "a_rhiresd.nc", "b_tabsd.nc")
    (out_dir / MARKER).write_text("{ truncated")

    _read(workspace, _fetcher(), _asset("a_rhiresd.nc"))

    assert read_pending(out_dir) == {"b_tabsd.nc"}


def test_a_failed_refresh_past_an_unreadable_record_releases_nothing(tmp_path):
    """Merging into an unreadable record turned "unknown" into a tidy empty set.

    An unrelated successful refresh then deleted that set, releasing the files the
    unreadable record was protecting.
    """
    workspace = Workspace(tmp_path)
    out_dir = _bronze(workspace, "a_rhiresd.nc", "b_tabsd.nc")
    (out_dir / MARKER).write_text("{ truncated")
    wanted = [_asset("a_rhiresd.nc"), _asset("c_rhiresd.nc")]

    with pytest.raises(FetchError, match="not safe to read"):
        _read(workspace, _fetcher(*wanted), *wanted)

    assert read_pending(out_dir) == {"a_rhiresd.nc", "b_tabsd.nc", "c_rhiresd.nc"}


def test_the_record_a_shared_workspace_relies_on(tmp_path):
    """A foehn 0.5.x process may use the same Workspace, and has to understand this one's record."""
    workspace = Workspace(tmp_path)
    wanted = [_asset("b.nc"), _asset("a.nc")]

    refresh(GRID, workspace, lambda: Listing(wanted, wanted), fetcher=_fetcher(*wanted))

    record = tmp_path / "bronze" / GRID / ".foehn-incoherent.json"
    assert json.loads(record.read_text()) == {"pending": ["a.nc", "b.nc"]}


def test_concurrent_refreshes_do_not_lose_each_others_pending_files(tmp_path):
    """Two failed refreshes for different matches each record their own names."""
    workspace = Workspace(tmp_path)
    start = threading.Barrier(2)

    def fail(*wanted):
        start.wait()
        for _ in range(20):
            refresh(GRID, workspace, lambda: Listing(list(wanted), list(wanted)), fetcher=_fetcher(*wanted))

    # Each lists only its own set, so neither may take the other's for withdrawn: all fail.
    sets = [[_asset(f"{letter}_{name}.nc") for letter in "ab"] for name in ("rhiresd", "tabsd")]
    threads = [threading.Thread(target=fail, args=wanted) for wanted in sets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert read_pending(workspace.bronze(GRID)) == {asset.name for wanted in sets for asset in wanted}


def test_after_a_failure_only_a_file_with_a_date_is_released(tmp_path):
    """Without one, the next refresh could not tell it from a file of a later generation."""
    workspace = Workspace(tmp_path)
    dated, undated, unfinished = wanted = [_asset("dated.nc"), _asset("undated.nc", ""), _asset("unfinished.nc")]
    fake = _fetcher(unfinished)

    refresh(GRID, workspace, lambda: Listing(wanted, wanted), fetcher=fake)
    first, fake.streams = fake.streams, []
    fake.errors.clear()
    (workspace.bronze(GRID) / dated.name).touch()
    refresh(GRID, workspace, lambda: Listing(wanted, wanted), fetcher=fake)

    assert len(first) == 3
    assert {undated.href, unfinished.href} <= set(fake.streams)
    assert read_pending(workspace.bronze(GRID)) == set()


def test_progress_is_recorded_within_seconds_and_not_for_every_file(tmp_path, monkeypatch):
    """The whole record is written each time, which for thousands of files adds up."""
    now = [0.0]
    writes = []
    write = refresh_module._write_pending

    def slow_write(out_dir, names):
        now[0] += 1.0  # a slow disk: 20 times this is more than the limit
        writes.append(len(names))
        write(out_dir, names)

    names = [f"{i}.nc" for i in range(100)]
    mark_pending(tmp_path, *names)
    monkeypatch.setattr(refresh_module, "_write_pending", slow_write)
    monkeypatch.setattr(refresh_module.time, "monotonic", lambda: now[0])

    with refresh_module._releasing(tmp_path, names) as finished:
        for name in names[:-1]:
            finished(name)
            now[0] += 0.5

    # The first at once, then one per five seconds of the fifty, then what was left.
    assert writes[0] == 99
    assert 9 <= len(writes) <= 12
    assert read_pending(tmp_path) == {names[-1]}


# --- Where the files go ---


def test_a_link_to_a_directory_that_does_not_exist_yet_creates_it(tmp_path):
    real = tmp_path / "disk" / GRID
    real.parent.mkdir()
    workspace = Workspace(tmp_path / "workspace")
    link = workspace.bronze(GRID)
    link.parent.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    wanted = [_asset("a.nc"), _asset("b.nc")]

    _read(workspace, _fetcher(), *wanted)

    assert link.is_symlink()
    assert sorted(path.name for path in real.iterdir()) == ["a.nc", "b.nc"]


# --- The Datasets that ship as one ZIP ---

ZIPS = {
    "climate_normals": "https://data.geo.admin.ch/x/normwerte.zip",
    "climate_scenarios_indoor": "https://data.geo.admin.ch/x/indoor.zip",
}
MEMBER = "ABE_2020_RCP26_a.csv"


def _zip_fetcher(dataset, body):
    fake = InMemoryFetcher()
    fake.any_items = [stac_item("i", ZIPS[dataset])]
    fake.default_body = make_zip({MEMBER: body})
    return fake


@pytest.mark.parametrize("stop", [FetchError("timed out"), KeyboardInterrupt()], ids=["failure", "interrupt"])
@pytest.mark.parametrize("dataset", ZIPS)
def test_a_forced_zip_download_that_stopped_is_finished_by_the_next_run(tmp_path, dataset, stop):
    workspace = Workspace(tmp_path)
    member = workspace.bronze(dataset) / MEMBER
    registry.download(dataset, workspace, fetcher=_zip_fetcher(dataset, b"damaged"))

    stopped = _zip_fetcher(dataset, b"whole")

    def stream(_url, _path):
        raise stop

    stopped.stream_hook = stream
    with pytest.raises(type(stop)):
        registry.download(dataset, workspace, force=True, fetcher=stopped)
    assert member.read_bytes() == b"damaged"  # nothing half-replaced

    fake = _zip_fetcher(dataset, b"whole")
    assert registry.download(dataset, workspace, fetcher=fake).downloaded == 1
    assert member.read_bytes() == b"whole"
    assert registry.download(dataset, workspace, fetcher=fake).skipped == 1


@pytest.mark.parametrize("force", [False, True])
def test_a_first_zip_download_that_fails_leaves_no_empty_directory(tmp_path, force):
    """An empty directory would pass for a Dataset that was downloaded."""
    workspace = Workspace(tmp_path)
    asset = _asset("normals.zip")

    with pytest.raises(FetchError, match="offline"):
        refresh_archive("climate_normals", workspace, lambda: asset, force=force, fetcher=_fetcher(asset))

    assert not workspace.bronze("climate_normals").exists()


def test_the_zip_is_listed_with_the_lock_held(tmp_path):
    """Listed before, an older listing could replace what a newer refresh had just published."""
    from foehn._locking import is_held
    from foehn.bronze import _lock_path

    workspace = Workspace(tmp_path)
    held = []

    def listing():
        held.append(is_held(_lock_path(workspace.bronze("climate_normals"))))

    assert refresh_archive("climate_normals", workspace, listing, fetcher=_fetcher()).listed_nothing
    assert held == [True]
