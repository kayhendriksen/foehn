"""Tests at :mod:`foehn.transfer`'s interface.

The five download paths that used to carry their own copy of this loop are still
covered through their own interfaces (``test_client``, ``test_grids``). These
test the engine itself: the counting invariant, the two failure policies, ETag
bookkeeping, and destination collisions.
"""

from __future__ import annotations

import os
import threading
import time

import pytest

from foehn.assets import Asset
from foehn.atomicwrite import staged
from foehn.fetch import FetchError
from foehn.transfer import DownloadResult, WriteResult, already_current, csv_to_disk, fetch_all, stream_to_disk
from tests.fakes import InMemoryFetcher


def asset(name: str, href: str | None = None, *, updated: str = "") -> Asset:
    return Asset.from_stac(name, {"href": href or f"https://data.geo.admin.ch/x/{name}", "updated": updated})


# --- The counting invariant ---


def test_counts_sum_to_total(tmp_path):
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"payload"
    assets = [asset("a.nc"), asset("b.nc"), asset("c.nc")]
    (tmp_path / "c.nc").parent.mkdir(parents=True, exist_ok=True)

    result = fetch_all(assets, tmp_path, fetcher=fetcher)

    assert result.total_assets == 3
    assert result.downloaded + result.skipped + result.failed == result.total_assets
    assert sorted(result.filenames) == ["a.nc", "b.nc", "c.nc"]


def test_skip_rule_counts_as_skipped_not_missing(tmp_path):
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"payload"
    (tmp_path / "cached.nc").write_bytes(b"already here")

    result = fetch_all(
        [asset("cached.nc"), asset("fresh.nc")],
        tmp_path,
        fetcher=fetcher,
        skip=lambda _a, path: path.exists(),
    )

    assert (result.total_assets, result.downloaded, result.skipped, result.failed) == (2, 1, 1, 0)
    assert result.filenames == ["fresh.nc"]
    # The skipped file was never fetched.
    assert fetcher.streams == ["https://data.geo.admin.ch/x/fresh.nc"]


def test_destination_collision_is_kept_once_and_counted(tmp_path):
    """Two hrefs resolving to one filename must not have two workers on one .part."""
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"payload"
    duplicates = [
        asset("same.nc", "https://data.geo.admin.ch/one/same.nc"),
        asset("same.nc", "https://data.geo.admin.ch/two/same.nc"),
    ]

    result = fetch_all(duplicates, tmp_path, fetcher=fetcher)

    assert (result.total_assets, result.downloaded, result.skipped) == (2, 1, 1)
    assert len(fetcher.streams) == 1


# --- Failure policy ---


def test_on_error_count_isolates_one_failure(tmp_path):
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"payload"
    fetcher.fail("https://data.geo.admin.ch/x/bad.nc")

    result = fetch_all([asset("good.nc"), asset("bad.nc")], tmp_path, fetcher=fetcher)

    assert (result.downloaded, result.failed) == (1, 1)
    assert result.filenames == ["good.nc"]
    assert (tmp_path / "good.nc").exists()


def test_on_error_raise_surfaces_the_first_failure(tmp_path):
    """A grid read cannot proceed on a partial set, so its first failure is fatal."""
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"payload"
    fetcher.fail("https://data.geo.admin.ch/x/bad.nc")

    with pytest.raises(FetchError):
        fetch_all([asset("bad.nc")], tmp_path, fetcher=fetcher, on_error="raise")


def test_on_error_raise_cancels_transfers_that_have_not_started(tmp_path):
    """A fatal failure must not go on to fetch the rest of a set it has already lost."""
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"payload"
    fetcher.fail("https://data.geo.admin.ch/x/bad.nc")
    assets = [asset("bad.nc"), *(asset(f"later{i}.nc") for i in range(20))]

    with pytest.raises(FetchError):
        fetch_all(assets, tmp_path, fetcher=fetcher, workers=1, on_error="raise")

    assert len(fetcher.streams) < len(assets)


def test_stream_writer_stages_even_when_the_fetcher_adapter_does_not(tmp_path):
    target = tmp_path / "grid.nc"
    target.write_bytes(b"complete")
    fetcher = InMemoryFetcher()

    def fail_mid_stream(_url, path):
        path.write_bytes(b"partial")
        raise OSError("connection dropped")

    fetcher.stream_hook = fail_mid_stream
    result = fetch_all([asset("grid.nc")], tmp_path, fetcher=fetcher)

    assert result.failed == 1
    assert target.read_bytes() == b"complete"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["grid.nc"]


# --- ETag bookkeeping ---


def test_etag_304_counts_as_skipped_and_keeps_the_file(tmp_path):
    fetcher = InMemoryFetcher()
    fetcher.add_body("https://data.geo.admin.ch/x/s.csv", b"col\n1\n", etag="v1")
    (tmp_path / "s.csv").write_bytes(b"col\n1\n")
    etags = {"https://data.geo.admin.ch/x/s.csv": "v1"}

    result = fetch_all([asset("s.csv")], tmp_path, fetcher=fetcher, write=csv_to_disk, etags=etags)

    assert (result.downloaded, result.skipped) == (0, 1)
    assert etags == {"https://data.geo.admin.ch/x/s.csv": "v1"}


def test_stored_etag_is_ignored_when_the_local_file_is_gone(tmp_path):
    """A 304 must never report "skipped" over a file that no longer exists."""
    fetcher = InMemoryFetcher()
    fetcher.add_body("https://data.geo.admin.ch/x/s.csv", b"col\n1\n", etag="v1")
    etags = {"https://data.geo.admin.ch/x/s.csv": "v1"}

    result = fetch_all([asset("s.csv")], tmp_path, fetcher=fetcher, write=csv_to_disk, etags=etags)

    assert result.downloaded == 1
    assert (tmp_path / "s.csv").read_bytes() == b"col\n1\n"


def test_a_200_without_an_etag_drops_the_stored_one(tmp_path):
    """Keeping it would re-send If-None-Match forever, so the asset would never skip."""
    fetcher = InMemoryFetcher()
    fetcher.add_body("https://data.geo.admin.ch/x/s.csv", b"col\n1\n")  # no ETag
    (tmp_path / "s.csv").write_bytes(b"stale")
    etags = {"https://data.geo.admin.ch/x/s.csv": "v-old"}

    fetch_all([asset("s.csv")], tmp_path, fetcher=fetcher, write=csv_to_disk, etags=etags)

    assert etags == {}


def test_csv_writer_normalises_windows_1252_to_utf8(tmp_path):
    fetcher = InMemoryFetcher()
    fetcher.add_body("https://data.geo.admin.ch/x/s.csv", "name\nZ\xfcrich\n".encode("windows-1252"))

    fetch_all([asset("s.csv")], tmp_path, fetcher=fetcher, write=csv_to_disk)

    assert (tmp_path / "s.csv").read_bytes().decode("utf-8") == "name\nZürich\n"


# --- Result composition ---


def test_results_add(tmp_path):
    """The standard CSV path reports its metadata and data passes as one result."""
    meta = DownloadResult(total_assets=1, downloaded=1, filenames=["m.csv"])
    data = DownloadResult(total_assets=2, downloaded=1, skipped=1, failed=1, filenames=["a.csv"])

    combined = meta + data

    assert (combined.total_assets, combined.downloaded, combined.skipped, combined.failed) == (3, 2, 1, 1)
    assert combined.filenames == ["m.csv", "a.csv"]


def test_empty_input_is_a_noop(tmp_path):
    result = fetch_all([], tmp_path, fetcher=InMemoryFetcher(), write=stream_to_disk)
    assert result == DownloadResult()


def test_workers_must_be_positive_even_for_empty_input(tmp_path):
    with pytest.raises(ValueError, match="workers must be a positive integer"):
        fetch_all([], tmp_path, fetcher=InMemoryFetcher(), workers=0)


# --- already_current ---


def test_an_asset_with_no_updated_stamp_counts_as_current(tmp_path):
    """Nothing to compare against, and the file is there — re-fetching would be a guess."""
    path = tmp_path / "f.h5"
    path.write_bytes(b"x")
    assert already_current(Asset.from_stac("d", {"href": "https://x/f.h5"}), path) is True


def test_an_unparseable_updated_stamp_counts_as_current(tmp_path):
    """Upstream sending a malformed timestamp must not re-download the collection every run."""
    path = tmp_path / "f.h5"
    path.write_bytes(b"x")
    assert already_current(Asset.from_stac("d", {"href": "https://x/f.h5", "updated": "not-a-date"}), path) is True


def test_a_missing_file_is_never_current(tmp_path):
    asset = Asset.from_stac("d", {"href": "https://x/f.h5", "updated": "2026-01-01T00:00:00+00:00"})
    assert already_current(asset, tmp_path / "absent.h5") is False


@pytest.mark.parametrize(("updated", "current"), [("2000-01-01T00:00:00", True), ("2999-01-01T00:00:00", False)])
def test_an_updated_stamp_without_an_offset_is_read_as_utc(tmp_path, updated, current):
    """Compared as given, a naive stamp raised a TypeError that ended the whole download."""
    path = tmp_path / "f.h5"
    path.write_bytes(b"x")
    assert already_current(Asset.from_stac("d", {"href": "https://x/f.h5", "updated": updated}), path) is current


def test_a_download_is_dated_by_the_revision_it_holds(tmp_path):
    """Dated by when it finished, the file says nothing about which revision it is."""
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"x"
    revision = asset("f.h5", updated="2026-10-31T16:19:36Z")

    stream_to_disk(fetcher, revision, tmp_path / "f.h5", None)

    assert (tmp_path / "f.h5").stat().st_mtime == 1793463576
    assert already_current(revision, tmp_path / "f.h5") is True


def test_a_correction_published_mid_download_is_fetched_next_time(tmp_path):
    """The old bytes finished after the correction was published, and read as the correction for good."""
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"old"
    listed = asset("f.h5", updated="2026-10-31T00:00:00Z")
    stream_to_disk(fetcher, listed, tmp_path / "f.h5", None)  # completes now, long after the correction below

    correction = asset("f.h5", updated="2026-10-31T00:05:00Z")

    assert already_current(correction, tmp_path / "f.h5") is False


def test_a_filesystem_that_keeps_whole_seconds_does_not_refetch_forever(tmp_path):
    """The date is rounded down there, and without slack the file read as stale on every run."""
    path = tmp_path / "f.h5"
    path.write_bytes(b"x")
    os.utime(path, (1793463576, 1793463576))  # 16:19:36 kept, the .595489 dropped

    assert already_current(asset("f.h5", updated="2026-10-31T16:19:36.595489Z"), path) is True


def test_a_legacy_marker_is_rewritten_before_it_is_trusted(tmp_path):
    """Accepting a pre-0.5 marker is not enough to make it safe.

    It holds the source URL verbatim — which can carry a query token — and was
    written world-readable. Reading it is the moment to replace it.
    """
    import json
    import stat

    from foehn.assets import Asset
    from foehn.transfer import _MATERIALIZATION_MARKER, _href_digest, materialization_current

    out_dir = tmp_path / "archive"
    out_dir.mkdir()
    href = "https://data.geo.admin.ch/x/bundle.zip?token=secret"
    asset = Asset(
        href=href,
        name="bundle.zip",
        key="data",
        updated="2026-01-01T00:00:00+00:00",
        item_id="bundle",
        time_slice=None,
        granularity=None,
        forecast_run=None,
    )

    marker = out_dir / _MATERIALIZATION_MARKER
    marker.write_text(json.dumps({"href": href, "updated": asset.updated}))
    marker.chmod(0o644)

    assert materialization_current(asset, out_dir) is True

    rewritten = json.loads(marker.read_text())
    assert "href" not in rewritten
    assert rewritten["href_sha256"] == _href_digest(href)
    assert "secret" not in marker.read_text()
    assert stat.S_IMODE(marker.stat().st_mode) == 0o600
    # Still recognised after the rewrite, so nothing re-downloads.
    assert materialization_current(asset, out_dir) is True


def test_a_legacy_marker_that_cannot_be_rewritten_is_not_reported_current(tmp_path):
    """Swallowing the rewrite failure leaves the token there for good.

    The marker holds the source URL verbatim and is world-readable. If it cannot
    be replaced, saying "current" means nothing ever revisits it — so say not
    current and let the archive be written afresh.
    """
    import json
    from unittest.mock import patch

    from foehn import atomicwrite
    from foehn.assets import Asset
    from foehn.transfer import _MATERIALIZATION_MARKER, materialization_current

    out_dir = tmp_path / "archive"
    out_dir.mkdir()
    href = "https://data.geo.admin.ch/x/bundle.zip?token=secret"
    asset = Asset(
        href=href,
        name="bundle.zip",
        key="data",
        updated="2026-01-01T00:00:00+00:00",
        item_id="bundle",
        time_slice=None,
        granularity=None,
        forecast_run=None,
    )
    marker = out_dir / _MATERIALIZATION_MARKER
    marker.write_text(json.dumps({"href": href, "updated": asset.updated}))

    with patch.object(atomicwrite, "write_text", side_effect=PermissionError("read-only")):
        assert materialization_current(asset, out_dir) is False


def test_a_current_archive_is_not_materialized_again(tmp_path):
    """The marker is what makes a repeat run cheap."""
    import json

    from foehn.assets import Asset
    from foehn.transfer import _MATERIALIZATION_MARKER, _href_digest, materialize_archive

    out_dir = tmp_path / "archive"
    out_dir.mkdir()
    href = "https://data.geo.admin.ch/x/bundle.zip"
    asset = Asset(
        href=href,
        name="bundle.zip",
        key="data",
        updated="2026-01-01T00:00:00+00:00",
        item_id="bundle",
        time_slice=None,
        granularity=None,
        forecast_run=None,
    )
    (out_dir / _MATERIALIZATION_MARKER).write_text(
        json.dumps({"href_sha256": _href_digest(href), "updated": asset.updated})
    )

    result = materialize_archive(asset, out_dir, fetcher=InMemoryFetcher(), force=False)

    assert result.skipped == 1
    assert result.downloaded == 0


def test_a_marker_that_is_not_utf8_means_not_materialized(tmp_path):
    from foehn.transfer import materialization_current

    (tmp_path / ".foehn-complete.json").write_bytes(b"\xff")

    assert materialization_current(asset("normals.zip"), tmp_path) is False


def test_transfer_logs_redact_url_credentials_in_failures_and_collisions(tmp_path, caplog):
    url = "https://review-user:review-password@data.geo.admin.ch/a/same.nc?token=review-query#review-fragment"
    duplicate = url.replace("/a/", "/b/")
    fetcher = InMemoryFetcher()
    fetcher.fail(url, FetchError(f"nested failure fetching {url}"))

    result = fetch_all([asset("same.nc", url), asset("same.nc", duplicate)], tmp_path, fetcher=fetcher)

    assert (result.failed, result.skipped) == (1, 1)
    assert "data.geo.admin.ch/a/same.nc" in caplog.text
    for secret in ("review-user", "review-password", "review-query", "review-fragment"):
        assert secret not in caplog.text


def test_asset_filenames_do_not_publish_url_fragments(tmp_path):
    url = "https://data.geo.admin.ch/x/same.nc#review-fragment"
    fetcher = InMemoryFetcher()
    fetcher.default_body = b"data"

    result = fetch_all([asset("same.nc", url)], tmp_path, fetcher=fetcher)

    assert result.filenames == ["same.nc"]
    assert (tmp_path / "same.nc").read_bytes() == b"data"


def test_an_interrupt_stops_the_batch_instead_of_finishing_it(tmp_path):
    """A KeyboardInterrupt is not an asset failure to count: the queued assets are dropped."""
    written = []

    def write(_fetcher, item, _path, _etag):
        if not written:
            written.append(item.name)
            raise KeyboardInterrupt
        # Slow enough that the main thread always sees the interrupt long
        # before an uncancelled queue could drain (50 x 20 ms).
        time.sleep(0.02)
        written.append(item.name)
        return WriteResult(downloaded=True)

    assets = [asset(f"f{i}.nc") for i in range(50)]
    with pytest.raises(KeyboardInterrupt):
        fetch_all(assets, tmp_path, fetcher=InMemoryFetcher(), workers=1, write=write)

    assert len(written) < 10


def test_an_interrupted_batch_records_every_transfer_that_finished(tmp_path):
    """Including one still running when the interrupt arrived: the pool waits for it."""
    running = threading.Event()

    def write(_fetcher, item, path, _etag):
        if item.name == "interrupt.csv":
            assert running.wait(5)
            raise KeyboardInterrupt
        running.set()
        time.sleep(0.1)
        path.write_text("x")
        return WriteResult(downloaded=True, etag="fresh")

    slow, interrupt = asset("slow.csv"), asset("interrupt.csv")
    etags = {interrupt.href: "old"}
    finished = []
    with pytest.raises(KeyboardInterrupt):
        fetch_all(
            [slow, interrupt],
            tmp_path,
            fetcher=InMemoryFetcher(),
            workers=2,
            write=write,
            etags=etags,
            finished=finished.append,
        )

    assert etags == {slow.href: "fresh", interrupt.href: "old"}
    assert finished == ["slow.csv"]


def test_a_name_near_the_filesystem_limit_can_be_staged_twice(tmp_path):
    """A download is staged by the transfer and again by the fetcher, and both names carried the target's."""

    class Staging(InMemoryFetcher):
        def stream(self, url, path, *, timeout=120):
            with staged(path, suffix=".part") as tmp:
                super().stream(url, tmp, timeout=timeout)

    name = "x" * 200 + ".nc"
    fake = Staging()
    fake.default_body = b"grid"

    assert fetch_all([asset(name)], tmp_path, fetcher=fake).failed == 0
    assert (tmp_path / name).read_bytes() == b"grid"
