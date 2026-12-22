"""How one dataset's assets become files in :term:`Bronze`.

One :func:`stac_download` engine configured per dataset kind, plus the two kinds
that do not list STAC at all and ship a ZIP instead. Every adapter here has the
shape :class:`~foehn.registry.DownloadAdapter` names, so the registry row holds
one whichever path a kind takes.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Generator
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from foehn import coherence
from foehn._urls import asset_filename
from foehn.assets import Asset, assets_of, collection_assets, latest_run_of, select
from foehn.bronze import read_pending
from foehn.collections import (
    CLIMATE_NORMALS_ZIP_URL,
    COLLECTIONS,
    ROLLING_TIME_SLICES,
    forecast_run_from_filename,
    time_slice_from_filename,
)
from foehn.fetch import DEFAULT_WORKERS, Fetcher
from foehn.retention import record_listing
from foehn.state import EtagRun, parse_instant
from foehn.transfer import (
    DownloadResult,
    SkipRule,
    Writer,
    csv_to_disk,
    fetch_all,
    materialization_current,
    materialize_archive,
    refuse_a_shared_directory,
    skip_except,
    stream_to_disk,
    upstream_revision,
)
from foehn.workspace import Workspace

logger = logging.getLogger(__name__)


# --- One listing path, configured per dataset kind ---


def _banner(title: str, out_dir: Path) -> None:
    """Announce one download path, and where its files go."""
    logger.info("%s", "=" * 60)
    logger.info("%s", title)
    logger.info("Output dir: %s", out_dir)
    logger.info("%s", "=" * 60)


@contextlib.contextmanager
def _keeping_progress(dataset: str) -> Generator[None]:
    """Save what an interrupted batch finished, without replacing the interrupt.

    Runs while an exception is on its way out. An error raised in here would
    take its place, and ``foehn download`` would read a Ctrl-C as one Dataset's
    failure and go on to the next. Not saving only costs a repeated download.
    """
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - whatever went wrong, the interrupt matters more
        logger.warning("  Could not save the progress of %s: %s", dataset, exc)


def _since_instant(since: str | None) -> datetime | None:
    """Parse *since* up front, so a malformed one fails before any listing."""
    if not since:
        return None
    cutoff = parse_instant(since)
    if cutoff is None:
        raise ValueError(f"since={since!r} is not an ISO 8601 timestamp with a timezone.")
    return cutoff


def _changed_since(updated: str, cutoff: datetime) -> bool:
    """Compare STAC timestamps as instants, retaining files of unknown age."""
    revision = parse_instant(updated)
    return revision is None or revision > cutoff


# --- What Bronze keeps ---

Pruner = Callable[[Path, list[Asset]], list[str]]
"""``(dataset's Bronze directory, the Collection's full listing) -> names deleted``.

Called only after a clean run over a listing that held files, with the Dataset's
lock held, so nothing is reading or replacing the files it removes. Without one,
Bronze only ever grew:
a forecast run is ~1 GB, and a station MeteoSwiss stopped publishing kept its
rolling files in every later table.
"""


def _delete(paths: list[Path]) -> list[str]:
    for path in paths:
        path.unlink(missing_ok=True)
    return [path.name for path in paths]


def prune_unlisted_rolling(out_dir: Path, listed: list[Asset]) -> list[str]:
    """Delete the rolling-slice CSVs (``recent``, ``now``) the Collection no longer lists.

    Only those: a ``historical`` or unsliced file is still a correct record of
    what was measured, and nothing upstream will ever serve it again.
    """
    names = {asset.name for asset in listed}
    record_listing(out_dir, sorted(names))
    return _delete(
        [
            path
            for path in sorted(out_dir.glob("*.csv"))
            if path.name not in names and time_slice_from_filename(path.name) in ROLLING_TIME_SLICES
        ]
    )


def prune_other_runs(out_dir: Path, listed: list[Asset]) -> list[str]:
    """Leave of the forecasts exactly the run this download selected, which is what ``load`` returns.

    That run is the newest complete one in the full listing, and a clean run has
    just put all of it in Bronze. Conversion and ingestion choose again from what
    Bronze holds, by size alone, and anything else there can win: a couple of
    partial runs left by failed downloads, a file of this run renamed or withdrawn
    since, or a newer run MeteoSwiss took files out of after it was downloaded. One
    that is selected again later is downloaded again.
    """
    selected = latest_run_of(listed)
    if selected is None:
        return []

    names = {asset.name for asset in listed if asset.forecast_run == selected}

    def left_over(name: str) -> bool:
        return forecast_run_from_filename(name) is not None and name not in names

    paths = [path for path in sorted(out_dir.glob("*.csv")) if left_over(path.name)]
    # Pending until they are gone, since a crash or a file in use can keep them, and a
    # run is not converted while files of it are. Another run that lost only some could
    # win, and the selected one would get a withdrawn file's column back.
    if paths:
        coherence.mark(out_dir, [path.name for path in paths])
    deleted = _delete(paths)
    # Nor does anything wait for those that never arrived.
    coherence.clear(out_dir, [name for name in read_pending(out_dir) or () if left_over(name)])
    return deleted


def _prune(prune: Pruner | None, out_dir: Path, listed: list[Asset]) -> None:
    if prune is None or not out_dir.is_dir():
        return
    if removed := prune(out_dir, listed):
        logger.info("  Removed %d file(s) no longer published, or of another forecast run", len(removed))


def _forget_other_sources(store: dict[str, str], wanted: list[Asset], collection_id: str) -> None:
    """Drop the ETags of other URLs that would be saved under a wanted file's name.

    An ETag vouches for the bytes its own URL last wrote. Once another URL has
    replaced that file, going back to the first one came back 304 and kept the
    second one's bytes. A URL that names no Collection may be this one's, and
    forgetting it costs a download at most.
    """
    # The first, as fetch_all keeps where two URLs share a name in one run.
    sources = {asset.name: asset.href for asset in reversed(wanted)}
    elsewhere = [f"/{other}/" for other in COLLECTIONS.values() if other != collection_id]
    others = [
        href
        for href in store
        if sources.get(asset_filename(href), href) != href and not any(part in href for part in elsewhere)
    ]
    for href in others:
        del store[href]


def _after_cursor(
    wanted: list[Asset], items: list[dict[str, Any]], cutoff: datetime | None, out_dir: Path, pending: set[str]
) -> list[Asset]:
    """Narrow an incremental run without dropping missing files or pending repairs.

    Called with the Dataset lock held: a forced refresh can invalidate a file
    even when its upstream timestamp is older than the committed cursor.
    """
    if cutoff is None:
        return wanted
    changed_items = {
        item.get("id", "") for item in items if _changed_since(item.get("properties", {}).get("updated", ""), cutoff)
    }
    return [
        asset
        for asset in wanted
        if asset.item_id in changed_items
        or _changed_since(asset.updated, cutoff)
        or asset.name in pending
        or not (out_dir / asset.name).exists()
    ]


def _mark_refresh(
    out_dir: Path,
    wanted: list[Asset],
    skip: SkipRule | None,
    pending: set[str],
    *,
    coherent: bool,
    whole_run: bool,
    force: bool,
) -> None:
    """Record what this refresh is about to replace, until it has.

    A grid set is recorded as one; CSVs one by one, and only those explicitly
    invalidated. With *whole_run* the CSVs of a Forecast run still missing are
    recorded too: they are columns of one table, and a run short of a few has to
    be told apart from a complete one after this process is gone.
    """
    if coherent:
        replacing = [asset.name for asset in wanted if skip is None or not skip(asset, out_dir / asset.name)]
        if len(wanted) > 1 or force or pending:
            coherence.mark(out_dir, replacing)
    elif force or pending or whole_run:
        coherence.mark(
            out_dir,
            [
                asset.name
                for asset in wanted
                if force or asset.name in pending or (whole_run and not (out_dir / asset.name).exists())
            ],
        )


def stac_download(
    *,
    suffixes: tuple[str, ...],
    title: str,
    label: str = "file",
    write: Writer = stream_to_disk,
    skip: SkipRule | None = None,
    etags: bool = False,
    list_items: Callable[[str, Fetcher], list[dict[str, Any]]] | None = None,
    excludes: str | None = None,
    time_sliced: bool = False,
    latest_run: bool = False,
    with_metadata: bool = False,
    coherent: bool = False,
    prune: Pruner | None = None,
) -> Callable[..., DownloadResult]:
    """Build the download adapter for a kind whose assets come from a STAC listing.

    These kinds share one body — list, drop what has not been restated since last
    run, pick the assets, hand them to :func:`~foehn.transfer.fetch_all` — and
    differ only in the arguments below.

    Returns a :class:`~foehn.registry.DownloadAdapter`, so the odd kinds that do
    not list STAC at all (the ZIP-shipped ones) stay expressible as plain
    functions of the same shape.

    Args:
        suffixes: Which asset file types this kind downloads.
        title: Heading for the log banner, e.g. "GRIB2 collection".
        label: Noun for the per-file log lines ("CSV", "binary file").
        write: How one asset becomes one file — conditional GET for CSV,
            straight to disk for binaries.
        skip: Decided locally before anything is queued. A ``force`` call
            bypasses it, and the ETag store too.
        etags: Whether this kind keeps an ETag store (the conditional-GET path).
        list_items: How to list the Collection, for a kind whose plain walk is
            too slow — the GRIB2 forecasts are one item per file. Defaults to
            :meth:`~foehn.fetch.Fetcher.items`. Stopping that walk early is no
            shortcut: the API lists oldest first, so it only reaches the oldest
            run, whose files are already expiring.
        excludes: Drop assets whose name contains this, e.g. the ensemble
            members of a forecast run.
        time_sliced: Whether ``time_slice`` narrows this kind's assets. False
            where the filenames carry no slice.
        latest_run: Keep only the newest **Forecast run**. A forecast_local run
            is ~32 CSVs at ~30 MB; an ICON-CH1 run's control member is ~3,500
            GRIB2 files at ~2 MB.
        with_metadata: Whether the collection-level metadata files are fetched
            in the same pass and reported as one result.
        coherent: Whether this kind's files are read as a *set*, so a half-done
            replacement of one member spoils the rest. True for the grid kinds,
            whose readers open several files as one Dataset; false for the CSV
            kinds, which are converted before anything reads them.
        prune: What to delete from Bronze after a clean run, given the full
            listing. None for the grid kinds: their Bronze is also the
            ``open_dataset`` cache, and for radar it is the archive itself.
    """

    def download(
        dataset: str,
        workspace: Workspace,
        *,
        time_slice: list[str],
        since: str | None = None,
        workers: int = DEFAULT_WORKERS,
        force: bool = False,
        fetcher: Fetcher,
    ) -> DownloadResult:
        cutoff = _since_instant(since)
        collection_id = COLLECTIONS[dataset]
        out_dir = workspace.bronze(dataset)
        # Pruning acts on this listing. Take it under the same lock as publication
        # so an older walk cannot delete a file another refresh has just added.
        with coherence.refresh_lock(out_dir):
            # Listed here rather than inside the metadata pass: the data pass's
            # ETag prune below has to know these hrefs, or it drops their ETags as
            # "no longer listed" and every run downloads the metadata in full.
            metadata = metadata_assets(dataset, fetcher=fetcher) if with_metadata else []
            result = (
                _download_metadata_assets(metadata, dataset, workspace, workers=workers, force=force, fetcher=fetcher)
                if metadata
                else DownloadResult()
            )
            _banner(f"{title}: {collection_id}", out_dir)

            items = fetcher.items(collection_id) if list_items is None else list_items(collection_id, fetcher)
            logger.info("  Found %d items", len(items))

            # ``every`` is the full pre-filter set — the prune universe below, so
            # ETags for slices outside this run's time_slice are kept.
            every = assets_of(items, suffixes=suffixes, excludes=excludes)
            if not every:
                logger.warning("  %s lists no files right now", collection_id)
                result = replace(result, listed_nothing=True)
            wanted = select(
                every,
                time_slices=time_slice if time_sliced else None,
                latest_run=latest_run,
            )
            if latest_run and (run := latest_run_of(every)) is not None:
                available = len({a.forecast_run for a in every if a.forecast_run is not None})
                logger.info("  Newest complete forecast run: %s (of %d listed)", run, available)

            # Retry state precedes the cursor filter. Otherwise an invalidated
            # file that still exists looks unchanged forever after a failed
            # forced refresh, even though its ETag was correctly discarded.
            forced = coherence.blocked(out_dir, [asset.name for asset in wanted]) if coherent or etags else set()
            wanted = _after_cursor(wanted, items, cutoff, out_dir, forced)
            if since and not wanted:
                logger.info("  Nothing changed — skipping")
            names = [asset.name for asset in wanted]
            # The conditional-GET writer decides "unchanged" from the server's 304,
            # so the ETag store is this kind's skip rule.
            etag_run = EtagRun.begin(workspace) if etags else None
            store = etag_run.values if etag_run is not None else None
            if store is not None:
                # Unconditional GETs: a stored ETag would come back 304 and keep
                # whatever is on disk, however damaged. Each asset that downloads
                # records its new ETag again; one that fails stays without one. So
                # does one whose file is gone, or an interrupted run would take the
                # old ETag for proof that it had fetched it.
                for asset in wanted:
                    if force or asset.name in forced or not (out_dir / asset.name).exists():
                        store.pop(asset.href, None)
                _forget_other_sources(store, wanted, collection_id)

            # Files a previous run left half-replaced are fetched again whatever
            # the freshness rule says. Without this a retry can find both current
            # — the collection states no ``updated``, or the half-written file's
            # mtime is newer than it — skip everything, call that success and
            # clear a marker over a cache it has not repaired.
            run_skip = None if force else skip_except(skip, forced)

            # Only the files this run replaces can leave the set mixed; the rest
            # are not touched and keep the generation they had. Marking the whole
            # set made one failed file cost a re-download of every other one on
            # the next run — for radar, a whole day of composites over one 404.
            _mark_refresh(
                out_dir, wanted, run_skip, forced, coherent=coherent, whole_run=latest_run and etags, force=force
            )
            # A finished grid file is released on its own, or one failure would cost
            # every other file of a forecast run again. Only with a date to compare:
            # without one the next run could not tell it from a later generation.
            dated = [asset.name for asset in wanted if upstream_revision(asset) is not None] if coherent else []
            try:
                with coherence.releasing(out_dir, dated) as finished:
                    fetched = fetch_all(
                        wanted,
                        out_dir,
                        fetcher=fetcher,
                        workers=workers,
                        write=write,
                        skip=run_skip,
                        etags=store,
                        finished=finished,
                        label=label,
                    )
            except BaseException:
                # Ctrl-C: keep the ETags of the files that finished, or the next
                # run downloads every one of them again.
                if etag_run is not None:
                    with _keeping_progress(dataset):
                        etag_run.commit(collection_id)
                        # Whatever is pending had its ETag dropped above, so one that
                        # is back in the store has been fetched.
                        coherence.clear(out_dir, [a.name for a in wanted if a.href in etag_run.values])
                raise
            # Only a run that finished can say the set is whole again.
            if coherent and fetched.failed == 0:
                coherence.clear(out_dir, names)
                # Nor will anything deliver a file that never arrived and is no longer
                # listed. Left pending, it had offline reads refused for good.
                if every and (absent := coherence.missing(out_dir)):
                    listed_names = {asset.name for asset in assets_of(items, suffixes=suffixes)}
                    coherence.clear(out_dir, sorted(absent - listed_names))
            elif etags:
                # CSV repairs are independent. Keep only unsuccessful repairs
                # pending, so one failed station does not refetch its siblings.
                coherence.clear(out_dir, fetched.filenames)
            result += fetched
            # What is no longer listed goes, files and ETags alike, and only after a
            # clean run: after a failure the partial run on disk may be the newest
            # thing there is, and nothing is lost by waiting. ``every`` is the whole
            # Collection even with ``since``, which narrows what is fetched from it,
            # possibly to nothing.
            if result.complete:
                _prune(prune, out_dir, every)
            if etag_run is not None:
                listed = {a.href for a in [*every, *metadata]} if result.complete else None
                etag_run.commit(collection_id, listed=listed)

        return result

    return download


# --- Metadata downloads ---


def metadata_assets(dataset: str, *, fetcher: Fetcher) -> list[Asset]:
    """The Collection's metadata files (stations, parameters, inventory)."""
    return collection_assets(fetcher.collection(COLLECTIONS[dataset]), suffixes=(".csv",))


def _download_metadata_assets(
    assets: list[Asset],
    dataset: str,
    workspace: Workspace,
    *,
    workers: int,
    force: bool,
    fetcher: Fetcher,
) -> DownloadResult:
    """Fetch metadata files conditionally, as the data files are.

    The inventory alone is megabytes, too much to send again when unchanged. The
    ETag transition is this pass's own and prunes nothing: what is still listed
    is the data pass's to decide.
    """
    out_dir = workspace.bronze(dataset)
    with coherence.refresh_lock(out_dir):
        etag_run = EtagRun.begin(workspace)
        if force:
            for asset in assets:
                etag_run.values.pop(asset.href, None)
        _forget_other_sources(etag_run.values, assets, COLLECTIONS[dataset])
        try:
            result = fetch_all(
                assets,
                out_dir,
                fetcher=fetcher,
                workers=workers,
                write=csv_to_disk,
                etags=etag_run.values,
                label="metadata file",
            )
        except BaseException:
            # Ctrl-C: keep the ETags of the files that finished before it.
            with _keeping_progress(dataset):
                etag_run.commit(COLLECTIONS[dataset])
            raise
        etag_run.commit(COLLECTIONS[dataset])
        return result


def download_metadata(
    dataset: str, workspace: Workspace, workers: int = DEFAULT_WORKERS, *, fetcher: Fetcher, force: bool = False
) -> DownloadResult:
    """Download collection-level metadata files (stations, parameters, inventory)."""
    return _download_metadata_assets(
        metadata_assets(dataset, fetcher=fetcher), dataset, workspace, workers=workers, force=force, fetcher=fetcher
    )


# --- The Datasets that ship as one ZIP ---


def _refresh_archive(
    dataset: str, asset: Asset, workspace: Workspace, *, title: str, force: bool, fetcher: Fetcher, timeout: int
) -> DownloadResult:
    """Fetch and extract *asset* unless Bronze already holds it whole.

    Under the Dataset's lock, which a conversion holds while it reads:
    publication replaces the whole directory it would be reading from.
    """
    out_dir = workspace.bronze(dataset)
    with coherence.refresh_lock(out_dir):
        pending = force or coherence.blocked(out_dir, [asset.name])
        if not pending and materialization_current(asset, out_dir):
            logger.info("  %s already downloaded and extracted — skipping", dataset)
            return DownloadResult(total_assets=1, skipped=1)
        refuse_a_shared_directory(asset, out_dir)  # before anything is written there
        if force:
            # Outlives a repair that fails, so the next ordinary run finishes it.
            # Nothing has to clear it: publication replaces the directory it is in.
            coherence.mark(out_dir, [asset.name])

        _banner(title, out_dir)
        return materialize_archive(asset, out_dir, fetcher=fetcher, force=True, timeout=timeout)


def download_normals_zip(
    dataset: str, workspace: Workspace, *, force: bool = False, fetcher: Fetcher, **_: object
) -> DownloadResult:
    """Download the C6 climate normals ZIP and extract it.

    A :class:`~foehn.registry.DownloadAdapter` that never lists STAC: this is the
    one dataset MeteoSwiss publishes as a fixed-URL ZIP rather than a collection.
    """
    asset = Asset.from_stac("normals", {"href": CLIMATE_NORMALS_ZIP_URL})
    title = "Climate normals (C6): fixed-URL ZIP"
    return _refresh_archive(dataset, asset, workspace, title=title, force=force, fetcher=fetcher, timeout=120)


def download_indoor_zip(
    dataset: str, workspace: Workspace, *, force: bool = False, fetcher: Fetcher, **_: object
) -> DownloadResult:
    """Download and extract the indoor climate scenarios ZIP.

    A :class:`~foehn.registry.DownloadAdapter` that does not go through
    :func:`stac_download`: the collection ships a single ``.csv.zip`` of
    per-station CSVs rather than individual CSV assets, and its skip rule is "has
    all of it been extracted", which is a property of the output directory rather
    than of one asset.
    """
    collection_id = COLLECTIONS[dataset]
    archives = assets_of(fetcher.items(collection_id), suffixes=(".zip",))
    if not archives:
        logger.warning("  No .zip asset found for %s", dataset)
        return DownloadResult(listed_nothing=True)
    title = f"Indoor scenarios: {collection_id}"
    return _refresh_archive(dataset, archives[0], workspace, title=title, force=force, fetcher=fetcher, timeout=300)
