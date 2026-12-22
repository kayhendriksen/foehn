"""How one dataset's assets become files in :term:`Bronze`.

What each Dataset kind wants of its listing, handed to :mod:`foehn.refresh`, plus
the two kinds that ship a ZIP instead. Every adapter here has the shape
:class:`~foehn.registry.DownloadAdapter` names, so the registry row holds one
whichever path a kind takes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from foehn import coherence
from foehn.assets import Asset, assets_of, collection_assets, latest_run_of, select
from foehn.bronze import hold
from foehn.collections import (
    CLIMATE_NORMALS_ZIP_URL,
    COLLECTIONS,
    ROLLING_TIME_SLICES,
    forecast_run_from_filename,
    time_slice_from_filename,
)
from foehn.fetch import DEFAULT_WORKERS, Fetcher
from foehn.refresh import Listing, Pruner, refresh
from foehn.retention import record_listing
from foehn.transfer import DownloadResult, materialization_current, materialize_archive, refuse_a_shared_directory
from foehn.workspace import Workspace

logger = logging.getLogger(__name__)


def _banner(title: str, out_dir: Path) -> None:
    """Announce one download path, and where its files go."""
    logger.info("%s", "=" * 60)
    logger.info("%s", title)
    logger.info("Output dir: %s", out_dir)
    logger.info("%s", "=" * 60)


# --- What Bronze keeps ---


def unlisted_rolling(listed: list[Asset]) -> Callable[[str], bool]:
    """A Pruner: the rolling-slice CSVs (``recent``, ``now``) the Collection no longer lists.

    Only those: a ``historical`` or unsliced file is still a correct record of
    what was measured, and nothing upstream will ever serve it again.
    """
    names = {asset.name for asset in listed}

    def superseded(name: str) -> bool:
        return name.endswith(".csv") and name not in names and time_slice_from_filename(name) in ROLLING_TIME_SLICES

    return superseded


def other_runs(listed: list[Asset]) -> Callable[[str], bool]:
    """A Pruner: every forecast file but the run a download selects, which is what ``load`` returns.

    That run is the newest complete one in the full listing, and a clean run has
    just put all of it in Bronze. Conversion and ingestion choose again from what
    Bronze holds, by size alone, and anything else there can win: a couple of
    partial runs left by failed downloads, a file of this run renamed or withdrawn
    since, or a newer run MeteoSwiss took files out of after it was downloaded. One
    that is selected again later is downloaded again.
    """
    selected = latest_run_of(listed)
    names = {asset.name for asset in listed if asset.forecast_run == selected}

    def superseded(name: str) -> bool:
        return selected is not None and forecast_run_from_filename(name) is not None and name not in names

    return superseded


# --- One listing path, configured per dataset kind ---


def stac_download(
    *,
    suffixes: tuple[str, ...],
    title: str,
    list_items: Callable[[str, Fetcher], list[dict[str, Any]]] | None = None,
    excludes: str | None = None,
    time_sliced: bool = False,
    latest_run: bool = False,
    with_metadata: bool = False,
    prune: Pruner | None = None,
) -> Callable[..., DownloadResult]:
    """Build the download adapter for a kind whose assets come from a STAC listing.

    These kinds differ only in which files they want of it. How those get to disk is
    :func:`~foehn.refresh.refresh`'s.

    Returns a :class:`~foehn.registry.DownloadAdapter`, so the odd kinds that do
    not list STAC at all (the ZIP-shipped ones) stay expressible as plain
    functions of the same shape.

    Args:
        suffixes: Which asset file types this kind downloads.
        title: Heading for the log banner, e.g. "GRIB2 collection".
        list_items: How to list the Collection, for a kind whose plain walk is
            too slow — the GRIB2 forecasts are one item per file. Defaults to
            :meth:`~foehn.fetch.Fetcher.items`. Stopping that walk early is no
            shortcut: the API lists oldest first, so it only reaches the oldest
            run, whose files are already expiring.
        excludes: Do not want assets whose name contains this, e.g. the ensemble
            members of a forecast run.
        time_sliced: Whether ``time_slice`` narrows this kind's assets. False
            where the filenames carry no slice.
        latest_run: Keep only the newest **Forecast run**. A forecast_local run
            is ~32 CSVs at ~30 MB; an ICON-CH1 run's control member is ~3,500
            GRIB2 files at ~2 MB.
        with_metadata: Whether the collection-level metadata files (stations,
            parameters, inventory) are fetched with the data and reported as one
            result.
        prune: Which files a clean run deletes from Bronze. None for the grid
            kinds.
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
        collection_id = COLLECTIONS[dataset]
        out_dir = workspace.bronze(dataset)
        listed: list[str] = []

        def listing() -> Listing:
            _banner(f"{title}: {collection_id}", out_dir)
            metadata = collection_assets(fetcher.collection(collection_id), suffixes=(".csv",)) if with_metadata else []
            items = fetcher.items(collection_id) if list_items is None else list_items(collection_id, fetcher)
            logger.info("  Found %d items", len(items))
            every = assets_of(items, suffixes=suffixes)
            listed.extend(asset.name for asset in every)
            wanted = select(
                [asset for asset in every if excludes is None or excludes not in asset.name],
                time_slices=time_slice if time_sliced else None,
                latest_run=latest_run,
            )
            if latest_run and (run := latest_run_of(wanted)) is not None:
                available = len({a.forecast_run for a in every if a.forecast_run is not None})
                logger.info("  Newest complete forecast run: %s (of %d listed)", run, available)
            return Listing([*metadata, *wanted], every)

        with hold(out_dir):
            result = refresh(
                dataset, workspace, listing, prune=prune, since=since, workers=workers, force=force, fetcher=fetcher
            )
            # The evidence conversion and ingestion need to retire a table whose files
            # are gone. Only a clean run has seen everything there is.
            if time_sliced and result.complete:
                record_listing(out_dir, sorted(set(listed)))
        return result

    return download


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
