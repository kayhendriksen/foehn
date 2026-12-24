"""Bringing a Dataset's :term:`Bronze` files up to MeteoSwiss's current listing.

Replacing files safely takes a fixed order: lock, list, read what is pending, decide what
to skip, record what is about to be replaced, transfer, release what succeeded, prune.

* :func:`refresh` is for downloads, which count a failure and go on.
* :func:`refresh_to_read` is for grid reads, which need the whole set.
* :func:`refresh_archive` is for a Dataset that ships as one ZIP.

A CSV is current if the server answers its ETag with a 304. Any other file is compared
with the ``updated`` in its listing.

MeteoSwiss restates files under the same name, so a refresh that stops half-way leaves a
set of old and new files that nothing later could tell apart. The files not finished are
therefore recorded as :term:`Pending files`. Only this module writes that record.
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from foehn._urls import asset_filename
from foehn.assets import Asset
from foehn.atomicwrite import write_text
from foehn.bronze import MARKER, hold, read_pending
from foehn.collections import COLLECTIONS
from foehn.fetch import DEFAULT_WORKERS, Fetcher, FetchError
from foehn.state import EtagRun, parse_instant
from foehn.transfer import (
    DownloadResult,
    OnError,
    WriteResult,
    already_current,
    csv_to_disk,
    fetch_all,
    materialization_current,
    materialize_archive,
    refuse_a_shared_directory,
    stream_to_disk,
)
from foehn.workspace import Workspace

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Listing:
    """What a Collection lists, and what the caller wants of it."""

    wanted: list[Asset]
    every: list[Asset]
    """Every data file of the Dataset's kind that is listed, wanted or not.

    The only evidence that a file is gone upstream.
    """


Pruner = Callable[[list[Asset]], Callable[[str], bool]]
"""``(the full listing) -> (file name) -> is it superseded?``.

Asked after a clean run over a listing that held files. :func:`refresh` does the deleting.
"""


# --- The record of pending files ---

# How long finished files wait to be recorded: at most this many seconds, or this many times
# what the last recording took. Each one writes the whole record, so once per file would be
# slow for a forecast run of thousands.
_SAVE_WITHIN = 5.0
_SAVE_COST_FACTOR = 20


def _write_pending(out_dir: Path, names: set[str]) -> None:
    marker = out_dir / MARKER
    if not names:
        marker.unlink(missing_ok=True)
        return
    write_text(marker, json.dumps({"pending": sorted(names)}, indent=2))


def _every_file(out_dir: Path) -> set[str]:
    """What an unreadable marker could have been protecting: every file here."""
    return {path.name for path in out_dir.iterdir() if path.is_file() and not path.name.startswith(".")}


def _mark(out_dir: Path, names: list[str]) -> None:
    """Record that these files may be at different generations from each other.

    Before the fetch, since a process that is killed cannot do it afterwards.

    Callers hold the Dataset's lock.
    """
    known = read_pending(out_dir)
    if known is None:
        # Unreadable, so any file here could be pending. Name them all.
        known = _every_file(out_dir)
    _write_pending(out_dir, known | set(names))


def _clear(out_dir: Path, names: list[str]) -> None:
    """Release only the files a refresh actually brought to one generation.

    A refresh that did not complete may name only the files it finished, and of a grid set
    only those :func:`_releasing` allows. Callers hold the Dataset's lock.
    """
    pending = read_pending(out_dir)
    if pending is None:
        # Unreadable, so any other file here could be pending. Naming them lets each be
        # released by its own next refresh.
        pending = _every_file(out_dir)
    elif not pending & set(names):
        return
    _write_pending(out_dir, pending - set(names))


@contextmanager
def _releasing(
    out_dir: Path, names: Iterable[str], *, first: Callable[[], None] | None = None
) -> Generator[Callable[[str], None]]:
    """Release each of *names* once it has finished, however the refresh ends.

    Yields the function to call with the name of a finished file. One that is not among
    *names* stays pending. The record is saved every few seconds, in case the process is
    killed, and when the block ends for any reason.

    Name a grid file only if its listing says when it was updated. Without a date, the next
    refresh could not tell it from a later generation.

    *first* is called before each save, to save what the release relies on. If it raises,
    the files stay pending. A failed save is only logged, since it costs no more than a
    repeated download.
    """
    releasable = set(names)
    finished: set[str] = set()
    due = time.monotonic()

    def save() -> None:
        nonlocal due
        started = time.monotonic()
        try:
            if first is not None:
                first()
            _clear(out_dir, sorted(finished))
            finished.clear()
        except Exception as exc:  # noqa: BLE001 - whatever went wrong, the refresh itself is fine
            logger.warning("  Could not save the progress of %s: %s", out_dir.name, exc)
            due = time.monotonic() + _SAVE_WITHIN  # not again, and warned again, for every file
            return
        now = time.monotonic()
        due = now + min(_SAVE_WITHIN, _SAVE_COST_FACTOR * (now - started))

    def release(name: str) -> None:
        if name in releasable:
            finished.add(name)
            if time.monotonic() >= due:
                save()

    try:
        yield release
    finally:
        if finished:
            save()


def _missing(out_dir: Path) -> set[str]:
    """The pending files that are not on disk: a set they belong to is incomplete.

    Nothing for an unreadable marker, which names no file that is not there.
    """
    return {name for name in read_pending(out_dir) or () if not (out_dir / name).exists()}


def _blocked(out_dir: Path, names: list[str]) -> set[str]:
    """The subset of *names* recorded as being at an unknown generation."""
    pending = read_pending(out_dir)
    if pending is None:
        return set(names)  # an unreadable marker blocks everything it could name
    return pending & set(names)


# --- Which files are current ---


def _is_csv(asset: Asset) -> bool:
    return asset.extension == ".csv"


def _write(fetcher: Fetcher, asset: Asset, path: Path, etag: str | None) -> WriteResult:
    return (csv_to_disk if _is_csv(asset) else stream_to_disk)(fetcher, asset, path, etag)


def _since_instant(since: str | None) -> datetime | None:
    if not since:
        return None
    cutoff = parse_instant(since)
    if cutoff is None:
        raise ValueError(f"since={since!r} is not an ISO 8601 timestamp with a timezone.")
    return cutoff


def _changed_since(asset: Asset, cutoff: datetime) -> bool:
    """Whether *asset* or its item was restated after *cutoff*, or does not say when."""
    return any(moment is None or moment > cutoff for moment in (asset.updated_at, asset.item_updated_at))


def _forget_other_sources(store: dict[str, str], wanted: list[Asset], collection_id: str) -> None:
    """Drop the ETags of other URLs that would be saved under a wanted file's name.

    An ETag speaks for the bytes of its own URL. If another URL has since written the file,
    a 304 would keep the wrong bytes. A URL that names no Collection may be this one's, and
    is dropped too.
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


# --- The order ---


def _delete_superseded(out_dir: Path, superseded: Callable[[str], bool]) -> None:
    paths = [path for path in sorted(out_dir.iterdir()) if path.is_file() and superseded(path.name)]
    if not paths:
        return
    # Pending until they are gone: if some are left behind, that run must not be converted.
    _mark(out_dir, [path.name for path in paths])
    for path in paths:
        path.unlink(missing_ok=True)
    logger.info("  Removed %d file(s) no longer published, or of another forecast run", len(paths))


def _prune(out_dir: Path, listing: Listing, prune: Pruner | None) -> None:
    """Delete what the full listing supersedes, and stop waiting for what will never arrive."""
    superseded = prune(listing.every) if prune is not None else None
    if superseded is not None:
        _delete_superseded(out_dir, superseded)
    # A missing file that is no longer listed or wanted will never arrive. Left pending, it
    # would block offline reads for good.
    listed = {asset.name for asset in [*listing.every, *listing.wanted]}
    absent = _missing(out_dir)
    gone = [name for name in absent if name not in listed or (superseded is not None and superseded(name))]
    if gone:
        _clear(out_dir, gone)


def _replace(
    dataset: str,
    workspace: Workspace,
    wanted: list[Asset],
    listing: Listing,
    *,
    force: bool = False,
    workers: int = DEFAULT_WORKERS,
    on_error: OnError = "count",
    label: str = "file",
    fetcher: Fetcher,
) -> DownloadResult:
    """Bring *wanted* up to date, with the lock held: the order both kinds of refresh share.

    Whatever ends it, the files it did not finish are pending and the ones it did
    are not, except a grid file whose listing states no date.
    """
    collection_id = COLLECTIONS[dataset]
    out_dir = workspace.bronze(dataset)
    pending = _blocked(out_dir, [asset.name for asset in listing.wanted])

    def skip(asset: Asset, path: Path) -> bool:
        # A CSV is always asked for: its 304 says whether it is current. So is a pending
        # file, since one without a date in the listing would pass for current.
        return not (_is_csv(asset) or force or asset.name in pending) and already_current(asset, path)

    csvs = [asset for asset in wanted if _is_csv(asset)]
    grids = [asset for asset in wanted if not _is_csv(asset)]

    # Fetched without an ETag, since a 304 would keep whatever is on disk. Missing files are
    # recorded too, to tell a partial forecast run from a complete one.
    distrusted = [asset for asset in csvs if force or asset.name in pending or not (out_dir / asset.name).exists()]
    # Only files being replaced can leave a set mixed, and one file alone cannot.
    replaced = [asset for asset in grids if not skip(asset, out_dir / asset.name)]
    if not (len(grids) > 1 or force or pending):
        replaced = []

    etag_run = EtagRun.begin(workspace) if any(map(_is_csv, [*listing.every, *listing.wanted])) else None
    if etag_run is not None:
        for asset in distrusted:
            etag_run.values.pop(asset.href, None)
        _forget_other_sources(etag_run.values, wanted, collection_id)

    # Before the first transfer, since a process that is killed cannot do it afterwards.
    if recorded := [asset.name for asset in [*distrusted, *replaced]]:
        out_dir.resolve().mkdir(parents=True, exist_ok=True)
        _mark(out_dir, recorded)

    def save_etags() -> None:
        if etag_run is not None and etag_run.values != etag_run.original:
            etag_run.commit(collection_id)

    # A grid file without a date is released only with the whole set: see _releasing.
    releasable = [asset.name for asset in [*csvs, *(a for a in grids if a.updated_at is not None)]]
    with _releasing(out_dir, releasable, first=save_etags) as finished:
        result = fetch_all(
            wanted,
            out_dir,
            fetcher=fetcher,
            workers=workers,
            write=_write,
            skip=skip,
            etags=etag_run.values if etag_run is not None else None,
            on_error=on_error,
            finished=finished,
            label=label,
        )
    result.listed_nothing = not listing.every

    if etag_run is not None:
        # Unlike the saves on the way, this one raises. ETags of files no longer listed go
        # after a clean run only, as the files do.
        listed = {asset.href for asset in [*listing.every, *listing.wanted]} if result.complete else None
        etag_run.commit(collection_id, listed=listed)
    # Only a run that finished can say an undated set is whole again.
    if result.failed == 0 and read_pending(out_dir) != set():
        _clear(out_dir, [asset.name for asset in wanted])
    return result


def refresh(
    dataset: str,
    workspace: Workspace,
    listing: Callable[[], Listing],
    *,
    prune: Pruner | None = None,
    since: str | None = None,
    workers: int = DEFAULT_WORKERS,
    force: bool = False,
    fetcher: Fetcher,
) -> DownloadResult:
    """Fetch the files *listing* wants that are not current in Bronze, and count them.

    A file that fails is counted, and the rest go on. It stays pending, as does
    every file an interrupt or a kill kept from finishing: the next refresh fetches
    those whatever its freshness rule or *since* says. The ones that finished are
    not fetched again.

    Args:
        dataset: Whose Bronze directory is refreshed.
        workspace: Where that is.
        listing: Called with the Dataset's lock held, so an older listing cannot
            prune a file another refresh has just added. Nothing on disk has
            changed when it raises.
        prune: Which files the listing supersedes. None keeps everything, as the
            grid kinds do: their Bronze is also the ``open_dataset`` cache, and for
            radar it is the archive itself.
        since: Leave out files restated no later than this, unless they are
            missing or pending.
        workers: Concurrent transfers.
        force: Trust neither local files nor stored ETags.
        fetcher: The network port.
    """
    # Before anything is recorded: a refused call must not leave its files pending.
    if workers <= 0:
        raise ValueError("workers must be a positive integer")
    cutoff = _since_instant(since)
    collection_id = COLLECTIONS[dataset]
    out_dir = workspace.bronze(dataset)

    with hold(out_dir):
        found = listing()
        if not found.every:
            logger.warning("  %s lists no files right now", collection_id)

        pending = _blocked(out_dir, [asset.name for asset in found.wanted])

        # Pending files are wanted whatever ``since`` says, or they would never be repaired.
        wanted = [
            asset
            for asset in found.wanted
            if cutoff is None
            or _changed_since(asset, cutoff)
            or asset.name in pending
            or not (out_dir / asset.name).exists()
        ]
        if since and not wanted:
            logger.info("  Nothing changed — skipping")

        result = _replace(dataset, workspace, wanted, found, force=force, workers=workers, fetcher=fetcher)

        # Only after a clean run: after a failure, the partial run on disk may be the newest
        # there is. ``every`` is the whole Collection, also with ``since``.
        if result.complete:
            _prune(out_dir, found, prune)
        return result


def _use_local(dataset: str, out_dir: Path, cached: Callable[[str], bool], cause: FetchError) -> list[Path]:
    """The local copy of a set whose listing cannot be reached, if it is one to trust.

    Without a listing, only the record of pending files can say. Missing files are not in
    *paths*, so they are looked up by name.
    """
    paths = [path for path in sorted(out_dir.glob("*")) if path.is_file() and cached(path.name)]
    if not paths:
        raise cause
    mixed = _blocked(out_dir, [path.name for path in paths])
    absent = {name for name in _missing(out_dir) if cached(name)}
    if mixed or absent:
        problem = "mixes file generations" if mixed else "is incomplete"
        raise FetchError(
            f"The local cache for {dataset!r} {problem}: a previous refresh failed part-way "
            f"through and {len(mixed | absent)} of these file(s) were never completed. It is not safe to read. "
            f"Re-run with the collection reachable to finish the refresh, or delete {out_dir} to start clean."
        ) from cause
    what = paths[0].name if len(paths) == 1 else f"{len(paths)} locally cached files"
    warnings.warn(
        f"Could not reach the STAC API to verify the {dataset!r} cache ({type(cause).__name__}); "
        f"using {what} without checking the collection for a newer version or a complete/unique match.",
        stacklevel=2,
    )
    return paths


def refresh_to_read(
    dataset: str,
    workspace: Workspace,
    listing: Callable[[], list[Asset]],
    *,
    cached: Callable[[str], bool],
    label: str = "file",
    fetcher: Fetcher,
) -> list[Path]:
    """Bring the files *listing* names up to date, and return where they are.

    A read needs its whole set, so the first failure ends it. When MeteoSwiss cannot
    be reached there is one rule, whichever request failed: complete local files are
    used with a warning, and files that are pending never are.

    The paths are only safe to open while the caller holds the Dataset's lock
    (:func:`~foehn.bronze.hold`): once it is let go, another refresh can replace them.

    Args:
        dataset: Whose Bronze directory is read.
        workspace: Where that is.
        listing: Called with the lock held. What it raises other than a
            :class:`~foehn.fetch.FetchError` is the caller's to explain, and nothing
            on disk has changed.
        cached: Whether a file name belongs to this set, for when the listing cannot
            say.
        label: What the log calls one file.
        fetcher: The network port.

    Raises:
        FetchError: A file could not be fetched, or the listing not reached, and the
            local files are not a complete set of one :term:`Generation`.
    """
    out_dir = workspace.bronze(dataset)
    with hold(out_dir):
        try:
            wanted = listing()
        except FetchError as exc:
            return _use_local(dataset, out_dir, cached, exc)
        if not wanted:
            return []

        names = [asset.name for asset in wanted]
        paths = sorted({out_dir / name for name in names})
        try:
            _replace(
                dataset, workspace, wanted, Listing(wanted, wanted), on_error="raise", label=label, fetcher=fetcher
            )
        except FetchError as exc:
            # The record decides, not size or mtime: both can be unchanged in a replaced file.
            if _blocked(out_dir, names):
                raise FetchError(
                    f"Could not refresh {dataset!r} ({type(exc).__name__}: {exc}). The refresh did not "
                    "complete, so this set may now mix file generations and is not safe to read; re-run "
                    "to finish it."
                ) from exc
            if not all(path.exists() for path in paths):
                raise
            warnings.warn(
                f"Could not refresh {dataset!r} ({type(exc).__name__}); using the complete local cache.",
                stacklevel=2,
            )
            return paths

        # The whole listed set has arrived, so a file of it that is still missing is no
        # longer listed. Files of other sets stay pending.
        if gone := [name for name in _missing(out_dir) if cached(name)]:
            _clear(out_dir, gone)
        return paths


def refresh_archive(
    dataset: str,
    workspace: Workspace,
    listing: Callable[[], Asset | None],
    *,
    force: bool = False,
    timeout: int = 120,
    fetcher: Fetcher,
) -> DownloadResult:
    """Fetch and extract the ZIP *listing* names, unless Bronze already holds all of it.

    The directory is replaced whole or not at all, so there is no mix to record. A
    failure is raised, and leaves the files there were.

    Args:
        dataset: Whose Bronze directory is replaced.
        workspace: Where that is.
        listing: Called with the lock held. None when there is no archive to fetch.
        force: Fetch it whatever is on disk. Stays pending until it succeeds.
        timeout: Seconds the server may take between two parts of the archive.
        fetcher: The network port.
    """
    out_dir = workspace.bronze(dataset)
    # A conversion holds the lock while it reads the directory this replaces.
    with hold(out_dir):
        asset = listing()
        if asset is None:
            return DownloadResult(listed_nothing=True)
        if not (force or _blocked(out_dir, [asset.name])) and materialization_current(asset, out_dir):
            logger.info("  %s already downloaded and extracted — skipping", dataset)
            return DownloadResult(total_assets=1, skipped=1)
        refuse_a_shared_directory(asset, out_dir)  # before anything is written there
        if force and out_dir.is_dir():
            # So that the next run finishes it if this one fails. Publication removes the mark,
            # with the directory it is in.
            _mark(out_dir, [asset.name])
        return materialize_archive(asset, out_dir, fetcher=fetcher, timeout=timeout)


__all__ = ["Listing", "Pruner", "refresh", "refresh_archive", "refresh_to_read"]
