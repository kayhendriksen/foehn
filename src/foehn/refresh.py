"""Bringing a Dataset's :term:`Bronze` files up to MeteoSwiss's current listing.

Replacing files safely takes a fixed order: lock, list, read what is pending,
decide what to skip, record what is about to be replaced, transfer, release what
succeeded, prune. It is written here once. A caller says which files it wants;
what arrived is kept, and the next refresh fetches only the rest. :func:`refresh`
is for downloads, which count a failure and go on; :func:`refresh_to_read` is for
grid reads, which need the whole set; :func:`refresh_archive` is for a Dataset that
ships as one ZIP, whose directory is replaced whole.

The file type decides how a file is known to be current. A CSV is asked for with
the ETag of the copy on disk, and the server answers 304. Anything else is
compared with the ``updated`` its listing states.

Replacing several files one at a time has a middle: some new, some old, every one of
them present. MeteoSwiss restates a file under its original name, so a Dataset
assembled from that middle is wrong in a way nothing downstream can detect. The
middle is recorded while it exists, as :term:`Pending files`, and the record outlives
the process that made it. Only this module writes it.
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
    upstream_revision,
)
from foehn.workspace import Workspace

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Listing:
    """What a Collection lists, and what the caller wants of it."""

    wanted: list[Asset]
    every: list[Asset]
    """Every data file of the Dataset's kind that is listed, wanted or not.

    The only evidence that a file is gone upstream, so pruning trusts nothing else.
    """


Pruner = Callable[[list[Asset]], Callable[[str], bool]]
"""``(the full listing) -> (file name) -> is it superseded?``.

Only answers. :func:`refresh` asks after a clean run over a listing that held
files, and deletes. Without one, Bronze only ever grew: a forecast run is ~1 GB,
and a station MeteoSwiss stopped publishing kept its rolling files in every later
table.
"""


# --- The record of pending files ---

# How long :func:`_releasing` lets finished files wait to be recorded, in seconds
# and as a multiple of what the last recording cost. The whole record is written
# each time, so once per file would be quadratic in a forecast run of thousands.
# The multiple keeps the wait to milliseconds for a small set, whose last file can
# take longer than all the others together.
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

    Written *before* the fetch, not after a failure. A process killed outright
    between publishing one file and the next never reaches an exception handler,
    and the set it leaves behind is exactly the one this is for.

    Callers hold the Dataset's lock.
    """
    known = read_pending(out_dir)
    if known is None:
        # Unreadable, so every file here is at an unknown generation. Merging
        # into nothing would turn "state unknown" into a tidy empty set that the
        # next successful refresh of any set then deletes. Spelled out instead,
        # it still blocks every file, and is readable again.
        known = _every_file(out_dir)
    _write_pending(out_dir, known | set(names))


def _clear(out_dir: Path, names: list[str]) -> None:
    """Release only the files a refresh actually brought to one generation.

    Callers hold the Dataset's lock. A refresh that did not complete may name
    only the files it finished, and of a grid set only those :func:`_releasing`
    allows: whether the rest are mixed is exactly what it cannot answer.
    """
    pending = read_pending(out_dir)
    if pending is None:
        # Unreadable: every file here is still in question except the ones this
        # refresh has just brought to one generation. Left alone, the marker
        # blocked every set for good, and every refresh downloaded its whole set
        # again. Spelled out, each other set is released by its own next refresh.
        pending = _every_file(out_dir)
    elif not pending & set(names):
        return
    _write_pending(out_dir, pending - set(names))


@contextmanager
def _releasing(
    out_dir: Path, names: Iterable[str], *, first: Callable[[], None] | None = None
) -> Generator[Callable[[str], None]]:
    """Release each of *names* once it has finished, however the refresh ends.

    Yields the function to call with the name of a finished file; one that is not
    among *names* stays pending. What finished is recorded every few seconds at
    most, for a process that is killed, and when the block is left, for a failure
    or a Ctrl-C.

    *names* are for the caller to choose, and a grid file belongs there only if
    its listing says when it was updated. Released without that, it would pass
    for current beside files of a later generation, and nothing could tell.

    *first* is called before each release, to save what the release relies on. If it
    raises, the files stay pending.

    A record that cannot be saved only costs a repeated download, so it is logged:
    raised, it would end the refresh, or replace the interrupt already on its way.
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


def _changed_since(updated: str, cutoff: datetime) -> bool:
    """Compare STAC timestamps as instants, retaining files of unknown age."""
    revision = parse_instant(updated)
    return revision is None or revision > cutoff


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


# --- The order ---


def _delete_superseded(out_dir: Path, superseded: Callable[[str], bool]) -> None:
    paths = [path for path in sorted(out_dir.iterdir()) if path.is_file() and superseded(path.name)]
    if not paths:
        return
    # Pending until they are gone, since a crash or a file in use can keep them, and a
    # run is not converted while files of it are. Another run that lost only some could
    # win, and the selected one would get a withdrawn file's column back.
    _mark(out_dir, [path.name for path in paths])
    for path in paths:
        path.unlink(missing_ok=True)
    logger.info("  Removed %d file(s) no longer published, or of another forecast run", len(paths))


def _prune(out_dir: Path, listing: Listing, prune: Pruner | None) -> None:
    """Delete what the full listing supersedes, and stop waiting for what will never arrive."""
    superseded = prune(listing.every) if prune is not None else None
    if superseded is not None:
        _delete_superseded(out_dir, superseded)
    # Nothing delivers a file that never arrived and is no longer listed, or is not
    # wanted any more. Left pending, it had offline reads refused for good.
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
        # A CSV is never skipped here: its 304 says whether it is current. Nor is a
        # pending file: without a date in the listing every local file counts as current,
        # so a retry skipped the files it was there to repair, and then released them.
        return not (_is_csv(asset) or force or asset.name in pending) and already_current(asset, path)

    csvs = [asset for asset in wanted if _is_csv(asset)]
    grids = [asset for asset in wanted if not _is_csv(asset)]

    # Unconditional GETs for these: a stored ETag would come back 304 and keep
    # whatever is on disk, however damaged. One whose file is gone is recorded
    # too, since a forecast run short of a few files has to be told apart from a
    # complete one after this process is gone.
    distrusted = [asset for asset in csvs if force or asset.name in pending or not (out_dir / asset.name).exists()]
    # Only the grid files being replaced can leave a set mixed; the rest keep the
    # generation they had. One file on its own has nothing to be mixed with.
    replaced = [asset for asset in grids if not skip(asset, out_dir / asset.name)]
    if not (len(grids) > 1 or force or pending):
        replaced = []

    etag_run = EtagRun.begin(workspace) if any(map(_is_csv, [*listing.every, *listing.wanted])) else None
    if etag_run is not None:
        for asset in distrusted:
            etag_run.values.pop(asset.href, None)
        _forget_other_sources(etag_run.values, wanted, collection_id)

    # Recorded before the first byte moves: a process killed between publishing
    # one file and the next never reaches a handler.
    if recorded := [asset.name for asset in [*distrusted, *replaced]]:
        out_dir.resolve().mkdir(parents=True, exist_ok=True)
        _mark(out_dir, recorded)

    def save_etags() -> None:
        if etag_run is not None and etag_run.values != etag_run.original:
            etag_run.commit(collection_id)

    # A grid file is released on its own only with a date to compare: without
    # one the next refresh could not tell it from a later generation.
    releasable = [asset.name for asset in [*csvs, *(a for a in grids if upstream_revision(a) is not None)]]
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
        # Unlike the saves on the way, this one raises: a refresh that cannot keep
        # its ETags has not finished. Those of files no longer listed go after a
        # clean run only, as the files do.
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

        # Pending files come before the cursor. Otherwise an invalidated file that
        # still exists looks unchanged forever after a failed forced refresh.
        wanted = [
            asset
            for asset in found.wanted
            if cutoff is None
            or _changed_since(asset.updated, cutoff)
            or _changed_since(asset.item_updated, cutoff)
            or asset.name in pending
            or not (out_dir / asset.name).exists()
        ]
        if since and not wanted:
            logger.info("  Nothing changed — skipping")

        result = _replace(dataset, workspace, wanted, found, force=force, workers=workers, fetcher=fetcher)

        # What is no longer listed goes only after a clean run: after a failure the
        # partial run on disk may be the newest thing there is, and nothing is lost by
        # waiting. ``every`` is the whole Collection even with ``since``, which narrows
        # what is fetched from it, possibly to nothing.
        if result.complete:
            _prune(out_dir, found, prune)
        return result


def _use_local(dataset: str, out_dir: Path, cached: Callable[[str], bool], cause: FetchError) -> list[Path]:
    """The local copy of a set whose listing cannot be reached, if it is one to trust.

    The record of pending files is all that can speak for it: there is no listing to
    compare the files with. Those that did arrive are not pending themselves, so the
    ones that never did have to be asked for by name.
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
            # Whether the set was left mixed is not measured: a file can be rewritten
            # with other bytes at the same length and its mtime put back, and both
            # signals then say nothing happened. The record is what counts.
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

        # All of this set has arrived, so one that is still absent is no longer listed,
        # and nothing will deliver it. Files outside the set stay pending: finishing
        # ``tabs`` says nothing about whether ``rhiresd`` ever completed.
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
            # Outlives a repair that fails, so the next ordinary run finishes it.
            # Nothing has to clear it: publication replaces the directory it is in.
            _mark(out_dir, [asset.name])
        return materialize_archive(asset, out_dir, fetcher=fetcher, force=True, timeout=timeout)


__all__ = ["Listing", "Pruner", "refresh", "refresh_archive", "refresh_to_read"]
