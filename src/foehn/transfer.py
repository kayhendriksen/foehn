"""Turning a set of :class:`~foehn.assets.Asset` into files on disk.

:mod:`foehn.fetch` owns *one* HTTP call. This module owns *many*: the worker
pool, destination de-duplication, per-asset failure isolation, ETag bookkeeping,
atomic writes and the counting that produces a :class:`DownloadResult`.

Every download path shares :func:`fetch_all`. Three things vary between them, and
they are its parameters:

* which assets to skip without asking the network (``skip``),
* how one asset becomes one file (``write``),
* whether a failed asset is counted or fatal (``on_error``).

With one producer, ``DownloadResult.total_assets`` has one meaning, and
``downloaded + skipped + failed == total_assets`` holds.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import Future, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from foehn import atomicwrite
from foehn._urls import redact_urls, safe_url
from foehn.archives import safe_extract
from foehn.assets import Asset
from foehn.fetch import DEFAULT_WORKERS, Fetcher, worker_pool
from foehn.meteocsv import utf8_meteoswiss_csv

logger = logging.getLogger(__name__)


@dataclass
class DownloadResult:
    """Summary of a download call.

    Callers use this to decide whether to run expensive downstream work
    (e.g. Spark MERGE INTO) without scanning the output directory.

    ``downloaded + skipped + failed == total_assets`` always holds:
    ``total_assets`` is every asset handed to :func:`fetch_all`, ``skipped``
    counts both the ones ``skip`` rejected locally and the ones the server
    answered 304 for, and destination collisions count as skipped too.
    """

    total_assets: int = 0
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    filenames: list[str] = field(default_factory=list)
    listed_nothing: bool = False
    """The Collection listed no file of this kind, so this run says nothing about what changed.

    Not a failure: the hail radar is empty out of season.
    """

    @property
    def complete(self) -> bool:
        """Whether this run saw everything there is and fetched all it wanted of it.

        The one test of a run that later ones may build on: only then is a file that
        is not listed really gone, and only then may ``since`` move past this run. A
        cursor moved past a failure, or past an empty listing, skips whatever was
        restated before it.
        """
        return self.failed == 0 and not self.listed_nothing

    def __add__(self, other: DownloadResult) -> DownloadResult:
        """Combine two results, for callers that run more than one pass.

        The standard CSV path downloads collection metadata and item data as two
        passes and reports them as one.
        """
        return DownloadResult(
            total_assets=self.total_assets + other.total_assets,
            downloaded=self.downloaded + other.downloaded,
            skipped=self.skipped + other.skipped,
            failed=self.failed + other.failed,
            filenames=self.filenames + other.filenames,
            listed_nothing=self.listed_nothing or other.listed_nothing,
        )


# --- Writers: how one asset becomes one file ---


@dataclass(frozen=True)
class WriteResult:
    """What a :data:`Writer` did with one asset.

    ``downloaded=False`` is the conditional-GET case: the server said 304, so
    the file on disk is already current. ``etag`` is the validator to store for
    next time, or None when the response carried none.
    """

    downloaded: bool
    etag: str | None = None


Writer = Callable[[Fetcher, Asset, Path, str | None], WriteResult]
"""``(fetcher, asset, destination, stored etag) -> WriteResult``. Runs on a worker thread."""

SkipRule = Callable[[Asset, Path], bool]
"""``(asset, destination) -> skip it?``. Runs on the main thread, before anything is queued."""


def exists(_asset: Asset, filepath: Path) -> bool:
    """A :data:`SkipRule` for static assets: fetch each one once.

    Lives here rather than with either caller: the download paths and the
    gridded read path share the rule.
    """
    return filepath.exists()


def skip_except(skip: SkipRule | None, forced: set[str]) -> SkipRule:
    """*skip*, but never for a file whose generation is in question.

    When a Collection omits ``updated``, or states it in a form that will not
    parse, every local file counts as current. A retry then skipped the files it
    was there to repair, and clearing their marker on that "success" released
    the mix untouched.
    """

    def decide(asset: Asset, path: Path) -> bool:
        return path.name not in forced and skip is not None and skip(asset, path)

    return decide


# How far a file's mtime may sit below the ``updated`` it was dated with and
# still count as that revision. A filesystem that keeps whole (or even) seconds
# rounds the date down, and without slack it would read as stale on every run.
_MTIME_SLACK = timedelta(seconds=2)


def upstream_revision(asset: Asset) -> datetime | None:
    """When MeteoSwiss last restated *asset*, or None if the listing does not say."""
    if not asset.updated:
        return None
    try:
        moment = datetime.fromisoformat(asset.updated)
    except ValueError:
        return None
    # STAC timestamps are UTC. One written without its offset raised a
    # TypeError comparing naive with aware, which ended the whole download.
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def already_current(asset: Asset, filepath: Path) -> bool:
    """A :data:`SkipRule`: is the local copy of *asset* up to date?

    Handles MeteoSwiss's in-place overwrites — e.g. CombiPrecip reanalysis
    (CPCH) replaces the original CPC hourly file with the same filename
    ~8 days later. A plain :func:`exists` check would leave the stale version
    on disk; comparing the STAC "updated" timestamp against local mtime
    picks up those server-side updates. :func:`stream_to_disk` dates each file
    by the revision it holds, so the mtime answers "which revision", not "when
    did the transfer end".
    """
    if not filepath.exists():
        return False
    remote_dt = upstream_revision(asset)
    if remote_dt is None:
        return True
    try:
        local_dt = datetime.fromtimestamp(filepath.stat().st_mtime, tz=UTC)
    except OSError:
        return True
    return remote_dt <= local_dt + _MTIME_SLACK


def _date_by_revision(path: Path, asset: Asset) -> None:
    """Set *path*'s mtime to the ``updated`` of the revision it was fetched as.

    Dated by when the transfer ended, a file whose correction was published
    while the old bytes were still streaming finished *after* that correction,
    and :func:`already_current` took it for the correction from then on. Dated
    by the ``updated`` that chose it, the correction is newer and gets fetched.
    Best effort: where the filesystem refuses, the file keeps its completion
    time.
    """
    revision = upstream_revision(asset)
    if revision is None:
        return
    with contextlib.suppress(OSError):
        os.utime(path, (path.stat().st_atime, revision.timestamp()))


def stream_to_disk(fetcher: Fetcher, asset: Asset, path: Path, _etag: str | None) -> WriteResult:
    """Stream a binary Asset through Staging, independent of its Fetcher Adapter."""
    with atomicwrite.staged(path, suffix=".transfer") as staged:
        fetcher.stream(asset.href, staged)
    # Dated once published, not while staged: a stage carrying an old revision's
    # date looks abandoned to a process reaping stale stages.
    _date_by_revision(path, asset)
    return WriteResult(downloaded=True)


def csv_to_disk(fetcher: Fetcher, asset: Asset, path: Path, etag: str | None) -> WriteResult:
    """Fetch a CSV conditionally, re-encode to UTF-8, and write it.

    Only sends the stored ETag when the local file is still there — otherwise a
    304 would report "skipped" over a file that no longer exists.

    MeteoSwiss CSVs are usually UTF-8 but some are Windows-1252; normalise to
    UTF-8. Bytes in, bytes out — decoding to str here only to re-encode on write
    would hold three copies of a multi-hundred-MB CSV at once, times ``workers``.
    """
    validator = etag if etag and path.exists() else None
    fetched = fetcher.get(asset.href, etag=validator, timeout=60)
    if fetched.not_modified:
        return WriteResult(downloaded=False)
    atomicwrite.write_bytes(path, utf8_meteoswiss_csv(fetched.body))
    return WriteResult(downloaded=True, etag=fetched.etag)


_MATERIALIZATION_MARKER = ".foehn-complete.json"


def _href_digest(href: str) -> str:
    """Identify a source URL without keeping it.

    The marker only ever compares this for equality, and the URL can carry a
    query token. A digest answers the same question and leaves no credential on
    disk.
    """
    return hashlib.sha256(href.encode("utf-8")).hexdigest()


def _recorded_materialization(out_dir: Path) -> dict[str, Any]:
    """What the marker in *out_dir* says, or nothing if there is none that can be read."""
    try:
        recorded = json.loads((out_dir / _MATERIALIZATION_MARKER).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return recorded if isinstance(recorded, dict) else {}


def materialization_current(asset: Asset, out_dir: Path) -> bool:
    """Whether ``out_dir`` is a complete materialization of this Archive Asset."""
    recorded = _recorded_materialization(out_dir)
    # "href" is the pre-0.5 spelling. Still honoured on read so an existing
    # workspace is not re-downloaded; only ever written as a digest.
    legacy = recorded.get("href") == asset.href
    if not (recorded.get("href_sha256") == _href_digest(asset.href) or legacy):
        return False
    if asset.updated and recorded.get("updated") != asset.updated:
        return False
    # A marker without the list says nothing about them, and is taken at its word.
    members = recorded.get("members")
    if isinstance(members, list) and not all((out_dir / str(name)).is_file() for name in members):
        return False
    if legacy:
        # Accepting it is not enough: the URL it holds can carry a query token,
        # and it was written world-readable. Rewrite it before saying "current",
        # so the credential stops being at rest the first time we look at it.
        # If that rewrite fails, the token is still there — swallowing the error
        # and reporting "current" would leave it there for good, so report not
        # current instead and let the archive be materialized again.
        return _migrate_marker(out_dir / _MATERIALIZATION_MARKER, asset)
    return True


def _migrate_marker(marker: Path, asset: Asset) -> bool:
    """Replace a pre-0.5 marker with the digest schema, privately."""
    try:
        atomicwrite.write_text(
            marker,
            json.dumps({"href_sha256": _href_digest(asset.href), "updated": asset.updated}, sort_keys=True),
            mode=atomicwrite.PRIVATE_FILE_MODE,
        )
    except OSError:
        logger.warning(
            "Could not rewrite the legacy materialization marker at %s, which holds the source URL "
            "verbatim. Treating the archive as not materialized so it is written afresh.",
            marker,
        )
        return False
    return True


# What a file manager leaves in a folder that was merely looked at.
_FILE_MANAGER_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}


def _files_not_of(asset: Asset, directory: Path) -> list[str]:
    """The files in *directory* that no download of this Archive Asset put there."""
    members = _recorded_materialization(directory).get("members")
    if not isinstance(members, list):
        # foehn 0.5 did not list them, but it left the ZIP they came from beside them.
        members = []
        with (
            contextlib.suppress(OSError, ValueError, zipfile.BadZipFile),
            zipfile.ZipFile(directory / asset.name) as zf,
        ):
            members = zf.namelist()
    ours = {asset.name, *map(str, members)}
    found = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if (path.is_symlink() or not path.is_dir()) and path.name not in _FILE_MANAGER_FILES
    }
    return sorted(name for name in found - ours if not name.startswith(".foehn-"))


def refuse_a_shared_directory(asset: Asset, out_dir: Path, destination: Path | None = None) -> None:
    """Raise ValueError if *out_dir* is a link to a directory an archive may not replace.

    Publishing one replaces the whole directory. Behind a link that can be any
    directory: the one the link is in, another Dataset's, or one with other files.
    A download completed there earlier does not settle it, since anyone who uses
    the directory can have added to it since.

    *destination* is the directory about to be replaced, where that was settled
    earlier. *out_dir* has to lead there still: a link pointed elsewhere meanwhile
    would have the new place judged and the old one replaced.
    """
    real, bronze = out_dir.resolve(), out_dir.parent.resolve()
    if destination is not None and destination != real:
        raise ValueError(
            f"{out_dir} led to {destination} when this download started, and now leads to {real}. "
            "Nothing was replaced. Run the download again."
        )
    if real == bronze / out_dir.name:
        return  # no link: a directory of foehn's own
    if real.is_relative_to(bronze) or bronze.is_relative_to(real):
        held = "which holds other downloads, or is among them"
    elif others := _files_not_of(asset, real):
        held = f"which holds files foehn has no record of, such as {others[0]!r}"
    else:
        return
    raise ValueError(
        f"{out_dir} is a link to {real}, {held}. Downloading this dataset would replace all of it. "
        "Keep only this dataset there, or link to an empty directory instead."
    )


def materialize_archive(
    asset: Asset,
    out_dir: Path,
    *,
    fetcher: Fetcher,
    force: bool = False,
    timeout: int = 120,
) -> DownloadResult:
    """Fetch and extract one Archive Asset as a staged, complete Bronze directory."""
    if not force and materialization_current(asset, out_dir):
        return DownloadResult(total_assets=1, skipped=1)
    refuse_a_shared_directory(asset, out_dir)

    def write(fetcher: Fetcher, asset: Asset, path: Path, _etag: str | None) -> WriteResult:
        with atomicwrite.staged(path, suffix=".transfer") as staged:
            fetcher.stream(asset.href, staged, timeout=timeout)
        return WriteResult(downloaded=True)

    def check(destination: Path) -> None:
        refuse_a_shared_directory(asset, out_dir, destination)

    with atomicwrite.staged_directory(out_dir, check=check) as staged_dir:
        result = fetch_all(
            [asset],
            staged_dir,
            fetcher=fetcher,
            write=write,
            on_error="raise",
            label="archive",
        )
        safe_extract(staged_dir / asset.name, staged_dir)
        # The archive itself is not a member: deleting it to save space is fine.
        members = sorted(
            path.relative_to(staged_dir).as_posix()
            for path in staged_dir.rglob("*")
            if path.is_file() and path != staged_dir / asset.name
        )
        atomicwrite.write_text(
            staged_dir / _MATERIALIZATION_MARKER,
            json.dumps(
                {"href_sha256": _href_digest(asset.href), "updated": asset.updated, "members": members}, sort_keys=True
            ),
            mode=atomicwrite.PRIVATE_FILE_MODE,
        )
    return result


# --- The engine ---

OnError = Literal["count", "raise"]


def _dedupe_by_destination(pairs: list[tuple[Asset, Path]]) -> tuple[list[tuple[Asset, Path]], int]:
    """Keep one (asset, destination) pair per destination path, and count the drops.

    Two hrefs resolving to the same local filename would have workers streaming
    into the same ``.part`` file at once and corrupting it. A collision is an
    upstream naming quirk we can't resolve here, so keep the first and say so
    rather than dropping one silently.
    """
    kept: dict[Path, Asset] = {}
    dropped = 0
    for asset, filepath in pairs:
        if filepath in kept:
            logger.warning("  Duplicate destination %s — skipping %s", filepath.name, safe_url(asset.href))
            dropped += 1
            continue
        kept[filepath] = asset
    return [(asset, filepath) for filepath, asset in kept.items()], dropped


def _record_etag(etags: dict[str, str] | None, asset: Asset, outcome: WriteResult) -> None:
    if etags is None or not outcome.downloaded:
        return
    if outcome.etag:
        etags[asset.href] = outcome.etag
    else:
        # Server returned 200 without an ETag. Keeping the old one would re-send
        # it as If-None-Match forever, so this asset would re-download every run
        # and never once be skipped.
        etags.pop(asset.href, None)


def _record_finished(
    etags: dict[str, str] | None,
    transfers: dict[Future[WriteResult], Asset],
    finished: Callable[[str], None] | None,
) -> None:
    """Record what an interrupted batch still finished.

    The pool waits for the transfers already running, so their files are
    published too, with nobody left in the loop to record them.
    """
    for fut, asset in transfers.items():
        if fut.done() and not fut.cancelled() and fut.exception() is None:
            _record_etag(etags, asset, fut.result())
            if finished is not None:
                finished(asset.name)


def fetch_all(
    assets: Iterable[Asset],
    out_dir: Path,
    *,
    fetcher: Fetcher,
    workers: int = DEFAULT_WORKERS,
    write: Writer = stream_to_disk,
    skip: SkipRule | None = None,
    etags: dict[str, str] | None = None,
    on_error: OnError = "count",
    finished: Callable[[str], None] | None = None,
    label: str = "file",
) -> DownloadResult:
    """Fetch *assets* into *out_dir*, concurrently, and report what happened.

    Args:
        assets: What to fetch. Each lands at ``out_dir / asset.name``.
        out_dir: Destination directory, created if absent.
        fetcher: The network port. Safe to share across the pool — it hands each
            worker thread its own session.
        workers: Concurrent transfers.
        write: How one asset becomes one file. :func:`stream_to_disk` for
            binaries, :func:`csv_to_disk` for the conditional-GET CSV path.
        skip: Decided locally, before anything is queued — an existence check, or
            a "local mtime is newer than the STAC ``updated``" check. Assets it
            rejects are counted as skipped and never touched.
        etags: The ETag store, read when submitting and updated as results
            arrive. Mutated in place; the caller owns loading and saving it. An
            interrupted batch leaves it holding every transfer that finished.
        on_error: ``"count"`` isolates a failed asset so one transient 404 or
            timeout can't abort the batch (and discard the ETags collected from
            the others). ``"raise"`` re-raises the first failure, for callers
            that cannot proceed with a partial set — a grid read needs its files.
        finished: Called on the calling thread with the name of each file as its
            transfer completes, for a caller that keeps its own record of them.
            An interrupted batch can name a file twice, and leaves out none that
            finished.
        label: Noun for the log lines ("CSV", "metadata", "binary", "grid").

    Returns:
        A :class:`DownloadResult` whose four counts sum to ``total_assets``.
    """
    if workers <= 0:
        raise ValueError("workers must be a positive integer")

    assets = list(assets)
    out_dir.mkdir(parents=True, exist_ok=True)

    queued: list[tuple[Asset, Path]] = []
    preskipped = 0
    for asset in assets:
        filepath = out_dir / asset.name
        if skip is not None and skip(asset, filepath):
            preskipped += 1
            continue
        queued.append((asset, filepath))

    queued, collisions = _dedupe_by_destination(queued)
    skipped = preskipped + collisions

    total = len(queued)
    downloaded = 0
    failed = 0
    filenames: list[str] = []

    if total:
        logger.info("  %d %s(s) to process", total, label)
        future_to_asset: dict[Future[WriteResult], Asset] = {}
        try:
            with worker_pool(min(workers, total)) as pool:
                # ETags are read here, on the main thread, and written below as
                # results arrive — also on the main thread. The store is never
                # touched from a worker.
                for asset, filepath in queued:
                    etag = (etags or {}).get(asset.href)
                    future_to_asset[pool.submit(write, fetcher, asset, filepath, etag)] = asset
                for i, fut in enumerate(as_completed(future_to_asset), 1):
                    asset = future_to_asset[fut]
                    try:
                        outcome = fut.result()
                    except Exception as exc:
                        if on_error == "raise":
                            # The pool drops what has not started: a read that is
                            # already lost must not fetch the rest of its set.
                            raise
                        failed += 1
                        logger.warning(
                            "  [%d/%d] FAILED: %s — %s", i, total, safe_url(asset.href), redact_urls(str(exc))
                        )
                        continue
                    # The ETag first: a caller may save both when it is told of the file.
                    _record_etag(etags, asset, outcome)
                    if finished is not None:
                        finished(asset.name)
                    if not outcome.downloaded:
                        skipped += 1
                        continue
                    downloaded += 1
                    filenames.append(asset.name)
                    logger.info("  [%d/%d] Downloaded: %s", i, total, asset.name)
        except BaseException:
            _record_finished(etags, future_to_asset, finished)
            raise

    if skipped:
        logger.info("  Skipped %d unchanged %s(s)", skipped, label)
    if failed:
        logger.warning("  %d %s(s) failed to download", failed, label)
    logger.info("  Done — %d %s(s) downloaded", downloaded, label)

    return DownloadResult(
        total_assets=len(assets),
        downloaded=downloaded,
        skipped=skipped,
        failed=failed,
        filenames=filenames,
    )


__all__ = [
    "DownloadResult",
    "SkipRule",
    "WriteResult",
    "Writer",
    "already_current",
    "csv_to_disk",
    "exists",
    "fetch_all",
    "materialization_current",
    "materialize_archive",
    "refuse_a_shared_directory",
    "skip_except",
    "stream_to_disk",
]
