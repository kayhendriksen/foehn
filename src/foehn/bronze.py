"""Reading, converting and removing the files a Dataset has in :term:`Bronze`.

For code that takes the files as they are: the lock that keeps a refresh from
replacing them meanwhile, which of them are pending, and which belong to one table.
Replacing files is not done here, so nothing that only reads depends on the
download engine.
"""

from __future__ import annotations

import json
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from foehn._locking import reentrant_lock
from foehn.atomicwrite import recover_directory, recoverable
from foehn.collections import DatasetKind, forecast_run_from_filename, kind
from foehn.meteocsv import group_csv_paths

# Both names are shared with foehn 0.5.x, which may use the same Workspace.
MARKER = ".foehn-incoherent.json"
LOCK = ".foehn-refresh.lock"


def _lock_path(out_dir: Path) -> Path:
    """Where the lock of *out_dir* is: beside the directory itself, however it is reached.

    Two workspaces can link to one directory, and beside each link they held a
    lock of their own. Where nothing can be created beside the directory, as with
    the root of a disk, the place of the link has to do.
    """
    real = out_dir.resolve()
    if real.parent.exists() and not os.access(real.parent, os.W_OK):
        real = out_dir.parent.resolve() / out_dir.name
    return real.with_name(f".{real.name}{LOCK}")


@contextmanager
def hold(directory: Path) -> Generator[None]:
    """Hold one Dataset's Bronze directory for a whole refresh, snapshot or conversion.

    Not merely the marker's read-modify-write. Two refreshes of the same set
    each checked coherence, each downloaded, and each published into the same
    directory, interleaving into a set neither produced. A reader could likewise
    pass the coherence check and then take its files after a refresh had started
    replacing them. A conversion holds it too: it judges its output current by
    mtime, so a source replaced while it was still being read left stale
    Parquet newer than the new source, and every later run skipped it.

    Reentrant: a reader holds this across acquiring files and snapshotting them,
    and the acquisition takes it again inside that scope. A file lock belongs to
    the descriptor, so nesting it any other way deadlocks a thread against
    itself.

    The lock file sits beside the directory rather than in it. The ZIP-shipped
    kinds publish by replacing the whole directory, and Windows will not rename
    a directory with a file open inside it.

    Restores what an interrupted publication left, but does not create the
    directory: whether there is anything to read is the caller's to look at, and
    only once it holds this.
    """
    with reentrant_lock(_lock_path(directory)):
        # A killed archive publication can leave its complete previous version only
        # in the backup. Restored while holding the lock, so a second caller cannot
        # race it, and before a refresh creates the directory and obscures the gap.
        recover_directory(directory.resolve())
        yield


def is_present(directory: Path) -> bool:
    """Whether :func:`hold` would find a directory at *directory*, without taking it.

    For a caller that must leave nothing behind for a Dataset never downloaded: the
    lock is a file. A publication moves the directory away for a moment, for good if
    it is killed there, so the directory alone does not answer it. Asked again last,
    since the publication may have finished between the first two questions.
    """
    return directory.is_dir() or recoverable(directory) or directory.is_dir()


def read_pending(out_dir: Path) -> set[str] | None:
    """Which files a previous run left at an unknown generation.

    None means the marker exists but cannot be understood. That is not the same
    as "nothing pending": a marker truncated by the crash it was recording would
    otherwise fail open and release the very files it was written to protect.
    """
    try:
        raw = (out_dir / MARKER).read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeDecodeError):
        # Bytes that are not UTF-8 are as unreadable as a failed read. Raised,
        # they surfaced as a decode error from whichever read or refresh asked.
        return None
    try:
        recorded = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(recorded, dict):
        return None
    pending = recorded.get("pending")
    if not isinstance(pending, list):
        return None
    return {str(name) for name in pending}


def group_csv_files(csv_dir: Path, dataset: str) -> dict[tuple[str, ...], list[Path]]:
    """Group the data CSVs in a Dataset's Bronze directory into the tables built from them.

    Shared by the Parquet converter and the Delta ingestion script, which build
    one table per group and must agree on where the boundaries are. The naming
    rules are :func:`~foehn.meteocsv.group_csv_paths`'s; what is added here is
    what only the directory can say. An archive's members are found in its
    subdirectories too, as the load path finds them, and a Forecast run whose
    download is still missing files is left out: two partial runs left by failed
    downloads outnumber the complete one before them, and by size alone would
    pass for the usual run.
    """
    archive = kind(dataset) is DatasetKind.ARCHIVE_CSV
    csv_files = sorted(csv_dir.rglob("*.csv") if archive else csv_dir.glob("*.csv"))
    if kind(dataset) is DatasetKind.FORECAST_CSV:
        pending = read_pending(csv_dir)
        missing = [path.name for path in csv_files] if pending is None else pending
        unfinished = {run for name in missing if (run := forecast_run_from_filename(name)) is not None}
        csv_files = [path for path in csv_files if forecast_run_from_filename(path.name) not in unfinished]
    return group_csv_paths(csv_files, dataset)


__all__ = ["LOCK", "MARKER", "group_csv_files", "hold", "is_present", "read_pending"]
