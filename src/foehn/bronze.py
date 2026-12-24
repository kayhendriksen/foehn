"""Reading, converting and removing the files a Dataset has in :term:`Bronze`.

The lock that keeps a refresh from replacing them meanwhile, which of them are pending, and
which belong to one table. Replacing files is :mod:`foehn.refresh`'s, so what only reads does
not depend on the download engine.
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

    Two workspaces can link to one directory, and have to share its lock. Beside the link if
    nothing can be created beside the directory, as with the root of a disk.
    """
    real = out_dir.resolve()
    if real.parent.exists() and not os.access(real.parent, os.W_OK):
        real = out_dir.parent.resolve() / out_dir.name
    return real.with_name(f".{real.name}{LOCK}")


@contextmanager
def hold(directory: Path) -> Generator[None]:
    """Hold one Dataset's Bronze directory for a whole refresh, snapshot or conversion.

    The whole of it, because:

    * two refreshes at once would mix their files;
    * a reader could take files that a refresh has begun to replace;
    * a conversion judges its output by mtime, so a source replaced while it is read would
      leave stale Parquet that looks current.

    Reentrant, since a reader holds it around a refresh that takes it too.

    The lock file is beside the directory, because Windows cannot rename a directory with an
    open file in it, and the ZIP kinds replace theirs whole.

    Restores what an interrupted publication left, but does not create the directory. Whether
    there is anything to read is for the caller to check, once it holds this.
    """
    with reentrant_lock(_lock_path(directory)):
        # With the lock held, and before a refresh creates the directory, which would hide it.
        recover_directory(directory.resolve())
        yield


def is_present(directory: Path) -> bool:
    """Whether :func:`hold` would find a directory at *directory*, without taking it.

    For a caller that must leave nothing behind for a Dataset never downloaded, since the lock
    is a file. A publication moves the directory away for a moment, or for good if killed, so
    its backup counts too. The directory is asked for again last, in case it is back by then.
    """
    return directory.is_dir() or recoverable(directory) or directory.is_dir()


def read_pending(out_dir: Path) -> set[str] | None:
    """Which files a previous run left at an unknown generation.

    None if the marker cannot be understood. That is not "nothing pending": a marker damaged
    by a crash must not release the files it names.
    """
    try:
        raw = (out_dir / MARKER).read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeDecodeError):
        # Bytes that are not UTF-8 are as unreadable as a failed read.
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

    Shared by Parquet and Delta. The names decide, by
    :func:`~foehn.meteocsv.group_csv_paths`, and the directory adds two things. An archive's
    members are found in its subdirectories too. A Forecast run that is still missing files is
    left out, as several partial runs would make their size look like the usual one.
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
