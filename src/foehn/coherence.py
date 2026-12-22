"""Whether the grid files on disk are one generation, or several.

MeteoSwiss restates a grid file under its original name, so a refresh replaces
files rather than adding them. Replacing several one at a time has a middle:
some new, some old, every one of them present. A Dataset assembled from that
middle is wrong in a way nothing downstream can detect, so the middle is
recorded while it exists and the recording outlives the process that made it.

Two things live here because more than one module needs them and those modules
sit on opposite sides of a seam:

* the lock a writer holds for its whole refresh, and a reader holds while it
  takes its snapshot;
* the marker naming the files whose generation is unknown.

``gridfiles`` refreshes for a read, ``downloads`` refreshes for ``foehn.download()``,
and ``grids`` reads. All three write to or read from the same directory, so all
three speak this protocol. When only the read path did, an ordinary
``foehn.download()`` running beside it produced exactly the mixed set this is
for, with nothing on disk to say so.

Explicitly forced CSV refreshes use the same pending filenames for retry state:
an invalidated local file must be repaired even when its upstream timestamp is
older than the incremental cursor. CSV repairs clear independently; a grid set
is released only after its complete refresh succeeds. The files a Forecast run is
still missing are pending too, which is what tells a partial run on disk from a
complete one: :func:`group_csv_files` leaves it out.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from foehn._locking import reentrant_lock
from foehn.atomicwrite import recover_directory, write_text
from foehn.collections import DatasetKind, forecast_run_from_filename, kind
from foehn.meteocsv import group_csv_paths

logger = logging.getLogger(__name__)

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
def refresh_lock(out_dir: Path) -> Generator[None]:
    """Hold one dataset's Bronze directory for a whole refresh, snapshot or conversion.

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
    """
    with reentrant_lock(_lock_path(out_dir)):
        out_dir = out_dir.resolve()
        # A killed archive publication can leave its complete previous version
        # only in the backup. Recover before mkdir obscures that missing target,
        # and while holding the dataset lock so a second caller cannot race it.
        recover_directory(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        yield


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


def _write(out_dir: Path, names: set[str]) -> None:
    marker = out_dir / MARKER
    if not names:
        marker.unlink(missing_ok=True)
        return
    write_text(marker, json.dumps({"pending": sorted(names)}, indent=2))


def _every_file(out_dir: Path) -> set[str]:
    """What an unreadable marker could have been protecting: every file here."""
    return {path.name for path in out_dir.iterdir() if path.is_file() and not path.name.startswith(".")}


def mark(out_dir: Path, names: list[str]) -> None:
    """Record that these files may be at different generations from each other.

    Written *before* the fetch, not after a failure. A process killed outright
    between publishing one file and the next never reaches an exception handler,
    and the set it leaves behind is exactly the one this is for.

    Callers hold :func:`refresh_lock`.
    """
    known = read_pending(out_dir)
    if known is None:
        # Unreadable, so every file here is at an unknown generation. Merging
        # into nothing would turn "state unknown" into a tidy empty set that the
        # next successful refresh of any set then deletes. Spelled out instead,
        # it still blocks every file, and is readable again.
        known = _every_file(out_dir)
    _write(out_dir, known | set(names))


def clear(out_dir: Path, names: list[str]) -> None:
    """Release only the files a refresh actually brought to one generation.

    Callers hold :func:`refresh_lock`, and reach here only after a refresh that
    completed. A failed one never clears: whether it left the set mixed is
    exactly what it cannot answer.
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
    _write(out_dir, pending - set(names))


def blocked(out_dir: Path, names: list[str]) -> set[str]:
    """The subset of *names* recorded as being at an unknown generation."""
    pending = read_pending(out_dir)
    if pending is None:
        return set(names)  # an unreadable marker blocks everything it could name
    return pending & set(names)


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


__all__ = ["LOCK", "MARKER", "blocked", "clear", "group_csv_files", "mark", "read_pending", "refresh_lock"]
