"""Whether the grid files on disk are one generation, or several.

MeteoSwiss restates a grid file under its original name, so a refresh replaces
files rather than adding them. Replacing several one at a time has a middle:
some new, some old, every one of them present. A Dataset assembled from that
middle is wrong in a way nothing downstream can detect, so the middle is
recorded while it exists and the recording outlives the process that made it.

What lives here is for code that replaces files: writing the marker that names the
files whose generation is unknown. Reading it, and the lock a writer holds for its
whole refresh and a reader while it takes its snapshot, are :mod:`foehn.bronze`'s.

``gridfiles`` refreshes for a read, ``downloads`` refreshes for ``foehn.download()``,
and ``grids`` reads. All three write to or read from the same directory, so all
three speak this protocol. When only the read path did, an ordinary
``foehn.download()`` running beside it produced exactly the mixed set this is
for, with nothing on disk to say so.

Explicitly forced CSV refreshes use the same pending filenames for retry state:
an invalidated local file must be repaired even when its upstream timestamp is
older than the incremental cursor. CSV repairs clear independently, and so does a
grid file whose listing states when it was updated (:func:`releasing`): the next
refresh can tell from that date whether it is still current. Without one, a grid
set is released only after its complete refresh succeeds. The files a Forecast run
is still missing are pending too, which is what tells a partial run on disk from a
complete one: :func:`~foehn.bronze.group_csv_files` leaves it out.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from pathlib import Path

from foehn.atomicwrite import write_text
from foehn.bronze import MARKER, hold, read_pending

logger = logging.getLogger(__name__)

# How long :func:`releasing` lets finished files wait to be recorded, in seconds
# and as a multiple of what the last recording cost. The whole record is written
# each time, so once per file would be quadratic in a forecast run of thousands.
# The multiple keeps the wait to milliseconds for a small set, whose last file can
# take longer than all the others together.
_SAVE_WITHIN = 5.0
_SAVE_COST_FACTOR = 20


@contextmanager
def refresh_lock(out_dir: Path) -> Generator[None]:
    """:func:`~foehn.bronze.hold`, for a refresh: the directory is there to be written to."""
    with hold(out_dir):
        out_dir.resolve().mkdir(parents=True, exist_ok=True)
        yield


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

    Callers hold :func:`refresh_lock`. A refresh that did not complete may name
    only the files it finished, and of a grid set only those :func:`releasing`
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
    _write(out_dir, pending - set(names))


@contextmanager
def releasing(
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
            clear(out_dir, sorted(finished))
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


def missing(out_dir: Path) -> set[str]:
    """The pending files that are not on disk: a set they belong to is incomplete.

    Nothing for an unreadable marker, which names no file that is not there.
    """
    return {name for name in read_pending(out_dir) or () if not (out_dir / name).exists()}


def blocked(out_dir: Path, names: list[str]) -> set[str]:
    """The subset of *names* recorded as being at an unknown generation."""
    pending = read_pending(out_dir)
    if pending is None:
        return set(names)  # an unreadable marker blocks everything it could name
    return pending & set(names)


__all__ = [
    "blocked",
    "clear",
    "mark",
    "missing",
    "refresh_lock",
    "releasing",
]
