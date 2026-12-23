"""Read snapshots: files a reader can keep open while a refresh replaces them.

A **Read snapshot** is a private directory of hard links beside the files it was
taken from. :func:`take` makes one, or shares the one it made of the same files, and
:func:`transient` gives back those taken inside a block. The rest is this module's:
reuse, which process owns what, removing what a killed process left, and cleaning up
on exit.

Knows about files and nothing else: not what is in them, nor which Dataset they are of.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import shutil
import threading
import time
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import IO

from foehn._locking import is_held, take_hold
from foehn.bronze import hold

logger = logging.getLogger(__name__)

_SNAPSHOT_PREFIX = ".foehn-snapshot-"
_HOLD_PREFIX = ".foehn-hold-"
_SNAPSHOT_STALE_AFTER = 24 * 60 * 60

# One id for this process, for its whole life. It names both the hold and the
# snapshots the hold speaks for, so another process can ask "is the owner of
# this snapshot still running?" with a single lock file rather than one per
# snapshot. A hold per snapshot would cost a descriptor per read, and enough
# reads would exhaust the process's descriptors even with every Dataset closed.
_HOLD_ID = uuid.uuid4().hex

_holds: dict[Path, IO[bytes]] = {}
"""The one open hold per bronze directory this process has snapshotted into."""

_InodeKey = tuple[str, tuple[tuple[int, int], ...]]
"""A directory, and the ``(device, inode)`` of each file read from it."""

_reusable: dict[_InodeKey, list[Path]] = {}
"""Snapshots keyed by the inodes they link, so repeated reads share one."""

_made: list[Path] = []
"""Snapshot directories to remove on the way out."""

_pinned: set[Path] = set()
"""Snapshots an ordinary read was handed. Kept until exit: see _clean_snapshots."""

_users: dict[Path, int] = {}
"""How many open :func:`transient` scopes are reading through each snapshot."""

_registry_lock = threading.Lock()
"""Guards the four registries above: the MCP server reads grids from many threads."""

_scope = threading.local()


def _hold_id_of(snapshot: Path) -> str:
    return snapshot.name[len(_SNAPSHOT_PREFIX) :].split("-", 1)[0]


def _take_process_hold(out_dir: Path) -> None:
    """Say, once per directory, that this process has live snapshots here."""
    if out_dir in _holds:
        return
    _holds[out_dir] = take_hold(out_dir / f"{_HOLD_PREFIX}{_HOLD_ID}.lock")


def _reap_stale_snapshots(out_dir: Path) -> None:
    """Remove snapshots whose owner is gone.

    Age alone is not abandonment. A process can outlive the lifetime below and
    still be reading through its snapshot, and deleting one out from under a
    live Dataset turns a stale directory into a FileNotFoundError mid-read — so
    the owner's hold is asked first.
    """
    cutoff = time.time() - _SNAPSHOT_STALE_AFTER
    for candidate in out_dir.glob(f"{_SNAPSHOT_PREFIX}*"):
        try:
            if candidate.stat().st_mtime >= cutoff:
                continue
            if is_held(out_dir / f"{_HOLD_PREFIX}{_hold_id_of(candidate)}.lock"):
                logger.debug("%s is old but its owner is still running; leaving it", candidate.name)
                continue
            shutil.rmtree(candidate, ignore_errors=True)
        except OSError:
            continue
    # A process that is killed leaves its hold's file behind too. Only the
    # process that made one ever locks it, so an old one nobody holds is done with.
    for lock in out_dir.glob(f"{_HOLD_PREFIX}*.lock"):
        with contextlib.suppress(OSError):
            if lock.stat().st_mtime < cutoff and not is_held(lock):
                lock.unlink()


def _inode_key(out_dir: Path, files: list[Path]) -> _InodeKey | None:
    """What makes two reads the same read: the very inodes they would link."""
    try:
        return (str(out_dir), tuple(sorted((f.stat().st_dev, f.stat().st_ino) for f in files)))
    except OSError:
        return None


def take(files: list[Path], directory: Path) -> list[Path]:
    """Give the reader a set of files that cannot change underneath it.

    Holding the refresh lock until the files were open is not enough. xarray
    keeps a bounded cache of open files and *closes* the ones it evicts, then
    reopens them **by path** on the next lazy read — so a Dataset opened from a
    coherent set still returned a later generation once its handle had been
    evicted and the file replaced underneath.

    A hard link names the inode, not the path. Publication replaces a file by
    renaming over it, which leaves the inode this link holds untouched, so a
    reopen through the snapshot reads the bytes it opened. Nothing is copied.

    Reads of the same inodes share one snapshot: a loop that opens the same
    unchanged files would otherwise leave a directory per pass, each pinning the
    generation it linked.

    Where the filesystem has no hard links, the files are *copied* instead:
    falling back to the originals would silently bring the race back. The copy
    is announced because it is slow.

    Takes *directory*'s refresh lock itself, since reuse and removal are decided
    under it. A caller that has to be sure the set is still the one it checked holds
    that lock from the check on; it nests.
    """
    with hold(directory):
        # Resolved before it names anything: two spellings of one directory would
        # look like two, and the second would try to lock the hold this process
        # already has, which take_hold refuses.
        return _take(files, directory.resolve())


def _take(files: list[Path], out_dir: Path) -> list[Path]:
    _reap_stale_snapshots(out_dir)

    key = _inode_key(out_dir, files)
    if key is not None:
        with _registry_lock:
            existing = _reusable.get(key)
        if existing and all(link.exists() for link in existing):
            _claim(existing[0].parent)
            return existing

    snapshot = out_dir / f"{_SNAPSHOT_PREFIX}{_HOLD_ID}-{uuid.uuid4().hex}"
    snapshot.mkdir(mode=0o700)
    try:
        _take_process_hold(out_dir)
        linked = [_link_or_copy(source, snapshot / source.name) for source in files]
    except BaseException:
        shutil.rmtree(snapshot, ignore_errors=True)
        raise
    with _registry_lock:
        _made.append(snapshot)
        if key is not None:
            _reusable[key] = linked
    _claim(snapshot)
    return linked


def _claim(snapshot: Path) -> None:
    """Record who reads through *snapshot*: the innermost transient scope, or a pinned read."""
    stack = getattr(_scope, "stack", None)
    with _registry_lock:
        if stack:
            stack[-1].append(snapshot)
            _users[snapshot] = _users.get(snapshot, 0) + 1
        else:
            _pinned.add(snapshot)


@contextlib.contextmanager
def transient() -> Generator[None]:
    """Remove the read snapshots taken inside this block once it ends.

    For a caller that closes every Dataset it opens before leaving the block —
    the MCP server's ``describe_grid``. Snapshots are otherwise kept until the
    process exits (see :func:`_clean_snapshots`), so a long-running server kept
    one per call, each pinning the generation of the files it linked long after
    upstream had replaced them. A snapshot also handed to a read outside any
    scope stays pinned, since that Dataset may still be reading through it.
    """
    stack = getattr(_scope, "stack", None)
    if stack is None:
        stack = _scope.stack = []
    taken: list[Path] = []
    stack.append(taken)
    try:
        yield
    finally:
        stack.pop()
        for snapshot in taken:
            _release(snapshot)


def _release(snapshot: Path) -> None:
    """Give back one scope's use of *snapshot*, removing it when nothing else reads through it.

    Under the directory's refresh lock: a read decides to reuse a snapshot under
    that lock, so it cannot claim this one in the middle of its removal.
    """
    with hold(snapshot.parent):
        with _registry_lock:
            remaining = _users.get(snapshot, 0) - 1
            if remaining > 0:
                _users[snapshot] = remaining
                return
            _users.pop(snapshot, None)
            if snapshot in _pinned:
                return
            if snapshot in _made:
                _made.remove(snapshot)
            for key in [key for key, links in _reusable.items() if links and links[0].parent == snapshot]:
                del _reusable[key]
        shutil.rmtree(snapshot, ignore_errors=True)


def _link_or_copy(source: Path, destination: Path) -> Path:
    try:
        os.link(source, destination)
    except OSError as exc:
        logger.warning(
            "Could not hard-link %s into a read snapshot (%s); copying instead. This is slower, and "
            "happens on filesystems without hard links.",
            source.name,
            exc,
        )
        shutil.copy2(source, destination)
    return destination


def _clean_snapshots() -> None:
    """Drop this process's snapshots and release its holds.

    Not tied to a Dataset's lifetime: a Dataset derived from another shares its
    file handles but not its identity, so collecting the original would pull the
    files out from under the derived one. Released at exit instead, and reaped
    later by a process that finds them old and their owner gone.
    """
    for snapshot in _made:
        shutil.rmtree(snapshot, ignore_errors=True)
    _made.clear()
    _reusable.clear()
    _pinned.clear()
    _users.clear()
    for out_dir, held in _holds.items():
        with contextlib.suppress(Exception):
            held.close()
        with contextlib.suppress(OSError):
            (out_dir / f"{_HOLD_PREFIX}{_HOLD_ID}.lock").unlink()
    _holds.clear()


atexit.register(_clean_snapshots)


__all__ = ["take", "transient"]
