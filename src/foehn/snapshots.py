"""Read snapshots: files a reader can keep open while a refresh replaces them.

A **Read snapshot** is a private directory of hard links beside the files it was
taken from. :func:`take` makes or shares one, and :func:`transient` gives back those taken
inside a block. Knows nothing of what is in the files, or which Dataset they are of.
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

# Names this process's lock and its snapshots, so another process can ask whether the owner
# of a snapshot still runs. One lock per directory, since each costs a file descriptor. A
# forked child gets its own id: see _start_afresh.
_HOLD_ID = uuid.uuid4().hex

_holds: dict[Path, IO[bytes]] = {}
"""The one open hold per bronze directory this process has snapshotted into."""

_InodeKey = tuple[str, tuple[tuple[int, int], ...]]
"""A directory, and the ``(device, inode)`` of each file read from it."""

_reusable: dict[_InodeKey, list[Path]] = {}
"""Snapshots keyed by the inodes they link, so repeated reads share one."""

_Stamp = tuple[int, int, int]
"""A file's size, modification time and change time."""

_copied: dict[Path, _Stamp] = {}
"""What the source of each copied file looked like. A hard link needs no such note."""

_made: list[Path] = []
"""Snapshot directories to remove on the way out."""

_pinned: set[Path] = set()
"""Snapshots an ordinary read was handed. Kept until exit: see _clean_snapshots."""

_users: dict[Path, int] = {}
"""How many open :func:`transient` scopes are reading through each snapshot."""

_registry_lock = threading.Lock()
"""Guards the registries above: the MCP server reads grids from many threads."""

_scope = threading.local()

_inherited: list[IO[bytes]] = []
"""The parent's holds, in a forked child. Kept open: the child may be reading its parent's snapshots."""


def _hold_id_of(snapshot: Path) -> str:
    return snapshot.name[len(_SNAPSHOT_PREFIX) :].split("-", 1)[0]


def _take_process_hold(out_dir: Path) -> None:
    """Say, once per directory, that this process has live snapshots here."""
    if out_dir in _holds:
        return
    _holds[out_dir] = take_hold(out_dir / f"{_HOLD_PREFIX}{_HOLD_ID}.lock")


def _reap_stale_snapshots(out_dir: Path) -> None:
    """Remove snapshots whose owner is gone.

    Old is not enough: a process can still be reading through one it made days ago.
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
    # The lock files of killed processes. Only its owner ever locks one.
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


def _stamp(path: Path) -> _Stamp:
    found = path.stat()
    return (found.st_size, found.st_mtime_ns, found.st_ctime_ns)


def _still_holds(link: Path, source: Path) -> bool:
    """Whether *link*, taken from a file with *source*'s inode number, is of what *source* is now.

    A hard link keeps its inode, so the number cannot pass to another file. A copy
    leaves the original's free, and the file that replaces it can be given the same.
    """
    try:
        return link.samefile(source) or _copied.get(link) == _stamp(source)
    except OSError:
        return False


def take(files: list[Path], directory: Path) -> list[Path]:
    """Give the reader a set of files that cannot change underneath it.

    xarray closes files it has not used for a while and reopens them by path, so holding
    the refresh lock while opening them is not enough. A refresh replaces a file by renaming
    another over it, which does not touch a hard link to the old one.

    Reads of the same files share one snapshot. Without hard links the files are copied,
    which is slow and logged.

    Takes *directory*'s refresh lock itself. A caller that has checked the set holds the lock
    from that check on; it nests.
    """
    with hold(directory):
        # Two spellings of one directory have to share its lock.
        return _take(files, directory.resolve())


def original(path: Path) -> Path:
    """The Bronze file that *path* in a read snapshot was taken from. Any other path is its own."""
    return path.parent.parent / path.name if path.parent.name.startswith(_SNAPSHOT_PREFIX) else path


def _take(files: list[Path], out_dir: Path) -> list[Path]:
    _reap_stale_snapshots(out_dir)

    key = _inode_key(out_dir, files)
    if key is not None:
        with _registry_lock:
            existing = _reusable.get(key)
        if existing and all(_still_holds(existing[0].parent / source.name, source) for source in files):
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

    For a caller that closes every Dataset it opened before the block ends. Others are kept
    until the process exits, as is one that a read outside any block was given too.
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

    Under the refresh lock, so that no read can start to share it while it is removed.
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
            for link in [link for link in _copied if link.parent == snapshot]:
                del _copied[link]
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
        # Read before copying, so a source that changes meanwhile does not look like the copy.
        stamp = _stamp(source)
        shutil.copy2(source, destination)
        with _registry_lock:
            _copied[destination] = stamp
    return destination


def _clean_snapshots() -> None:
    """Drop this process's snapshots and release its holds.

    At exit rather than with the Dataset: one derived from it shares its files, and nothing
    says when the last is done.
    """
    for snapshot in _made:
        shutil.rmtree(snapshot, ignore_errors=True)
    _made.clear()
    _reusable.clear()
    _copied.clear()
    _pinned.clear()
    _users.clear()
    for out_dir, held in _holds.items():
        with contextlib.suppress(Exception):
            held.close()
        with contextlib.suppress(OSError):
            (out_dir / f"{_HOLD_PREFIX}{_HOLD_ID}.lock").unlink()
    _holds.clear()


atexit.register(_clean_snapshots)


def _start_afresh() -> None:
    """Forget, in a forked child, the snapshots its parent made: they are the parent's to remove.

    Otherwise the child would remove them on its own exit, while the parent reads them.
    """
    global _HOLD_ID, _registry_lock  # noqa: PLW0603 - a child needs its own of both
    # Another thread of the parent may have held it, and is not here to let go.
    _registry_lock = threading.Lock()
    _HOLD_ID = uuid.uuid4().hex
    _inherited.extend(_holds.values())
    for registry in (_holds, _reusable, _copied, _made, _pinned, _users, *getattr(_scope, "stack", ())):
        registry.clear()


# Windows cannot fork.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_start_afresh)


__all__ = ["original", "take", "transient"]
