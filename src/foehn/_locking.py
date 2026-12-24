"""Small cross-platform file-locking primitive.

``fcntl`` is imported only when a lock is taken, since Windows does not have it.
"""

from __future__ import annotations

import importlib
import os
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

_reentrant = threading.local()


@contextmanager
def reentrant_lock(path: Path) -> Generator[None]:
    """:func:`exclusive_lock`, but a thread may take it again while holding it.

    A file lock belongs to the file descriptor, so a thread that opens the lock file twice
    would wait for itself. Nesting is counted here, and only the outermost scope takes the
    file lock. Other threads and processes wait as usual.
    """
    key = str(path)
    depths = getattr(_reentrant, "depths", None)
    if depths is None:
        depths = _reentrant.depths = {}
    if depths.get(key, 0) > 0:
        depths[key] += 1
        try:
            yield
        finally:
            depths[key] -= 1
        return
    with exclusive_lock(path):
        depths[key] = 1
        try:
            yield
        finally:
            depths[key] = 0


@contextmanager
def exclusive_lock(path: Path) -> Generator[None]:
    """Hold an exclusive advisory lock for the duration of the context."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            msvcrt = importlib.import_module("msvcrt")
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            while True:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl = importlib.import_module("fcntl")
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def take_hold(path: Path) -> IO[bytes]:
    """Lock *path* and keep it locked until the handle returned is closed.

    For telling later processes that something is still in use. Close the handle to release.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            msvcrt = importlib.import_module("msvcrt")
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl = importlib.import_module("fcntl")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise
    return handle


def is_held(path: Path) -> bool:
    """Whether anyone still holds *path* — including this process.

    For before something is deleted as old: its owner can still be running and reading it.
    """
    if not path.exists():
        return False
    try:
        handle = take_hold(path)
    except OSError:
        return True
    handle.close()
    return False


@contextmanager
def exclusive_directory_lock(path: Path) -> Generator[None]:
    """Lock a directory directly on POSIX and through one stable file on Windows."""
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        # Windows cannot lock a directory. The file is never deleted, or two processes could
        # each hold a lock on a different one.
        with exclusive_lock(path / ".foehn-publish.lock"):
            yield
        return

    descriptor = os.open(path, os.O_RDONLY)
    fcntl = importlib.import_module("fcntl")
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


__all__ = ["exclusive_directory_lock", "exclusive_lock", "is_held", "reentrant_lock", "take_hold"]
