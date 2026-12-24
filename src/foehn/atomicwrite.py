"""Never leave a torn file at its final path.

Every file foehn replaces in the **Workspace** is written to a sibling temp file and then
moved into place. A write that fails part-way leaves nothing, rather than a truncated file
that skip rules would take for complete. Zarr appends are in place and do not use this.

Temp names share one prefix, so abandoned ones can be recognised and removed.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import stat
import threading
import time
import uuid
from collections.abc import Callable, Generator
from pathlib import Path

from foehn._locking import exclusive_directory_lock

_STAGE_PREFIX = ".foehn-stage-"
# Where a directory publication keeps the previous version meanwhile. It is moved and deleted,
# so its name must be one that no user would choose.
_BACKUP_PREFIX = ".foehn-previous-"
_STALE_AFTER_SECONDS = 24 * 60 * 60
# Published files follow the process umask, which is measured: see _umask_applied.
#
# For content nobody else should read: the run state and the ETag store, whose URLs can carry
# tokens. Also applied to a file that is there already.
PRIVATE_FILE_MODE = 0o600

# Scanned once per directory and process: for every write, a bulk download would be quadratic,
# and stages old enough to remove cannot appear while this process runs.
_reaped: set[Path] = set()
_reaped_lock = threading.Lock()


def _umask_applied(*, directory: bool, near: Path) -> int:
    """What the OS would grant a new file or directory created here.

    Measured by creating a throwaway file, because reading the umask means setting it, for the
    whole process: other threads would create files without one meanwhile. Private if the
    file cannot be created.
    """
    probe = near / f"{_STAGE_PREFIX}umask-{uuid.uuid4().hex}"
    try:
        if directory:
            probe.mkdir()
        else:
            probe.touch(exist_ok=False)
        granted = stat.S_IMODE(probe.stat().st_mode)
    except OSError:
        return 0o700 if directory else 0o600
    finally:
        with contextlib.suppress(OSError):
            probe.rmdir() if directory else probe.unlink()
    return granted


def _remove_tree(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path)


def _reap_stale_stages(path: Path) -> None:
    """Remove abandoned stages old enough that no live write owns them.

    Runs once per directory and process: see ``_reaped``.

    Only foehn's own namespace: the parent can be any directory a user exports to,
    and a hidden file named after the target there is theirs.
    """
    parent = path.parent
    with _reaped_lock:
        if parent in _reaped:
            return
        _reaped.add(parent)

    cutoff = time.time() - _STALE_AFTER_SECONDS
    for candidate in list(parent.glob(f"{_STAGE_PREFIX}*")):
        try:
            if candidate.stat().st_mtime < cutoff:
                _remove_tree(candidate)
        except FileNotFoundError:
            # The stage was claimed or cleaned between the glob and the stat.
            pass


def _stage_name(path: Path, suffix: str) -> Path:
    # Only the end of the target's name, which is there for a person looking at
    # the directory: a stage can itself be staged, and filesystems cap a name at 255.
    return path.parent / f"{_STAGE_PREFIX}{uuid.uuid4().hex}-{path.name[-40:]}{suffix}"


def _new_stage_file(path: Path, suffix: str) -> Path:
    while True:
        candidate = _stage_name(path, suffix)
        try:
            # Private until it is published, whatever the umask.
            descriptor = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        except FileExistsError:
            continue
        os.close(descriptor)
        return candidate


def _published_file_mode(path: Path) -> int:
    """Preserve an existing target's permissions; apply the umask to a new file."""
    try:
        return stat.S_IMODE(path.stat().st_mode) & 0o777
    except FileNotFoundError:
        return _umask_applied(directory=False, near=path.parent)


def _new_stage_directory(path: Path) -> Path:
    while True:
        candidate = _stage_name(path, "")
        try:
            candidate.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return candidate


def _published_directory_mode(path: Path) -> int:
    """Preserve an existing directory mode; apply the umask to a new one."""
    try:
        return stat.S_IMODE(path.stat().st_mode) & 0o777
    except FileNotFoundError:
        return _umask_applied(directory=True, near=path.parent)


def _fsync_file(path: Path) -> None:
    # Opened for writing: Windows will not flush a handle that cannot write.
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    """Make a rename into *path* durable, where the platform lets a directory be synced."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    except OSError:
        pass  # some filesystems refuse to sync a directory; the file itself is synced
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def staged(path: Path, *, suffix: str = ".tmp", mode: int | None = None, durable: bool = False) -> Generator[Path]:
    """Yield a sibling path to write to, then move it onto *path*.

    The move happens when the block completes; the temp file is removed when it
    raises, also on a Ctrl-C.

    The suffix shows in the directory meanwhile. The middle of the name is unique, so two
    processes never share a file.

    ``mode`` sets the permissions, instead of keeping the target's or following the umask.
    For content that is sensitive whatever the environment.

    ``durable`` syncs the file and its directory to disk. Without it, a power loss can leave
    the new name on a file without its bytes. For the Run state, not for data files, which can
    be fetched again and are written by the thousand.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _reap_stale_stages(path)
    tmp = _new_stage_file(path, suffix)
    try:
        yield tmp
        tmp.chmod(_published_file_mode(path) if mode is None else mode)
        if durable:
            _fsync_file(tmp)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if durable:
        _fsync_directory(path.parent)


@contextlib.contextmanager
def _directory_lock(path: Path) -> Generator[None]:
    """Serialize the short directory exchange with a cross-platform lock."""
    with exclusive_directory_lock(path):
        yield


def _recover_directory(path: Path, backup_path: Path) -> None:
    if backup_path.exists() and not path.exists():
        backup_path.replace(path)
    elif backup_path.exists():
        _remove_tree(backup_path)


def recoverable(path: Path) -> bool:
    """Whether a publication of *path* was stopped with the previous version set aside."""
    path = path.resolve()  # where staged_directory puts the backup
    return path.with_name(_BACKUP_PREFIX + path.name).exists()


def recover_directory(path: Path) -> None:
    """Restore a directory publication interrupted between its two renames.

    Call before creating a missing target: with a directory there, the backup looks obsolete.

    Checks before it takes the directory lock, which some filesystems refuse (Linux NFS).
    That is safe because a backup exists only while its publisher holds the same dataset
    lock, or after it was killed.
    """
    path = path.resolve()  # where staged_directory puts the backup
    backup_path = path.with_name(_BACKUP_PREFIX + path.name)
    if backup_path.exists():
        with _directory_lock(path.parent):
            _recover_directory(path, backup_path)


@contextlib.contextmanager
def staged_directory(path: Path, *, check: Callable[[Path], None] | None = None) -> Generator[Path]:
    """Build a complete sibling directory, then publish it at ``path``.

    An existing directory stays as it is until the replacement is complete. Between the two
    renames the path is missing for a moment, but a reader never sees a mixture. A backup left
    by a killed process is restored first.

    ``check`` is called with *path* right before what is there is deleted, and
    raises to keep it. A build can take minutes, and the directory can change meanwhile.

    A link is followed, and the directory it leads to is replaced.
    """
    path = path.resolve()
    backup_path = path.with_name(_BACKUP_PREFIX + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    _reap_stale_stages(path)
    with _directory_lock(path.parent):
        _recover_directory(path, backup_path)
    staged_path = _new_stage_directory(path)

    try:
        yield staged_path
        staged_path.chmod(_published_directory_mode(path))
        with _directory_lock(path.parent):
            _recover_directory(path, backup_path)
            if check is not None:
                check(path)
            if path.exists():
                path.replace(backup_path)
            try:
                staged_path.replace(path)
            except BaseException:
                if backup_path.exists() and not path.exists():
                    backup_path.replace(path)
                raise
            _remove_tree(backup_path)
    except BaseException:
        _remove_tree(staged_path)
        raise


def write_bytes(path: Path, data: bytes | memoryview, *, mode: int | None = None, durable: bool = False) -> None:
    """Write bytes to *path* so readers never see a torn write."""
    with staged(path, mode=mode, durable=durable) as tmp:
        tmp.write_bytes(data)


def write_text(path: Path, text: str, *, mode: int | None = None, durable: bool = False) -> None:
    """Write UTF-8 text to *path* so readers never see a torn write."""
    write_bytes(path, text.encode("utf-8"), mode=mode, durable=durable)


__all__ = [
    "PRIVATE_FILE_MODE",
    "recover_directory",
    "recoverable",
    "staged",
    "staged_directory",
    "write_bytes",
    "write_text",
]
