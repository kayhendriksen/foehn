"""Read snapshots, through the two calls a reader has.

What a snapshot does when a process exits, is killed or keeps running is asked of
real processes: this one's own exit cannot be watched from inside a test.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from foehn import snapshots
from foehn.bronze import hold

# On disk, where the snapshots of another foehn version can lie beside this one's.
SNAPSHOTS = ".foehn-snapshot-*"
LOCKS = ".foehn-hold-*.lock"

# Takes a snapshot of a.nc, says where it is, and exits once told to.
OWNER = """
import sys
from pathlib import Path
from foehn import snapshots
directory = Path(sys.argv[1])
print(snapshots.take([directory / "a.nc"], directory)[0], flush=True)
sys.stdin.readline()
"""


@pytest.fixture
def bronze(tmp_path):
    """A Bronze directory with one file, a.nc."""
    directory = tmp_path / "bronze"
    directory.mkdir()
    (directory / "a.nc").write_text("generation 0")
    return directory


@pytest.fixture
def owner(bronze):
    """Another process that is reading a.nc through a snapshot, and that snapshot's file."""
    process = subprocess.Popen(  # noqa: S603 - this interpreter, running the script above
        [sys.executable, "-c", OWNER, str(bronze)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert process.stdout is not None
    try:
        yield process, Path(process.stdout.readline().strip())
    finally:
        process.kill()
        process.communicate()


def _replace(path: Path, text: str) -> None:
    """Publish *text* at *path* as a refresh does: written beside it, then renamed over it."""
    staged = path.with_name(".staged")
    staged.write_text(text)
    staged.replace(path)


def _age(*paths: Path) -> None:
    long_ago = time.time() - 48 * 60 * 60
    for path in paths:
        os.utime(path, (long_ago, long_ago))


def _found(directory: Path, pattern: str) -> list[Path]:
    return sorted(directory.glob(pattern))


# --- What a reader is given ---


def test_a_snapshot_outlives_the_replacement_of_its_file(bronze):
    source = bronze / "a.nc"

    (read,) = snapshots.take([source], bronze)
    _replace(source, "generation 1")

    assert read != source
    assert read.read_text() == "generation 0"


def test_files_are_copied_where_hard_links_are_unavailable(bronze, caplog):
    """Falling back to the originals put the race straight back, silently."""
    source = bronze / "a.nc"

    with patch("foehn.snapshots.os.link", side_effect=OSError("not supported")):
        (read,) = snapshots.take([source], bronze)
    _replace(source, "generation 1")

    assert read != source
    assert read.read_text() == "generation 0"
    assert "copying instead" in caplog.text


def test_reads_of_unchanged_files_share_one_snapshot(bronze):
    """Otherwise a loop over unchanged files leaves a directory per pass, each pinning the files it linked."""
    source = bronze / "a.nc"

    first = snapshots.take([source], bronze)

    assert snapshots.take([source], bronze) == first
    assert len(_found(bronze, SNAPSHOTS)) == 1

    _replace(source, "generation 1")
    (after,) = snapshots.take([source], bronze)

    assert after.read_text() == "generation 1"
    assert first[0].read_text() == "generation 0"


@pytest.fixture
def no_hard_links():
    with patch("foehn.snapshots.os.link", side_effect=OSError("not supported")):
        yield


@pytest.mark.usefixtures("no_hard_links")
def test_reads_of_unchanged_files_share_one_copy(bronze):
    """Copies stay until the process exits, so a loop would fill the disk with them."""
    first = snapshots.take([bronze / "a.nc"], bronze)

    assert snapshots.take([bronze / "a.nc"], bronze) == first
    assert len(_found(bronze, SNAPSHOTS)) == 1


@pytest.mark.usefixtures("no_hard_links")
def test_a_copy_taken_in_a_transient_block_is_removed_and_made_again(bronze):
    with snapshots.transient():
        snapshots.take([bronze / "a.nc"], bronze)
    assert not _found(bronze, SNAPSHOTS)

    (read,) = snapshots.take([bronze / "a.nc"], bronze)
    assert read.read_text() == "generation 0"


def test_a_snapshot_that_somebody_deleted_is_made_again(bronze):
    (deleted,) = snapshots.take([bronze / "a.nc"], bronze)
    deleted.unlink()

    (read,) = snapshots.take([bronze / "a.nc"], bronze)
    assert read.read_text() == "generation 0"


@pytest.mark.usefixtures("no_hard_links")
@pytest.mark.parametrize(
    ("text", "dated"), [("a longer generation 1", 0), ("generation 1", 60)], ids=["another-size", "another-date"]
)
def test_a_copy_is_not_reused_for_a_file_that_got_the_old_inode_number(bronze, text, dated):
    """A hard link keeps its inode number taken; a copy leaves it free for the next file."""
    source = bronze / "a.nc"
    os.utime(source, (1_700_000_000, 1_700_000_000))
    real_stat = Path.stat

    def stat(self, *args, **kwargs):
        found = real_stat(self, *args, **kwargs)
        if self != source:
            return found
        fields = {name: getattr(found, name) for name in dir(found) if name.startswith("st_")}
        return SimpleNamespace(**fields | {"st_ino": 42})

    with patch.object(Path, "stat", stat):
        (old,) = snapshots.take([source], bronze)
        _replace(source, text)
        os.utime(source, (1_700_000_000 + dated, 1_700_000_000 + dated))
        (new,) = snapshots.take([source], bronze)

    assert new.read_text() == text
    assert old.read_text() == "generation 0"


def test_two_spellings_of_a_directory_are_one(bronze):
    """The second read tried to lock what this process already held, and raised BlockingIOError."""
    source = bronze / "a.nc"
    (bronze / "sub").mkdir()

    first = snapshots.take([source], bronze)

    assert snapshots.take([source], bronze / "sub" / "..") == first
    assert len(_found(bronze, LOCKS)) == 1


def test_many_snapshots_cost_one_descriptor(bronze):
    """A lock per snapshot exhausted the process's descriptors after some ninety reads."""
    source = bronze / "a.nc"
    descriptors = Path("/dev/fd")
    before = len(list(descriptors.iterdir())) if descriptors.is_dir() else None

    for number in range(50):
        _replace(source, f"generation {number}")
        snapshots.take([source], bronze)

    assert len(_found(bronze, SNAPSHOTS)) == 50
    assert len(_found(bronze, LOCKS)) == 1
    if before is not None:
        assert len(list(descriptors.iterdir())) - before <= 2


def test_a_snapshot_that_cannot_be_built_leaves_nothing_behind(bronze):
    with (
        patch("foehn.snapshots.os.link", side_effect=OSError("no links")),
        patch("foehn.snapshots.shutil.copy2", side_effect=OSError("no space")),
        pytest.raises(OSError, match="no space"),
    ):
        snapshots.take([bronze / "a.nc"], bronze)

    assert not _found(bronze, SNAPSHOTS)


def test_a_missing_file_is_refused_and_leaves_nothing_behind(bronze):
    with pytest.raises(FileNotFoundError):
        snapshots.take([bronze / "a.nc", bronze / "missing.nc"], bronze)

    assert not _found(bronze, SNAPSHOTS)


def test_taking_a_snapshot_waits_for_a_refresh(bronze):
    """Asked of the caller only, a forgotten lock would let a refresh replace half the set."""
    taken = threading.Event()

    def read():
        snapshots.take([bronze / "a.nc"], bronze)
        taken.set()

    reader = threading.Thread(target=read)
    with hold(bronze):
        reader.start()
        assert not taken.wait(0.3)
    reader.join(timeout=10)

    assert taken.is_set()


# --- Giving snapshots back ---


def test_a_transient_block_removes_its_snapshot_when_it_ends(bronze):
    """A long-running server kept one per call, each pinning files that upstream had replaced."""
    with snapshots.transient():
        (read,) = snapshots.take([bronze / "a.nc"], bronze)
        assert read.read_text() == "generation 0"

    assert not _found(bronze, SNAPSHOTS)
    assert (bronze / "a.nc").exists()

    # And it is not handed out again.
    (again,) = snapshots.take([bronze / "a.nc"], bronze)
    assert again.read_text() == "generation 0"


def test_a_transient_block_that_fails_still_removes_its_snapshot(bronze):
    def read():
        with snapshots.transient():
            snapshots.take([bronze / "a.nc"], bronze)
            raise RuntimeError("unreadable")

    with pytest.raises(RuntimeError, match="unreadable"):
        read()

    assert not _found(bronze, SNAPSHOTS)


def test_a_snapshot_shared_with_an_ordinary_read_outlives_the_block(bronze):
    """A Dataset from outside the block may still be reading through it."""
    kept = snapshots.take([bronze / "a.nc"], bronze)

    with snapshots.transient():
        assert snapshots.take([bronze / "a.nc"], bronze) == kept

    assert kept[0].read_text() == "generation 0"


def test_a_block_does_not_speak_for_another_threads_reads(bronze):
    kept: list[Path] = []

    with snapshots.transient():
        shared = snapshots.take([bronze / "a.nc"], bronze)
        other = threading.Thread(target=lambda: kept.extend(snapshots.take([bronze / "a.nc"], bronze)))
        other.start()
        other.join(timeout=10)

    assert kept == shared
    assert kept[0].read_text() == "generation 0"


def test_a_shared_snapshot_goes_only_when_its_last_block_ends(bronze):
    with snapshots.transient():
        outer = snapshots.take([bronze / "a.nc"], bronze)
        with snapshots.transient():
            assert snapshots.take([bronze / "a.nc"], bronze) == outer
        assert outer[0].exists()

    assert not _found(bronze, SNAPSHOTS)


# --- Other processes ---


def test_a_process_that_exits_removes_its_snapshots(bronze, owner):
    process, read = owner
    assert read.read_text() == "generation 0"

    process.communicate("\n", timeout=30)

    assert process.returncode == 0
    assert not _found(bronze, SNAPSHOTS)
    assert not _found(bronze, LOCKS)
    assert (bronze / "a.nc").exists()


def test_an_old_snapshot_is_kept_while_its_owner_runs(bronze, owner):
    """Age is not abandonment: removing it would fail the owner's next read."""
    _, read = owner
    (lock,) = _found(bronze, LOCKS)
    _age(read.parent, lock)

    snapshots.take([bronze / "a.nc"], bronze)

    assert read.read_text() == "generation 0"
    assert lock.exists()


def test_what_a_killed_process_left_is_removed_once_it_is_old(bronze, owner):
    process, read = owner
    (lock,) = _found(bronze, LOCKS)
    process.kill()
    process.wait(timeout=30)

    snapshots.take([bronze / "a.nc"], bronze)
    assert read.exists()
    assert lock.exists()

    _age(read.parent, lock)
    snapshots.take([bronze / "a.nc"], bronze)
    assert not read.parent.exists()
    assert not lock.exists()


def test_a_snapshot_that_disappears_while_old_ones_are_looked_for_is_ignored(bronze):
    """Its own process can remove it between the listing and the look at its age."""
    vanishing = bronze / ".foehn-snapshot-vanishing"
    vanishing.mkdir()
    real_stat = Path.stat

    def stat(self, *args, **kwargs):
        if self == vanishing:
            raise FileNotFoundError(self)
        return real_stat(self, *args, **kwargs)

    with patch.object(Path, "stat", stat):
        (read,) = snapshots.take([bronze / "a.nc"], bronze)

    assert read.read_text() == "generation 0"


# Forks inside a transient block after an ordinary read, and lets the child leave both
# the block and the process. Prints what each of the two could then read.
FORK = """
import os, sys
from pathlib import Path
from foehn import snapshots
directory = Path(sys.argv[1])
(kept,) = snapshots.take([directory / "a.nc"], directory)
with snapshots.transient():
    (passing,) = snapshots.take([directory / "b.nc"], directory)
    child = os.fork()
    if child == 0:
        (own,) = snapshots.take([directory / "a.nc"], directory)
        print("child", own.read_text(), own != kept, flush=True)
    else:
        assert os.waitpid(child, 0)[1] == 0
        print("parent", kept.read_text(), passing.read_text(), flush=True)
        print("left", len(list(directory.glob(".foehn-snapshot-*"))), flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this platform has no fork")
def test_a_forked_child_leaves_its_parents_snapshots_alone(bronze):
    """The child inherited the list of what to remove, and removed files its parent was reading."""
    (bronze / "b.nc").write_text("generation 0b")

    finished = subprocess.run(  # noqa: S603 - this interpreter, running the script above
        [sys.executable, "-c", FORK, str(bronze)], capture_output=True, text=True, timeout=60, check=False
    )

    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.splitlines() == ["child generation 0 True", "parent generation 0 generation 0b", "left 2"]
    # Each removed its own on the way out.
    assert not _found(bronze, SNAPSHOTS)
    assert not _found(bronze, LOCKS)


# Takes a snapshot, forks, and leaves only the child, as a program that goes into the
# background does when it was not given time to clean up.
ORPHAN = """
import os, sys
from pathlib import Path
from foehn import snapshots
directory = Path(sys.argv[1])
(read,) = snapshots.take([directory / "a.nc"], directory)
if os.fork():
    os._exit(0)
print(read, flush=True)
sys.stdin.readline()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this platform has no fork")
def test_an_old_snapshot_is_kept_while_a_child_of_its_owner_runs(bronze):
    """The child can still be reading what its parent opened before it was forked."""
    with subprocess.Popen(  # noqa: S603 - this interpreter, running the script above
        [sys.executable, "-c", ORPHAN, str(bronze)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        assert process.stdout is not None
        read = Path(process.stdout.readline().strip())
        process.wait(timeout=30)
        (lock,) = _found(bronze, LOCKS)
        _age(read.parent, lock)

        snapshots.take([bronze / "a.nc"], bronze)

        assert read.read_text(encoding="utf-8") == "generation 0"
