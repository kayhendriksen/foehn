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
