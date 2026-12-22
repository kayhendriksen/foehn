"""Tests for reading what a Dataset has on disk: the lock, and the record of pending files.

Several processes touch the same directory, and the lock and the marker are what
they share. Writing the marker is :mod:`foehn.refresh`'s, and tested there.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from foehn import bronze


@pytest.mark.parametrize(
    "content",
    ['{"pending": "not-a-list"}', "[]", '"just a string"', "{ truncated"],
)
def test_a_marker_that_cannot_be_understood_blocks(tmp_path, content):
    """Every unreadable shape has to fail closed, not just invalid JSON."""

    out_dir = tmp_path / "bronze" / "surface_derived_grid"
    out_dir.mkdir(parents=True)
    (out_dir / bronze.MARKER).write_text(content)

    assert bronze.read_pending(out_dir) is None


def test_a_marker_that_is_not_utf8_blocks(tmp_path):
    """A torn write can leave bytes that do not decode; that blocked by raising instead."""
    out_dir = tmp_path / "bronze" / "surface_derived_grid"
    out_dir.mkdir(parents=True)
    (out_dir / bronze.MARKER).write_bytes(b'{"pending": ["a_rhiresd.nc"]}\xff\xfe')

    assert bronze.read_pending(out_dir) is None


def test_an_unreadable_marker_file_blocks_like_a_corrupt_one(tmp_path):
    """A marker we cannot even open is state we do not know."""

    out_dir = tmp_path / "bronze" / "surface_derived_grid"
    out_dir.mkdir(parents=True)
    (out_dir / bronze.MARKER).write_text('{"pending": ["a.nc"]}')

    with patch.object(Path, "read_text", side_effect=PermissionError("denied")):
        assert bronze.read_pending(out_dir) is None


def test_the_lock_lives_beside_the_directory_it_guards(tmp_path):
    """The ZIP kinds publish by replacing the directory; Windows will not rename one with a file open in it."""
    out_dir = tmp_path / "bronze" / "climate_normals"

    with bronze.hold(out_dir):
        assert not (out_dir / bronze.LOCK).exists()
        # Spelled out: a foehn 0.5.x process may share the Workspace, and looks for this name.
        assert (out_dir.parent / ".climate_normals.foehn-refresh.lock").exists()


def test_a_refresh_with_no_backup_to_recover_takes_no_directory_lock(tmp_path):
    """Linux NFS refuses to flock a read-only directory handle, which would fail every refresh there."""
    out_dir = tmp_path / "bronze" / "smn"

    with (
        patch("foehn.atomicwrite._directory_lock", side_effect=OSError("flock refused")),
        bronze.hold(out_dir),
    ):
        pass


def test_holding_a_directory_that_does_not_exist_does_not_create_it(tmp_path):
    """An empty directory would pass for a Dataset that was downloaded."""
    out_dir = tmp_path / "bronze" / "smn"

    with bronze.hold(out_dir):
        assert not out_dir.exists()


def test_a_publication_that_finishes_while_it_is_looked_for_is_found(tmp_path, monkeypatch):
    """The directory is away between the two renames, and the backup gone right after them."""
    out_dir = tmp_path / "bronze" / "climate_normals"

    def finishes(_path):
        out_dir.mkdir(parents=True)
        return False

    monkeypatch.setattr(bronze, "recoverable", finishes)

    assert bronze.is_present(out_dir)


def _linked(tmp_path):
    """One directory on a disk, and a link to it from each of two workspaces."""
    real = tmp_path / "disk" / "normals"
    real.mkdir(parents=True)
    links = [tmp_path / name / "normals" for name in ("one", "two")]
    for link in links:
        link.parent.mkdir()
        link.symlink_to(real, target_is_directory=True)
    return real, links


def test_two_links_to_one_directory_share_its_lock(tmp_path):
    """Each held a lock of its own, so one could replace what the other was still converting."""
    from foehn._locking import is_held

    real, (one, two) = _linked(tmp_path)

    with bronze.hold(one):
        assert is_held(bronze._lock_path(two))
        with bronze.hold(real):  # and it is one lock to this thread, too
            pass

    assert not is_held(bronze._lock_path(two))


def test_the_root_of_a_disk_is_locked_where_it_is_linked(tmp_path):
    """Nothing can be created beside it, and every download into it would have failed."""
    _real, (link, _) = _linked(tmp_path)

    with patch("foehn.bronze.os.access", return_value=False), bronze.hold(link):
        assert (link.parent / f".normals{bronze.LOCK}").exists()
