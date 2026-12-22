"""Tests for the ETag store and the last-run cursor.

Both reads are total: a corrupt file is treated as absent, because a lost cursor
costs one redundant download and a raised exception costs the whole run.
"""

from datetime import UTC, datetime, timedelta

import pytest

from foehn.state import (
    EtagRun,
    advance_cursor,
    load_cursor,
    load_etags,
    load_last_run,
    run_watermark,
    save_etags,
    save_last_run,
)
from foehn.workspace import Workspace

# --- State management ---


def test_load_etags_missing_file_returns_empty(tmp_path):
    assert load_etags(Workspace(tmp_path)) == {}


def test_save_and_load_etags_roundtrip(tmp_path):
    etags = {"https://data.geo.admin.ch/file.csv": '"abc123"'}
    save_etags(Workspace(tmp_path), etags)
    assert load_etags(Workspace(tmp_path)) == etags


def test_save_etags_creates_parent_dirs(tmp_path):
    nested = Workspace(tmp_path / "a" / "b")
    save_etags(nested, {"k": "v"})
    assert nested.etags.exists()


def test_save_etags_overwrites_existing(tmp_path):
    save_etags(Workspace(tmp_path), {"k": "old"})
    save_etags(Workspace(tmp_path), {"k": "new"})
    assert load_etags(Workspace(tmp_path)) == {"k": "new"}


def test_load_etags_corrupt_file_returns_empty(tmp_path):
    """A torn write must not brick subsequent runs — treat as empty state."""
    (tmp_path / "_etags.json").write_text('{"truncated": ')
    assert load_etags(Workspace(tmp_path)) == {}


def test_load_etags_valid_json_with_wrong_shape_returns_empty(tmp_path):
    (tmp_path / "_etags.json").write_text("[]")
    assert load_etags(Workspace(tmp_path)) == {}


def test_load_etags_rejects_non_string_entries(tmp_path):
    (tmp_path / "_etags.json").write_text('{"asset": 42}')
    assert load_etags(Workspace(tmp_path)) == {}


def test_overlapping_dataset_etag_runs_merge_their_changes(tmp_path):
    workspace = Workspace(tmp_path)
    first = EtagRun.begin(workspace)
    second = EtagRun.begin(workspace)
    first.values["https://data.geo.admin.ch/a/file.csv"] = '"a"'
    second.values["https://data.geo.admin.ch/b/file.csv"] = '"b"'

    first.commit("a")
    second.commit("b")

    assert load_etags(workspace) == {
        "https://data.geo.admin.ch/a/file.csv": '"a"',
        "https://data.geo.admin.ch/b/file.csv": '"b"',
    }


def test_a_stale_listing_does_not_prune_a_concurrently_discovered_asset(tmp_path):
    workspace = Workspace(tmp_path)
    old = "https://data.geo.admin.ch/ch.example.collection/old.csv"
    new = "https://data.geo.admin.ch/ch.example.collection/new.csv"
    save_etags(workspace, {old: '"old"'})
    stale_listing = EtagRun.begin(workspace)
    concurrent = EtagRun.begin(workspace)
    concurrent.values[new] = '"new"'

    concurrent.commit("ch.example.collection")
    stale_listing.commit("ch.example.collection", listed=set())

    assert load_etags(workspace) == {new: '"new"'}


def test_load_last_run_corrupt_file_returns_none(tmp_path):
    (tmp_path / "_last_run.json").write_text("not json")
    assert load_last_run(Workspace(tmp_path)) is None


def test_load_last_run_valid_json_with_wrong_shape_returns_none(tmp_path):
    (tmp_path / "_last_run.json").write_text("[]")
    assert load_last_run(Workspace(tmp_path)) is None


@pytest.mark.parametrize("payload", ['{"timestamp": 42}', '{"timestamp": "not-a-date"}', '{"timestamp": "2026-01-01"}'])
def test_load_last_run_rejects_invalid_timestamps(tmp_path, payload):
    (tmp_path / "_last_run.json").write_text(payload)
    assert load_last_run(Workspace(tmp_path)) is None


def test_load_last_run_missing_file_returns_none(tmp_path):
    assert load_last_run(Workspace(tmp_path)) is None


def test_save_and_load_last_run_roundtrip(tmp_path):
    save_last_run(Workspace(tmp_path))
    timestamp = load_last_run(Workspace(tmp_path))
    assert timestamp is not None
    dt = datetime.fromisoformat(timestamp)
    assert dt.tzinfo is not None


def test_save_last_run_is_recent(tmp_path):
    before = datetime.now(UTC)
    save_last_run(Workspace(tmp_path))
    after = datetime.now(UTC)

    saved = datetime.fromisoformat(load_last_run(Workspace(tmp_path)))
    assert before <= saved <= after


def test_save_last_run_accepts_the_pre_listing_watermark(tmp_path):
    watermark = "2026-08-31T10:00:00+00:00"
    save_last_run(Workspace(tmp_path), watermark)
    assert load_last_run(Workspace(tmp_path)) == watermark


def test_an_older_concurrent_run_cannot_move_the_cursor_backwards(tmp_path):
    workspace = Workspace(tmp_path)
    save_last_run(workspace, "2026-08-31T10:05:00+00:00")

    save_last_run(workspace, "2026-08-31T10:00:00+00:00")

    assert load_last_run(workspace) == "2026-08-31T10:05:00+00:00"


# --- Scoped cursors ---


def _with_bronze(tmp_path, *datasets):
    workspace = Workspace(tmp_path)
    for dataset in datasets:
        workspace.bronze(dataset).mkdir(parents=True, exist_ok=True)
        (workspace.bronze(dataset) / "file.csv").write_text("x")
    return workspace


def test_a_cursor_belongs_to_one_dataset_and_time_slice(tmp_path):
    """One Workspace-wide cursor let smn's run filter pollen's never-fetched Items."""
    workspace = _with_bronze(tmp_path, "smn", "pollen")
    advance_cursor(workspace, "smn", ["recent"], "2026-10-25T10:00:00+00:00")

    assert load_cursor(workspace, "smn", ["recent"]) == "2026-10-25T10:00:00+00:00"
    assert load_cursor(workspace, "pollen", ["recent"]) is None
    # A slice requested for the first time lists everything, even beside a known one.
    assert load_cursor(workspace, "smn", ["historical", "recent"]) is None


def test_several_slices_resume_from_the_earliest_cursor(tmp_path):
    workspace = _with_bronze(tmp_path, "smn")
    advance_cursor(workspace, "smn", ["historical"], "2026-10-24T00:00:00Z")
    advance_cursor(workspace, "smn", ["recent"], "2026-10-25T00:00:00Z")

    assert load_cursor(workspace, "smn", ["historical", "recent"]) == "2026-10-24T00:00:00Z"


def test_a_cursor_only_moves_forward_and_keeps_its_neighbours(tmp_path):
    workspace = _with_bronze(tmp_path, "smn")
    save_last_run(workspace, "2026-01-01T00:00:00+00:00")
    advance_cursor(workspace, "smn", ["recent"], "2026-10-25T12:00:00+02:00")
    advance_cursor(workspace, "smn", ["recent"], "2026-10-25T09:30:00Z")  # earlier instant
    advance_cursor(workspace, "pollen", ["recent"], "2026-10-26T00:00:00Z")

    assert load_cursor(workspace, "smn", ["recent"]) == "2026-10-25T12:00:00+02:00"
    assert load_last_run(workspace) == "2026-01-01T00:00:00+00:00"


def test_an_advance_needs_a_timezone(tmp_path):
    with pytest.raises(ValueError, match="timezone"):
        advance_cursor(Workspace(tmp_path), "smn", ["recent"], "2026-10-25T10:00:00")


@pytest.mark.parametrize("name", ["_etags.json", "_last_run.json"])
def test_state_that_is_not_utf8_is_treated_as_absent(tmp_path, name):
    workspace = _with_bronze(tmp_path, "smn")
    (tmp_path / name).write_bytes(b"\xff\xfe not json")

    assert load_etags(workspace) == {}
    assert load_last_run(workspace) is None
    assert load_cursor(workspace, "smn", ["recent"]) is None


def test_a_corrupt_stored_cursor_gives_way_to_a_valid_one(tmp_path):
    workspace = _with_bronze(tmp_path, "smn")
    workspace.last_run.write_text('{"smn/recent": "not a time", "timestamp": "2026-01-01T00:00:00Z"}')

    advance_cursor(workspace, "smn", ["recent"], "2026-10-25T10:00:00Z")

    assert load_cursor(workspace, "smn", ["recent"]) == "2026-10-25T10:00:00Z"
    assert load_cursor(workspace, "smn", []) is None


def test_a_valid_stored_cursor_is_kept_over_a_corrupt_one(tmp_path):
    from foehn.state import _later

    assert _later("2026-10-25T10:00:00Z", "garbage") == "2026-10-25T10:00:00Z"
    assert _later("garbage", "2026-10-25T10:00:00Z") == "2026-10-25T10:00:00Z"


def test_the_legacy_timestamp_needs_a_timezone_too(tmp_path):
    with pytest.raises(ValueError, match="timezone"):
        save_last_run(Workspace(tmp_path), "2026-10-25T10:00:00")


def test_the_run_watermark_leaves_room_for_clock_skew():
    """The cursor is this machine's clock, compared later with the API's ``updated``.

    With this clock ahead of the API's, an Item restated just after its page was
    read carried an ``updated`` before the cursor, and the next run filtered it
    out — for a historical slice, until the next full refresh. Starting the
    cursor early costs only conditional requests that come back unchanged.
    """
    from foehn.state import CURSOR_SKEW_MARGIN

    before = datetime.now(UTC)
    watermark = datetime.fromisoformat(run_watermark())
    after = datetime.now(UTC)

    assert timedelta(minutes=5) <= CURSOR_SKEW_MARGIN
    assert before - CURSOR_SKEW_MARGIN <= watermark <= after - CURSOR_SKEW_MARGIN


def test_an_etag_earned_again_after_an_earlier_save_is_stored(tmp_path):
    """Dropped for a repair and saved as dropped, the same ETag looked unchanged from the start."""
    workspace = Workspace(tmp_path)
    save_etags(workspace, {"a": "1", "b": "2"})
    run = EtagRun.begin(workspace)
    run.values.clear()
    run.values["b"] = "2"
    run.commit("collection")
    assert load_etags(workspace) == {"b": "2"}

    run.values["a"] = "1"
    run.commit("collection")

    assert load_etags(workspace) == {"a": "1", "b": "2"}
