"""Tests for the Bronze → Parquet convert stage.

How a group's CSVs become one table is tested in test_tablegroups; what is here is
grouping into outputs, the up-to-date skip, the atomic write and each kind's Parquet.
"""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from conftest import CLIMATE_SCENARIOS_CSV, make_zip

import foehn
from foehn.collections import COLLECTIONS
from foehn.convert import (
    ConversionGroup,
    convert_normals_to_parquet,
    convert_to_parquet,
    run_conversions,
)
from foehn.retention import RETIREMENT_GRACE, record_listing
from foehn.workspace import Workspace
from tests.fakes import stac_item

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def smn_workspace(tmp_path):
    """A workspace whose bronze holds SMN CSVs and metadata."""
    smn_dir = Workspace(tmp_path).bronze("smn")
    smn_dir.mkdir(parents=True)
    shutil.copy(FIXTURES_DIR / "smn_sample.csv", smn_dir / "ogd-smn_abo_d_recent.csv")
    shutil.copy(FIXTURES_DIR / "smn_sample.csv", smn_dir / "ogd-smn_ber_d_recent.csv")
    shutil.copy(FIXTURES_DIR / "smn_meta_parameters.csv", smn_dir / "ogd-smn_meta_parameters.csv")
    return Workspace(tmp_path)


@pytest.fixture
def climate_normals_workspace(tmp_path):
    """A workspace whose bronze holds a single climate normals TXT."""
    cn_dir = Workspace(tmp_path).bronze("climate_normals")
    cn_dir.mkdir(parents=True)
    shutil.copy(FIXTURES_DIR / "climate_normals_sample.txt", cn_dir / "sample.txt")
    return Workspace(tmp_path)


_INDOOR_CSV = (
    "time.yy,time.mm,time.dd,time.hh,tre200h0,ure200h0\n"
    "2035,1,1,0,0.3,94.5\n2035,1,1,1,-0.2,94.6\n2035,1,1,2,-0.5,94.8\n"
)


# --- convert_to_parquet ---


def test_convert_to_parquet_creates_combined_file(smn_workspace, tmp_path):
    parquet_dir = smn_workspace.parquet()
    convert_to_parquet("smn", smn_workspace)

    out = parquet_dir / "smn" / "smn_d_recent.parquet"
    assert out.exists()


def test_convert_to_parquet_combines_stations(smn_workspace, tmp_path):
    """Two per-station CSVs in the same group should be combined into one Parquet."""
    parquet_dir = smn_workspace.parquet()
    convert_to_parquet("smn", smn_workspace)

    df = pl.read_parquet(parquet_dir / "smn" / "smn_d_recent.parquet")
    assert "station_abbr" in df.columns
    # 2 files × 3 rows each = 6 rows
    assert len(df) == 6


def test_convert_to_parquet_skips_up_to_date(smn_workspace, tmp_path):
    """If Parquet is already newer than all CSVs, the group should not be re-written."""
    parquet_dir = smn_workspace.parquet()
    convert_to_parquet("smn", smn_workspace)

    out = parquet_dir / "smn" / "smn_d_recent.parquet"
    mtime_before = out.stat().st_mtime

    convert_to_parquet("smn", smn_workspace)
    assert out.stat().st_mtime == mtime_before


def _two_station_bronze(tmp_path) -> Workspace:
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("smn")
    bronze.mkdir(parents=True)
    for station in ("AAA", "BBB"):
        (bronze / f"ogd-smn_{station.lower()}_d_recent.csv").write_text(
            f"station_abbr;reference_timestamp;tre200d0\n{station};01.01.2026 00:00;1.5\n"
        )
    return workspace


def test_a_source_removed_from_bronze_is_removed_from_its_table(tmp_path):
    """Every remaining source was older than the output, so the mtime rule kept the stale table.

    Downloads now delete rolling files a station no longer publishes; the table
    built from them has to lose that station too, not wait for a newer file.
    """
    workspace = _two_station_bronze(tmp_path)
    convert_to_parquet("smn", workspace)
    (workspace.bronze("smn") / "ogd-smn_bbb_d_recent.csv").unlink()

    assert convert_to_parquet("smn", workspace) == 0

    table = pl.read_parquet(workspace.parquet("smn") / "smn_d_recent.parquet")
    assert table["station_abbr"].to_list() == ["AAA"]


def test_last_rolling_source_retired_by_a_listing_removes_its_output(tmp_path):
    workspace = _two_station_bronze(tmp_path)
    assert convert_to_parquet("smn", workspace) == 0
    bronze = workspace.bronze("smn")
    retained = bronze / "ogd-smn_aaa_h_recent.csv"
    shutil.copy(bronze / "ogd-smn_aaa_d_recent.csv", retained)
    for source in bronze.glob("*_d_recent.csv"):
        source.unlink()
    record_listing(bronze, [retained.name])

    assert convert_to_parquet("smn", workspace) == 0
    assert (workspace.parquet("smn") / "smn_d_recent.parquet").exists()  # one listing proves nothing

    record_listing(bronze, [retained.name], now=datetime.now(UTC) + RETIREMENT_GRACE)

    assert convert_to_parquet("smn", workspace) == 0
    assert not (workspace.parquet("smn") / "smn_d_recent.parquet").exists()
    assert (workspace.parquet("smn") / "smn_h_recent.parquet").exists()
    assert convert_to_parquet("smn", workspace) == 0  # reconciliation is repeatable


def _retired_output(workspace: Workspace) -> Path:
    """Leave smn_d_recent's output behind evidence that its group has been retired."""
    assert convert_to_parquet("smn", workspace) == 0
    bronze = workspace.bronze("smn")
    for source in bronze.glob("*.csv"):
        source.unlink()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    record_listing(bronze, ["ogd-smn_aaa_h_recent.csv"], now=start)
    record_listing(bronze, ["ogd-smn_aaa_h_recent.csv"], now=start + RETIREMENT_GRACE)
    return workspace.parquet("smn") / "smn_d_recent.parquet"


def test_an_unreadable_retired_output_is_kept_without_failing_the_run(tmp_path, caplog):
    """Its source is gone, so a failure here would repeat every run and hold the cursor back for good."""
    workspace = _two_station_bronze(tmp_path)
    output = _retired_output(workspace)
    output.write_bytes(b"not parquet")

    with caplog.at_level("WARNING", logger="foehn"):
        assert convert_to_parquet("smn", workspace) == 0

    assert output.read_bytes() == b"not parquet"
    assert output.name in caplog.text


def test_a_retired_output_that_cannot_be_removed_fails_the_run(tmp_path, monkeypatch):
    """Unlike an unreadable footer, this one is ours and a later run can finish the job."""
    workspace = _two_station_bronze(tmp_path)
    output = _retired_output(workspace)
    unlink = Path.unlink

    def refuse(path, *args, **kwargs):
        if path == output:
            raise PermissionError("read-only")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", refuse)

    assert convert_to_parquet("smn", workspace) == 1
    assert output.exists()


def test_locally_missing_sources_without_a_listing_keep_the_output(tmp_path):
    workspace = _two_station_bronze(tmp_path)
    assert convert_to_parquet("smn", workspace) == 0
    for source in workspace.bronze("smn").glob("*.csv"):
        source.unlink()
    assert convert_to_parquet("smn", workspace) == 0
    assert (workspace.parquet("smn") / "smn_d_recent.parquet").exists()


@pytest.mark.parametrize("with_source_footer", [False, True])
def test_legacy_csv_outputs_rebuild_once_without_a_type_record(tmp_path, with_source_footer):
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("smn")
    bronze.mkdir(parents=True)
    source = bronze / "ogd-smn_aaa_d_recent.csv"
    source.write_text("tre200d0\n1\n")
    out = workspace.parquet("smn") / "smn_d_recent.parquet"
    out.parent.mkdir(parents=True)
    # The old output may reflect a float declaration that was later removed.
    footer = {"foehn_sources": json.dumps([source.name])} if with_source_footer else None
    pl.DataFrame({"tre200d0": [1.0]}).write_parquet(out, metadata=footer)

    assert convert_to_parquet("smn", workspace) == 0
    assert pl.read_parquet_schema(out)["tre200d0"] == pl.Int64
    with patch.object(pl.LazyFrame, "sink_parquet", side_effect=AssertionError("unexpected rewrite")):
        assert convert_to_parquet("smn", workspace) == 0


def test_parameter_type_changes_alone_invalidate_the_parquet(tmp_path):
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("smn")
    bronze.mkdir(parents=True)
    (bronze / "ogd-smn_ber_d_recent.csv").write_text("tre200d0;rre150d0\n1;2\n")
    metadata = bronze / "ogd-smn_meta_parameters.csv"
    header = "parameter_shortname;parameter_datatype;description\n"
    output = workspace.parquet("smn") / "smn_d_recent.parquet"

    assert convert_to_parquet("smn", workspace) == 0
    assert pl.read_parquet_schema(output)["tre200d0"] == pl.Int64

    metadata.write_text(header + "tre200d0;Float;temperature\nrre150d0;Integer;rain\n")
    assert convert_to_parquet("smn", workspace) == 0
    assert pl.read_parquet_schema(output)["tre200d0"] == pl.Float64

    # Non-type changes, case and row order leave the effective schema unchanged.
    metadata.write_text(header + "rre150d0;integer;rainfall\ntre200d0;float;temperature\n")
    with patch.object(pl.LazyFrame, "sink_parquet", side_effect=AssertionError("unexpected rewrite")):
        assert convert_to_parquet("smn", workspace) == 0

    metadata.unlink()
    assert convert_to_parquet("smn", workspace) == 0
    assert pl.read_parquet_schema(output)["tre200d0"] == pl.Int64


def test_a_legacy_normals_output_without_type_inputs_still_uses_mtime(climate_normals_workspace):
    out = climate_normals_workspace.parquet("climate_normals") / "sample.parquet"
    out.parent.mkdir(parents=True)
    pl.DataFrame({"legacy": [1]}).write_parquet(out)
    assert convert_normals_to_parquet("climate_normals", climate_normals_workspace) == 0
    assert pl.read_parquet(out).columns == ["legacy"]


def test_convert_to_parquet_failed_write_leaves_no_output(smn_workspace, tmp_path, monkeypatch):
    """A sink that dies part-way must leave nothing at the final path.

    sink_parquet creates the file before it can fail (disk full, source read
    error). Left at the final path, that truncated file carries a fresh mtime —
    so the up-to-date check would skip it forever and the next run would report
    success over a corrupt Parquet.
    """
    parquet_dir = smn_workspace.parquet()

    def flaky_sink(self, path, **kwargs):
        Path(path).write_bytes(b"PAR1\x00\x00truncated")
        raise OSError("No space left on device")

    monkeypatch.setattr(pl.LazyFrame, "sink_parquet", flaky_sink)
    assert convert_to_parquet("smn", smn_workspace) == 1

    out_dir = parquet_dir / "smn"
    assert not (out_dir / "smn_d_recent.parquet").exists()
    assert list(out_dir.glob("*.tmp")) == []


def test_convert_to_parquet_retries_after_failed_write(smn_workspace, tmp_path, monkeypatch):
    """The group is retried on the next run rather than skipped as up-to-date."""
    parquet_dir = smn_workspace.parquet()

    def flaky_sink(self, path, **kwargs):
        Path(path).write_bytes(b"PAR1\x00\x00truncated")
        raise OSError("No space left on device")

    monkeypatch.setattr(pl.LazyFrame, "sink_parquet", flaky_sink)
    assert convert_to_parquet("smn", smn_workspace) == 1

    monkeypatch.undo()
    assert convert_to_parquet("smn", smn_workspace) == 0
    assert len(pl.read_parquet(parquet_dir / "smn" / "smn_d_recent.parquet")) == 6


def test_convert_to_parquet_no_csv_is_noop(tmp_path):
    """Empty bronze dir should not raise and should produce no output."""
    workspace = Workspace(tmp_path)
    bronze_dir = workspace.bronze()
    (bronze_dir / "smn").mkdir(parents=True)
    parquet_dir = workspace.parquet()

    convert_to_parquet("smn", workspace)

    assert not (parquet_dir / "smn").exists() or not list((parquet_dir / "smn").iterdir())


def test_conversion_holds_the_lock_downloads_publish_under(smn_workspace, monkeypatch):
    """A CSV replaced while its old bytes were being read left Parquet newer than it, skipped for good."""
    from foehn import convert, registry
    from foehn._locking import is_held
    from foehn.bronze import _lock_path

    held = []
    write = convert._write_parquet_atomic

    def recording(frame, group, compression="zstd"):
        held.append(is_held(_lock_path(smn_workspace.bronze("smn"))))
        write(frame, group, compression)

    monkeypatch.setattr(convert, "_write_parquet_atomic", recording)

    assert registry.convert("smn", smn_workspace) == 0
    assert held
    assert all(held)  # every attempt, including the retry after a column is widened


@pytest.mark.parametrize("linked", [False, True], ids=["directory", "link"])
@pytest.mark.parametrize("dataset", ["climate_normals", "climate_scenarios_indoor"])
def test_a_zip_dataset_left_by_a_killed_download_is_converted(tmp_path, dataset, linked):
    """Killed between its two renames, a publication leaves the complete files in the backup.

    The directory was looked for before the lock restored it, so nothing was
    converted and nothing was said.
    """
    from foehn import registry

    workspace = Workspace(tmp_path / "workspace")
    target = workspace.bronze(dataset)
    target.parent.mkdir(parents=True)
    if linked:
        real = tmp_path / "disk" / dataset
        real.parent.mkdir()
        target.symlink_to(real, target_is_directory=True)
        target = real
    backup = target.with_name(f".foehn-previous-{dataset}")
    backup.mkdir()
    if dataset == "climate_normals":
        shutil.copy(FIXTURES_DIR / "climate_normals_sample.txt", backup / "sample.txt")
    else:
        (backup / "ABE_2020_RCP26_a.csv").write_text("time.yy,time.mm,time.dd,time.hh,top\n2020,1,1,0,21.5\n")

    assert registry.convert(dataset, workspace) == 0

    assert list(workspace.parquet(dataset).glob("*.parquet"))
    assert target.is_dir()
    assert not backup.exists()


def test_converting_a_dataset_never_downloaded_leaves_no_lock_beside_the_others(tmp_path):
    from foehn import registry

    workspace = Workspace(tmp_path)
    workspace.bronze().mkdir()

    assert registry.convert("smn", workspace) == 0
    assert list(workspace.bronze().iterdir()) == []


def test_converting_a_dataset_never_downloaded_creates_nothing(tmp_path):
    from foehn import registry

    assert registry.convert("smn", Workspace(tmp_path)) == 0
    assert not (tmp_path / "bronze").exists()


def test_convert_applies_metadata_types(smn_workspace, tmp_path):
    """Columns listed as Float in metadata should be Float64 in the Parquet output."""
    parquet_dir = smn_workspace.parquet()
    convert_to_parquet("smn", smn_workspace)

    df = pl.read_parquet(parquet_dir / "smn" / "smn_d_recent.parquet")
    assert df["tre200d0"].dtype == pl.Float64
    assert df["rre150d0"].dtype == pl.Float64


def test_convert_skips_meta_files(smn_workspace, tmp_path):
    """Metadata CSVs should not be converted to Parquet."""
    parquet_dir = smn_workspace.parquet()
    convert_to_parquet("smn", smn_workspace)

    out_dir = parquet_dir / "smn"
    parquet_files = list(out_dir.glob("*.parquet"))
    assert all("_meta_" not in f.name for f in parquet_files)


# --- convert_normals_to_parquet ---


def test_convert_normals_creates_file(climate_normals_workspace, tmp_path):
    parquet_dir = climate_normals_workspace.parquet()
    convert_normals_to_parquet("climate_normals", climate_normals_workspace)

    out = parquet_dir / "climate_normals" / "sample.parquet"
    assert out.exists()


def test_convert_normals_readable(climate_normals_workspace, tmp_path):
    parquet_dir = climate_normals_workspace.parquet()
    convert_normals_to_parquet("climate_normals", climate_normals_workspace)

    df = pl.read_parquet(parquet_dir / "climate_normals" / "sample.parquet")
    assert "Station" in df.columns
    assert "Jan" in df.columns
    assert len(df) == 2


# --- convert_to_parquet error handling ---


def test_convert_to_parquet_handles_bad_csv(tmp_path):
    """A corrupt CSV should be reported as a failure, not crash the whole conversion."""
    workspace = Workspace(tmp_path)
    bronze_dir = workspace.bronze()
    csv_dir = bronze_dir / "smn"
    csv_dir.mkdir(parents=True)
    (csv_dir / "ogd-smn_ber_d_recent.csv").write_text("a;b\n1;2\n")
    (csv_dir / "ogd-smn_zur_d_recent.csv").write_bytes(b"")

    failed = convert_to_parquet("smn", workspace)

    # The bad group is counted as a failure; the call returns rather than raising.
    assert failed >= 1


# --- convert_normals edge cases ---


def test_convert_normals_no_txt_files(tmp_path):
    """Empty climate_normals dir should not raise."""
    workspace = Workspace(tmp_path)
    bronze_dir = workspace.bronze()
    (bronze_dir / "climate_normals").mkdir(parents=True)
    parquet_dir = workspace.parquet()
    convert_normals_to_parquet("climate_normals", workspace)
    # Dir may be created but should contain no parquet files
    cn_dir = parquet_dir / "climate_normals"
    assert not cn_dir.exists() or not list(cn_dir.glob("*.parquet"))


def test_convert_normals_skips_up_to_date(climate_normals_workspace, tmp_path):
    """Already-converted files should be skipped on second run."""
    parquet_dir = climate_normals_workspace.parquet()
    convert_normals_to_parquet("climate_normals", climate_normals_workspace)

    out_file = parquet_dir / "climate_normals" / "sample.parquet"
    mtime_before = out_file.stat().st_mtime

    convert_normals_to_parquet("climate_normals", climate_normals_workspace)
    assert out_file.stat().st_mtime == mtime_before


def test_convert_normals_handles_bad_file(tmp_path):
    """A corrupt TXT should be reported as a failure, not crash."""
    workspace = Workspace(tmp_path)
    cn_dir = workspace.bronze("climate_normals")
    cn_dir.mkdir(parents=True)
    (cn_dir / "bad.txt").write_bytes(b"\x00\xff")

    failed = convert_normals_to_parquet("climate_normals", workspace)

    assert failed >= 1


def test_convert_indoor_scenarios_parses_filename_and_timestamp(tmp_path):
    workspace = Workspace(tmp_path)
    bronze_dir = workspace.bronze()
    indoor_dir = bronze_dir / "climate_scenarios_indoor"
    indoor_dir.mkdir(parents=True)
    (indoor_dir / "ABO_2035_RCP85_1in10-warmsummer.csv").write_text(_INDOOR_CSV)
    (indoor_dir / "AIG_2060_RCP26_DRY.csv").write_text(_INDOOR_CSV)

    parquet_dir = workspace.parquet()
    failed = convert_to_parquet("climate_scenarios_indoor", workspace)
    assert failed == 0

    out = parquet_dir / "climate_scenarios_indoor" / "climate_scenarios_indoor.parquet"
    assert out.exists()

    df = pl.read_parquet(out)
    # 3 rows per file × 2 files
    assert len(df) == 6
    # filename-derived columns + synthesised timestamp + dropped time.* cols
    assert {"station_abbr", "period", "scenario", "variant", "reference_timestamp"} <= set(df.columns)
    assert not any(c.startswith("time.") for c in df.columns)
    assert set(df["station_abbr"].unique()) == {"ABO", "AIG"}
    assert set(df["scenario"].unique()) == {"RCP85", "RCP26"}
    assert "1in10-warmsummer" in set(df["variant"].unique())
    assert df["reference_timestamp"].dtype == pl.Datetime


def test_convert_indoor_scenarios_no_files_returns_zero(tmp_path):
    assert convert_to_parquet("climate_scenarios_indoor", Workspace(tmp_path)) == 0


def test_convert_indoor_scenarios_skips_metadata_file(tmp_path):
    """The archive's non-data metadata CSV must be skipped, not counted as a failure."""
    workspace = Workspace(tmp_path)
    bronze_dir = workspace.bronze()
    indoor_dir = bronze_dir / "climate_scenarios_indoor"
    indoor_dir.mkdir(parents=True)
    (indoor_dir / "ABO_2035_RCP85_DRY.csv").write_text(_INDOOR_CSV)
    (indoor_dir / "Klimaszenarien-Raumklima_Metadata.csv").write_text("foo,bar\n1,2\n")

    parquet_dir = workspace.parquet()
    failed = convert_to_parquet("climate_scenarios_indoor", workspace)
    assert failed == 0

    df = pl.read_parquet(parquet_dir / "climate_scenarios_indoor" / "climate_scenarios_indoor.parquet")
    assert set(df["station_abbr"].unique()) == {"ABO"}


# --- climate_scenarios C8 (metadata preamble + wide model table) ---


def test_convert_preamble_to_parquet(tmp_path):
    workspace = Workspace(tmp_path)
    bronze_dir = workspace.bronze()
    cs_dir = bronze_dir / "climate_scenarios"
    cs_dir.mkdir(parents=True)
    (cs_dir / "ogd-climate-scenarios-ch2025_abe_pr_gwl1.5.csv").write_text(CLIMATE_SCENARIOS_CSV)
    (cs_dir / "ogd-climate-scenarios-ch2025_ber_tas_gwl2.0.csv").write_text(CLIMATE_SCENARIOS_CSV)

    parquet_dir = workspace.parquet()
    failed = convert_to_parquet("climate_scenarios", workspace)
    assert failed == 0

    df = pl.read_parquet(parquet_dir / "climate_scenarios" / "climate_scenarios.parquet")
    assert set(df["station_abbr"].unique()) == {"abe", "ber"}
    assert set(df["variable"].unique()) == {"pr", "tas"}
    assert set(df["gwl"].unique()) == {"gwl1.5", "gwl2.0"}
    assert len(df) == 4


def test_a_table_with_unreadable_files_is_one_failure_that_names_them_all(tmp_path, caplog):
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("climate_scenarios")
    bronze.mkdir(parents=True)
    (bronze / "ogd-climate-scenarios-ch2025_abe_pr_gwl1.5.csv").write_text(CLIMATE_SCENARIOS_CSV)
    # No 'DATE;' header: named, and nothing partial is published in its place.
    bad = [f"ogd-climate-scenarios-ch2025_{station}_tas_gwl2.0.csv" for station in ("ber", "zur")]
    for name in bad:
        (bronze / name).write_text("TITLE;nope\n")

    with caplog.at_level("WARNING", logger="foehn"):
        assert convert_to_parquet("climate_scenarios", workspace) == 1

    assert all(name in caplog.text for name in bad)
    assert not (workspace.parquet("climate_scenarios") / "climate_scenarios.parquet").exists()


# --- Nothing to convert ---


@pytest.mark.parametrize(
    ("convert", "dataset"),
    [
        (convert_to_parquet, "smn"),
        (convert_to_parquet, "climate_scenarios_indoor"),
        (convert_to_parquet, "climate_scenarios"),
        (convert_normals_to_parquet, "climate_normals"),
    ],
)
def test_an_empty_bronze_directory_is_not_a_failure(convert, dataset, tmp_path):
    """``foehn to-parquet`` before any download must exit 0, not report a failure."""
    workspace = Workspace(tmp_path)
    workspace.bronze(dataset).mkdir(parents=True)

    assert convert(dataset, workspace) == 0
    assert not workspace.parquet(dataset).exists()


def test_run_conversions_reports_nothing_for_an_empty_group_list():
    calls = []
    assert run_conversions([], calls.append, label="smn") == 0
    assert calls == []


def test_the_indoor_metadata_csv_is_skipped_without_failing(tmp_path):
    """The archive ships a metadata CSV beside the data; it is not a conversion failure."""
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("climate_scenarios_indoor")
    bronze.mkdir(parents=True)
    (bronze / "metadata.csv").write_text("not,data\n1,2\n")
    (bronze / "ABE_2020_RCP26_a.csv").write_text("time.yy,time.mm,time.dd,time.hh,top\n2020,1,1,0,21.5\n")

    assert convert_to_parquet("climate_scenarios_indoor", workspace) == 0

    out = pl.read_parquet(workspace.parquet("climate_scenarios_indoor") / "climate_scenarios_indoor.parquet")
    assert out["station_abbr"].unique().to_list() == ["ABE"]


def test_an_archive_of_only_non_data_files_writes_nothing_and_fails_nothing(tmp_path):
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("climate_scenarios_indoor")
    bronze.mkdir(parents=True)
    (bronze / "metadata.csv").write_text("not,data\n1,2\n")

    assert convert_to_parquet("climate_scenarios_indoor", workspace) == 0
    assert not (workspace.parquet("climate_scenarios_indoor") / "climate_scenarios_indoor.parquet").exists()


def test_a_failed_refresh_keeps_the_last_complete_output_and_retries(tmp_path):
    """Publishing what parsed made a partial output newer than every source.

    The next run then skipped it as up to date and reported success, with the
    unreadable station still missing for good.
    """
    import os

    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("climate_scenarios")
    bronze.mkdir(parents=True)
    abe = bronze / "ogd-climate-scenarios-ch2025_ABE_pr_GWL1.5.csv"
    ber = bronze / "ogd-climate-scenarios-ch2025_BER_pr_GWL1.5.csv"
    abe.write_text(CLIMATE_SCENARIOS_CSV)
    ber.write_text(CLIMATE_SCENARIOS_CSV)
    assert convert_to_parquet("climate_scenarios", workspace) == 0
    out = workspace.parquet("climate_scenarios") / "climate_scenarios.parquet"
    complete = pl.read_parquet(out)

    ber.write_text("no data header here\n")
    os.utime(out, (0, 0))  # the restated source is newer than the output

    for _attempt in range(2):
        assert convert_to_parquet("climate_scenarios", workspace) == 1
        assert pl.read_parquet(out).equals(complete)


def test_a_collection_where_every_file_fails_writes_nothing(tmp_path):
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("climate_scenarios")
    bronze.mkdir(parents=True)
    (bronze / "ogd-climate-scenarios-ch2025_ABE_pr_GWL1.5.csv").write_text("no data header here\n")

    assert convert_to_parquet("climate_scenarios", workspace) == 1
    assert not (workspace.parquet("climate_scenarios") / "climate_scenarios.parquet").exists()


# --- When dtype widening cannot recover ---


def _smn_bronze(tmp_path):
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("smn")
    bronze.mkdir(parents=True)
    (bronze / "ogd-smn_ber_d_recent.csv").write_text("station_abbr;reference_timestamp;tre200d0\nBER;01.01.2026;1\n")
    return workspace


def test_a_failure_naming_no_column_is_counted_not_retried(tmp_path, monkeypatch):
    """Without a column to widen there is nothing to try differently."""
    workspace = _smn_bronze(tmp_path)

    def boom(*args, **kwargs):
        raise pl.exceptions.ComputeError("the file is truncated")

    monkeypatch.setattr(pl.LazyFrame, "sink_parquet", boom)

    assert convert_to_parquet("smn", workspace) == 1


def test_a_column_that_stays_broken_after_widening_is_counted_not_retried_forever(tmp_path, monkeypatch):
    """Float64 is as wide as it goes; retrying the same parse would not terminate."""
    workspace = _smn_bronze(tmp_path)

    def boom(*args, **kwargs):
        raise pl.exceptions.ComputeError("could not parse at column 'tre200d0'")

    monkeypatch.setattr(pl.LazyFrame, "sink_parquet", boom)

    assert convert_to_parquet("smn", workspace) == 1


# --- forecast_local: one row per point and time ---

# Point 1 exists as two point types (IDs are reused across them), so the join has
# to key on the pair. Each file is one parameter of the run for every point.
_FORECAST_TRE = (
    "point_id;point_type_id;Date;tre200h0\n1;1;202605210000;10.5\n1;1;202605210100;11.0\n1;2;202605210000;3.5\n"
)
_FORECAST_RRE = (
    "point_id;point_type_id;Date;rre150h0\n1;1;202605210000;0.0\n1;1;202605210100;0.2\n1;2;202605210000;1.4\n"
)


def _forecast_bronze(tmp_path, files: dict[str, str]) -> Workspace:
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("forecast_local")
    bronze.mkdir(parents=True)
    for name, content in files.items():
        (bronze / name).write_text(content)
    return workspace


def _read_forecast_parquet(workspace: Workspace) -> pl.DataFrame:
    return pl.read_parquet(workspace.parquet("forecast_local") / "forecast_local.parquet")


def test_forecast_files_are_joined_into_one_row_per_point_and_time(tmp_path):
    workspace = _forecast_bronze(
        tmp_path,
        {
            "vnut12.lssw.202605210000.tre200h0.csv": _FORECAST_TRE,
            "vnut12.lssw.202605210000.rre150h0.csv": _FORECAST_RRE,
        },
    )

    assert convert_to_parquet("forecast_local", workspace) == 0

    df = _read_forecast_parquet(workspace)
    assert df.height == 3
    assert {"tre200h0", "rre150h0", "reference_timestamp"} <= set(df.columns)
    assert df.select("tre200h0", "rre150h0").null_count().row(0) == (0, 0)
    other_type = df.filter(pl.col("point_id") == 1, pl.col("point_type_id") == 2)
    assert other_type.select("tre200h0", "rre150h0").row(0) == (3.5, 1.4)
    assert df["reference_timestamp"].dtype == pl.Datetime


def test_a_point_time_missing_from_one_forecast_file_is_kept(tmp_path):
    """A full join: a row one parameter file lacks keeps the other parameters."""
    workspace = _forecast_bronze(
        tmp_path,
        {
            "vnut12.lssw.202605210000.tre200h0.csv": _FORECAST_TRE,
            "vnut12.lssw.202605210000.rre150h0.csv": "point_id;point_type_id;Date;rre150h0\n1;1;202605210000;0.0\n",
        },
    )

    assert convert_to_parquet("forecast_local", workspace) == 0

    df = _read_forecast_parquet(workspace)
    assert df.height == 3
    assert df["tre200h0"].null_count() == 0
    assert df["rre150h0"].null_count() == 2


def test_only_the_newest_forecast_run_in_bronze_is_converted(tmp_path):
    """Bronze keeps older runs; their files would collide with the newest's columns."""
    stale = _FORECAST_TRE.replace("10.5", "-99").replace("11.0", "-99").replace("3.5", "-99")
    workspace = _forecast_bronze(
        tmp_path,
        {
            "vnut12.lssw.202605200000.tre200h0.csv": stale,
            "vnut12.lssw.202605210000.tre200h0.csv": _FORECAST_TRE,
            "vnut12.lssw.202605210000.rre150h0.csv": _FORECAST_RRE,
        },
    )

    assert convert_to_parquet("forecast_local", workspace) == 0

    df = _read_forecast_parquet(workspace)
    assert df.height == 3
    assert -99 not in df["tre200h0"].to_list()


def test_a_forecast_parameter_that_drifts_to_float_is_widened(tmp_path):
    """The dtype-drift retry still finds the column through the join."""
    ints = "".join(f"{i};1;202605210000;{i}\n" for i in range(1, 10_002))
    drifted = f"point_id;point_type_id;Date;rre150h0\n{ints}10002;1;202605210000;0.5\n"
    workspace = _forecast_bronze(
        tmp_path,
        {
            "vnut12.lssw.202605210000.rre150h0.csv": drifted,
            "vnut12.lssw.202605210000.tre200h0.csv": "point_id;point_type_id;Date;tre200h0\n1;1;202605210000;10.5\n",
        },
    )

    assert convert_to_parquet("forecast_local", workspace) == 0

    df = _read_forecast_parquet(workspace)
    assert df["rre150h0"].dtype == pl.Float64
    assert df.height == 10_002


def test_a_polars_panic_fails_one_group_not_the_whole_run(tmp_path):
    """A panic is a BaseException; the per-group isolation has to catch it explicitly."""
    from foehn.convert import ConversionGroup, run_conversions

    sources = []
    for name in ("a.csv", "b.csv"):
        path = tmp_path / name
        path.write_text("x\n1\n")
        sources.append(path)
    groups = [ConversionGroup(tmp_path / "out" / f"{p.stem}.parquet", [p]) for p in sources]
    written = []

    def convert_one(group):
        if group.out_path.stem == "a":
            raise pl.exceptions.PanicException("slice index starts at 1 but ends at 0")
        written.append(group.out_path.stem)
        return 0

    assert run_conversions(groups, convert_one, label="test") == 1
    assert written == ["b"]


def test_an_output_whose_footer_cannot_be_read_is_rebuilt(tmp_path):
    """Truncated by something outside foehn, it has a fresh mtime and nothing else going for it."""
    workspace = _two_station_bronze(tmp_path)
    out = workspace.parquet("smn") / "smn_d_recent.parquet"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"PAR1 not really")

    assert convert_to_parquet("smn", workspace) == 0

    assert sorted(pl.read_parquet(out)["station_abbr"].to_list()) == ["AAA", "BBB"]


def test_an_output_whose_recorded_sources_are_garbled_is_rebuilt(tmp_path):
    workspace = _two_station_bronze(tmp_path)
    out = workspace.parquet("smn") / "smn_d_recent.parquet"
    out.parent.mkdir(parents=True)
    pl.DataFrame({"legacy": [1]}).write_parquet(
        out, metadata={"foehn_sources": "not json", "foehn_parameter_types": "{}"}
    )

    assert convert_to_parquet("smn", workspace) == 0

    assert "station_abbr" in pl.read_parquet(out).columns


def test_a_group_that_failed_is_not_counted_as_converted(tmp_path, caplog):
    """The previous output still standing made the summary call the failure a success."""
    source = tmp_path / "source.csv"
    source.write_text("x")
    out = tmp_path / "out.parquet"
    out.write_bytes(b"previous")

    def fail(_group):
        raise OSError("disk full")

    with caplog.at_level("INFO", logger="foehn"):
        assert run_conversions([ConversionGroup(out, [source])], fail, label="smn") == 1

    assert "0 converted" in caplog.text


def test_a_station_without_readings_leaves_the_timestamps_dated(tmp_path):
    """Its header alone turned every timestamp of the table into text."""
    workspace = Workspace(tmp_path)
    bronze = workspace.bronze("smn")
    bronze.mkdir(parents=True)
    header = "station_abbr;reference_timestamp;tre200d0\n"
    (bronze / "ogd-smn_ber_d_recent.csv").write_text(header + "BER;01.01.2026 00:00;1.5\n")
    (bronze / "ogd-smn_zur_d_recent.csv").write_text(header)
    (bronze / "ogd-smn_meta_parameters.csv").write_text("parameter_shortname;parameter_datatype\ntre200d0;Float\n")

    assert convert_to_parquet("smn", workspace) == 0

    (parquet,) = workspace.parquet("smn").glob("*.parquet")
    df = pl.read_parquet(parquet)
    assert df["reference_timestamp"].to_list() == [datetime(2026, 1, 1)]
    assert df["tre200d0"].to_list() == [1.5]


def test_indoor_files_in_folders_are_converted_as_they_are_loaded(fetcher, tmp_path):
    archive = {"BAS_2030_rcp85_a.csv": _INDOOR_CSV, "folder/BER_2030_rcp85_a.csv": _INDOOR_CSV}
    href = "https://data.geo.admin.ch/indoor.csv.zip"
    fetcher.add_items(COLLECTIONS["climate_scenarios_indoor"], [stac_item("archive", href)])
    fetcher.add_body(href, make_zip({name: text.encode() for name, text in archive.items()}))

    foehn.download("climate_scenarios_indoor", data_dir=tmp_path)
    foehn.to_parquet("climate_scenarios_indoor", data_dir=tmp_path)

    (parquet,) = Workspace(tmp_path).parquet("climate_scenarios_indoor").glob("*.parquet")
    converted = pl.read_parquet(parquet).sort("station_abbr", "reference_timestamp")
    assert converted["station_abbr"].unique().sort().to_list() == ["BAS", "BER"]
    loaded = foehn.load("climate_scenarios_indoor").sort("station_abbr", "reference_timestamp")
    assert converted.height == loaded.height
