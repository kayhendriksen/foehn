"""Tests for MeteoSwiss's CSV conventions — decoding, typing, filenames, preamble.

Split out of test_convert alongside the module: these describe how upstream
writes a file, and hold whether or not foehn ever produces a Parquet one.
"""

import re
import shutil
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
from conftest import CLIMATE_SCENARIOS_CSV

from foehn.bronze import group_csv_files
from foehn.meteocsv import (
    add_forecast_local_timestamp,
    decode_meteoswiss_csv,
    derive_timestamp,
    load_metadata_types,
    parse_forecast_points,
    parse_metadata_types,
    read_metadata_csv,
    read_normals_txt,
    scan_dataset_csv,
    utf8_meteoswiss_csv,
    with_wider_types,
)
from foehn.workspace import Workspace

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_normals_identity_is_opt_in_so_per_file_parquet_keeps_its_schema(tmp_path):
    path = tmp_path / "climate-reports-normtables_fkl010m0_1991-2020_en.txt"
    shutil.copy(FIXTURES_DIR / "climate_normals_sample.txt", path)

    original = read_normals_txt(path)
    combined = read_normals_txt(path, with_identity=True)

    assert combined.select(original.columns).equals(original)
    assert not {"parameter", "unit", "normal_period", "source_file"} & set(original.columns)
    assert combined["parameter"].unique().to_list() == ["fkl010m0"]
    assert combined["unit"].unique().to_list() == ["meter/second"]


@pytest.mark.parametrize("filename", ["unknown_en.txt", "climate-reports-normtables_fkl010m0_1961-1990_en.txt"])
def test_normals_refuse_unknown_or_inconsistent_identity(tmp_path, filename):
    path = tmp_path / filename
    shutil.copy(FIXTURES_DIR / "climate_normals_sample.txt", path)

    with pytest.raises(ValueError, match="Cannot identify"):
        read_normals_txt(path, with_identity=True)


@pytest.fixture
def smn_workspace(tmp_path):
    """A workspace whose bronze holds SMN CSVs and metadata."""
    smn_dir = Workspace(tmp_path).bronze("smn")
    smn_dir.mkdir(parents=True)
    shutil.copy(FIXTURES_DIR / "smn_sample.csv", smn_dir / "ogd-smn_abo_d_recent.csv")
    shutil.copy(FIXTURES_DIR / "smn_sample.csv", smn_dir / "ogd-smn_ber_d_recent.csv")
    shutil.copy(FIXTURES_DIR / "smn_meta_parameters.csv", smn_dir / "ogd-smn_meta_parameters.csv")
    return Workspace(tmp_path)


def test_decode_meteoswiss_csv_handles_utf8_and_windows1252():
    assert decode_meteoswiss_csv("café".encode()) == "café"
    assert decode_meteoswiss_csv("café".encode("utf-8-sig")) == "café"  # BOM stripped
    assert decode_meteoswiss_csv(b"caf\xe9") == "café"  # Windows-1252 fallback


def test_decode_meteoswiss_csv_is_total():
    # 0x81 is invalid UTF-8 *and* unmapped in cp1252 — must replace, not raise.
    decoded = decode_meteoswiss_csv(b"col\n\x81\n")
    assert "col" in decoded


# --- group_csv_files ---


def test_group_csv_files(smn_workspace):
    groups = group_csv_files(smn_workspace.bronze("smn"), "smn")
    assert ("d", "recent") in groups
    assert len(groups[("d", "recent")]) == 2


def test_group_csv_files_excludes_meta(smn_workspace):
    groups = group_csv_files(smn_workspace.bronze("smn"), "smn")
    all_files = [f for files in groups.values() for f in files]
    assert all("_meta_" not in f.name for f in all_files)


def test_group_csv_files_empty(tmp_path):
    empty_dir = tmp_path / "smn"
    empty_dir.mkdir()
    assert group_csv_files(empty_dir, "smn") == {}


def test_group_csv_files_decade_split_historical_share_one_group(tmp_path):
    """Per-decade historical chunks belong to the same (frequency, slice) group."""
    d = tmp_path / "smn"
    d.mkdir()
    for name in ("ogd-smn_ber_t_historical_2000-2009.csv", "ogd-smn_ber_t_historical_2010-2019.csv"):
        (d / name).write_text("a;b\n1;2\n")

    groups = group_csv_files(d, "smn")
    assert list(groups) == [("t", "historical")]
    assert len(groups[("t", "historical")]) == 2


def test_group_csv_files_no_granularity_collection_is_one_group(tmp_path):
    """forecast_local filenames don't carry the collection prefix at all.

    They are vnut12.lssw.<run>.<param>.csv, so the prefix-stripping path would
    slice arbitrary characters off the stem — the collection collapses to a
    single unkeyed group instead.
    """
    d = tmp_path / "forecast_local"
    d.mkdir()
    for name in ("vnut12.lssw.202607210600.dkl010h0.csv", "vnut12.lssw.202607210600.tre200h0.csv"):
        (d / name).write_text("a;b\n1;2\n")

    groups = group_csv_files(d, "forecast_local")
    assert list(groups) == [()]
    assert len(groups[()]) == 2


def test_group_csv_files_keeps_only_the_newest_forecast_run(tmp_path):
    """Bronze accumulates runs; the group is joined, so only one run may be in it."""
    d = tmp_path / "forecast_local"
    d.mkdir()
    names = (
        "vnut12.lssw.202607210000.tre200h0.csv",
        "vnut12.lssw.202607210600.dkl010h0.csv",
        "vnut12.lssw.202607210600.tre200h0.csv",
    )
    for name in names:
        (d / name).write_text("a;b\n1;2\n")

    groups = group_csv_files(d, "forecast_local")
    assert [path.name for path in groups[()]] == list(names[1:])


def test_a_partly_downloaded_newest_run_is_not_the_one_converted(tmp_path):
    """A failed file is counted, not fatal, so Bronze can hold part of the newest run.

    Picked by ``max()``, that partial run became the table — missing the columns
    of every parameter that failed — while the download and ``foehn.load`` both
    use the newest *complete* run.
    """
    d = tmp_path / "forecast_local"
    d.mkdir()
    complete = [f"vnut12.lssw.202607210000.{param}.csv" for param in ("dkl010h0", "tre200h0", "rre150h0")]
    for name in [*complete, "vnut12.lssw.202607210600.dkl010h0.csv"]:
        (d / name).write_text("a;b\n1;2\n")

    groups = group_csv_files(d, "forecast_local")
    assert [path.name for path in groups[()]] == sorted(complete)


# --- load_metadata_types ---


def test_load_metadata_types(smn_workspace):
    """Metadata file should produce a mapping of parameter names to Polars dtypes."""
    types = load_metadata_types(smn_workspace.bronze("smn"))
    assert types["tre200d0"] == pl.Float64
    assert types["rre150d0"] == pl.Float64
    assert types["ure200d0"] == pl.Int64
    assert types["sre000d0"] == pl.Int64
    assert "station_abbr" not in types


def test_load_metadata_types_no_file(tmp_path):
    """Returns empty dict when no metadata file exists."""
    assert load_metadata_types(tmp_path) == {}


# --- parse_metadata_types edge cases ---


def test_parse_metadata_types_invalid_content():
    """Unparseable content returns empty dict."""
    assert parse_metadata_types(b"not;valid;csv\x00\xff") == {}


def test_parse_metadata_types_missing_columns():
    """CSV without expected columns returns empty dict."""
    assert parse_metadata_types(b"col_a;col_b\nfoo;bar\n") == {}


# --- Reading one data CSV, from Bronze or from memory ---

_SCENARIO = "ogd-climate-scenarios-ch2025_abe_pr_gwl1.5.csv"
_STATION = "ogd-smn_ber_d_recent.csv"
_HEADER = "station_abbr;reference_timestamp;x;y\n"


@pytest.fixture(params=["path", "bytes"])
def scan(request, tmp_path):
    """Scan the same content both ways ``scan_dataset_csv`` takes it."""

    def scan(content: str, dataset: str, filename: str, **options) -> pl.LazyFrame:
        source: Path | bytes = content.encode()
        if request.param == "path":
            source = tmp_path / filename
            source.write_bytes(content.encode())
        return scan_dataset_csv(source, dataset, filename, **options)

    return scan


def test_a_scenario_file_is_tagged_and_loses_its_preamble(scan):
    df = scan(CLIMATE_SCENARIOS_CSV, "climate_scenarios", _SCENARIO).collect()

    assert df.columns[:4] == ["station_abbr", "variable", "gwl", "date"]
    assert df.row(0)[:4] == ("abe", "pr", "gwl1.5", "0001-01-01")
    assert df["date"].to_list() == ["0001-01-01", "0001-01-02"]
    assert df["MODEL_A"].dtype == pl.Float64


def test_a_quote_in_the_preamble_does_not_shift_the_header(scan):
    content = CLIMATE_SCENARIOS_CSV.replace("Daily precipitation sum", 'Daily precipitation ("mm')

    assert scan(content, "climate_scenarios", _SCENARIO).collect().height == 2


def test_a_scenario_file_without_a_data_header_is_named(scan):
    with pytest.raises(ValueError, match=re.escape(_SCENARIO)):
        scan("TITLE;Climate\nVARIABLE;pr\n", "climate_scenarios", _SCENARIO)


def test_a_scenario_filename_has_to_name_the_station(scan):
    with pytest.raises(ValueError, match="cannot extract station/variable/gwl"):
        scan("DATE;MODEL_A\n0001-01-01;1\n", "climate_scenarios", "weird.csv")


def test_an_archive_member_that_is_not_data_is_refused(scan):
    """Whether a member is data is ``indoor_station``'s answer, asked before the read."""
    with pytest.raises(ValueError, match="indoor_station"):
        scan("a,b\n1,2\n", "climate_scenarios_indoor", "metadata.csv")


def test_a_dataset_without_data_csvs_is_refused(scan):
    with pytest.raises(ValueError, match="radar_precip"):
        scan("a;b\n1;2\n", "radar_precip", "x.csv")


@pytest.mark.parametrize("written", ["02.01.2026 00:00", "02.01.2026", "2026-01-02", "2026-01-02T00:00:00"])
def test_the_timestamp_has_one_type_however_it_is_written(scan, written):
    df = scan(f"{_HEADER}BER;{written};1;2\n", "smn", _STATION).collect()

    assert df.schema["reference_timestamp"] == pl.Datetime("us")
    assert df["reference_timestamp"].to_list() == [datetime(2026, 1, 2)]


def test_a_file_without_rows_has_its_own_columns_and_a_typed_timestamp(scan):
    """Declared types name every parameter of the Dataset, and a station has some of them."""
    df = scan(_HEADER, "smn", _STATION, types={"x": pl.Float64, "elsewhere": pl.Float64}).collect()

    assert df.columns == ["station_abbr", "reference_timestamp", "x", "y"]
    assert df.schema["reference_timestamp"] == pl.Datetime("us")
    assert df.schema["x"] == pl.Float64


def _read(content: str, declared=None):
    """Read as ``load`` does, and count the attempts."""
    attempts = []

    def read(widened):
        attempts.append(widened)
        types = {**(declared or {}), **widened}
        return scan_dataset_csv(content.encode(), "smn", _STATION, types=types).collect()

    return attempts, lambda: with_wider_types(read, declared)


def test_columns_that_turn_out_to_hold_decimals_are_widened_one_by_one():
    attempts, read = _read(f"{_HEADER}BER;01.01.2026 00:00;1.5;2.5\n", {"x": pl.Int64, "y": pl.Int64})

    assert read().row(0)[2:] == (1.5, 2.5)
    assert [sorted(widened) for widened in attempts] == [[], ["x"], ["x", "y"]]


@pytest.mark.parametrize(
    ("row", "declared", "expected"),
    [
        ("BER;01.01.2026 00:00;n/a;1", {"x": pl.Int64}, 2),
        ("BER;01.01.2026 00:00;n/a;1", {"x": pl.Float64}, 1),
        ("BER;yesterday;1;1", None, 1),
    ],
    ids=["text among whole numbers", "already Float64", "the timestamp"],
)
def test_what_float64_cannot_hold_is_not_retried_forever(row, declared, expected):
    attempts, read = _read(f"{_HEADER}{row}\n", declared)

    with pytest.raises(pl.exceptions.ComputeError):
        read()
    assert len(attempts) == expected


def test_an_empty_file_is_an_error_and_not_an_empty_table():
    attempts, read = _read("")

    with pytest.raises(pl.exceptions.NoDataError):
        read()
    assert len(attempts) == 1


# --- forecast_local Date -> reference_timestamp ---


def test_add_forecast_local_timestamp():
    df = pl.DataFrame({"point_id": [1], "Date": [202605202100], "dkl010h0": [282]})
    out = add_forecast_local_timestamp(df)
    assert "reference_timestamp" in out.columns
    assert out["reference_timestamp"].dtype == pl.Datetime
    ts = out["reference_timestamp"][0]
    assert (ts.year, ts.month, ts.day, ts.hour) == (2026, 5, 20, 21)


def test_add_forecast_local_timestamp_noop_without_date():
    df = pl.DataFrame({"a": [1]})
    assert add_forecast_local_timestamp(df).columns == ["a"]


# --- which kinds derive a timestamp, and from what ---


def test_derive_timestamp_is_a_no_op_for_kinds_that_ship_one():
    """Callers derive unconditionally; the kind decides whether anything happens."""
    frame = pl.DataFrame({"Date": [202605202100], "v": [1]})
    assert derive_timestamp(frame, "smn").equals(frame)
    assert "reference_timestamp" in derive_timestamp(frame, "forecast_local").columns


def test_derive_timestamp_leaves_an_existing_column_alone():
    frame = pl.DataFrame({"Date": [202605202100], "reference_timestamp": [None]})
    assert derive_timestamp(frame, "forecast_local").equals(frame)


# --- What upstream can send that must not raise ---


def test_a_utf8_bom_is_skipped_without_copying_the_file():
    """MeteoSwiss ships some CSVs BOM-first; polars would read it into the first column name."""
    content = b"\xef\xbb\xbfstation_abbr;tre200d0\nBER;12.5\n"

    out = utf8_meteoswiss_csv(content)

    assert bytes(out).startswith(b"station_abbr")
    assert pl.read_csv(bytes(out), separator=";").columns == ["station_abbr", "tre200d0"]


def test_unreadable_metadata_yields_no_dtypes_rather_than_raising():
    """A truncated _meta_parameters.csv must cost inferred dtypes, not the whole load."""
    assert parse_metadata_types(b"\x00\x01\x02 not a csv") == {}


def test_metadata_without_the_expected_columns_yields_no_dtypes():
    assert parse_metadata_types(b"something;else\n1;2\n") == {}


def test_an_unreadable_metadata_file_yields_no_dtypes(tmp_path, monkeypatch):
    """The file-based counterpart: an I/O failure is the same non-event."""
    (tmp_path / "ogd-smn_meta_parameters.csv").write_bytes(b"x")

    def boom(_self, *args, **kwargs):
        raise OSError("device error")

    monkeypatch.setattr(Path, "read_bytes", boom)
    assert load_metadata_types(tmp_path) == {}


def test_no_metadata_file_yields_no_dtypes(tmp_path):
    assert load_metadata_types(tmp_path) == {}


def test_a_filename_without_a_time_slice_groups_by_granularity_alone(tmp_path):
    """A name carrying a granularity and no slice groups on the granularity alone."""
    for name in ("ogd-nbcn_ber_d.csv", "ogd-nbcn_zur_d.csv"):
        (tmp_path / name).write_text("station_abbr;x\nBER;1\n")

    groups = group_csv_files(tmp_path, "nbcn")

    assert list(groups) == [("d",)]
    assert len(groups[("d",)]) == 2


def test_empty_metadata_content_yields_no_dtypes():
    """A zero-byte _meta_parameters.csv is what a truncated download leaves behind."""
    assert parse_metadata_types(b"") == {}


# --- The indoor archive's members ---


def test_the_archives_metadata_csv_has_no_station():
    """The one member that is not data, and the question both pipelines ask of a name."""
    from foehn.meteocsv import indoor_station

    assert indoor_station("ABO_2035_RCP85_DRY.csv") == "ABO"
    assert indoor_station("indoor/AIG_2060_RCP26_DRY_v2.csv") == "AIG"
    assert indoor_station("metadata.csv") is None


# --- Compressed input is refused, never inflated ---

_PLAIN_CSV = "station_abbr;reference_timestamp;tre200d0\n" + "BER;2020-01-01 00:00;1.5\n" * 3


@pytest.mark.parametrize(
    "compress",
    [
        pytest.param(lambda data: __import__("gzip").compress(data), id="gzip"),
        pytest.param(lambda data: __import__("zlib").compress(data, 1), id="zlib-78-01"),
        pytest.param(lambda data: __import__("zlib").compress(data), id="zlib-78-9c"),
        pytest.param(lambda data: __import__("zlib").compress(data, 9), id="zlib-78-da"),
        pytest.param(lambda data: b"\x28\xb5\x2f\xfd" + data, id="zstd"),
    ],
)
def test_compressed_input_is_refused_rather_than_decompressed(compress, tmp_path):
    """Polars inflates gzip/zlib/zstd in read_csv and scan_csv, in memory, before anything checks size."""
    data = compress(_PLAIN_CSV.encode())
    path = tmp_path / _STATION
    path.write_bytes(data)

    for source in (data, path):
        with pytest.raises(ValueError, match="compressed data"):
            scan_dataset_csv(source, "smn", _STATION)
    with pytest.raises(ValueError, match="compressed data"):
        read_metadata_csv(path)


def test_an_ascii_zlib_stream_survives_utf8_normalisation_and_is_still_refused():
    """The case that reaches Polars in practice: a 78 01 header followed only by ASCII bytes."""
    crafted = b"\x78\x01" + b"station_abbr;tre200d0\n"
    assert utf8_meteoswiss_csv(crafted) == crafted
    with pytest.raises(ValueError, match="compressed data"):
        scan_dataset_csv(bytes(utf8_meteoswiss_csv(crafted)), "smn", _STATION)
    with pytest.raises(ValueError, match="compressed data"):
        parse_forecast_points(crafted)


def test_metadata_types_stay_total_on_compressed_input():
    assert parse_metadata_types(__import__("zlib").compress(_PLAIN_CSV.encode(), 1)) == {}


def test_a_polars_panic_while_reading_is_a_parse_error():
    """A panic is a BaseException, so it skipped every ``except Exception`` that
    keeps one bad file from failing a whole run.
    """

    def read(_widened):
        raise pl.exceptions.PanicException("slice index starts at 1 but ends at 0")

    with pytest.raises(pl.exceptions.ComputeError, match="slice index"):
        with_wider_types(read)


def test_an_eager_read_turns_a_polars_panic_into_a_parse_error(monkeypatch):
    def panic(*_args, **_kwargs):
        raise pl.exceptions.PanicException("boom")

    monkeypatch.setattr(pl, "read_csv", panic)
    with pytest.raises(pl.exceptions.ComputeError, match="boom"):
        parse_forecast_points(b"point_id;Date\n1;202601010000\n")


def test_input_that_made_polars_panic_raises_a_parse_error():
    """Found by fuzz/fuzz_csv.py, when the widening retry made Polars 1.44 and 2.0 panic."""
    data = (FIXTURES_DIR / "polars_panic.bin").read_bytes()

    for body in (data, bytes(utf8_meteoswiss_csv(data))):
        with pytest.raises(pl.exceptions.ComputeError):
            with_wider_types(
                lambda widened, body=body: scan_dataset_csv(body, "smn", _STATION, types=widened).collect()
            )


def test_the_compression_guard_reads_any_bytes_like_input():
    """utf8_meteoswiss_csv returns a memoryview for BOM input; the guard must take it too."""
    from foehn.meteocsv import _read_csv, _scan_csv

    view = utf8_meteoswiss_csv(b"\xef\xbb\xbfstation_abbr;tre200d0\nBER;1.5\n")
    assert isinstance(view, memoryview)

    assert _read_csv(view, separator=";").shape == (1, 2)
    assert _read_csv(bytearray(b"a;b\n1;2\n"), separator=";").shape == (1, 2)
    assert _scan_csv(view, separator=";").collect().shape == (1, 2)
