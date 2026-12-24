"""Tests for the public Python API."""

import io
import warnings
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import polars as pl
import pytest
from conftest import CLIMATE_SCENARIOS_CSV

import foehn
from foehn.api import (
    download,
    inventory,
    list_datasets,
    load,
    parameters,
    stations,
    to_parquet,
)
from foehn.collections import COLLECTIONS
from foehn.fetch import default_fetcher
from foehn.workspace import Workspace


def test_import_from_foehn():
    assert callable(foehn.download)
    assert callable(foehn.to_parquet)
    assert callable(foehn.list_datasets)


def test_list_datasets_returns_all():
    rows = list_datasets()
    assert len(rows) == len(COLLECTIONS)
    expected_keys = {
        "dataset",
        "collection_id",
        "category",
        "subcategory",
        "description",
        "format",
        "frequencies",
        "time_slices",
    }
    for row in rows:
        assert set(row.keys()) == expected_keys


def test_list_datasets_categories():
    rows = {r["dataset"]: r for r in list_datasets()}
    assert rows["smn"]["category"] == "A"
    assert rows["smn"]["format"] == "CSV"
    assert rows["forecast_icon_ch1"]["format"] == "GRIB2"
    assert rows["surface_derived_grid"]["format"] == "NetCDF"
    assert rows["forecast_local"]["format"] == "CSV"


def test_list_datasets_returns_detached_rows():
    rows = list_datasets()
    smn = next(row for row in rows if row["dataset"] == "smn")
    smn["frequencies"].append("made-up")

    fresh = next(row for row in list_datasets() if row["dataset"] == "smn")
    assert "made-up" not in fresh["frequencies"]


def test_download_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        download("nonexistent")


def test_a_refused_download_leaves_no_directory_behind(tmp_path):
    workspace = tmp_path / "ws"
    with pytest.raises(ValueError, match="Unknown dataset"):
        download("nonexistent", data_dir=workspace)
    with pytest.raises(ValueError, match="Invalid time_slice"):
        download("smn", data_dir=workspace, time_slice="bogus")

    assert not workspace.exists()


@pytest.mark.parametrize("dataset", ["smn", "forecast_icon_ch1", "surface_derived_grid", "climate_scenarios_indoor"])
@patch("foehn.registry.download")
def test_download_delegates_to_the_registry(mock_dl, dataset, tmp_path):
    """Whichever kind it is, download() hands it to the registry and returns the result."""
    from foehn.transfer import DownloadResult

    mock_dl.return_value = DownloadResult(total_assets=1, downloaded=1)

    res = download(dataset, data_dir=tmp_path)

    assert mock_dl.call_args.args == (dataset, Workspace(tmp_path))
    assert res.downloaded == 1


_INDOOR_CSV = "time.yy,time.mm,time.dd,time.hh,tre200h0,ure200h0\n2035,1,1,0,0.3,94.5\n2035,1,1,1,-0.2,94.6\n"


def _make_indoor_zip(data_names):
    """Build an in-memory indoor .csv.zip with the given data CSVs + a metadata file."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n in data_names:
            zf.writestr(n, _INDOOR_CSV)
        zf.writestr("Klimaszenarien-Raumklima_Metadata.csv", "a,b\n1,2\n")
    return buf.getvalue()


@patch("foehn.registry.download")
def test_download_passes_force_through(mock_dl, tmp_path):
    from foehn.transfer import DownloadResult

    mock_dl.return_value = DownloadResult()
    download("climate_scenarios_indoor", data_dir=tmp_path, force=True)
    assert mock_dl.call_args.kwargs["force"] is True


@patch("foehn.registry.convert")
def test_to_parquet_raises_when_the_registry_reports_failures(mock_conv, tmp_path):
    mock_conv.return_value = 1
    with pytest.raises(RuntimeError, match="did not convert"):
        to_parquet("climate_scenarios_indoor", data_dir=tmp_path)


def test_load_indoor_frequency_raises():
    with pytest.raises(ValueError, match="does not support frequency"):
        load("climate_scenarios_indoor", frequency="h")


def test_load_indoor_returns_dataframe(fetcher):
    fetcher.any_items = [{"assets": {"d": {"href": "https://data.geo.admin.ch/x/raumklima.csv.zip"}}}]
    zip_bytes = _make_indoor_zip(["ABO_2035_RCP85_DRY.csv", "AIG_2060_RCP26_DRY.csv"])
    fetcher.default_body = zip_bytes

    df = load("climate_scenarios_indoor")
    assert isinstance(df, pl.DataFrame)
    assert {"station_abbr", "period", "scenario", "variant", "reference_timestamp"} <= set(df.columns)
    assert not any(c.startswith("time.") for c in df.columns)
    assert set(df["station_abbr"].unique()) == {"ABO", "AIG"}
    # 2 rows per data file × 2 files; the metadata CSV is skipped
    assert len(df) == 4


def test_load_indoor_station_filter(fetcher):
    fetcher.any_items = [{"assets": {"d": {"href": "https://data.geo.admin.ch/x/raumklima.csv.zip"}}}]
    zip_bytes = _make_indoor_zip(["ABO_2035_RCP85_DRY.csv", "AIG_2060_RCP26_DRY.csv"])
    fetcher.default_body = zip_bytes

    df = load("climate_scenarios_indoor", station="ABO")
    assert set(df["station_abbr"].unique()) == {"ABO"}
    assert len(df) == 2


# --- climate_scenarios (C8: metadata preamble + wide model table) ---


def test_load_climate_scenarios_year_filter_raises():
    with pytest.raises(ValueError, match="nominal"):
        load("climate_scenarios", year=2025)


def test_load_climate_scenarios_returns_dataframe(fetcher):
    href = "https://data.geo.admin.ch/x/ogd-climate-scenarios-ch2025_abe_pr_gwl1.5.csv"
    fetcher.any_items = [{"id": "abe", "assets": {"d": {"href": href}}}]
    fetcher.default_body = CLIMATE_SCENARIOS_CSV

    df = load("climate_scenarios")
    assert isinstance(df, pl.DataFrame)
    assert df.columns[:4] == ["station_abbr", "variable", "gwl", "date"]
    assert df["station_abbr"][0] == "abe"
    assert "MODEL_A" in df.columns
    assert df["date"].to_list() == ["0001-01-01", "0001-01-02"]


# --- forecast_local Date normalization ---

_FORECAST_LOCAL_CSV = "point_id;point_type_id;Date;dkl010h0\n1;1;202605202100;282\n1;1;202605202200;315\n"


def test_load_forecast_local_adds_reference_timestamp(fetcher):
    fetcher.any_collection = {"assets": {}}
    href = "https://data.geo.admin.ch/x/vnut12.lssw.202605210000.dkl010h0.csv"
    fetcher.any_items = [{"id": "x", "properties": {"datetime": "2026-05-21"}, "assets": {"d": {"href": href}}}]
    fetcher.default_body = _FORECAST_LOCAL_CSV

    df = load("forecast_local")
    assert "reference_timestamp" in df.columns
    assert df["reference_timestamp"].dtype == pl.Datetime
    assert df["reference_timestamp"][0].year == 2026


def test_load_forecast_local_keeps_its_timestamp_source_under_columns(fetcher):
    """An explicit columns= narrows the parse; the derivation's source has to survive it.

    Which column that is is a fact about the kind — it used to be a
    ``dataset == "forecast_local"`` comparison inside the reader.
    """
    fetcher.any_collection = {"assets": {}}
    href = "https://data.geo.admin.ch/x/vnut12.lssw.202605210000.dkl010h0.csv"
    fetcher.any_items = [{"id": "x", "properties": {"datetime": "2026-05-21"}, "assets": {"d": {"href": href}}}]
    fetcher.default_body = _FORECAST_LOCAL_CSV

    df = load("forecast_local", columns=["dkl010h0"], sort="asc")

    assert "reference_timestamp" in df.columns
    assert df["reference_timestamp"].dtype == pl.Datetime
    assert df["dkl010h0"].to_list() == [282, 315]


def test_load_forecast_local_date_filter_applies(fetcher):
    """forecast_local rows are filtered by date even though its timestamp is derived.

    Its reference_timestamp is synthesised from the compact Date column, which
    used to happen only after the concat — so the per-frame filter pass has to
    derive it first or it would silently skip filtering this dataset.
    """
    fetcher.any_collection = {"assets": {}}
    href = "https://data.geo.admin.ch/x/vnut12.lssw.202605210000.dkl010h0.csv"
    fetcher.any_items = [{"id": "x", "properties": {"datetime": "2026-05-21"}, "assets": {"d": {"href": href}}}]
    fetcher.default_body = _FORECAST_LOCAL_CSV

    both = load("forecast_local")
    assert len(both) == 2

    # The fixture's two rows are 2026-05-20 21:00 and 22:00 — an exact bound splits them.
    narrowed = load("forecast_local", date_to="2026-05-20 21:00:00")
    assert len(narrowed) == 1
    assert narrowed["reference_timestamp"][0].hour == 21


def test_load_time_filters_match_across_multiple_stations(fetcher):
    """Filtering per-frame must give the same rows as filtering after the concat."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [
        {"id": s, "assets": {"data": {"href": f"https://data.geo.admin.ch/smn/ogd-smn_{s.lower()}_d_recent.csv"}}}
        for s in ("BER", "ZUR", "GVE")
    ]
    fetcher.default_body = _FILTER_CSV

    everything = load("smn", frequency="d")
    narrowed = load("smn", frequency="d", year=2025, month=[6, 7])

    expected = everything.filter(
        pl.col("reference_timestamp").dt.year().eq(2025) & pl.col("reference_timestamp").dt.month().is_in([6, 7])
    )
    assert narrowed.sort("temp").to_dicts() == expected.sort("temp").to_dicts()
    assert len(narrowed) == 6  # 3 stations x 2 matching rows


# --- The download budget ---


def _station_files(fetcher, count: int) -> int:
    """*count* smn stations serving the same daily CSV; returns one file's size in bytes."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [
        {"id": f"s{i}", "assets": {"data": {"href": f"https://data.geo.admin.ch/smn/ogd-smn_s{i}_d_recent.csv"}}}
        for i in range(count)
    ]
    fetcher.default_body = _FILTER_CSV
    return len(_FILTER_CSV.encode())


def test_load_refuses_a_query_that_downloads_more_than_max_bytes(fetcher):
    """The calendar filters trim rows only after each file has been downloaded.

    So a query's cost is how many files it selects, not how many rows it keeps,
    and a caller that has to stay bounded — the MCP server, whose caller is a
    model — needs a ceiling on the download itself.
    """
    size = _station_files(fetcher, 20)

    with pytest.raises(ValueError, match=r"max_bytes=.*station="):
        load("smn", frequency="d", year=2025, max_bytes=3 * size, workers=1)

    # Stopped at the file that crossed the budget rather than after all twenty.
    assert len(fetcher.gets) == 4


def test_a_spent_budget_stops_the_queued_fetches_too(fetcher):
    """With a worker pool, files already queued must not be fetched once the budget is gone."""
    size = _station_files(fetcher, 40)

    with pytest.raises(ValueError, match="max_bytes"):
        load("smn", frequency="d", max_bytes=3 * size, workers=8)

    # At most the files that fit, the one that crossed, and what was already in flight.
    assert len(fetcher.gets) <= 4 + 8


def test_a_query_inside_its_budget_is_unchanged(fetcher):
    size = _station_files(fetcher, 3)

    assert load("smn", frequency="d", max_bytes=3 * size).equals(load("smn", frequency="d"))


def test_the_forecast_reader_spends_the_same_budget(fetcher):
    body = _param_csv("a", [(7, 1, 1)])
    _forecast_run(fetcher, dict.fromkeys(("a", "b", "c", "d"), body))

    with pytest.raises(ValueError, match="max_bytes"):
        load("forecast_local", max_bytes=len(body.encode()), workers=1)

    assert len(fetcher.gets) == 2


def test_the_archive_reader_refuses_an_archive_over_budget(fetcher):
    fetcher.any_items = [{"assets": {"d": {"href": "https://data.geo.admin.ch/x/raumklima.csv.zip"}}}]
    fetcher.default_body = _make_indoor_zip(["ABO_2035_RCP85_DRY.csv"])

    with pytest.raises(ValueError, match="max_bytes"):
        load("climate_scenarios_indoor", max_bytes=10)


def _forecast_item(item_id: str, runs: dict[str, list[str]]) -> dict:
    """Build a forecast STAC item: one item = one day, holding several hourly runs."""
    return {
        "id": item_id,
        # All items share a near-identical refresh timestamp upstream — it is not
        # the forecast date, so item selection must not rank on it.
        "properties": {"datetime": "2026-07-21T04:00:16.387170Z"},
        "assets": {
            f"{run}.{param}": {"href": f"https://data.geo.admin.ch/x/vnut12.lssw.{run}.{param}.csv"}
            for run, params in runs.items()
            for param in params
        },
    }


def test_load_forecast_local_skips_empty_newest_item(fetcher):
    """The newest day is created empty at ~04:00 UTC and filled as runs publish.

    Selecting it as "latest" returned zero CSVs — the cause of issue #27.
    """
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [
        _forecast_item("20260720-ch", {"202607200600": ["dkl010h0"]}),
        _forecast_item("20260721-ch", {"202607210600": ["dkl010h0"]}),
        _forecast_item("20260722-ch", {}),  # newest day, not yet populated
    ]
    fetcher.default_body = _FORECAST_LOCAL_CSV

    df = load("forecast_local")
    assert len(df) > 0
    # Newest *run* across the populated days, not the newest item.
    assert "202607210600" in fetcher.gets[-1]


def test_load_forecast_local_fetches_only_latest_run(fetcher):
    """One run is ~32 files at ~30 MB; the retained window is ~40 runs (~40 GB)."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [
        _forecast_item(
            "20260721-ch",
            {
                "202607210400": ["dkl010h0", "fu3010h0"],
                "202607210500": ["dkl010h0", "fu3010h0"],
                "202607210600": ["dkl010h0", "fu3010h0"],
            },
        )
    ]
    fetcher.default_body = _FORECAST_LOCAL_CSV

    load("forecast_local")
    fetched = fetcher.gets
    assert len(fetched) == 2
    assert all("202607210600" in url for url in fetched)


_RUN = "202607210600"
_POINTS_HREF = "https://data.geo.admin.ch/x/ogd-local-forecasting_meta_point.csv"
# Point 7 exists twice: as station BER and as a point of interest. The ID alone
# is not a point.
_POINTS_CSV = (
    "point_id;point_type_id;station_abbr;postal_code;point_name\n"
    "7;1;BER;;Bern / Zollikofen\n"
    "7;3;;;Gurten\n"
    "301100;2;;3011;Bern\n"
)


def _forecast_run(fetcher, params: dict[str, str]) -> None:
    """One run whose files are *params* (name -> CSV body), plus the point table."""
    fetcher.any_collection = {"assets": {"points": {"href": _POINTS_HREF}}}
    fetcher.add_body(_POINTS_HREF, _POINTS_CSV)
    fetcher.any_items = [_forecast_item("20260721-ch", {_RUN: list(params)})]
    for param, body in params.items():
        fetcher.add_body(f"https://data.geo.admin.ch/x/vnut12.lssw.{_RUN}.{param}.csv", body)


def _param_csv(param: str, rows: list[tuple[int, int, int]]) -> str:
    lines = [f"point_id;point_type_id;Date;{param}"]
    lines += [f"{pid};{ptype};202607210700;{value}" for pid, ptype, value in rows]
    return "\n".join(lines) + "\n"


def test_load_forecast_local_joins_parameters_into_one_row_per_point_and_time(fetcher):
    """Each file is one parameter; stacking them gave one non-null value per row."""
    _forecast_run(
        fetcher,
        {
            "dkl010h0": _param_csv("dkl010h0", [(7, 1, 280), (7, 3, 90)]),
            "tre200h0": _param_csv("tre200h0", [(7, 1, 12), (7, 3, 9)]),
        },
    )

    df = load("forecast_local", sort="asc")

    assert len(df) == 2
    assert df.select("point_type_id", "dkl010h0", "tre200h0").sort("point_type_id").rows() == [
        (1, 280, 12),
        (3, 90, 9),
    ]


def test_load_forecast_local_station_resolves_through_the_point_table(fetcher):
    """Items are days, not stations: the filter used to compare station names to dates."""
    _forecast_run(fetcher, {"tre200h0": _param_csv("tre200h0", [(7, 1, 12), (7, 3, 9), (301100, 2, 11)])})

    by_station = load("forecast_local", station="ber")
    by_postal_code = load("forecast_local", station="3011")

    assert by_station.select("point_id", "point_type_id").rows() == [(7, 1)]
    assert by_postal_code.select("point_id", "point_type_id").rows() == [(301100, 2)]


def test_load_forecast_local_unknown_station_names_the_lookup(fetcher):
    _forecast_run(fetcher, {"tre200h0": _param_csv("tre200h0", [(7, 1, 12)])})

    with pytest.raises(ValueError, match=r"foehn\.points\('forecast_local'\)"):
        load("forecast_local", station="XYZ")


def test_load_forecast_local_refuses_an_unknown_point_beside_a_known_one(fetcher):
    _forecast_run(fetcher, {"tre200h0": _param_csv("tre200h0", [(7, 1, 12)])})

    with pytest.raises(ValueError, match=r"No forecast points match station=\['xyz'\]"):
        load("forecast_local", station=["BER", "3011", "XYZ"])


def test_load_forecast_local_station_needs_the_point_table(fetcher):
    """A collection without its point table can name no point, so the filter says so."""
    _forecast_run(fetcher, {"tre200h0": _param_csv("tre200h0", [(7, 1, 12)])})
    fetcher.any_collection = {"assets": {}}

    with pytest.raises(ValueError, match="No forecast points match"):
        load("forecast_local", station="BER")


def test_load_forecast_local_with_no_run_published_says_so(fetcher):
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [_forecast_item("20260722-ch", {})]

    with pytest.raises(ValueError, match="No forecast CSV files found"):
        load("forecast_local")


def test_load_forecast_local_columns_fetch_only_those_parameter_files(fetcher):
    """Every file covers every point, so columns= is the one lever on network volume."""
    _forecast_run(
        fetcher,
        {
            "dkl010h0": _param_csv("dkl010h0", [(7, 1, 280)]),
            "tre200h0": _param_csv("tre200h0", [(7, 1, 12)]),
        },
    )

    df = load("forecast_local", columns=["tre200h0"])

    assert df.columns == ["point_id", "point_type_id", "reference_timestamp", "tre200h0"]
    assert [url for url in fetcher.gets if "vnut12" in url] == [
        f"https://data.geo.admin.ch/x/vnut12.lssw.{_RUN}.tre200h0.csv"
    ]


@patch("foehn.registry.download")
def test_download_passes_the_requested_time_slice(mock_dl, tmp_path):
    from foehn.transfer import DownloadResult

    mock_dl.return_value = DownloadResult()
    download("smn", data_dir=tmp_path, time_slice=["historical"])

    assert mock_dl.call_args.kwargs["time_slice"] == ["historical"]


def test_to_parquet_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        to_parquet("nonexistent")


@patch("foehn.registry.convert")
def test_to_parquet_delegates_to_the_registry(mock_conv, tmp_path):
    mock_conv.return_value = 0
    to_parquet("smn", data_dir=tmp_path)
    mock_conv.assert_called_once_with("smn", Workspace(tmp_path))


@patch("foehn.registry.convert")
def test_to_parquet_raises_on_convert_failure(mock_conv, tmp_path):
    """Python API should mirror the CLI: any conversion failure raises, not silent."""
    mock_conv.return_value = 2
    with pytest.raises(RuntimeError, match="2 group"):
        to_parquet("smn", data_dir=tmp_path)


@patch("foehn.registry.convert")
def test_to_parquet_silent_when_no_failures(mock_conv, tmp_path):
    mock_conv.return_value = 0
    to_parquet("smn", data_dir=tmp_path)  # must not raise


# --- read() tests ---


def test_load_is_exported():
    assert callable(foehn.load)


def test_load_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        load("nonexistent")


def test_load_dataset_without_a_reader_says_what_to_do_instead():
    """climate_normals is neither loadable nor gridded — the old message said "binary/grid"."""
    with pytest.raises(ValueError, match="no in-memory reader"):
        foehn.load("climate_normals")


def test_load_grib2_dataset_raises():
    with pytest.raises(ValueError, match="gridded"):
        load("forecast_icon_ch1")


def test_load_netcdf_dataset_raises():
    with pytest.raises(ValueError, match="gridded"):
        load("surface_derived_grid")


def test_load_frequency_on_unsupported_dataset_raises():
    """Frequency filter on datasets without standard filenames should raise."""
    with pytest.raises(ValueError, match="does not support frequency"):
        load("climate_scenarios", frequency="d")

    with pytest.raises(ValueError, match="does not support frequency"):
        load("forecast_local", frequency="h")


def test_stale_catalogue_granularities_do_not_veto_an_upstream_asset():
    from foehn import registry
    from foehn.readers import Filters

    registry.validate_load("pollen", Filters.build(frequency="t"))


def test_stale_catalogue_time_slices_do_not_veto_an_upstream_asset():
    from foehn import registry
    from foehn.readers import Filters

    registry.validate_load("nime", Filters.build(frequency="d", time_slice="now"))


def _mock_response(content, status_code=200):
    """Create a mock HTTP response."""
    resp = MagicMock()
    resp.status_code = status_code
    if isinstance(content, str):
        resp.content = content.encode("utf-8")
    else:
        resp.content = content
    resp.headers = {}
    resp.raise_for_status = MagicMock()
    return resp


def test_load_returns_dataframe(fetcher):
    """load() should download CSVs in memory and return a concatenated DataFrame."""
    # No metadata assets
    fetcher.any_collection = {"assets": {}}

    # Two STAC items, each with one CSV asset
    fetcher.any_items = [
        {"assets": {"data": {"href": "https://data.geo.admin.ch/smn/file1_recent.csv"}}},
        {"assets": {"data": {"href": "https://data.geo.admin.ch/smn/file2_recent.csv"}}},
    ]

    fetcher.add_body("https://data.geo.admin.ch/smn/file1_recent.csv", "station;temperature\nBER;20.5\nZUR;18.3\n")
    fetcher.add_body("https://data.geo.admin.ch/smn/file2_recent.csv", "station;temperature\nGEN;22.1\n")

    df = load("smn")

    assert isinstance(df, pl.DataFrame)
    assert len(df) == 3
    assert "station" in df.columns
    assert "temperature" in df.columns


def test_load_with_metadata_types(fetcher):
    """load() should use metadata to infer column types."""
    meta_csv = "parameter_shortname;parameter_datatype\nvalue;float\n"
    fetcher.any_collection = {
        "assets": {"params": {"href": "https://data.geo.admin.ch/smn/ogd-smn_meta_parameters.csv"}}
    }

    fetcher.any_items = [
        {"assets": {"data": {"href": "https://data.geo.admin.ch/smn/file_recent.csv"}}},
    ]

    fetcher.add_body("https://data.geo.admin.ch/smn/ogd-smn_meta_parameters.csv", meta_csv)
    fetcher.add_body("https://data.geo.admin.ch/smn/file_recent.csv", "station;value\nBER;20.5\n")

    df = load("smn")

    assert isinstance(df, pl.DataFrame)
    assert df.schema["value"] == pl.Float64


def test_load_filters_time_slice(fetcher):
    """load() should only include CSVs matching the requested time_slice."""
    fetcher.any_collection = {"assets": {}}

    fetcher.any_items = [
        {
            "assets": {
                "recent": {"href": "https://data.geo.admin.ch/smn/file_recent.csv"},
                "historical": {"href": "https://data.geo.admin.ch/smn/file_historical.csv"},
            }
        },
    ]

    csv_data = "station;temp\nBER;20\n"

    fetcher.default_body = csv_data

    df = load("smn", time_slice=["recent"])

    assert isinstance(df, pl.DataFrame)
    # Only one CSV should have been fetched (the recent one)
    assert len(fetcher.gets) == 1


def test_load_no_csvs_raises(fetcher):
    """load() should raise ValueError when no CSVs match."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [{"assets": {"data": {"href": "https://data.geo.admin.ch/smn/file_historical.csv"}}}]

    with pytest.raises(ValueError, match="No CSV files found"):
        load("smn", time_slice=["now"])


def _smn_items(*stations):
    """Build STAC items with realistic SMN filenames for the given station abbrevs."""
    return [
        {
            "id": stn.lower(),
            "assets": {
                "d_recent": {"href": f"https://data.geo.admin.ch/smn/ogd-smn_{stn.lower()}_d_recent.csv"},
                "h_recent": {"href": f"https://data.geo.admin.ch/smn/ogd-smn_{stn.lower()}_h_recent.csv"},
                "t_recent": {"href": f"https://data.geo.admin.ch/smn/ogd-smn_{stn.lower()}_t_recent.csv"},
            },
        }
        for stn in stations
    ]


def test_load_station_filter_single(fetcher):
    """load(station='ber') should only download files for that station."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = _smn_items("ber", "zur", "gen")

    csv_data = "station;temp\nBER;20\n"
    fetcher.default_body = csv_data

    df = load("smn", station="BER")

    assert isinstance(df, pl.DataFrame)
    # 3 granularities (d, h, t) for 1 station
    assert len(fetcher.gets) == 3


def test_load_station_filter_multiple(fetcher):
    """load(station=['ber', 'zur']) should download files for both stations."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = _smn_items("ber", "zur", "gen")

    csv_data = "station;temp\nX;20\n"
    fetcher.default_body = csv_data

    df = load("smn", station=["BER", "ZUR"])

    assert isinstance(df, pl.DataFrame)
    # 3 granularities × 2 stations = 6
    assert len(fetcher.gets) == 6


def test_load_frequency_filter(fetcher):
    """load(frequency='d') should only download daily files."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = _smn_items("ber")

    csv_data = "station;temp\nBER;20\n"
    fetcher.default_body = csv_data

    df = load("smn", station="BER", frequency="d")

    assert isinstance(df, pl.DataFrame)
    # Only 1 file: ber_d_recent
    assert len(fetcher.gets) == 1


def test_load_frequency_filter_multiple(fetcher):
    """load(frequency=['d', 'h']) should download daily + hourly."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = _smn_items("ber")

    csv_data = "station;temp\nBER;20\n"
    fetcher.default_body = csv_data

    df = load("smn", station="BER", frequency=["d", "h"])

    assert isinstance(df, pl.DataFrame)
    # 2 files: ber_d_recent + ber_h_recent
    assert len(fetcher.gets) == 2


def test_load_station_case_insensitive(fetcher):
    """Station filter should be case-insensitive."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = _smn_items("ber")

    csv_data = "station;temp\nBER;20\n"
    fetcher.default_body = csv_data

    df = load("smn", station="ber", frequency="d")
    assert isinstance(df, pl.DataFrame)
    assert len(fetcher.gets) == 1


# --- metadata tests ---

_PARAMS_CSV = (
    "parameter_shortname;parameter_description_de;parameter_description_fr;"
    "parameter_description_it;parameter_description_en;parameter_group_de;"
    "parameter_group_fr;parameter_group_it;parameter_group_en;"
    "parameter_granularity;parameter_decimals;parameter_datatype;parameter_unit\n"
    "tre200d0;Temp de;Temp fr;Temp it;Air temperature 2m daily mean;"
    "Temperatur;Température;Temperatura;Temperature;D;1;Float;°C\n"
)

_STATIONS_CSV = (
    "station_abbr;station_name;station_canton;station_wigos_id;station_type_de;"
    "station_type_fr;station_type_it;station_type_en;station_dataowner;"
    "station_data_since;station_height_masl;station_height_barometer_masl;"
    "station_coordinates_lv95_east;station_coordinates_lv95_north;"
    "station_coordinates_wgs84_lat;station_coordinates_wgs84_lon;"
    "station_exposition_de;station_exposition_fr;station_exposition_it;"
    "station_exposition_en;station_url_de;station_url_fr;station_url_it;station_url_en\n"
    "BER;Bern;BE;0-20000-0-06631;Auto;Auto;Auto;Auto;MeteoSchweiz;"
    "01.01.1864;553.0;554.0;2601933.0;1199885.0;46.9508;7.4394;"
    "Ebene;Plaine;Pianura;plain;url_de;url_fr;url_it;url_en\n"
)

_INVENTORY_CSV = (
    "station_abbr;parameter_shortname;meas_cat_nr;data_since;data_till;owner\n"
    "BER;tre200d0;1;01.01.1864 00:00;;MeteoSchweiz\n"
)


def _stac_assets(suffix, href):
    return {"assets": {suffix: {"href": href}}}


def test_parameters_returns_dataframe(fetcher):
    fetcher.any_collection = _stac_assets("params", "https://data.geo.admin.ch/smn/ogd-smn_meta_parameters.csv")
    fetcher.default_body = _PARAMS_CSV.encode("windows-1252")

    df = parameters("smn")

    assert isinstance(df, pl.DataFrame)
    assert df.columns == ["shortname", "description", "unit", "type", "granularity", "decimals", "group"]
    assert df["shortname"][0] == "tre200d0"
    assert df["description"][0] == "Air temperature 2m daily mean"
    assert df["unit"][0] == "°C"


def test_stations_returns_dataframe(fetcher):
    fetcher.any_collection = _stac_assets("stations", "https://data.geo.admin.ch/smn/ogd-smn_meta_stations.csv")
    fetcher.default_body = _STATIONS_CSV

    df = stations("smn")

    assert isinstance(df, pl.DataFrame)
    assert df.columns == [
        "abbr",
        "name",
        "canton",
        "altitude",
        "lv95_east",
        "lv95_north",
        "lat",
        "lon",
        "data_since",
    ]
    assert df["abbr"][0] == "BER"
    assert df["name"][0] == "Bern"
    assert df["canton"][0] == "BE"
    assert df["lv95_east"][0] == 2601933.0
    assert df["lv95_north"][0] == 1199885.0
    assert df["data_since"][0] == "01.01.1864"


@pytest.mark.live
def test_declared_time_slices_match_what_meteoswiss_publishes():
    """COLLECTION_META's time_slices must match the real listing.

    These are surfaced by list_datasets(), the CLI and the MCP tools, so a
    missing slice tells callers a slice does not exist when it does — pollen's
    hourly "now" series was invisible this way.
    """
    from foehn import registry
    from foehn._urls import asset_filename
    from foehn.collections import (
        COLLECTION_META,
        COLLECTIONS,
        DatasetKind,
        kind,
        time_slice_from_filename,
    )

    # The archive kind ships one ZIP rather than per-slice CSV assets, so it has
    # no time slices to compare.
    tabular = [k for k in registry.tabular_datasets() if kind(k) is not DatasetKind.ARCHIVE_CSV]
    mismatches = {}
    for key in tabular:
        found = set()
        for item in default_fetcher().items(COLLECTIONS[key]):
            for asset in item.get("assets", {}).values():
                name = asset_filename(asset.get("href", ""))
                if name.endswith(".csv") and "_meta_" not in name:
                    found.add(time_slice_from_filename(name))
        actual = sorted(s for s in found if s)
        declared = sorted(COLLECTION_META[key]["time_slices"])
        if actual != declared:
            mismatches[key] = {"declared": declared, "actual": actual}

    assert not mismatches, f"COLLECTION_META time_slices out of step with MeteoSwiss: {mismatches}"


@pytest.mark.live
def test_stations_live_returns_lv95_and_source_date_format():
    df = stations("smn")

    assert isinstance(df, pl.DataFrame)
    assert df.columns == [
        "abbr",
        "name",
        "canton",
        "altitude",
        "lv95_east",
        "lv95_north",
        "lat",
        "lon",
        "data_since",
    ]
    assert df.height > 0

    dates = df["data_since"].drop_nulls().to_list()
    assert dates
    assert all(len(date) == 10 and date[2] == "." and date[5] == "." for date in dates)

    ber = df.filter(pl.col("abbr") == "BER")
    assert ber.height == 1
    row = ber.to_dicts()[0]
    assert row["name"].startswith("Bern")
    assert row["canton"] == "BE"
    assert 2_400_000 < row["lv95_east"] < 2_900_000
    assert 1_000_000 < row["lv95_north"] < 1_400_000
    assert 45.0 < row["lat"] < 48.0
    assert 5.0 < row["lon"] < 11.0
    assert row["data_since"] == "01.01.1864"


def test_inventory_returns_dataframe(fetcher):
    fetcher.any_collection = _stac_assets("inv", "https://data.geo.admin.ch/smn/ogd-smn_meta_datainventory.csv")
    fetcher.default_body = _INVENTORY_CSV

    df = inventory("smn")

    assert isinstance(df, pl.DataFrame)
    assert df.columns == ["station", "parameter", "data_since", "data_till", "owner"]
    assert df["station"][0] == "BER"
    assert df["parameter"][0] == "tre200d0"


def test_parameters_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        parameters("nonexistent")


def test_stations_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        stations("nonexistent")


def test_inventory_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        inventory("nonexistent")


def test_metadata_no_matching_asset_raises(fetcher):
    fetcher.any_collection = {"assets": {}}

    with pytest.raises(ValueError, match="No _meta_parameters metadata found"):
        parameters("smn")


def test_metadata_exported_from_foehn():
    assert callable(foehn.parameters)
    assert callable(foehn.stations)
    assert callable(foehn.inventory)


# --- post-load filter tests ---

# CSV with reference_timestamp for filter tests.
_FILTER_CSV = (
    "station_abbr;reference_timestamp;temp;precip\n"
    "BER;2024-07-01T00:00:00;22.0;5.0\n"
    "BER;2025-01-15T00:00:00;0.0;10.0\n"
    "BER;2025-06-15T00:00:00;20.0;\n"
    "BER;2025-07-15T00:00:00;25.0;8.0\n"
    "BER;2025-12-01T00:00:00;-1.0;3.0\n"
)


def _setup_filter_fetcher(fetcher):
    """Wire the fetcher every filter test shares."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [
        {"id": "BER", "assets": {"data": {"href": "https://data.geo.admin.ch/smn/ogd-smn_ber_d_recent.csv"}}},
    ]
    fetcher.default_body = _FILTER_CSV


def test_load_year_filter(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", year=2025)
    assert len(df) == 4
    assert all(ts.year == 2025 for ts in df["reference_timestamp"].to_list())


def test_load_year_filter_list(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", year=[2024, 2025])
    assert len(df) == 5


def test_load_month_filter(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", month=[6, 7])
    assert len(df) == 3
    assert all(ts.month in (6, 7) for ts in df["reference_timestamp"].to_list())


def test_load_year_and_month_combined(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", year=2025, month=7)
    assert len(df) == 1
    assert df["temp"][0] == 25.0


def test_load_date_from_filter(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", date_from="2025-06-01")
    assert len(df) == 3


def test_load_date_to_filter(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", date_to="2025-01-15")
    assert len(df) == 2


def test_load_date_range_filter(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", date_from="2025-06-01", date_to="2025-08-31")
    assert len(df) == 2


def test_date_to_bare_date_includes_the_whole_final_day():
    """A bare "YYYY-MM-DD" date_to names the whole day, not its midnight.

    Comparing <= the parsed midnight is right for d/m/y (timestamps sit at
    00:00) but silently drops every 10-minute and hourly reading after 00:00,
    while the docstring promises an inclusive bound.
    """
    from foehn.readers import Filters, apply_time_filters

    df = pl.DataFrame(
        {
            "station_abbr": ["BER"] * 4,
            "reference_timestamp": [
                "2025-08-30 12:00",
                "2025-08-31 00:00",
                "2025-08-31 12:00",
                "2025-08-31 23:50",
            ],
        }
    ).with_columns(pl.col("reference_timestamp").str.to_datetime())

    out = apply_time_filters(df, Filters.build(date_from="2025-08-30", date_to="2025-08-31"))
    assert len(out) == 4

    # The day after is still excluded — the bound is the next midnight, exclusive.
    assert len(apply_time_filters(df, Filters.build(date_to="2025-08-30"))) == 1


def test_date_to_with_explicit_time_stays_an_exact_bound():
    """An explicit timestamp means exactly that instant, not the end of its day."""
    from foehn.readers import Filters, apply_time_filters

    df = pl.DataFrame(
        {
            "station_abbr": ["BER"] * 3,
            "reference_timestamp": ["2025-08-31 11:00", "2025-08-31 12:00", "2025-08-31 13:00"],
        }
    ).with_columns(pl.col("reference_timestamp").str.to_datetime())

    out = apply_time_filters(df, Filters.build(date_to="2025-08-31 12:00:00"))
    assert len(out) == 2


def test_a_bare_date_to_accepts_a_date_from_later_that_same_day():
    """Validated against midnight while the filter takes the whole day, the valid query was refused."""
    from foehn.readers import Filters, apply_time_filters

    df = pl.DataFrame({"station_abbr": ["BER"] * 2, "reference_timestamp": ["2025-08-31 11:00", "2025-08-31 13:00"]})
    df = df.with_columns(pl.col("reference_timestamp").str.to_datetime())

    out = apply_time_filters(df, Filters.build(date_from="2025-08-31T12:00:00", date_to="2025-08-31"))

    assert out["reference_timestamp"].dt.hour().to_list() == [13]


@pytest.mark.parametrize(
    ("date_from", "date_to"),
    [("2025-09-01", "2025-08-31"), ("2025-09-01T00:00:00", "2025-08-31"), ("2025-08-31T12:00:01", "2025-08-31T12:00")],
)
def test_a_date_from_after_date_to_is_still_refused(date_from, date_to):
    from foehn.readers import Filters

    with pytest.raises(ValueError, match="date_from must be before or equal to date_to"):
        Filters.build(date_from=date_from, date_to=date_to)


def test_date_filter_on_date_typed_column_does_not_raise():
    """date_from/date_to must work when reference_timestamp parsed as Date, not Datetime."""
    from datetime import date

    from foehn.readers import Filters, apply_time_filters

    df = pl.DataFrame(
        {
            "station_abbr": ["BER", "BER", "BER"],
            "reference_timestamp": [date(2025, 1, 1), date(2025, 6, 1), date(2025, 12, 1)],
        }
    )
    assert df["reference_timestamp"].dtype == pl.Date  # guard: column really is Date-typed

    out = apply_time_filters(df, Filters.build(date_from="2025-03-01", date_to="2025-08-31"))
    assert len(out) == 1
    assert out["reference_timestamp"][0] == date(2025, 6, 1)


def test_load_drop_null_filter(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", drop_null="precip")
    assert len(df) == 4
    assert df["precip"].null_count() == 0


def test_load_drop_null_nonexistent_column_raises(fetcher):
    # Silently ignoring the filter would return every null row it was asked to
    # drop — a plausible-looking wrong answer for a mistyped shortcode.
    _setup_filter_fetcher(fetcher)
    with pytest.raises(ValueError, match=r"Unknown column\(s\) \['nonexistent'\] in drop_null="):
        load("smn", station="BER", frequency="d", drop_null="nonexistent")


def test_load_sort_desc(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", sort="desc")
    timestamps = df["reference_timestamp"].to_list()
    assert timestamps == sorted(timestamps, reverse=True)


def test_load_sort_asc(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", sort="asc")
    timestamps = df["reference_timestamp"].to_list()
    assert timestamps == sorted(timestamps)


def test_load_columns_filter(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", columns=["temp"])
    assert set(df.columns) == {"station_abbr", "reference_timestamp", "temp"}


def test_load_columns_nonexistent_raises(fetcher):
    # Dropping the unknown name silently would hand back only the always-kept
    # key columns, with no signal that the requested parameter was a typo.
    _setup_filter_fetcher(fetcher)
    with pytest.raises(ValueError, match=r"Unknown column\(s\) \['nonexistent'\] in columns="):
        load("smn", station="BER", frequency="d", columns=["temp", "nonexistent"])


@pytest.mark.parametrize("filters", [{"columns": ["temp", "nope"]}, {"columns": ["temp"], "drop_null": "nope"}])
def test_an_unknown_column_is_answered_with_every_column_there_is(fetcher, filters):
    """Only the requested columns are parsed, and the message listed those as all the dataset has."""
    _setup_filter_fetcher(fetcher)

    with pytest.raises(ValueError, match=r"\['nope'\].*has: precip, reference_timestamp, station_abbr, temp$"):
        load("smn", station="BER", frequency="d", **filters)


def test_an_unknown_forecast_column_is_answered_with_every_parameter(fetcher):
    """Only the requested parameters' files are fetched, so the others were missing from the answer."""
    _forecast_run(
        fetcher,
        {
            "dkl010h0": _param_csv("dkl010h0", [(7, 1, 280)]),
            "tre200h0": _param_csv("tre200h0", [(7, 1, 12)]),
        },
    )

    with pytest.raises(ValueError, match=r"\['nope'\].*has: .*dkl010h0.*tre200h0"):
        load("forecast_local", columns=["tre200h0", "nope"])


def test_load_all_filters_combined(fetcher):
    _setup_filter_fetcher(fetcher)
    df = load(
        "smn",
        station="BER",
        frequency="d",
        year=2025,
        month=[6, 7],
        columns=["temp"],
        sort="desc",
    )
    assert len(df) == 2
    assert set(df.columns) == {"station_abbr", "reference_timestamp", "temp"}
    assert df["temp"][0] == 25.0  # July first (desc)


# --- column projection (parsed columns pushed into read_csv) ---


def test_load_columns_projection_matches_unprojected(fetcher):
    """Selecting columns up front must give exactly what selecting afterwards did."""
    _setup_filter_fetcher(fetcher)
    projected = load("smn", station="BER", frequency="d", columns=["temp"])

    _setup_filter_fetcher(fetcher)
    everything = load("smn", station="BER", frequency="d")

    assert projected.columns == ["station_abbr", "reference_timestamp", "temp"]
    assert projected.to_dicts() == everything.select(projected.columns).to_dicts()


def test_load_columns_projection_keeps_drop_null_column(fetcher):
    """drop_null must still work on a column the caller didn't ask to return.

    The projection has to keep it, or the filter silently loses its subject.
    """
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", columns=["temp"], drop_null="precip")

    assert df.columns == ["station_abbr", "reference_timestamp", "temp"]
    assert len(df) == 4  # the one null-precip row is gone


def test_load_columns_projection_handles_station_missing_the_column(fetcher):
    """A station whose file lacks the column still contributes rows, padded with null.

    Projecting per file must not turn a heterogeneous schema into a hard error —
    the diagonal concat filled these with nulls before and must keep doing so.
    """
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = [
        {"id": s, "assets": {"d": {"href": f"https://data.geo.admin.ch/smn/ogd-smn_{s.lower()}_d_recent.csv"}}}
        for s in ("BER", "ZUR")
    ]
    fetcher.add_body(
        "https://data.geo.admin.ch/smn/ogd-smn_ber_d_recent.csv",
        b"station_abbr;reference_timestamp;temp\nBER;2025-06-15T00:00:00;20.0\n",
    )
    fetcher.add_body(
        "https://data.geo.admin.ch/smn/ogd-smn_zur_d_recent.csv",
        b"station_abbr;reference_timestamp;precip\nZUR;2025-06-16T00:00:00;3.0\n",
    )

    df = load("smn", frequency="d", columns=["temp"], sort="asc")

    assert df.columns == ["station_abbr", "reference_timestamp", "temp"]
    assert df.to_dicts()[1]["station_abbr"] == "ZUR"
    assert df.to_dicts()[1]["temp"] is None


def test_load_columns_projection_keeps_forecast_local_date(fetcher):
    """forecast_local derives its timestamp from Date, so the projection must keep it."""
    fetcher.any_collection = {"assets": {}}
    href = "https://data.geo.admin.ch/x/vnut12.lssw.202605210000.dkl010h0.csv"
    fetcher.any_items = [{"id": "x", "properties": {"datetime": "2026-05-21"}, "assets": {"d": {"href": href}}}]
    fetcher.default_body = _FORECAST_LOCAL_CSV

    df = load("forecast_local", columns=["dkl010h0"])

    assert "reference_timestamp" in df.columns
    assert df["reference_timestamp"].null_count() == 0
    assert df["dkl010h0"].to_list() == [282, 315]


# --- limit + concurrent fetching ---


def test_load_limit_caps_rows(fetcher):
    """limit param should cap the returned DataFrame to N rows."""
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", limit=2)
    assert len(df) == 2


def test_load_limit_applied_after_sort(fetcher):
    """limit + sort='desc' should give the N newest rows."""
    _setup_filter_fetcher(fetcher)
    df = load("smn", station="BER", frequency="d", sort="desc", limit=1)
    assert len(df) == 1
    # newest row in _FILTER_CSV is 2025-12-01
    assert df["reference_timestamp"][0].year == 2025
    assert df["reference_timestamp"][0].month == 12


def test_load_workers_one_uses_serial_path(fetcher):
    """workers=1 should still produce a correct DataFrame (covers the serial branch)."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = _smn_items("ber")

    csv_data = "station;temp\nBER;20\n"
    fetcher.default_body = csv_data

    df = load("smn", station="BER", frequency="d", workers=1)
    assert isinstance(df, pl.DataFrame)


def test_load_concurrent_fetch_multiple_files(fetcher):
    """With multiple CSVs and workers>1, all are fetched and concatenated."""
    fetcher.any_collection = {"assets": {}}
    fetcher.any_items = _smn_items("ber", "zur", "gen")

    csv_data = "station;temp\nX;20\n"
    fetcher.default_body = csv_data

    df = load("smn", frequency="d", workers=4)
    # 3 stations × 1 frequency = 3 fetches
    assert len(fetcher.gets) == 3
    assert len(df) == 3


# --- metadata tables ---


def test_the_metadata_functions_are_the_table(fetcher):
    """Each is a name over one implementation; the table says suffix and columns."""
    from foehn.api import METADATA_TABLES

    assert set(METADATA_TABLES) == {"parameters", "stations", "points", "inventory"}
    for name, table in METADATA_TABLES.items():
        assert table.suffix.startswith("_meta_")
        assert table.columns, f"{name} publishes no columns"


def test_metadata_rejects_an_unknown_table():
    from foehn.api import metadata

    with pytest.raises(ValueError, match="Unknown metadata table"):
        metadata("smn", "nonexistent")


def test_metadata_publishes_the_tables_column_names(fetcher):
    """The rename map is foehn's public schema, applied in one place."""
    from foehn.api import METADATA_TABLES, metadata

    href = "https://data.geo.admin.ch/x/ogd-smn_meta_stations.csv"
    fetcher.any_collection = {"assets": {"m": {"href": href}}}
    fetcher.default_body = (
        b"station_abbr;station_name;station_canton;station_height_masl;"
        b"station_coordinates_lv95_east;station_coordinates_lv95_north;"
        b"station_coordinates_wgs84_lat;station_coordinates_wgs84_lon;station_data_since\n"
        b"BER;Bern;BE;553;2600000;1200000;46.9;7.4;01.01.1980\n"
    )

    df = metadata("smn", "stations")

    assert df.columns == list(METADATA_TABLES["stations"].columns.values())
    assert df["abbr"][0] == "BER"


# --- one guard, not six ---


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: foehn.download("nope"), id="download"),
        pytest.param(lambda: foehn.to_parquet("nope"), id="to_parquet"),
        pytest.param(lambda: foehn.load("nope"), id="load"),
        pytest.param(lambda: foehn.open_dataset("nope"), id="open_dataset"),
        pytest.param(lambda: foehn.to_zarr("nope"), id="to_zarr"),
        pytest.param(lambda: foehn.parameters("nope"), id="parameters"),
    ],
)
def test_every_entry_point_refuses_an_unknown_dataset_the_same_way(call, tmp_path, monkeypatch):
    """The message was written out at all six; it is collections.collection_id now."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=r"Unknown dataset: 'nope'\. Use list_datasets\(\)"):
        call()


def test_load_leaves_query_validation_to_the_registry():
    """api.load builds Filters and delegates; the row knows whether it can answer."""
    from foehn import registry
    from foehn.readers import Filters

    with pytest.raises(ValueError, match="does not support frequency filtering"):
        registry.validate_load("climate_scenarios", Filters.build(frequency="d"))
    with pytest.raises(ValueError, match="nominal 30-year dates"):
        registry.validate_load("climate_scenarios", Filters.build(year=2026))
    with pytest.raises(ValueError, match="Invalid sort"):
        registry.validate_load("smn", Filters.build(sort="sideways"))
    with pytest.raises(ValueError, match="Invalid time_slice"):
        registry.validate_load("smn", Filters.build(time_slice="yesterday"))
    with pytest.raises(ValueError, match="Invalid sort"):
        registry.validate_load("smn", Filters(sort="ascending"))


def test_a_polars_that_cannot_run_here_names_the_databricks_build():
    """The AVX2 failure is an import-time crash with an unrelated message ("Illegal
    instruction"), so foehn smoke-tests polars itself and names the fix.

    The guard's source is executed in a fresh namespace rather than reloaded: it
    runs once per process, and the suite has long since imported the package.
    """
    source = (Path(foehn.__file__)).read_text(encoding="utf-8")
    guard = source[: source.index("from foehn.api import")]

    with (
        patch("polars.DataFrame", side_effect=RuntimeError("Illegal instruction")),
        pytest.raises(ImportError, match=r"foehn\[databricks\].*polars\[rtcompat\]"),
    ):
        # S102: deliberate — this executes foehn's own guard source in an isolated
        # namespace, which is the only way to reach an import-time branch.
        exec(compile(guard, "foehn/__init__.py", "exec"), {"__name__": "probe"})  # noqa: S102


def test_to_zarr_refuses_rechunk_together_with_stack():
    """The cube is written straight to the store, so there is no Dataset left to chunk."""
    with pytest.raises(ValueError, match="rechunk= is not supported with stack="):
        foehn.to_zarr("radar_precip", stack=True, rechunk={"time": 24})


@pytest.mark.parametrize("given", [True, False])
def test_stack_takes_a_bool_without_a_warning(given):
    from foehn.api import _stack_flag

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _stack_flag(given) is given


@pytest.mark.parametrize(("given", "expected"), [("auto", True), ("time", True), (None, False)])
def test_stack_still_takes_the_v0_4_values_with_a_warning(tmp_path, given, expected):
    """v0.4.0 typed stack as ``str | None`` defaulting to None, so all three were valid calls."""
    with (
        patch("foehn.api.registry.write_zarr") as write,
        pytest.warns(DeprecationWarning, match=f"use stack={expected}") as caught,
    ):
        foehn.to_zarr("radar_precip", match="cpc26130", data_dir=tmp_path, stack=given)

    assert write.call_args.kwargs["stack"] is expected
    assert caught[0].filename == __file__  # it names the caller's line, not foehn's


def test_a_network_failure_can_be_caught_from_the_top_level_package():
    from foehn.fetch import FetchError

    assert foehn.FetchError is FetchError
    assert "FetchError" in foehn.__all__


@pytest.mark.parametrize("given", ["bogus", "", 3])
def test_stack_rejects_a_value_that_means_nothing(given):
    """v0.4.0 raised ValueError on an unknown token.

    Narrowing the parameter to a bool made every other string truthy instead, so
    ``stack="bogus"`` quietly cubed rather than complaining.
    """
    from foehn.api import _stack_flag

    with pytest.raises(ValueError, match="not a valid value"):
        _stack_flag(given)
