"""Every kind of Dataset through every public operation, and one answer from each stage.

The other modules test a stage at a time, on data of their own. These hold the
stages to one another: what a kind supports, and that a table is the same table
whether it was loaded, converted to Parquet or handed to Delta.
"""

from __future__ import annotations

from functools import partial
from unittest.mock import MagicMock

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import foehn
from foehn.collections import COLLECTIONS, KIND_OF, DatasetKind
from foehn.workspace import Workspace
from scripts import ingest_delta
from tests.published import HOST, in_order, publish

requires = pytest.mark.requires

# What reads each kind, and what a caller is told who asks for the other.
_LOAD, _OPEN, _CONVERT = "foehn.load()", "foehn.open_dataset()", "foehn.to_parquet()"

_READ_WITH = {
    "smn": _LOAD,
    "climate_scenarios": _LOAD,
    "climate_scenarios_indoor": _LOAD,
    "forecast_local": _LOAD,
    "climate_normals": _CONVERT,
    "surface_derived_grid": _OPEN,
    "forecast_icon_ch1": _OPEN,
    "radar_precip": _OPEN,
}

_NEEDS = {
    "surface_derived_grid": requires("xarray", "h5netcdf", "zarr"),
    "forecast_icon_ch1": requires("xarray", "cfgrib", "eccodes", "zarr"),
    "radar_precip": requires("xarray", "h5py", "pyproj", "zarr"),
}

_TABULAR = [dataset for dataset, reader in _READ_WITH.items() if reader == _LOAD]


def test_every_kind_is_covered_here():
    assert {KIND_OF[dataset] for dataset in _READ_WITH} == set(DatasetKind)
    assert len(_READ_WITH) == len(DatasetKind)


@pytest.mark.parametrize("dataset", [pytest.param(name, marks=_NEEDS.get(name, ())) for name in _READ_WITH])
def test_each_operation_works_or_names_the_one_that_does(fetcher, tmp_path, dataset):
    match = publish(fetcher, dataset, tmp_path / "published")
    reader = _READ_WITH[dataset]
    data = tmp_path / "data"
    workspace = Workspace.resolve(data)

    first = foehn.download(dataset, data_dir=data)
    assert first.complete
    assert first.downloaded > 0
    again = foehn.download(dataset, data_dir=data)
    assert again.complete
    assert again.downloaded == 0

    # A grid has no Parquet form, and converting one is a no-op rather than an error.
    foehn.to_parquet(dataset, data_dir=data)
    assert bool(list(workspace.parquet().rglob("*.parquet"))) is (reader != _OPEN)

    if reader == _LOAD:
        assert foehn.load(dataset).height > 0
    else:
        with pytest.raises(ValueError, match=dataset) as refused:
            foehn.load(dataset)
        assert reader in str(refused.value)

    if reader == _OPEN:
        assert foehn.open_dataset(dataset, match=match, data_dir=data).data_vars
        assert foehn.to_zarr(dataset, match=match, data_dir=data).is_dir()
    else:
        for grid_only in (foehn.open_dataset, foehn.to_zarr):
            with pytest.raises(ValueError, match=dataset) as refused:
                grid_only(dataset, data_dir=data)
            assert reader in str(refused.value)


_ROW = "BER;01.01.2026 00:00;{}\n"
_COLUMN = "station_abbr;reference_timestamp;{}\n"

# Where the paths could part ways: what a first look at a file does not show.
_ODD = {
    "decimals late in a file": (
        "smn",
        {"ogd-smn_ber_d_recent.csv": _COLUMN.format("new") + _ROW.format(1) * 10_100 + _ROW.format(1.5)},
    ),
    "text late in a file": (
        "smn",
        {"ogd-smn_ber_d_recent.csv": _COLUMN.format("new") + _ROW.format(1) * 150 + _ROW.format("n/a")},
    ),
    "a date without a time": (
        "smn",
        {"ogd-smn_ber_d_recent.csv": _COLUMN.format("tre200d0") + "BER;2026-01-01;1\nBER;2026-01-02;2\n"},
    ),
    "Windows-1252": (
        "climate_scenarios",
        {
            "ogd-climate-scenarios-ch2025_abe_pr_gwl1.5.csv": (
                "TITLE;Höhe\nDATE;Zürich\n0001-01-01;1.5\n0001-01-02;2\n".encode("cp1252")
            )
        },
    ),
}


@pytest.mark.parametrize(
    ("dataset", "tables"),
    [pytest.param(name, None, id=name) for name in _TABULAR]
    + [pytest.param(*case, id=name) for name, case in _ODD.items()],
)
def test_load_parquet_and_delta_hold_the_same_table(fetcher, tmp_path, monkeypatch, dataset, tables):
    """Same rows, same columns, same types, from one publication.

    Delta is held to it at the frame handed to Spark; test_ingest_delta_spark
    reads the table back out of a real one.
    """
    publish(fetcher, dataset, tmp_path / "published", tables=tables)
    handed_over = {}
    monkeypatch.setattr(
        ingest_delta, "_write_to_delta", lambda _spark, df, table, **_: handed_over.setdefault(table, df)
    )

    loaded = foehn.load(dataset)
    foehn.download(dataset, data_dir=tmp_path)
    foehn.to_parquet(dataset, data_dir=tmp_path)
    (parquet,) = Workspace(tmp_path).parquet(dataset).glob("*.parquet")
    ingest_delta._ingest_collection(MagicMock(), dataset, Workspace(tmp_path).bronze(dataset), "c", "s")

    assert loaded.height > 1
    assert_frame_equal(in_order(pl.read_parquet(parquet)), in_order(loaded))
    assert_frame_equal(in_order(handed_over[f"c.s.`{parquet.stem}`"]), in_order(loaded))


@pytest.mark.parametrize(
    ("dataset", "cube"),
    [
        pytest.param(name, cube, marks=_NEEDS[name], id=f"{name}{'-cube' if cube else ''}")
        for name, cube in [
            ("surface_derived_grid", False),
            ("forecast_icon_ch1", False),
            ("forecast_icon_ch1", True),
            ("radar_precip", False),
            ("radar_precip", True),
        ]
    ],
)
def test_the_error_for_a_damaged_grid_file_names_the_one_to_delete(fetcher, tmp_path, dataset, cube):
    """It named the read snapshot's copy, or nothing, so deleting what it named did not help."""
    match = publish(fetcher, dataset, tmp_path / "published")
    (whole,) = (tmp_path / "published").iterdir()
    url = f"{HOST}/{COLLECTIONS[dataset]}/{whole.name}"
    fetcher.add_body(url, whole.read_bytes()[: whole.stat().st_size * 2 // 3])
    in_bronze = Workspace(tmp_path).bronze(dataset) / whole.name

    read = partial(foehn.to_zarr, stack=True) if cube else foehn.open_dataset
    with pytest.raises(OSError, match="delete it and try again") as refused:
        read(dataset, match=match, data_dir=tmp_path)
    assert str(in_bronze) in str(refused.value)
    assert ".foehn-snapshot-" not in str(refused.value)

    fetcher.add_body(url, whole.read_bytes())
    in_bronze.unlink()
    assert foehn.open_dataset(dataset, match=match, data_dir=tmp_path).data_vars
