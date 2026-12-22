"""Tests for the gridded read path (foehn.open_dataset)."""

import contextlib
import json
import os
import time
import warnings
from unittest.mock import patch

import pytest
from conftest import write_grib2_members, write_odim_composite

import foehn
from foehn import grids
from foehn.api import open_dataset, to_zarr
from foehn.collections import COLLECTIONS
from foehn.workspace import Workspace
from tests.fakes import InMemoryFetcher, stac_item

requires = pytest.mark.requires


def _items_for(*filenames):
    """STAC items whose .nc asset hrefs map to the given (already cached) filenames.

    Wired into a fetcher so an unfiltered open finds everything it expects
    already on disk and performs no download.
    """
    return [{"assets": {"d": {"href": f"https://data.geo.admin.ch/x/{name}"}}} for name in filenames]


def _fake(items=None, *, body=b"x"):
    """A fetcher listing *items*, serving *body* for every asset."""
    fake = InMemoryFetcher()
    fake.any_items = items if items is not None else []
    fake.default_body = body
    return fake


def test_open_dataset_is_exported():
    assert callable(foehn.open_dataset)


def test_to_zarr_is_exported():
    assert callable(foehn.to_zarr)


def test_open_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        open_dataset("nonexistent")


def test_open_csv_dataset_raises():
    """Tabular collections should redirect callers to load()."""
    with pytest.raises(ValueError, match="tabular"):
        open_dataset("smn")


def test_open_grib2_without_match_raises():
    """GRIB2 collections are huge multi-file sets — open_dataset requires match=."""
    with pytest.raises(ValueError, match="match="):
        open_dataset("forecast_icon_ch1")


@requires("h5py", "pyproj")
def test_open_radar_without_match_raises():
    """Radar is per-5-min single-file — open_dataset requires a narrowing match."""
    with pytest.raises(ValueError, match="match="):
        open_dataset("radar_precip")


@requires("xarray", "h5netcdf")
def test_open_dataset_reads_local_netcdf(fetcher, tmp_path):
    """End-to-end: open a real NetCDF from the local cache and select a variable."""
    fetcher.any_items = _items_for("grid.nc")
    import numpy as np
    import xarray as xr

    ds = xr.Dataset(
        {
            "tas": (("y", "x"), np.arange(6, dtype="float32").reshape(2, 3)),
            "pr": (("y", "x"), np.ones((2, 3), dtype="float32")),
        },
        coords={"y": [0, 1], "x": [0, 1, 2]},
    )
    out_dir = tmp_path / "bronze" / "surface_derived_grid"
    out_dir.mkdir(parents=True)
    ds.to_netcdf(out_dir / "grid.nc", engine="h5netcdf")

    opened = open_dataset("surface_derived_grid", data_dir=tmp_path)
    assert "tas" in opened.data_vars
    assert "pr" in opened.data_vars

    only_tas = open_dataset("surface_derived_grid", data_dir=tmp_path, variables="tas")
    assert "tas" in only_tas.data_vars
    assert "pr" not in only_tas.data_vars


def _write_nc(path, xr, np, var="tas"):
    ds = xr.Dataset(
        {var: (("y", "x"), np.arange(6, dtype="float32").reshape(2, 3))},
        coords={"y": [0, 1], "x": [0, 1, 2]},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, engine="h5netcdf")


def _write_grib2(path, shortname="2t", step=0, datatime=0):
    """Write a tiny 2x3 regular lat/lon GRIB2 message via eccodes (offline fixture).

    ``step`` (lead time, hours) and ``datatime`` (reference HHMM) let a set of
    files differ along the forecast axes so they can be combined into a cube.
    """
    import eccodes
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    eccodes.codes_set(gid, "Ni", 3)
    eccodes.codes_set(gid, "Nj", 2)
    eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 47.0)
    eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 7.0)
    eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", 46.0)
    eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", 9.0)
    eccodes.codes_set(gid, "iDirectionIncrementInDegrees", 1.0)
    eccodes.codes_set(gid, "jDirectionIncrementInDegrees", 1.0)
    eccodes.codes_set(gid, "shortName", shortname)
    eccodes.codes_set(gid, "dataTime", datatime)
    eccodes.codes_set(gid, "endStep", step)
    eccodes.codes_set_values(gid, np.arange(6, dtype=float))
    with open(path, "wb") as f:
        eccodes.codes_write(gid, f)
    eccodes.codes_release(gid)


@requires("xarray", "cfgrib", "eccodes")
def test_open_dataset_reads_grib2(fetcher, tmp_path):
    """End-to-end: read a real GRIB2 file from the cache via cfgrib (match required)."""
    fetcher.any_items = _items_for("icon-ch1-eps-202605231500-0-t_2m-ctrl.grib2")

    base = tmp_path / "bronze" / "forecast_icon_ch1"
    _write_grib2(base / "icon-ch1-eps-202605231500-0-t_2m-ctrl.grib2")

    # listing confirms the match is unique; the cached file is reused (no .idx sidecar).
    ds = open_dataset("forecast_icon_ch1", data_dir=tmp_path, match="202605231500-0-t_2m-ctrl")
    assert "t2m" in ds.data_vars
    assert ds["t2m"].shape == (2, 3)
    assert not list(base.glob("*.idx"))


@requires("cfgrib")
def test_open_grib2_overbroad_match_refused_before_download(fetcher, tmp_path):
    """A GRIB2 match resolving to >1 file is refused up front, with no download."""
    items = [
        {"assets": {"a": {"href": "https://data.geo.admin.ch/x/icon-ch1-eps-202605231500-0-t_2m-ctrl.grib2"}}},
        {"assets": {"b": {"href": "https://data.geo.admin.ch/x/icon-ch1-eps-202605231500-1-t_2m-ctrl.grib2"}}},
    ]
    fetcher.any_items = items
    with pytest.raises(ValueError, match="one file at a time"):
        open_dataset("forecast_icon_ch1", data_dir=tmp_path, match="t_2m-ctrl")
    assert fetcher.streams == []


@requires("xarray", "cfgrib", "eccodes", "zarr")
def test_to_zarr_grib2_writes_store(fetcher, tmp_path):
    """to_zarr works for GRIB2 and encodes the (required) match in the store name."""
    fetcher.any_items = _items_for("icon-ch1-eps-202605231500-0-t_2m-ctrl.grib2")
    import xarray as xr

    base = tmp_path / "bronze" / "forecast_icon_ch1"
    _write_grib2(base / "icon-ch1-eps-202605231500-0-t_2m-ctrl.grib2")

    store = to_zarr("forecast_icon_ch1", data_dir=tmp_path, match="t_2m-ctrl")
    assert store == Workspace(tmp_path).zarr("forecast_icon_ch1", "t_2m-ctrl")
    assert store.exists()
    assert "t2m" in xr.open_zarr(store).data_vars


@requires("xarray", "cfgrib", "eccodes", "zarr")
def test_to_zarr_grib2_hypercube(fetcher, tmp_path):
    """stack= promotes the varying forecast axes (time, step) into one cube."""
    fetcher.any_items = _items_for(
        "icon-ch1-eps-202605230000-0-t_2m-ctrl.grib2",
        "icon-ch1-eps-202605230000-6-t_2m-ctrl.grib2",
        "icon-ch1-eps-202605230600-0-t_2m-ctrl.grib2",
        "icon-ch1-eps-202605230600-6-t_2m-ctrl.grib2",
    )
    import xarray as xr

    base = tmp_path / "bronze" / "forecast_icon_ch1"
    for dt in (0, 600):
        for st in (0, 6):
            _write_grib2(base / f"icon-ch1-eps-20260523{dt:04d}-{st}-t_2m-ctrl.grib2", step=st, datatime=dt)

    store = to_zarr("forecast_icon_ch1", data_dir=tmp_path, match="t_2m-ctrl", stack=True)
    cube = xr.open_zarr(store)
    assert "time" in cube.dims
    assert "step" in cube.dims
    assert cube.sizes["time"] == 2
    assert cube.sizes["step"] == 2
    assert cube["t2m"].dims[-2:] == ("latitude", "longitude")  # spatial dims preserved


@requires("cfgrib")
def test_to_zarr_grib2_stack_requires_match(tmp_path):
    """A GRIB2 cube needs a match to scope it."""
    with pytest.raises(ValueError, match="needs match="):
        to_zarr("forecast_icon_ch1", data_dir=tmp_path, stack=True)


@requires("xarray", "h5netcdf", "zarr")
def test_to_zarr_netcdf_stack_writes_combined(fetcher, tmp_path):
    """NetCDF has no cube builder, so stack= writes the already-combined match."""
    fetcher.any_items = _items_for("g.rain.nc", "g.anom.nc")
    import numpy as np
    import xarray as xr

    base = tmp_path / "bronze" / "surface_derived_grid"
    _write_nc(base / "g.rain.nc", xr, np, var="rain")
    _write_nc(base / "g.anom.nc", xr, np, var="anom")

    store = to_zarr("surface_derived_grid", data_dir=tmp_path, match="g.", stack=True)
    ds = xr.open_zarr(store)
    assert "rain" in ds.data_vars
    assert "anom" in ds.data_vars  # both files combined into one store


@requires("xarray", "h5py", "pyproj")
def test_open_dataset_reads_radar(fetcher, tmp_path):
    """End-to-end: read an ODIM COMP composite — scaling, masking, LV95 coords."""
    fetcher.any_items = _items_for("cpc2613000000_00060.001.h5")
    import numpy as np

    base = tmp_path / "bronze" / "radar_precip"
    write_odim_composite(base / "cpc2613000000_00060.001.h5")

    ds = open_dataset("radar_precip", data_dir=tmp_path, match="cpc2613000000")
    assert "acrr" in ds.data_vars
    assert ds["acrr"].dims == ("y", "x")
    assert dict(ds.sizes) == {"y": 2, "x": 3}

    a = ds["acrr"].values
    assert np.isnan(a[0, 2])  # nodata -> NaN
    assert a[1, 0] == 0.0  # undetect -> 0
    assert a[0, 1] == 1.5  # scaled value (gain=1, offset=0)

    # Swiss LV95 cell-centre coords, 1 km spacing, north-to-south rows.
    assert float(ds.x[1] - ds.x[0]) == 1000.0
    assert float(ds.y[1] - ds.y[0]) == -1000.0
    assert 2_250_000 < float(ds.x[0]) < 2_300_000
    assert "time" in ds.coords


@requires("xarray", "h5py", "pyproj", "zarr")
def test_to_zarr_radar_writes_store(fetcher, tmp_path):
    """to_zarr works for radar and encodes the (required) match in the store name."""
    fetcher.any_items = _items_for("cpc2613000000_00060.001.h5")
    import xarray as xr

    base = tmp_path / "bronze" / "radar_precip"
    write_odim_composite(base / "cpc2613000000_00060.001.h5")

    store = to_zarr("radar_precip", data_dir=tmp_path, match="cpc2613000000")
    assert store == Workspace(tmp_path).zarr("radar_precip", "cpc2613000000")
    assert store.exists()
    assert "acrr" in xr.open_zarr(store).data_vars


@requires("xarray", "h5py", "pyproj", "zarr")
def test_to_zarr_radar_stacked_time_cube(fetcher, tmp_path):
    """stack= assembles radar timesteps into one (time, y, x) cube."""
    fetcher.any_items = _items_for("cpc26130000000.h5", "cpc26130000500.h5", "cpc26130001000.h5")
    import numpy as np
    import xarray as xr

    base = tmp_path / "bronze" / "radar_precip"
    write_odim_composite(base / "cpc26130000000.h5", time="000000")
    write_odim_composite(base / "cpc26130000500.h5", time="000500")
    write_odim_composite(base / "cpc26130001000.h5", time="001000")

    store = to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", stack=True)
    ds = xr.open_zarr(store)
    assert ds["acrr"].dims == ("time", "y", "x")
    assert dict(ds.sizes) == {"time": 3, "y": 2, "x": 3}
    # Time axis must be correct + strictly increasing (the append-encoding trap).
    times = ds.time.values
    assert (np.diff(times).astype("int64") > 0).all()
    assert str(times[0])[:16] == "2026-05-10T00:00"
    assert str(times[1])[:16] == "2026-05-10T00:05"


@requires("xarray", "h5py", "pyproj", "zarr")
def test_to_zarr_radar_appends_new_timesteps_in_place(fetcher, tmp_path):
    """A later radar batch extends time instead of rewriting or copying the store."""
    import xarray as xr

    base = tmp_path / "bronze" / "radar_precip"
    first = "cpc26130000000.h5"
    second = "cpc26130000500.h5"
    write_odim_composite(base / first, time="000000")
    fetcher.any_items = _items_for(first)
    store = to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", stack=True)

    write_odim_composite(base / second, time="000500")
    fetcher.any_items = _items_for(second)
    to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", stack=True, mode="a")

    appended = xr.open_zarr(store)
    assert appended.sizes["time"] == 2
    assert str(appended.time.values[1])[:16] == "2026-05-10T00:05"


@requires("xarray", "h5py", "pyproj", "zarr")
def test_to_zarr_radar_append_does_not_restack_timesteps_already_stored(fetcher, tmp_path):
    """The listing an append sees is cumulative, not just what is new.

    ``match`` scopes the STAC listing, and the listing returns everything
    published under that match — so the second call sees the first timestep
    again. Appending the whole set wrote it twice: [00:00] then [00:00, 00:05]
    produced a cube reading [00:00, 00:00, 00:05]. The sibling test above feeds
    back only the new file, which is the one listing shape that hides this.
    """
    import numpy as np
    import xarray as xr

    base = tmp_path / "bronze" / "radar_precip"
    first = "cpc26130000000.h5"
    second = "cpc26130000500.h5"

    write_odim_composite(base / first, time="000000")
    fetcher.any_items = _items_for(first)
    store = to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", stack=True)

    write_odim_composite(base / second, time="000500")
    # What upstream actually returns for this match the second time round.
    fetcher.any_items = _items_for(first, second)
    to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", stack=True, mode="a")

    appended = xr.open_zarr(store)
    assert appended.sizes["time"] == 2
    times = appended.time.values
    assert len(set(times.tolist())) == 2
    assert (np.diff(times).astype("int64") > 0).all()
    assert str(times[0])[:16] == "2026-05-10T00:00"
    assert str(times[1])[:16] == "2026-05-10T00:05"


@requires("xarray", "h5py", "pyproj", "zarr")
def test_to_zarr_radar_append_creates_the_store_when_none_exists(fetcher, tmp_path):
    """mode="a" against a fresh workspace has nothing to extend, so it creates."""
    import xarray as xr

    base = tmp_path / "bronze" / "radar_precip"
    write_odim_composite(base / "cpc26130000000.h5", time="000000")
    fetcher.any_items = _items_for("cpc26130000000.h5")

    store = to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", stack=True, mode="a")

    assert xr.open_zarr(store).sizes["time"] == 1


@requires("h5py", "pyproj")
def test_to_zarr_stack_requires_match(tmp_path):
    """A radar cube needs a match to scope the time range."""
    with pytest.raises(ValueError, match="needs match="):
        to_zarr("radar_precip", data_dir=tmp_path, stack=True)


@requires("xarray", "h5netcdf")
def test_open_dataset_match_selects_subset(fetcher, tmp_path):
    """match should restrict a multi-file collection to the matching files."""
    fetcher.any_items = _items_for("grid.rhiresd_ch01h.nc", "grid.ranomm9120_ch01r.nc")
    import numpy as np
    import xarray as xr

    base = tmp_path / "bronze" / "surface_derived_grid"
    _write_nc(base / "grid.rhiresd_ch01h.nc", xr, np, var="rain")
    _write_nc(base / "grid.ranomm9120_ch01r.nc", xr, np, var="anom")

    ds = open_dataset("surface_derived_grid", data_dir=tmp_path, match="rhiresd")
    assert "rain" in ds.data_vars
    assert "anom" not in ds.data_vars


@requires("xarray", "h5netcdf")
def test_open_netcdf_combines_multiple_files_without_dask(tmp_path):
    """Multiple files combine via combine_by_coords — no dask chunk manager required."""
    import numpy as np
    import xarray as xr

    from foehn.grids import open_netcdf

    a = tmp_path / "a.nc"
    b = tmp_path / "b.nc"
    xr.Dataset({"t": (("x",), np.array([1.0, 2.0], "float32"))}, coords={"x": [0, 1]}).to_netcdf(a, engine="h5netcdf")
    xr.Dataset({"t": (("x",), np.array([3.0, 4.0], "float32"))}, coords={"x": [2, 3]}).to_netcdf(b, engine="h5netcdf")

    ds = open_netcdf([a, b], dataset="surface_derived_grid")
    assert ds["t"].shape == (4,)
    assert list(ds["x"].values) == [0, 1, 2, 3]


def _two_netcdf_files(tmp_path):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")
    import numpy as np

    files = [tmp_path / "a.nc", tmp_path / "b.nc"]
    for path, values, coords in zip(files, ([1.0, 2.0], [3.0, 4.0]), ([0, 1], [2, 3]), strict=True):
        xr.Dataset({"t": (("x",), np.array(values))}, coords={"x": coords}).to_netcdf(path, engine="h5netcdf")
    return files


def test_combining_without_dask_warns_when_it_reads_a_lot_into_memory(tmp_path, monkeypatch):
    """Without dask the combine reads every value as it builds the Dataset: 382 MB for four 67 MB files."""
    files = _two_netcdf_files(tmp_path)
    monkeypatch.setattr(grids, "_dask_available", lambda: False)
    monkeypatch.setattr(grids, "_IN_MEMORY_COMBINE_WARN_BYTES", 0)

    with pytest.warns(UserWarning, match="into memory"):
        grids.open_netcdf(files, dataset="surface_derived_grid")


@requires("dask")
def test_combining_with_dask_stays_lazy(tmp_path):
    files = _two_netcdf_files(tmp_path)

    ds = grids.open_netcdf(files, dataset="surface_derived_grid")

    assert not ds["t"].variable._in_memory
    assert list(ds["t"].values) == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("lazy", [True, False])
@requires("xarray")
def test_the_files_behind_a_combined_dataset_are_released(monkeypatch, lazy):
    """Lazily combined, the result is new and needs a closer for every file it reads from.

    Combined without dask, every value is already in memory, so the files are
    released at once rather than held, locks and all, until the result is closed.
    """
    from types import SimpleNamespace

    import xarray as xr

    closed = []

    def open_one(source, **_):
        ds = xr.Dataset({"t": ("x", [1.0])}, coords={"x": [int(source)]})
        ds.set_close(lambda: closed.append(source))
        return ds

    monkeypatch.setattr(grids, "_dask_available", lambda: lazy)
    stub = SimpleNamespace(open_dataset=open_one, combine_by_coords=xr.combine_by_coords)

    combined = grids._open_grid(stub, ["0", "1"], engine=None)
    if lazy:
        assert closed == []
        combined.close()

    assert closed == ["0", "1"]


@requires("xarray")
def test_selecting_variables_keeps_the_closer():
    """A selection is a new Dataset: closing it, or leaving a ``with`` block, kept the file open."""
    import xarray as xr

    closed = []
    ds = xr.Dataset({"a": ("x", [1.0]), "b": ("x", [2.0])})
    ds.set_close(lambda: closed.append(True))

    with grids.select_variables(ds, "a"):
        pass

    assert closed == [True]


@requires("xarray")
def test_selecting_an_implicit_dimension_returns_its_coordinates():
    import xarray as xr

    ds = xr.Dataset({"rain": ("cell", [3.0, 5.0])})

    with grids.select_variables(ds, "cell") as selected:
        assert selected["cell"].values.tolist() == [0, 1]


@requires("xarray", "h5netcdf")
def test_open_netcdf_combines_despite_conflicting_global_attrs(tmp_path):
    """Differing global attrs (history/source) must not block an otherwise-clean combine."""
    import numpy as np
    import xarray as xr

    from foehn.grids import open_netcdf

    a = tmp_path / "a.nc"
    b = tmp_path / "b.nc"
    xr.Dataset(
        {"t": (("x",), np.array([1.0, 2.0], "float32"))},
        coords={"x": [0, 1]},
        attrs={"title": "rhiresd", "history": "made monday", "source": "A"},
    ).to_netcdf(a, engine="h5netcdf")
    xr.Dataset(
        {"t": (("x",), np.array([3.0, 4.0], "float32"))},
        coords={"x": [2, 3]},
        attrs={"title": "rhiresd", "history": "made tuesday", "source": "B"},
    ).to_netcdf(b, engine="h5netcdf")

    ds = open_netcdf([a, b], dataset="surface_derived_grid")
    assert ds["t"].shape == (4,)
    # Shared attrs survive; conflicting ones are dropped rather than raising.
    assert ds.attrs.get("title") == "rhiresd"
    assert "history" not in ds.attrs
    assert "source" not in ds.attrs


@requires("xarray", "h5netcdf", "zarr")
def test_to_zarr_writes_store(fetcher, tmp_path):
    """to_zarr should write a readable Zarr store under data_dir/zarr/."""
    fetcher.any_items = _items_for("grid.nc")
    import numpy as np
    import xarray as xr

    _write_nc(tmp_path / "bronze" / "surface_derived_grid" / "grid.nc", xr, np)

    store = to_zarr("surface_derived_grid", data_dir=tmp_path)
    assert store == tmp_path / "zarr" / "surface_derived_grid.zarr"
    assert store.exists()

    roundtrip = xr.open_zarr(store)
    assert "tas" in roundtrip.data_vars
    assert roundtrip["tas"].shape == (2, 3)


@requires("xarray", "h5netcdf", "zarr")
def test_to_zarr_match_yields_distinct_stores(fetcher, tmp_path):
    """Different match= filters must write to distinct stores, not clobber each other."""
    fetcher.any_items = _items_for("g.rhiresd.nc", "g.tabsd.nc")
    import numpy as np
    import xarray as xr

    base = tmp_path / "bronze" / "surface_derived_grid"
    _write_nc(base / "g.rhiresd.nc", xr, np, var="rain")
    _write_nc(base / "g.tabsd.nc", xr, np, var="temp")

    s1 = to_zarr("surface_derived_grid", data_dir=tmp_path, match="rhiresd")
    s2 = to_zarr("surface_derived_grid", data_dir=tmp_path, match="tabsd")

    assert s1 == Workspace(tmp_path).zarr("surface_derived_grid", "rhiresd")
    assert s2 == Workspace(tmp_path).zarr("surface_derived_grid", "tabsd")
    assert s1 != s2
    assert s1.exists()
    assert s2.exists()
    assert "rain" in xr.open_zarr(s1).data_vars
    assert "temp" in xr.open_zarr(s2).data_vars


@requires("xarray", "h5netcdf", "zarr")
def test_to_zarr_explicit_store_path(fetcher, tmp_path):
    """An explicit store= path overrides the derived data_dir/zarr/<name>.zarr location."""
    fetcher.any_items = _items_for("g.nc")
    import numpy as np
    import xarray as xr

    _write_nc(tmp_path / "bronze" / "surface_derived_grid" / "g.nc", xr, np)

    out = tmp_path / "custom" / "mine.zarr"
    store = to_zarr("surface_derived_grid", data_dir=tmp_path, store=out)
    assert store == out
    assert store.exists()


@requires("xarray", "h5netcdf", "zarr")
def test_to_zarr_does_not_leak_consolidated_warning(fetcher, tmp_path, recwarn):
    """to_zarr keeps consolidated metadata but must not surface zarr's out-of-spec warning."""
    fetcher.any_items = _items_for("grid.nc")
    import numpy as np
    import xarray as xr

    _write_nc(tmp_path / "bronze" / "surface_derived_grid" / "grid.nc", xr, np)

    to_zarr("surface_derived_grid", data_dir=tmp_path)

    messages = [str(w.message) for w in recwarn.list]
    assert not any("Consolidated metadata is currently not part" in m for m in messages), messages


def test_to_zarr_grib2_without_match_raises():
    """to_zarr inherits open_dataset's GRIB2 match= requirement."""
    with pytest.raises(ValueError, match="match="):
        to_zarr("forecast_icon_ch1")


@requires("xarray", "h5netcdf", "zarr")
def test_to_zarr_rechunk_without_dask_raises(fetcher, tmp_path):
    """rechunk= must raise a helpful ImportError when dask is unavailable."""
    import importlib.util

    import numpy as np
    import xarray as xr

    _write_nc(tmp_path / "bronze" / "surface_derived_grid" / "grid.nc", xr, np)

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        # Pretend dask is not installed, regardless of the test environment.
        return None if name == "dask" else real_find_spec(name, *args, **kwargs)

    fetcher.any_items = _items_for("grid.nc")
    with (
        patch("importlib.util.find_spec", side_effect=fake_find_spec),
        pytest.raises(ImportError, match="requires dask"),
    ):
        to_zarr("surface_derived_grid", data_dir=tmp_path, rechunk={"x": 1})


@requires("xarray", "zarr")
def test_a_written_store_carries_no_noncf_time_units(tmp_path):
    """'years since ...' throws on every later ``open_zarr``, calendar included.

    Asserted through ``write_zarr`` rather than the renaming step: moving the
    units aside is something a store *has done to it*, not a call a caller makes.
    """
    import numpy as np
    import xarray as xr

    from foehn.grids import write_zarr

    ds = xr.Dataset(
        {"v": (("time",), np.array([1.0]))},
        coords={"time": ("time", np.array([0.0]), {"units": "years since 1991-01-01", "calendar": "standard"})},
    )
    store = tmp_path / "noncf.zarr"
    write_zarr(ds, store)

    written = xr.open_zarr(store)
    assert "units" not in written["time"].attrs
    assert "calendar" not in written["time"].attrs
    assert written["time"].attrs["units_noncf"] == "years since 1991-01-01"
    assert written["time"].attrs["calendar_noncf"] == "standard"


@requires("xarray", "zarr")
def test_a_written_store_keeps_valid_cf_time_units(tmp_path):
    """Well-formed CF units must survive, decoded, rather than being moved aside too."""
    import numpy as np
    import xarray as xr

    from foehn.grids import write_zarr

    ds = xr.Dataset(
        {"v": (("time",), np.array([1.0]))},
        coords={"time": ("time", np.array([0.0]), {"units": "days since 2000-01-01"})},
    )
    store = tmp_path / "cf.zarr"
    write_zarr(ds, store)

    written = xr.open_zarr(store)
    assert "units_noncf" not in written["time"].attrs
    assert written["time"].values[0] == np.datetime64("2000-01-01")


def test_append_writes_in_place_without_copying_the_existing_store(tmp_path):
    from foehn import grids

    store = tmp_path / "existing.zarr"
    store.mkdir()
    (store / "existing").write_text("keep")
    dataset = object()

    with (
        patch.object(grids, "_write_zarr") as implementation,
        patch("foehn.atomicwrite.shutil.copytree", side_effect=AssertionError("copied whole store")),
    ):
        grids.write_zarr(dataset, store, mode="a")

    implementation.assert_called_once_with(dataset, store, "a", rechunk=None, append_dim=None)


@requires("xarray")
def test_grid_reader_append_targets_the_existing_store(fetcher, tmp_path):
    import xarray as xr

    from foehn import grids, registry
    from foehn.workspace import Workspace

    store = tmp_path / "existing.zarr"
    store.mkdir()
    dataset = xr.Dataset()
    reader = registry.spec("surface_derived_grid").grid
    assert reader is not None

    with (
        patch.object(grids.GridReader, "open_dataset", return_value=dataset),
        patch.object(grids, "_write_zarr") as implementation,
        patch("foehn.atomicwrite.shutil.copytree", side_effect=AssertionError("copied whole store")),
    ):
        reader.write_store(
            "surface_derived_grid",
            store,
            match=None,
            variables=None,
            rechunk=None,
            mode="a",
            stack=False,
            workspace=Workspace(tmp_path),
            fetcher=fetcher,
        )

    implementation.assert_called_once_with(dataset, store, "a", rechunk=None, append_dim=None)


@requires("xarray", "zarr")
def test_to_zarr_with_noncf_time_reopens_cleanly(fetcher, tmp_path):
    """End-to-end: a NetCDF with non-CF time units must produce a re-openable store."""
    fetcher.any_items = _items_for("normals_yearly.nc")
    import numpy as np
    import xarray as xr

    ds = xr.Dataset(
        {"TnormY": (("time", "y", "x"), np.ones((1, 2, 3), dtype="float32"))},
        coords={
            "time": ("time", np.array([0.0]), {"units": "years since 1991-01-01", "calendar": "standard"}),
            "y": [0, 1],
            "x": [0, 1, 2],
        },
    )
    out_dir = tmp_path / "bronze" / "climate_normals_grid"
    out_dir.mkdir(parents=True)
    # h5netcdf preserves the non-CF units without netCDF4's deprecated NumPy
    # shape assignment during synthetic fixture creation.
    ds.to_netcdf(out_dir / "normals_yearly.nc", engine="h5netcdf")

    store = to_zarr("climate_normals_grid", data_dir=tmp_path)
    roundtrip = xr.open_zarr(store)  # default CF decode must not throw
    assert "TnormY" in roundtrip.data_vars


# --- What a cube builder refuses ---


@requires("xarray", "cfgrib", "eccodes")
def test_grib2_cube_refuses_a_match_whose_files_do_not_differ(fetcher, tmp_path):
    """Two identical fields have no axis to promote — there is no cube to build."""
    fetcher.any_items = _items_for(
        "icon-ch1-eps-202605230000-0-t_2m-ctrl.grib2",
        "icon-ch1-eps-202605230000-0-t_2m-ctrl-copy.grib2",
    )
    base = tmp_path / "bronze" / "forecast_icon_ch1"
    for name in ("icon-ch1-eps-202605230000-0-t_2m-ctrl", "icon-ch1-eps-202605230000-0-t_2m-ctrl-copy"):
        _write_grib2(base / f"{name}.grib2", step=0, datatime=0)

    with pytest.raises(ValueError, match="nothing to assemble into a cube"):
        to_zarr("forecast_icon_ch1", data_dir=tmp_path, match="t_2m-ctrl", stack=True)


@pytest.mark.parametrize("builds", [True, False], ids=["written", "refused"])
@requires("xarray", "cfgrib", "eccodes", "zarr")
def test_a_grib2_cube_closes_every_file_it_opened(fetcher, tmp_path, monkeypatch, builds):
    """Up to 1000 files per cube: each one held open until GC can exhaust descriptors."""
    import xarray as xr

    names = (
        ["icon-ch1-eps-202605230000-0-t_2m-ctrl", "icon-ch1-eps-202605230000-6-t_2m-ctrl"]
        if builds
        else ["icon-ch1-eps-202605230000-0-t_2m-ctrl", "icon-ch1-eps-202605230000-0-t_2m-ctrl-copy"]
    )
    fetcher.any_items = _items_for(*(f"{name}.grib2" for name in names))
    base = tmp_path / "bronze" / "forecast_icon_ch1"
    for name in names:
        _write_grib2(base / f"{name}.grib2", step=6 if name.endswith("-6-t_2m-ctrl") else 0)

    opened, closed = [], []
    real_open, real_close = xr.open_dataset, xr.Dataset.close

    def tracking_open(*args, **kwargs):
        ds = real_open(*args, **kwargs)
        opened.append(ds)
        return ds

    def tracking_close(self):
        closed.append(self)
        return real_close(self)

    monkeypatch.setattr(xr, "open_dataset", tracking_open)
    monkeypatch.setattr(xr.Dataset, "close", tracking_close)

    if builds:
        to_zarr("forecast_icon_ch1", data_dir=tmp_path, match="t_2m-ctrl", stack=True)
    else:
        with pytest.raises(ValueError, match="nothing to assemble"):
            to_zarr("forecast_icon_ch1", data_dir=tmp_path, match="t_2m-ctrl", stack=True)

    assert len(opened) == 2
    assert all(any(ds is shut for shut in closed) for ds in opened)


def test_refused_to_zarr_leaves_no_directory_behind(tmp_path):
    with pytest.raises(ValueError, match="Unknown dataset"):
        to_zarr("bogus", data_dir=tmp_path / "ws")
    with pytest.raises(ValueError, match="tabular"):
        to_zarr("smn", data_dir=tmp_path / "ws")

    assert not (tmp_path / "ws").exists()


@requires("xarray", "h5py", "pyproj", "zarr")
def test_radar_cube_refuses_a_composite_with_no_time(fetcher, tmp_path):
    """Without a stamp there is no axis to append along, and appending anyway would misdate it."""
    fetcher.any_items = _items_for("cpc2613000000_00060.001.h5")
    base = tmp_path / "bronze" / "radar_precip"
    write_odim_composite(base / "cpc2613000000_00060.001.h5", date="", time="")
    store = Workspace(tmp_path).zarr("radar_precip", "cpc26130")
    store.mkdir(parents=True)
    (store / ".zgroup").write_text('{"zarr_format": 2}')
    (store / "complete").write_text("previous")

    with pytest.raises(ValueError, match="no time coordinate"):
        to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", stack=True)

    assert (store / "complete").read_text() == "previous"
    assert not (store / "zarr.json").exists()


@requires("xarray", "h5py", "pyproj", "zarr")
def test_radar_cube_keeps_only_the_requested_variables(fetcher, tmp_path):
    """``variables=`` is applied per timestep, before the append."""
    import xarray as xr

    fetcher.any_items = _items_for("cpc2613000000_00060.001.h5", "cpc2613000500_00060.001.h5")
    base = tmp_path / "bronze" / "radar_precip"
    write_odim_composite(base / "cpc2613000000_00060.001.h5", time="000000")
    write_odim_composite(base / "cpc2613000500_00060.001.h5", time="000500")

    store = to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", stack=True, variables="acrr")
    cube = xr.open_zarr(store)

    assert list(cube.data_vars) == ["acrr"]
    assert cube.sizes["time"] == 2


# --- What a NetCDF open refuses ---


@requires("xarray", "h5netcdf")
def test_netcdf_open_points_at_match_when_files_will_not_combine(fetcher, tmp_path):
    """A heterogeneous multi-file set is the common mistake; the error has to name the fix."""
    import numpy as np
    import xarray as xr

    fetcher.any_items = _items_for("a.nc", "b.nc")
    base = tmp_path / "bronze" / "surface_derived_grid"
    base.mkdir(parents=True)
    # Same variable, incompatible shapes on the same dim: combine_by_coords cannot merge them.
    xr.Dataset({"v": ("x", np.arange(3.0))}, coords={"x": [0, 1, 2]}).to_netcdf(base / "a.nc", engine="h5netcdf")
    xr.Dataset({"v": (("x", "y"), np.zeros((3, 2)))}, coords={"x": [0, 1, 2], "y": [0, 1]}).to_netcdf(
        base / "b.nc", engine="h5netcdf"
    )

    with pytest.raises(ValueError, match="narrow to a coherent set with match="):
        open_dataset("surface_derived_grid", data_dir=tmp_path)


# --- The optional-dependency guards ---


@pytest.mark.parametrize(
    ("require", "missing"),
    [
        ("require_netcdf", "xarray"),
        ("require_grib2", "cfgrib"),
        ("require_radar", "h5py"),
        ("require_radar", "pyproj"),
    ],
)
def test_a_missing_grid_dependency_names_the_extra(require, missing):
    """Checked before anything is fetched, so the message has to be the whole fix."""
    import builtins

    import foehn.grids as grids_mod

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == missing:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", refuse), pytest.raises(ImportError, match=r"foehn\[grids\]"):
        getattr(grids_mod, require)()


@requires("xarray")
def test_a_source_that_cannot_be_read_at_all_reports_the_original_failure(tmp_path):
    """The decode_times=False retry is for non-CF units; it must not mask an unrelated error."""
    from foehn.grids import open_netcdf

    corrupt = tmp_path / "broken.nc"
    corrupt.write_bytes(b"not a netcdf file at all")

    with pytest.raises(Exception, match=r"(?i)broken|netcdf|magic|unable"):
        open_netcdf([corrupt], dataset="surface_derived_grid")


@requires("xarray", "cfgrib", "eccodes", "zarr")
def test_a_grib2_cube_recomputes_valid_time_after_combining(fetcher, tmp_path):
    """valid_time conflicts on concat, so it is dropped before the merge and rebuilt after."""
    import xarray as xr

    from foehn.grids import cube_grib2

    base = tmp_path / "bronze" / "forecast_icon_ch1"
    files = []
    for step in (0, 6):
        path = base / f"icon-ch1-eps-202605230000-{step}-t_2m-ctrl.grib2"
        _write_grib2(path, step=step, datatime=0)
        files.append(path)

    store = tmp_path / "cube.zarr"
    with patch("foehn.grids.icon.attach_lonlat", side_effect=lambda ds, *a, **k: ds):
        cube_grib2(files, store, dataset="forecast_icon_ch1", workspace=Workspace(tmp_path), fetcher=fetcher)

    cube = xr.open_zarr(store)

    assert "step" in cube.dims
    assert (cube["valid_time"] == cube["time"] + cube["step"]).all()


@requires("xarray", "h5netcdf")
def test_an_unreadable_netcdf_file_is_reported_as_itself(tmp_path):
    """A corrupt file is not a heterogeneous set, and must not be described as one.

    Every multi-file failure used to be relabelled "this set mixes
    parameters/levels/resolutions — narrow with match=". For an unreadable file
    that diagnosis is wrong and the remedy impossible: no match narrows away a
    corrupt cache entry, and the caller is sent looking for a parameter split
    that does not exist. The underlying error names the file; that is the useful
    thing. A real one looks exactly like this — valid HDF5 magic, nothing behind
    it — which is why the fixture is not simply random bytes.
    """
    import numpy as np
    import xarray as xr

    from foehn.grids import open_netcdf

    good = tmp_path / "a_rhiresd.nc"
    corrupt = tmp_path / "b_rhiresd.nc"
    xr.Dataset({"v": ("x", np.arange(3.0))}, coords={"x": [0, 1, 2]}).to_netcdf(good, engine="h5netcdf")
    corrupt.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 512)

    with pytest.raises(OSError, match=corrupt.name) as caught:
        open_netcdf([good, corrupt], dataset="surface_derived_grid")

    assert "mixes parameters" not in str(caught.value)
    assert corrupt.name in str(caught.value)


@requires("xarray", "h5netcdf")
def test_open_netcdf_accepts_an_explicit_engine(tmp_path):
    """``engine=`` was a documented v0.4.0 keyword; removing it broke those calls."""
    import numpy as np
    import xarray as xr

    from foehn.grids import open_netcdf

    source = tmp_path / "grid.nc"
    xr.Dataset({"v": ("x", np.arange(3.0))}, coords={"x": [0, 1, 2]}).to_netcdf(source, engine="h5netcdf")

    opened = open_netcdf([source], dataset="surface_derived_grid", engine="h5netcdf")

    assert list(opened["v"].values) == [0.0, 1.0, 2.0]


def _radar_cube(tmp_path, times=("000000", "000500")):
    from foehn.grids import cube_radar

    files = []
    for stamp in times:
        path = tmp_path / f"cpc2613{stamp}.h5"
        write_odim_composite(path, time=stamp)
        files.append(path)
    store = tmp_path / "cube.zarr"
    cube_radar(files, store, mode="w")
    return store, files


@pytest.mark.parametrize("mode", ["w-", "a-", "r+"])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_non_overwriting_mode_never_truncates_the_store(tmp_path, mode):
    """Only "w" means "replace what is there".

    Coercing every mode that was not "a" into "w" turned "w-" (create, never
    clobber) and "r+" (modify, never truncate) into a silent overwrite of the
    store they were chosen to protect — "r+" reduced a two-timestep cube to one.
    """
    import xarray as xr

    from foehn.grids import cube_radar

    store, files = _radar_cube(tmp_path)
    assert xr.open_zarr(store).sizes["time"] == 2

    with contextlib.suppress(Exception):
        cube_radar(files[:1], store, mode=mode)

    # Whether the mode refused or was a no-op, the existing cube survives.
    assert xr.open_zarr(store).sizes["time"] == 2


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_restated_observation_is_rewritten_rather_than_skipped(tmp_path):
    """MeteoSwiss republishes a timestamp's values under its original name.

    CombiPrecip reanalysis replaces the original hourly file about eight days
    later, which is why the download path compares STAC ``updated`` rather than
    mere existence. De-duplicating an append on the timestamp alone undid that:
    bronze refreshed and the cube kept the superseded numbers forever.
    """
    import xarray as xr

    from foehn.grids import cube_radar

    source = tmp_path / "cpc2613000000.h5"
    write_odim_composite(source, time="000000", values=[[0.0, 1.5, 9.0], [9.0, 2.0, 3.0]])
    store = tmp_path / "cube.zarr"
    cube_radar([source], store, mode="w")
    assert float(xr.open_zarr(store).acrr.values.ravel()[1]) == 1.5

    write_odim_composite(source, time="000000", values=[[0.0, 42.0, 9.0], [9.0, 2.0, 3.0]])
    cube_radar([source], store, mode="a")

    revised = xr.open_zarr(store)
    assert float(revised.acrr.values.ravel()[1]) == 42.0
    assert revised.sizes["time"] == 1  # rewritten in place, not appended alongside


@pytest.mark.parametrize("variables", [None, "acrr", ["y", "time", "acrr"], ["x"]])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_an_unchanged_source_is_still_skipped_on_append(tmp_path, variables):
    """The common re-run: same listing, same files, nothing to do."""
    import xarray as xr

    from foehn.grids import cube_radar

    store, files = _radar_cube(tmp_path)
    with patch("foehn.odim.open_composite") as decode:
        cube_radar(files, store, mode="a", variables=variables)
    decode.assert_not_called()

    appended = xr.open_zarr(store)
    assert appended.sizes["time"] == 2
    assert len(set(appended.time.values.tolist())) == 2


@requires("xarray", "h5py", "pyproj", "zarr")
def test_unchanged_composites_still_validate_variables_against_the_source(tmp_path):
    from foehn.grids import cube_radar

    store, files = _radar_cube(tmp_path)
    with pytest.raises(ValueError, match=r"Unknown variable\(s\) \['missing'\].*acrr"):
        cube_radar(files, store, mode="a", variables=["x", "missing"])
    cube_radar(files, store, mode="a", variables="time.year")


@requires("xarray", "h5py", "pyproj", "zarr")
def test_source_fingerprints_survive_in_the_store(tmp_path):

    from foehn.grids import _CubeHistory

    store, _ = _radar_cube(tmp_path)

    assert len(_CubeHistory.read(store).sources) == 2
    assert _CubeHistory.read(tmp_path / "missing.zarr").sources == {}


@requires("xarray")
def test_grib2_honours_an_explicit_engine(tmp_path):
    """A caller who names a backend and silently gets another cannot tell."""
    import foehn.grids as grids_mod

    with (
        patch.object(grids_mod, "_open_grid") as opened,
        patch.object(grids_mod.icon, "attach_lonlat", lambda ds, *a, **k: ds),
    ):
        grids_mod.open_grib2(
            [tmp_path / "x.grib2"],
            dataset="forecast_icon_ch1",
            workspace=Workspace(tmp_path),
            fetcher=None,
            engine="cfgrib-custom",
        )

    assert opened.call_args.kwargs["engine"] == "cfgrib-custom"


def _hourly_cube(tmp_path):
    """A cube of two CombiPrecip hours at the best quality, and a poorer file for the first."""
    good = [_composite(tmp_path, f"cpc261300{hour}009_00060.001.h5", f"0{hour}0000", 42.0 + hour) for hour in range(2)]
    store = tmp_path / "cube.zarr"
    grids.cube_radar(good, store)
    return store, _composite(tmp_path, "cpc2613000001_00060.001.h5", "000000", 1.0)


def _cube_values(store):
    import xarray as xr

    with xr.open_zarr(store) as cube:
        return cube["acrr"].values[:, 0, 0].tolist()


@requires("xarray", "h5py", "pyproj", "zarr")
@pytest.mark.parametrize(
    ("name", "damaged"),
    [
        ("foehn_qualities", {"123": None}),
        ("foehn_qualities", None),
        ("foehn_sources", ["1"]),
        ("foehn_sources", {"123": 5}),
        ("foehn_series", 5),
    ],
)
def test_a_cube_with_a_damaged_record_is_refused(tmp_path, name, damaged):
    """One bad entry discarded the whole record, and the poorer file replaced the better one."""
    import zarr

    store, poorer = _hourly_cube(tmp_path)
    attrs = zarr.open_group(str(store), mode="r+").attrs
    attrs[name] = {**attrs[name], **damaged} if isinstance(damaged, dict) else damaged

    with pytest.raises(ValueError, match=rf"damaged record.*{name}"):
        grids.cube_radar([poorer], store, mode="a")
    assert _cube_values(store) == [42.0, 43.0]

    # The way out the message names, for a cube that cannot be built again.
    del attrs[name]
    grids.cube_radar([_composite(tmp_path, "cpc2613002009_00060.001.h5", "020000", 44.0)], store, mode="a")
    assert _cube_values(store) == [42.0, 43.0, 44.0]


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_record_that_cannot_be_saved_is_an_error_and_costs_no_other_timestep(tmp_path):
    """It failed in silence, after the append had already wiped what the store recorded."""
    from zarr.core.attributes import Attributes

    store, poorer = _hourly_cube(tmp_path)
    later = _composite(tmp_path, "cpc2613002009_00060.001.h5", "020000", 44.0)

    with (
        patch.object(Attributes, "update", side_effect=OSError(28, "No space left")),
        pytest.raises(OSError, match="No"),
    ):
        grids.cube_radar([later], store, mode="a")
    grids.cube_radar([poorer], store, mode="a")

    assert _cube_values(store) == [42.0, 43.0, 44.0]


@requires("xarray", "h5py", "pyproj", "zarr")
def test_an_interrupt_is_not_replaced_by_a_failure_to_record(tmp_path, caplog):
    from zarr.core.attributes import Attributes

    store, _ = _hourly_cube(tmp_path)
    later = [_composite(tmp_path, f"cpc261300{hour}009_00060.001.h5", f"0{hour}0000", 1.0) for hour in (2, 3)]
    opened = grids.odim.open_composite

    def interrupted(xr, path, **kwargs):
        if path == later[1]:
            raise KeyboardInterrupt
        return opened(xr, path, **kwargs)

    with (
        patch.object(grids.odim, "open_composite", interrupted),
        patch.object(Attributes, "update", side_effect=OSError(28, "No space left")),
        pytest.raises(KeyboardInterrupt),
    ):
        grids.cube_radar(later, store, mode="a")

    assert "Could not record what cube.zarr holds" in caplog.text


@requires("xarray", "h5py", "pyproj", "zarr")
def test_an_unknown_radar_mode_is_rejected_before_anything_branches_on_it(tmp_path):
    """An unrecognised mode used to fall through to the extending path.

    From there it could skip a file as already stored, or take the in-place
    region update — both on the strength of a value that means nothing.
    """
    import xarray as xr

    from foehn.grids import cube_radar

    store, files = _radar_cube(tmp_path)

    with pytest.raises(ValueError, match="not a Zarr write mode"):
        cube_radar(files, store, mode="bogus")

    assert xr.open_zarr(store).sizes["time"] == 2


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_restatement_that_keeps_size_and_mtime_still_reaches_the_cube(tmp_path):
    """Metadata is reproducible; contents are the thing that changed.

    A source replaced with different same-length bytes and its mtime restored is
    indistinguishable by stat, and the revised values never reached the cube.
    """
    import os

    import xarray as xr

    from foehn.grids import cube_radar

    source = tmp_path / "cpc2613000000.h5"
    write_odim_composite(source, time="000000", values=[[0.0, 1.5, 9.0], [9.0, 2.0, 3.0]])
    original = source.stat()
    store = tmp_path / "cube.zarr"
    cube_radar([source], store, mode="w")
    assert float(xr.open_zarr(store).acrr.values.ravel()[1]) == 1.5

    write_odim_composite(source, time="000000", values=[[0.0, 42.0, 9.0], [9.0, 2.0, 3.0]])
    # Same length, and put the timestamps back exactly as they were.
    assert source.stat().st_size == original.st_size
    os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))

    cube_radar([source], store, mode="a")

    assert float(xr.open_zarr(store).acrr.values.ravel()[1]) == 42.0


@requires("xarray", "h5py", "pyproj", "zarr")
def test_the_fingerprint_always_describes_the_values_that_were_decoded(tmp_path):
    """The pair has to be consistent even if the file changes A -> B -> A.

    Hashing the path on both sides of the decode matches on an A -> B -> A
    sequence, so B's values get stored under A's fingerprint and every later
    append skips the correction for good. Reading the bytes once and both
    hashing and decoding *those* makes the race structurally impossible.
    """
    import hashlib

    import xarray as xr

    from foehn import odim
    from foehn.grids import _CubeHistory, cube_radar

    source = tmp_path / "cpc2613000000.h5"
    write_odim_composite(source, time="000000", values=[[0.0, 1.5, 9.0], [9.0, 2.0, 3.0]])
    original_bytes = source.read_bytes()
    store = tmp_path / "cube.zarr"

    real_open = odim.open_composite

    def replace_during_decode(xr_module, path, *, data=None):
        opened = real_open(xr_module, path, data=data)
        # Another process publishes a different revision mid-decode.
        write_odim_composite(path, time="000000", values=[[0.0, 42.0, 9.0], [9.0, 2.0, 3.0]])
        return opened

    with patch.object(odim, "open_composite", replace_during_decode):
        cube_radar([source], store)

    # The fingerprint names the revision the values actually came from, not
    # whatever happens to be at the path now.
    assert list(_CubeHistory.read(store).sources.values()) == [
        hashlib.blake2b(original_bytes, digest_size=16).hexdigest()
    ]
    with xr.open_zarr(store) as ds:
        assert float(ds["acrr"].values.ravel()[1]) == 1.5
    assert source.read_bytes() != original_bytes  # the path really did move on


@requires("xarray", "h5py", "pyproj", "zarr")
def test_an_append_keeps_the_fingerprints_of_timesteps_it_did_not_touch(tmp_path):
    """xarray restates the group's attributes on every append.

    Recording only the current call's entries dropped every earlier one, so the
    next incremental write had no history to skip against and rewrote regions
    that had not changed.
    """

    from foehn.grids import _CubeHistory, cube_radar

    store = tmp_path / "cube.zarr"
    first = tmp_path / "cpc2613000000.h5"
    write_odim_composite(first, time="000000")
    cube_radar([first], store, mode="w")
    assert len(_CubeHistory.read(store).sources) == 1

    second = tmp_path / "cpc2613000500.h5"
    write_odim_composite(second, time="000500")
    cube_radar([first, second], store, mode="a")

    # Both timesteps are still accounted for, so neither is rewritten next time.
    assert len(_CubeHistory.read(store).sources) == 2


@requires("xarray", "h5netcdf")
def test_a_refresh_cannot_land_between_validating_the_files_and_opening_them(fetcher, tmp_path):
    """The acquisition validates the set, then hands back paths.

    Letting go of its lock at that point left the reader holding names rather
    than files: another refresh could publish between the check and the open, and
    open_dataset returned a Dataset mixing generations that had each been
    coherent when checked — [101, 2] for a set that should read [1, 2].

    The intruder holds foehn's own refresh lock, which is what the lock can
    speak for. A writer that bypasses foehn entirely is outside its reach.
    """
    import threading

    import numpy as np
    import xarray as xr

    from foehn import coherence

    base = tmp_path / "bronze" / "surface_derived_grid"
    base.mkdir(parents=True)

    def write_grid(name, value, coord):
        # Published the way foehn's refreshes publish: staged, then renamed over
        # the target. Written in place, it collides with the HDF5 lock a lazy
        # reader holds on the file it is still reading.
        staged = base / f".{name}.staged"
        xr.Dataset({"v": ("x", np.array([value], "float64"))}, coords={"x": [coord]}).to_netcdf(
            staged, engine="h5netcdf"
        )
        staged.replace(base / name)

    write_grid("a_rhiresd.nc", 1.0, 0)
    write_grid("b_rhiresd.nc", 2.0, 1)
    fetcher.any_items = _items_for("a_rhiresd.nc", "b_rhiresd.nc")

    window_open = threading.Event()
    half_refreshed = threading.Event()
    reader_finished = threading.Event()

    def partial_refresh():
        """A concurrent refresh, paused with one file replaced and one not."""
        window_open.wait(timeout=5)
        with coherence.refresh_lock(base):
            write_grid("a_rhiresd.nc", 101.0, 0)
            half_refreshed.set()
            reader_finished.wait(timeout=5)

    real_open_grid = grids._open_grid

    def open_after_opening_the_window(*args, **kwargs):
        # Validated, not yet opened. Give the other refresh every chance to
        # publish into the set before the files are opened.
        window_open.set()
        half_refreshed.wait(timeout=1.5)
        return real_open_grid(*args, **kwargs)

    intruder = threading.Thread(target=partial_refresh)
    intruder.start()
    try:
        with patch.object(grids, "_open_grid", open_after_opening_the_window):
            ds = open_dataset("surface_derived_grid", data_dir=tmp_path, match="rhiresd")
        values = sorted(ds["v"].values.ravel().tolist())
    finally:
        reader_finished.set()
        intruder.join(timeout=15)

    # One generation, not a mix. [1.0, 101.0] is the failure this covers.
    assert values == [1.0, 2.0]


@requires("xarray", "h5netcdf")
def test_a_lazy_read_is_not_reopened_from_a_replaced_file(fetcher, tmp_path):
    """xarray closes evicted handles and reopens them by path.

    So holding the refresh lock until the files were open was not enough: once a
    handle is evicted from xarray's bounded file cache, the next lazy read goes
    back to the path, and a file replaced in the meantime is what it finds. The
    snapshot is hard-linked, and a hard link names the inode rather than the
    path.
    """
    import numpy as np
    import xarray as xr

    base = tmp_path / "bronze" / "surface_derived_grid"
    base.mkdir(parents=True)

    def write_grid(path, value):
        xr.Dataset({"v": ("x", np.array([value] * 4, "float64"))}, coords={"x": [0, 1, 2, 3]}).to_netcdf(
            path, engine="h5netcdf"
        )

    write_grid(base / "a_rhiresd.nc", 1.0)
    fetcher.any_items = _items_for("a_rhiresd.nc")

    with xr.set_options(file_cache_maxsize=1):
        ds = open_dataset("surface_derived_grid", data_dir=tmp_path, match="rhiresd")

        # Evict this dataset's handle by opening and touching another file.
        other = tmp_path / "other.nc"
        write_grid(other, 999.0)
        evictor = xr.open_dataset(other)
        _ = evictor["v"].values

        # A new generation lands at the original path, exactly as a refresh
        # publishes one: staged alongside, then renamed over.
        staged = base / ".staged.nc"
        write_grid(staged, 101.0)
        staged.replace(base / "a_rhiresd.nc")

        assert float(ds["v"].values[0]) == 1.0


def test_a_snapshot_copies_when_hard_links_are_unavailable(tmp_path):
    """Falling back to the originals put the race straight back, silently.

    A filesystem without hard links still has to give the reader something that
    cannot change underneath it, so the files are copied. It is slower, which is
    why it says so.
    """
    from foehn.grids import _snapshot

    source = tmp_path / "a.nc"
    source.write_bytes(b"generation one")

    with patch("foehn.grids.os.link", side_effect=OSError("not supported")):
        linked = _snapshot([source], tmp_path)

    assert linked != [source]
    assert linked[0].read_bytes() == b"generation one"

    # The point of the snapshot: replacing the original leaves it alone.
    replacement = tmp_path / ".staged"
    replacement.write_bytes(b"generation two")
    replacement.replace(source)

    assert linked[0].read_bytes() == b"generation one"


def test_stale_snapshots_are_reaped_and_live_ones_left(tmp_path):
    """A process that dies before atexit leaves its links behind.

    They hold the superseded generation's inodes alive, so they are reaped by
    age — but only once no reader could still be using them.
    """
    import os
    import time

    from foehn.grids import _SNAPSHOT_PREFIX, _reap_stale_snapshots

    stale = tmp_path / f"{_SNAPSHOT_PREFIX}dead"
    fresh = tmp_path / f"{_SNAPSHOT_PREFIX}live"
    for snapshot in (stale, fresh):
        snapshot.mkdir()
        (snapshot / "a.nc").write_bytes(b"payload")
    long_ago = time.time() - (48 * 60 * 60)
    os.utime(stale, (long_ago, long_ago))

    _reap_stale_snapshots(tmp_path)

    assert not stale.exists()
    assert fresh.exists()


def test_reaping_tolerates_a_snapshot_disappearing_mid_scan(tmp_path):
    """Another process's atexit can win the race between the glob and the stat."""
    from pathlib import Path

    from foehn.grids import _SNAPSHOT_PREFIX, _reap_stale_snapshots

    vanishing = tmp_path / f"{_SNAPSHOT_PREFIX}vanishing"
    vanishing.mkdir()

    real_stat = Path.stat

    def stat_that_loses_the_race(self, *args, **kwargs):
        if self.name.startswith(_SNAPSHOT_PREFIX):
            raise OSError("gone")
        return real_stat(self, *args, **kwargs)

    with patch.object(Path, "stat", stat_that_loses_the_race):
        _reap_stale_snapshots(tmp_path)  # must not raise

    assert vanishing.exists()


def test_snapshots_are_removed_when_the_process_exits(tmp_path):
    """Held until exit rather than tied to a Dataset's lifetime.

    A Dataset derived from another shares its file handles but not its identity,
    so cleaning up when the original is collected would pull the files out from
    under the derived one.
    """
    from foehn import grids as grids_mod

    source = tmp_path / "a.nc"
    source.write_bytes(b"payload")

    linked = grids_mod._snapshot([source], tmp_path)
    snapshot = linked[0].parent

    assert snapshot.exists()
    assert linked[0].read_bytes() == b"payload"
    assert linked[0] != source

    grids_mod._clean_snapshots()

    assert not snapshot.exists()
    assert source.exists()  # the original is untouched


def test_an_old_snapshot_whose_owner_is_running_is_not_deleted(tmp_path):
    """Age is not abandonment.

    A process can outlive the snapshot lifetime and still be reading through one.
    Deleting it turns a stale directory into a FileNotFoundError in the middle of
    a read, so the owner's hold is asked first.
    """
    import os
    import time

    from foehn.grids import _clean_snapshots, _reap_stale_snapshots, _snapshot

    source = tmp_path / "a.nc"
    source.write_bytes(b"payload")
    linked = _snapshot([source], tmp_path)
    snapshot = linked[0].parent

    # Make it look long abandoned, while this process still holds the directory.
    long_ago = time.time() - (48 * 60 * 60)
    os.utime(snapshot, (long_ago, long_ago))

    _reap_stale_snapshots(tmp_path)

    assert snapshot.exists()
    assert linked[0].read_bytes() == b"payload"

    # Once the owner is gone, the same scan takes it away.
    _clean_snapshots()
    orphan = tmp_path / snapshot.name
    orphan.mkdir()
    (orphan / "a.nc").write_bytes(b"payload")
    os.utime(orphan, (long_ago, long_ago))

    _reap_stale_snapshots(tmp_path)

    assert not orphan.exists()


def test_one_descriptor_serves_every_read_in_a_directory(tmp_path):
    """A hold per snapshot cost a descriptor per read and never gave it back.

    Ninety-odd reads exhausted the process's descriptors even though every
    Dataset had been closed, because ``close()`` says nothing about whether a
    derived Dataset is still reading. Ownership is per process instead.
    """
    from pathlib import Path

    from foehn.grids import _clean_snapshots, _holds, _snapshot

    _clean_snapshots()
    source = tmp_path / "a.nc"
    source.write_bytes(b"payload")

    descriptors = Path("/dev/fd")
    before = len(list(descriptors.iterdir())) if descriptors.is_dir() else None
    for _ in range(50):
        _snapshot([source], tmp_path)

    assert len(_holds) == 1
    if before is not None:
        assert len(list(descriptors.iterdir())) - before <= 2


def test_equivalent_path_spellings_do_not_lock_against_each_other(tmp_path):
    """A second read naming the same directory a different way must not self-deadlock.

    ``take_hold`` opens a fresh file descriptor per call; flock's exclusivity is
    per *open file description*, so a process that already holds a directory's
    lock blocks against its own second descriptor the instant it reopens the
    same lock file under a different spelling — non-blocking, so it surfaces as
    ``BlockingIOError`` rather than a hang. Resolving ``out_dir`` before it is
    used as a hold/cache key means the second read recognizes the directory it
    already owns instead of racing itself for the same lock.
    """
    from foehn.grids import _clean_snapshots, _holds, _snapshot

    _clean_snapshots()
    source = tmp_path / "a.nc"
    source.write_bytes(b"payload")
    (tmp_path / "sub").mkdir()

    equivalent = tmp_path / "sub" / ".."

    first = _snapshot([source], tmp_path)
    second = _snapshot([source], equivalent)

    assert first == second
    assert len(_holds) == 1


def test_reads_of_the_same_inodes_share_one_snapshot(tmp_path):
    """Otherwise a loop over unchanged files leaves a directory per pass,
    each one pinning the generation it linked."""
    from foehn.grids import _clean_snapshots, _made, _snapshot

    _clean_snapshots()
    source = tmp_path / "a.nc"
    source.write_bytes(b"generation one")

    first = _snapshot([source], tmp_path)
    again = _snapshot([source], tmp_path)

    assert first == again
    assert len(_made) == 1

    # A replacement is a different inode, so it gets its own snapshot — and the
    # one already handed out still reads what it was given.
    staged = tmp_path / ".staged"
    staged.write_bytes(b"generation two")
    staged.replace(source)

    after = _snapshot([source], tmp_path)

    assert after != first
    assert first[0].read_bytes() == b"generation one"
    assert after[0].read_bytes() == b"generation two"


def test_a_snapshot_that_cannot_be_built_leaves_nothing_behind(tmp_path):
    """A half-linked snapshot is not something to hand a reader, or to leave lying about."""
    from foehn.grids import _SNAPSHOT_PREFIX, _snapshot

    source = tmp_path / "a.nc"
    source.write_bytes(b"payload")

    with (
        patch("foehn.grids.os.link", side_effect=OSError("no links")),
        patch("foehn.grids.shutil.copy2", side_effect=OSError("no space")),
        pytest.raises(OSError, match="no space"),
    ):
        _snapshot([source], tmp_path)

    assert not list(tmp_path.glob(f"{_SNAPSHOT_PREFIX}*"))


@requires("xarray")
def test_rechunking_needs_dask(tmp_path):
    """dask is not part of the 'grids' extra, and the message says so."""
    import numpy as np
    import xarray as xr

    from foehn.grids import _write_zarr

    ds = xr.Dataset({"v": ("x", np.arange(4.0))}, coords={"x": [0, 1, 2, 3]})
    with patch("foehn.grids._require_dask", side_effect=ImportError("no dask")), pytest.raises(ImportError):
        _write_zarr(ds, tmp_path / "s.zarr", "w", rechunk={"x": 2})


def test_a_file_that_vanishes_before_snapshotting_does_not_break_reuse(tmp_path):
    """The reuse key is the inodes; without them the read simply does not share."""
    from foehn.grids import _inode_key

    assert _inode_key(tmp_path, [tmp_path / "missing.nc"]) is None


def test_the_source_fingerprint_is_the_file_contents():
    """Two files with identical bytes fingerprint alike; a changed byte does not."""
    import hashlib

    from foehn.grids import _source_fingerprint

    assert _source_fingerprint(b"generation one") == hashlib.blake2b(b"generation one", digest_size=16).hexdigest()
    assert _source_fingerprint(b"generation one") != _source_fingerprint(b"generation two")


@requires("xarray", "h5py", "pyproj", "zarr")
def test_the_time_axis_of_a_store_without_one_is_empty(tmp_path):
    """Nothing to skip, nothing to revise."""
    import numpy as np
    import xarray as xr

    timeless = tmp_path / "timeless.zarr"
    xr.Dataset({"v": ("x", np.arange(3.0))}, coords={"x": [0, 1, 2]}).to_zarr(timeless, consolidated=False)

    assert grids._held(xr, timeless)[0] == {}
    assert grids._held(xr, tmp_path / "absent.zarr") == ({}, None)


@requires("xarray", "h5py", "pyproj", "zarr")
def test_two_quality_codes_for_one_observation_keep_only_the_better(tmp_path):
    """MeteoSwiss leaves the original beside the reanalysis when the quality code changes.

    Both used to be appended as equal timestamps, and the next append then put the
    original's value back over the correction.
    """
    import xarray as xr

    from foehn.grids import cube_radar

    original = tmp_path / "CPC2613000000_00060.001.h5"
    corrected = tmp_path / "CPC2613000009_00060.001.h5"
    write_odim_composite(original, time="000000", values=[[0.0, 1.5, 9.0], [9.0, 2.0, 3.0]])
    write_odim_composite(corrected, time="000000", values=[[0.0, 42.0, 9.0], [9.0, 2.0, 3.0]])
    store = tmp_path / "cube.zarr"

    for mode, order in (("w", [original, corrected]), ("a", [corrected, original])):
        cube_radar(order, store, mode=mode)
        with xr.open_zarr(store) as cube:
            assert cube.sizes["time"] == 1
            assert cube["acrr"].values[0, 0, 1] == 42.0


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_timestep_written_twice_in_one_call_is_revised_not_duplicated(tmp_path):
    """Names outside the convention cannot be ranked, but the axis still stays unique."""
    import xarray as xr

    from foehn.grids import cube_radar

    first, second = tmp_path / "a-first.h5", tmp_path / "b-second.h5"
    write_odim_composite(first, time="000000", values=[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    write_odim_composite(second, time="000000", values=[[7.0, 7.0, 7.0], [7.0, 7.0, 7.0]])
    store = tmp_path / "cube.zarr"

    cube_radar([first, second], store, mode="w")

    with xr.open_zarr(store) as cube:
        assert cube.sizes["time"] == 1
        assert cube["acrr"].values[0, 0, 0] == 7.0


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_cube_is_not_mixed_with_another_when_its_link_moves(fetcher, tmp_path):
    """Put back in time order, the one the link had led to was filled from the one it led to by then."""
    import xarray as xr

    base = tmp_path / "bronze" / "radar_precip"
    names = [f"cpc26130{hour}000.h5" for hour in ("00", "06", "07")]
    fetcher.any_items = _items_for(*names)
    mine, other, link = (tmp_path / f"{name}.zarr" for name in ("mine", "other", "link"))
    for store, values in ((other, (70.0, 80.0, 90.0)), (mine, (1.0, 2.0, 3.0))):
        for name, value in zip(names, values, strict=True):
            write_odim_composite(base / name, time=f"{name[8:10]}0000", values=[[value] * 3] * 2)
        if store is mine:
            fetcher.any_items = _items_for(*names[1:])  # midnight comes late
        to_zarr("radar_precip", store=store, data_dir=tmp_path, match="cpc26130", stack=True)
    link.symlink_to(mine, target_is_directory=True)
    fetcher.any_items = _items_for(*names)
    staged_directory = grids.atomicwrite.staged_directory

    def meanwhile(*args, **kwargs):
        link.unlink()
        link.symlink_to(other, target_is_directory=True)
        return staged_directory(*args, **kwargs)

    with patch.object(grids.atomicwrite, "staged_directory", meanwhile):
        written = to_zarr("radar_precip", store=link, data_dir=tmp_path, match="cpc26130", stack=True, mode="a")

    assert written == link
    for store, values in ((mine, [1.0, 2.0, 3.0]), (other, [70.0, 80.0, 90.0])):
        with xr.open_zarr(store) as cube:
            assert cube["acrr"].values[:, 0, 0].tolist() == values


@requires("xarray", "cfgrib", "zarr")
def test_a_control_and_an_ensemble_file_cube_along_number(tmp_path):
    """The control file's ``number`` is a scalar; the ensemble file's is already a dimension."""
    import xarray as xr

    from foehn.grids import cube_grib2

    control, ensemble = tmp_path / "ctrl.grib2", tmp_path / "perturb.grib2"
    write_grib2_members(control, [0])
    write_grib2_members(ensemble, [1, 2])
    store = tmp_path / "cube.zarr"

    cube_grib2(
        [control, ensemble],
        store,
        dataset="forecast_icon_ch1",
        workspace=Workspace(tmp_path),
        fetcher=InMemoryFetcher(),
    )

    with xr.open_zarr(store) as cube:
        assert cube["number"].values.tolist() == [0, 1, 2]
        assert cube["t2m"].values[:, 0, 0].tolist() == [0.0, 1.0, 2.0]


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_store_left_with_duplicate_timestamps_is_rebuilt_not_extended(tmp_path):
    """Stores from before the per-observation rule can repeat an instant; appending cannot fix that."""
    import numpy as np
    import xarray as xr

    from foehn.grids import cube_radar

    corrected = tmp_path / "CPC2613000009_00060.001.h5"
    write_odim_composite(corrected, time="000000", values=[[0.0, 42.0, 9.0], [9.0, 2.0, 3.0]])
    store = tmp_path / "cube.zarr"
    when = np.array(["2026-05-10T00:00:00", "2026-05-10T00:00:00"], dtype="datetime64[ns]")
    stale = xr.Dataset({"acrr": (("time", "y", "x"), np.array([[[0.0, 1.5]], [[0.0, 42.0]]]))}, coords={"time": when})
    with warnings.catch_warnings():  # zarr's consolidated-metadata notice; the fixture's, not foehn's
        warnings.simplefilter("ignore")
        stale.to_zarr(store, mode="w")

    with pytest.raises(ValueError, match=r'repeats 1 timestamp.*mode="w"'):
        cube_radar([corrected], store, mode="a")

    cube_radar([corrected], store, mode="w")
    with xr.open_zarr(store) as cube:
        assert cube.sizes["time"] == 1
        assert cube["acrr"].values[0, 0, 1] == 42.0


# --- Snapshots a caller is done with ---


def test_a_snapshot_taken_in_a_transient_scope_is_removed_when_it_ends(tmp_path):
    """A read that closes its Dataset itself — the MCP server's describe_grid — gives its snapshot back.

    Held until exit, a long-running server kept one per call, each pinning the
    generation of the files it linked after upstream had replaced them.
    """
    from foehn.grids import _clean_snapshots, _made, _snapshot, transient_snapshots

    _clean_snapshots()
    source = tmp_path / "a.nc"
    source.write_bytes(b"payload")

    with transient_snapshots():
        linked = _snapshot([source], tmp_path)
        assert linked[0].read_bytes() == b"payload"

    assert not linked[0].parent.exists()
    assert _made == []
    assert source.exists()


def test_a_snapshot_also_handed_to_an_ordinary_read_outlives_the_scope(tmp_path):
    """Reuse shares one snapshot; a Dataset from outside the scope may still be reading through it."""
    from foehn.grids import _clean_snapshots, _snapshot, transient_snapshots

    _clean_snapshots()
    source = tmp_path / "a.nc"
    source.write_bytes(b"payload")

    kept = _snapshot([source], tmp_path)
    with transient_snapshots():
        assert _snapshot([source], tmp_path) == kept

    assert kept[0].exists()
    _clean_snapshots()


def test_a_shared_snapshot_goes_only_when_its_last_scope_ends(tmp_path):
    from foehn.grids import _clean_snapshots, _snapshot, transient_snapshots

    _clean_snapshots()
    source = tmp_path / "a.nc"
    source.write_bytes(b"payload")

    with transient_snapshots():
        outer = _snapshot([source], tmp_path)
        with transient_snapshots():
            assert _snapshot([source], tmp_path) == outer
        assert outer[0].exists()

    assert not outer[0].parent.exists()


@requires("xarray", "h5netcdf")
def test_a_combine_error_never_retries_with_undecoded_times(tmp_path):
    """Different epochs can encode the same instant; raw values cannot resolve a conflict."""
    import xarray as xr

    files = [tmp_path / "a.nc", tmp_path / "b.nc"]
    for path, value, stamp, units in zip(
        files, [1, 9], [0, 1], ["days since 2020-01-01", "days since 2019-12-31"], strict=True
    ):
        xr.Dataset({"v": ("time", [value])}, coords={"time": ("time", [stamp], {"units": units})}).to_netcdf(
            path, engine="h5netcdf"
        )

    with pytest.raises(ValueError, match="Could not combine"):
        grids.open_netcdf(files, dataset="surface_derived_grid")


@requires("xarray")
def test_an_unrelated_file_open_error_does_not_disable_time_decoding(tmp_path):
    import xarray as xr

    with (
        patch.object(xr, "open_dataset", side_effect=ValueError("invalid variable shape")) as opened,
        pytest.raises(ValueError, match="invalid variable shape"),
    ):
        grids.open_netcdf([tmp_path / "a.nc"], dataset="surface_derived_grid")

    assert opened.call_count == 1


@requires("xarray", "h5netcdf", "zarr")
def test_boundary_delimited_matches_do_not_overwrite_a_broader_store(fetcher, tmp_path):
    """Real CH2025 names distinguish tas from tasmax; stripping delimiters loses that distinction."""
    import numpy as np
    import xarray as xr

    base = tmp_path / "bronze" / "climate_scenarios_grid"
    names = [f"ogd-climate-scenarios-ch2025-grid_ch_{var}_clmcom-cclm4-cccma_gwl1.5.nc" for var in ("tas", "tasmax")]
    for name, var in zip(names, ("tas", "tasmax"), strict=True):
        _write_nc(base / name, xr, np, var=var)
    fetcher.any_items = _items_for(*names)

    broad = to_zarr("climate_scenarios_grid", data_dir=tmp_path, match="tas")
    narrow = to_zarr("climate_scenarios_grid", data_dir=tmp_path, match="_tas_")

    assert broad != narrow
    with xr.open_zarr(broad) as ds:
        assert set(ds.data_vars) == {"tas", "tasmax"}
    with xr.open_zarr(narrow) as ds:
        assert set(ds.data_vars) == {"tas"}


@pytest.mark.parametrize("outcome", ["success", "write_failure", "rechunk_failure", "selection_failure"])
@requires("xarray", "h5netcdf", "zarr")
def test_conversion_releases_every_source_revision(fetcher, tmp_path, monkeypatch, outcome):
    """Only a Path escapes to_zarr: no reader needs its snapshots after success or failure."""
    import xarray as xr

    base = tmp_path / "bronze" / "surface_derived_grid"
    base.mkdir(parents=True)
    fetcher.any_items = _items_for("grid.nc")
    opened, closed = [], []
    real_open = grids._open_grid

    def tracking_open(*args, **kwargs):
        ds = real_open(*args, **kwargs)
        opened.append(ds)
        close = ds._close

        def tracking_close():
            closed.append(ds)
            if close is not None:
                close()

        ds.set_close(tracking_close)
        return ds

    monkeypatch.setattr(grids, "_open_grid", tracking_open)
    options = {}
    if outcome == "write_failure":

        def fail_write(*_args, **_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(grids, "_write_zarr", fail_write)
    elif outcome == "rechunk_failure":
        # Fails in the rechunk itself, with dask or without. A missing dask is
        # refused before anything is opened.
        monkeypatch.setattr(grids, "_require_dask", lambda: None)
        options["rechunk"] = {"no_such_dim": 1}
    elif outcome == "selection_failure":
        options["variables"] = "missing"

    for revision in range(3):
        replacement = base / ".replacement.nc"
        xr.Dataset({"v": ("x", [float(revision)])}).to_netcdf(replacement, engine="h5netcdf")
        replacement.replace(base / "grid.nc")
        if outcome == "success":
            to_zarr("surface_derived_grid", data_dir=tmp_path, **options)
        else:
            with pytest.raises((OSError, ImportError, ValueError)):
                to_zarr("surface_derived_grid", data_dir=tmp_path, **options)

        assert not list(base.glob(".foehn-snapshot-*"))
        assert any(ds is opened[-1] for ds in closed)


@requires("xarray")
def test_an_unknown_variable_is_named_with_the_ones_the_dataset_has():
    """xarray's bare KeyError said neither what was wrong nor what would be right."""
    import numpy as np
    import xarray as xr

    closed = []
    ds = xr.Dataset({"TabsD": ("x", [1.0]), "RhiresD": ("x", [2.0])}, coords={"time": np.datetime64("2026-11-19")})
    ds.set_close(lambda: closed.append(True))

    with pytest.raises(ValueError, match=r"Unknown variable\(s\) \['time.typo', 'tabsd'\].*RhiresD, TabsD"):
        grids.select_variables(ds, ["TabsD", "time.year", "time.typo", "tabsd"])

    assert closed == [True]


@pytest.mark.parametrize("stack", [False, True])
@requires("xarray")
def test_an_invalid_mode_is_refused_before_the_download(fetcher, tmp_path, stack):

    with pytest.raises(ValueError, match="not a Zarr write mode"):
        to_zarr("surface_derived_grid", match="grid", data_dir=tmp_path, mode="bogus", stack=stack)

    assert fetcher.listings == fetcher.streams == []


@requires("xarray", "h5netcdf", "zarr")
def test_a_missing_dask_is_reported_before_the_download(fetcher, tmp_path, monkeypatch):
    monkeypatch.setattr(grids, "_dask_available", lambda: False)

    with pytest.raises(ImportError, match="requires dask"):
        to_zarr("surface_derived_grid", match="grid", data_dir=tmp_path, rechunk={"x": 1})

    assert fetcher.listings == fetcher.streams == []


@requires("xarray", "h5netcdf", "zarr")
def test_stores_of_different_variables_live_side_by_side(fetcher, tmp_path):
    """The second ``variables=`` used to overwrite the first one's store."""
    import xarray as xr

    base = tmp_path / "bronze" / "surface_derived_grid"
    base.mkdir(parents=True)
    xr.Dataset({"a": ("x", [1.0]), "b": ("x", [2.0])}).to_netcdf(base / "grid.nc", engine="h5netcdf")
    fetcher.any_items = _items_for("grid.nc")

    first = to_zarr("surface_derived_grid", variables="a", data_dir=tmp_path)
    second = to_zarr("surface_derived_grid", variables="b", data_dir=tmp_path)

    for store, name in ((first, "a"), (second, "b")):
        with xr.open_zarr(store) as ds:
            assert set(ds.data_vars) == {name}


@pytest.mark.parametrize(
    "variables",
    [["time.hour", "valid_time.hour"], ["valid_time.hour", "time.hour"], ["hour", "time.hour"], ["time.hour", "hour"]],
)
@requires("xarray")
def test_two_selectors_that_would_share_one_name_are_refused(variables):
    """xarray keeps the last one, so the order decided the values while the store name ignored it."""
    import numpy as np
    import xarray as xr

    time = np.array(["2026-01-01T00", "2026-01-01T01"], dtype="datetime64[ns]")
    closed = []
    ds = xr.Dataset(
        {"pr": ("time", [1.0, 2.0]), "hour": ("time", [7, 8])},
        coords={"time": time, "valid_time": ("time", time + np.timedelta64(5, "h"))},
    )
    ds.set_close(lambda: closed.append(True))

    with pytest.raises(ValueError, match=r"would both be stored as 'hour'"):
        grids.select_variables(ds, variables)

    assert closed == [True]


@requires("xarray")
def test_selectors_that_keep_their_own_names_combine():
    import numpy as np
    import xarray as xr

    time = np.array(["2026-01-01T03"], dtype="datetime64[ns]")
    ds = xr.Dataset({"pr": ("time", [1.0]), "a.hour": ("time", [9])}, coords={"time": time})

    selected = grids.select_variables(ds, ["pr", "time.hour", "a.hour", "time.year", "pr"])

    assert selected["hour"].item() == 3
    assert selected["a.hour"].item() == 9
    assert set(selected.variables) == {"pr", "hour", "a.hour", "year", "time"}


# --- Joining an existing store: only ever adding to it ---


def _daily(first, days, *, value, name="rain", unit="days since 1961-01-01", **extra):
    """A daily (time, y, x) grid, encoded the way the NetCDF sources are."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    import numpy as np

    time = np.datetime64(first, "ns") + np.arange(days) * np.timedelta64(1, "D")
    ds = xr.Dataset(
        {name: (("time", "y", "x"), np.full((days, 2, 3), value, dtype="float32"))},
        coords={"time": time, "y": [0, 1], "x": [0, 1, 2], **extra},
    )
    ds["time"].encoding.update({"units": unit, "dtype": "int64"})
    return ds


@pytest.fixture
def december(tmp_path):
    """A store holding December 2025, and what it must still hold after a refused append."""
    xr = pytest.importorskip("xarray")
    store = tmp_path / "rain.zarr"
    grids.write_zarr(_daily("2025-12-01", 31, value=1.0), store)

    def intact():
        with xr.open_zarr(store) as ds:
            return ds.sizes["time"] == 31 and str(ds.time.values[0])[:10] == "2025-12-01" and bool((ds.rain == 1).all())

    assert intact()
    return store, intact


@pytest.mark.parametrize("mode", ["a", "a-"])
@pytest.mark.parametrize("days", [31, 28], ids=["same-length", "other-length"])
def test_appending_later_timesteps_keeps_the_earlier_ones(december, mode, days):
    """January, as long as December, replaced it without a word; February raised."""
    import numpy as np
    import xarray as xr

    store, _ = december

    grids.write_zarr(_daily("2026-01-01", days, value=2.0), store, mode=mode)

    with xr.open_zarr(store) as ds:
        expected = np.datetime64("2025-12-01") + np.arange(31 + days) * np.timedelta64(1, "D")
        assert (ds.time.values == expected).all()
        assert (ds.rain.values[:31] == 1.0).all()
        assert (ds.rain.values[31:] == 2.0).all()


@requires("h5netcdf")
def test_to_zarr_appends_a_later_netcdf_file(fetcher, tmp_path):
    """The same through the public call, from files on disk."""
    import xarray as xr

    base = tmp_path / "bronze" / "surface_derived_grid"
    base.mkdir(parents=True)
    _daily("2025-12-01", 31, value=1.0).to_netcdf(base / "rain_202512.nc", engine="h5netcdf")
    _daily("2026-01-01", 31, value=2.0).to_netcdf(base / "rain_202601.nc", engine="h5netcdf")
    fetcher.any_items = _items_for("rain_202512.nc", "rain_202601.nc")
    store = tmp_path / "rain.zarr"

    for match, mode in (("202512", "w"), ("202601", "a")):
        to_zarr("surface_derived_grid", data_dir=tmp_path, match=match, store=store, mode=mode)

    with xr.open_zarr(store) as ds:
        assert ds.sizes["time"] == 62
        assert ds.rain.values[[0, -1], 0, 0].tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    ("first", "days", "complaint"),
    [
        ("2025-12-01", 31, "31 are already in it"),
        ("2025-12-20", 31, "12 are already in it"),
        ("2025-11-01", 30, "0 are already in it"),
    ],
    ids=["same", "overlapping", "older"],
)
def test_an_append_that_is_not_later_is_refused_and_changes_nothing(december, first, days, complaint):
    store, intact = december

    with pytest.raises(ValueError, match=complaint):
        grids.write_zarr(_daily(first, days, value=2.0), store, mode="a")

    assert intact()


def test_an_append_that_would_change_the_grid_is_refused(december):
    """The coordinates belong to every timestep, so new ones would move the old data."""
    store, intact = december

    with pytest.raises(ValueError, match=r"would overwrite \['x'\]"):
        grids.write_zarr(_daily("2026-01-01", 31, value=2.0).assign_coords(x=[5, 6, 7]), store, mode="a")

    assert intact()


def test_an_append_missing_a_variable_is_refused(december):
    """``rain`` would end in January and ``temp`` begin in December, on one time axis."""
    store, intact = december

    with pytest.raises(ValueError, match="different lengths"):
        grids.write_zarr(_daily("2026-01-01", 31, value=2.0, name="temp"), store, mode="a")

    assert intact()


def test_append_adds_a_variable_on_the_same_axes(december):
    import xarray as xr

    store, intact = december

    grids.write_zarr(_daily("2025-12-01", 31, value=9.0, name="temp"), store, mode="a")

    assert intact()
    with xr.open_zarr(store) as ds:
        assert (ds.temp == 9).all()


@pytest.mark.parametrize(
    ("dims", "shape"),
    [(("y", "x"), (2, 4)), (("time",), (30,)), (("time", "y", "x"), (31, 3, 3))],
    ids=["static", "time", "field"],
)
@pytest.mark.parametrize("labelled", [True, False], ids=["coordinates", "bare"])
def test_a_variable_of_another_size_is_refused(tmp_path, labelled, dims, shape):
    """Without coordinates there was nothing to compare, and the store never opened again."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    import numpy as np

    store = tmp_path / "rain.zarr"
    held = _daily("2025-12-01", 31, value=1.0)
    grids.write_zarr(held if labelled else held.drop_vars(["time", "y", "x"]), store)

    with pytest.raises(ValueError, match=r"another grid|different lengths"):
        grids.write_zarr(xr.Dataset({"temp": (dims, np.ones(shape))}), store, mode="a")

    with xr.open_zarr(store) as ds:
        assert set(ds.data_vars) == {"rain"}
        assert (ds.rain == 1).all()


def _measured_in(ds, unit, name="rain"):
    ds[name].attrs = {} if unit is None else {"units": unit}
    return ds


@pytest.mark.parametrize("unit", ["cm", None], ids=["other", "unstated"])
@pytest.mark.parametrize(("mode", "first"), [("a", "2026-01-01"), ("r+", "2025-12-01")])
def test_values_in_another_unit_are_refused(tmp_path, mode, first, unit):
    """The store kept its own unit, so 2 cm read back as 2 mm."""
    xr = pytest.importorskip("xarray")
    store = tmp_path / "rain.zarr"
    grids.write_zarr(_measured_in(_daily("2025-12-01", 31, value=1.0), "mm"), store)

    with pytest.raises(ValueError, match="holds 'rain' in 'mm'"):
        grids.write_zarr(_measured_in(_daily(first, 31, value=2.0), unit), store, mode=mode)

    with xr.open_zarr(store) as ds:
        assert ds.sizes["time"] == 31
        assert (ds.rain == 1).all()


@pytest.mark.parametrize(
    ("held", "added"),
    [("mm", "mm"), (1.0, "1"), (None, "mm")],
    ids=["same", "dimensionless-respelled", "store-states-none"],
)
def test_units_that_do_not_contradict_the_store_are_appended(tmp_path, held, added):
    """MeteoSwiss's satellite series changed how they write "no dimension" along the way."""
    xr = pytest.importorskip("xarray")
    store = tmp_path / "rain.zarr"
    grids.write_zarr(_measured_in(_daily("2025-12-01", 31, value=1.0), held), store)

    grids.write_zarr(_measured_in(_daily("2026-01-01", 31, value=2.0), added), store, mode="a")

    with xr.open_zarr(store) as ds:
        assert ds.sizes["time"] == 62


@pytest.mark.parametrize("mode", ["a", "r+"])
def test_times_the_stores_unit_cannot_hold_are_refused(december, mode):
    """xarray wrote 06:00 as "6" beside "days since", so it read back as six days later."""
    store, intact = december
    first = "2026-01-01T06:00" if mode == "a" else "2025-12-01T06:00"

    with pytest.raises(ValueError, match="cannot hold the times"):
        grids.write_zarr(_daily(first, 31, value=2.0), store, mode=mode)

    assert intact()


def test_r_plus_still_overwrites_values_in_place(december):
    """That is what the mode is for."""
    import xarray as xr

    store, _ = december

    grids.write_zarr(_daily("2025-12-01", 31, value=5.0), store, mode="r+")

    with xr.open_zarr(store) as ds:
        assert ds.sizes["time"] == 31
        assert (ds.rain == 5).all()


def _monthly(origin, *, name="rain", value=1.0):
    """One month of a MeteoSwiss monthly grid, whose time is 0 "months since" that month."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    import numpy as np

    return xr.Dataset(
        {name: (("time", "x"), np.full((1, 3), value))},
        coords={"time": ("time", np.array([0.0]), {"units": f"months since {origin}"}), "x": [0, 1, 2]},
    )


@requires("xarray", "zarr")
@pytest.mark.parametrize("mode", ["a", "r+"])
@pytest.mark.parametrize("name", ["rain", "temp"], ids=["same", "other"])
def test_months_counted_from_different_origins_do_not_share_an_axis(tmp_path, name, mode):
    """Both read 0, so October passed for September: over it, or beside it as another variable."""
    import xarray as xr

    store = tmp_path / "monthly.zarr"
    grids.write_zarr(_monthly("2026-09-01"), store)

    with pytest.raises(ValueError, match=r"holds 'time' in 'months since 2026-09-01'.*'months since 2026-10-01'"):
        grids.write_zarr(_monthly("2026-10-01", name=name, value=2.0), store, mode=mode)

    with xr.open_zarr(store) as ds:
        assert set(ds.data_vars) == {"rain"}
        assert (ds.rain == 1).all()


@requires("xarray", "zarr")
def test_a_month_can_be_corrected_in_place(tmp_path):
    import xarray as xr

    store = tmp_path / "monthly.zarr"
    grids.write_zarr(_monthly("2026-09-01"), store)

    grids.write_zarr(_monthly("2026-09-01", value=2.0), store, mode="r+")

    with xr.open_zarr(store) as ds:
        assert (ds.rain == 2).all()


@requires("xarray", "h5py", "pyproj", "zarr")
def test_appending_a_single_composite_is_refused_not_misdated(fetcher, tmp_path):
    """21:35 replaced 21:30 and read back as five days later. A lone field has no axis to extend."""
    import xarray as xr

    base = tmp_path / "bronze" / "radar_precip"
    for stamp in ("000000", "000500"):
        write_odim_composite(base / f"cpc26130{stamp}.h5", time=stamp)
    fetcher.any_items = _items_for("cpc26130000000.h5", "cpc26130000500.h5")
    store = tmp_path / "one.zarr"
    to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130000000", store=store)

    with pytest.raises(ValueError, match="stack=True"):
        to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130000500", store=store, mode="a")

    with xr.open_zarr(store) as ds:
        assert str(ds.time.values)[:16] == "2026-05-10T00:00"


@requires("cfgrib", "eccodes", "zarr")
def test_a_grib2_cube_grows_by_later_runs(fetcher, tmp_path):
    """The second pair of runs replaced the first, being the same shape."""
    import xarray as xr

    base = tmp_path / "bronze" / "forecast_icon_ch1"
    names = {}
    for datatime in (0, 300, 600, 900):
        names[datatime] = f"icon-ch1-eps-20260523{datatime:04d}-0-t_2m-ctrl.grib2"
        _write_grib2(base / names[datatime], datatime=datatime)
    store = tmp_path / "cube.zarr"

    for runs, mode in (((0, 300), "w"), ((600, 900), "a")):
        fetcher.any_items = _items_for(*(names[run] for run in runs))
        to_zarr("forecast_icon_ch1", data_dir=tmp_path, match="t_2m-ctrl", store=store, stack=True, mode=mode)

    with xr.open_zarr(store) as cube:
        hours = (cube.time.values - cube.time.values[0]).astype("timedelta64[h]").astype(int)
        assert hours.tolist() == [0, 3, 6, 9]
        assert (cube.valid_time.values.ravel() == cube.time.values).all()


# --- Radar cubes stay in time order ---


def _stamped(tmp_path, stamp, value):
    path = tmp_path / f"cpc26130{stamp}.h5"
    write_odim_composite(path, time=stamp, values=[[value] * 3] * 2)
    return path


@pytest.mark.parametrize("block", [2, 16])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_timestep_older_than_the_cube_is_put_in_its_place(tmp_path, monkeypatch, block):
    """Left at the end, it made selecting a time range raise a KeyError."""
    import xarray as xr

    monkeypatch.setattr(grids, "_REORDER_BLOCK", block)
    late = [_stamped(tmp_path, stamp, 1.0) for stamp in ("000000", "000500")]
    early = [_stamped(tmp_path, stamp, 2.0) for stamp in ("001000", "001500", "002000")]
    store = tmp_path / "cube.zarr"
    grids.cube_radar(early, store, mode="w")

    grids.cube_radar(late, store, mode="a")

    with xr.open_zarr(store) as cube:
        assert cube.indexes["time"].is_monotonic_increasing
        assert cube["acrr"].values[:, 0, 0].tolist() == [1.0, 1.0, 2.0, 2.0, 2.0]
        assert cube.sel(time=slice("2026-05-10T00:03", "2026-05-10T00:12")).sizes["time"] == 2
    # Each timestep's source moved with it, so nothing is decoded or written again.
    with patch.object(grids, "_write_zarr", side_effect=AssertionError("rewrote an unchanged cube")):
        grids.cube_radar([*late, *early], store, mode="a")


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_cube_an_earlier_version_left_out_of_order_is_repaired(tmp_path, monkeypatch):
    import xarray as xr

    first, second = (_stamped(tmp_path, stamp, 1.0) for stamp in ("000000", "000500"))
    store = tmp_path / "cube.zarr"
    grids.cube_radar([second], store, mode="w")
    with monkeypatch.context() as before:
        before.setattr(grids, "_restore_time_order", lambda *_: None)
        grids.cube_radar([first], store, mode="a")
    with xr.open_zarr(store) as cube:
        assert not cube.indexes["time"].is_monotonic_increasing

    grids.cube_radar([first, second], store, mode="a")

    with xr.open_zarr(store) as cube:
        assert cube.indexes["time"].is_monotonic_increasing


def _older_cube(tmp_path):
    """A cube from before its product was recorded, the file it holds, and a way to make others."""
    import zarr

    def composite(name, hour, quantity="RATE", unit="mm"):
        path = tmp_path / name
        write_odim_composite(path, quantity=quantity, time=f"{hour:02d}0000", unit=unit)
        return path

    held = composite("aqc261300500vl.801.h5", 5)
    store = tmp_path / "cube.zarr"
    grids.cube_radar([held], store)
    del zarr.open_group(str(store), mode="r+").attrs["foehn_series"]
    return store, held, composite


@requires("xarray", "h5py", "pyproj", "zarr")
def test_an_older_cube_learns_its_product_from_a_file_it_already_holds(tmp_path):
    """Nothing else had changed, so it was not written down, and the next product was let in."""
    store, held, composite = _older_cube(tmp_path)

    grids.cube_radar([held], store, mode="a")

    assert grids._CubeHistory.read(store).series == "aqc"
    with pytest.raises(ValueError, match="mix aqc, rzc"):
        grids.cube_radar([composite("rzc261300600vl.801.h5", 6)], store, mode="a")


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_refused_file_does_not_name_the_cubes_product(tmp_path):
    store, held, composite = _older_cube(tmp_path)

    with pytest.raises(ValueError, match="holds 'rate' in 'mm'"):
        grids.cube_radar([composite("rzc261300600vl.801.h5", 6, unit="cm")], store, mode="a")
    assert grids._CubeHistory.read(store).series is None

    grids.cube_radar([held, composite("aqc261300700vl.801.h5", 7)], store, mode="a")
    assert grids._CubeHistory.read(store).series == "aqc"


def _on_a_grid(tmp_path, hour, value=1.0, shape=(2, 3), **where):
    path = tmp_path / f"rzc26130{hour:02d}00vl.801.h5"
    write_odim_composite(path, time=f"{hour:02d}0000", values=[[value] * shape[1]] * shape[0], unit="mm", where=where)
    return path


@pytest.mark.parametrize("write", ["append", "revise", "one call"])
@pytest.mark.parametrize(
    "other",
    [{"UL_lon": 3.5}, {"UL_lat": 49.0}, {"xscale": 2000.0}, {"shape": (2, 4)}],
    ids=lambda other: next(iter(other)),
)
@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_cube_refuses_a_file_on_another_grid(tmp_path, write, other):
    """An append moved every earlier timestep onto the new grid, and a revision put the new values on the old one."""
    import xarray as xr

    first = _on_a_grid(tmp_path, 5)
    store = tmp_path / "cube.zarr"
    grids.cube_radar([first], store)
    second = _on_a_grid(tmp_path, 5 if write == "revise" else 6, 9.0, **other)

    files, target, mode = (
        ([first, second], tmp_path / "new.zarr", "w") if write == "one call" else ([second], store, "a")
    )

    with pytest.raises(ValueError, match="is on another grid than"):
        grids.cube_radar(files, target, mode=mode)

    with xr.open_zarr(store) as cube:
        assert (cube.x.values[0], cube.y.values[0]) == (2255500.0, 1479500.0)
        assert cube.acrr.values.tolist() == [[[1.0] * 3] * 2]


@pytest.mark.parametrize("hour", [5, 6])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_cube_from_before_corners_were_snapped_is_still_extended(tmp_path, hour):
    """foehn 0.5.0 left them 0.2 m and 3 m off the lattice."""
    import zarr

    store = tmp_path / "cube.zarr"
    grids.cube_radar([_on_a_grid(tmp_path, 5)], store)
    root = zarr.open_group(str(store), mode="r+")
    root["x"][:] += 0.2
    root["y"][:] += 3.0

    grids.cube_radar([_on_a_grid(tmp_path, hour, 9.0)], store, mode="a")

    assert _cube_values(store) == ([9.0] if hour == 5 else [1.0, 9.0])


@requires("xarray", "zarr")
def test_overwriting_one_field_does_not_move_another(tmp_path):
    """Written in place on another grid, the field took the shared axis along, and the other with it."""
    import xarray as xr

    def on(x, **fields):
        return xr.Dataset({name: ("x", values) for name, values in fields.items()}, {"x": x})

    store = tmp_path / "x.zarr"
    grids.write_zarr(on([1.0, 2.0], rain=[1.0, 2.0], snow=[3.0, 4.0]), store)

    with pytest.raises(ValueError, match=r"\['x'\] of the data .* would move \['snow'\]"):
        grids.write_zarr(on([100.0, 200.0], rain=[8.0, 9.0]), store, "r+")
    grids.write_zarr(on([1.0, 2.0], rain=[8.0, 9.0]), store, "r+")
    with xr.open_zarr(store) as ds:
        assert ds.identical(on([1.0, 2.0], rain=[8.0, 9.0], snow=[3.0, 4.0]))

    grids.write_zarr(on([100.0, 200.0], rain=[5.0, 6.0], snow=[7.0, 8.0]), store, "r+")
    with xr.open_zarr(store) as ds:
        assert ds.identical(on([100.0, 200.0], rain=[5.0, 6.0], snow=[7.0, 8.0]))


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_cube_refuses_a_file_with_another_variable(tmp_path):
    """Added beside the first, it was a timestep long and the axis two: the store never opened again."""
    import xarray as xr

    store, _, composite = _older_cube(tmp_path)

    with pytest.raises(ValueError, match=r"holds \['rate', 'time'\] along time and .* has \['poh', 'time'\]"):
        grids.cube_radar([composite("rzc261300600vl.801.h5", 6, quantity="POH")], store, mode="a")

    with xr.open_zarr(store) as cube:
        assert set(cube.data_vars) == {"rate"}
        assert cube.sizes["time"] == 1


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_backfill_keeps_what_else_the_store_holds(tmp_path):
    """Putting the cube in time order rebuilt the store from the cube alone."""
    import xarray as xr
    import zarr

    later = _composite(tmp_path, "cpc2613005009_00060.001.h5", "050000", 5.0)
    earlier = _composite(tmp_path, "cpc2613002009_00060.001.h5", "020000", 2.0)
    store = tmp_path / "cube.zarr"
    grids.cube_radar([later], store)
    xr.Dataset({"mean": ("y", [7.0, 8.0])}).to_zarr(store, group="stats/daily", mode="a")
    (store / "README.txt").write_text("what this is")

    grids.cube_radar([earlier], store, mode="a")

    assert _cube_values(store) == [2.0, 5.0]
    assert (store / "README.txt").read_text() == "what this is"
    with xr.open_zarr(store, group="stats/daily") as stats:
        assert stats["mean"].values.tolist() == [7.0, 8.0]
    # Through the root as well, which lists its members.
    assert zarr.open_group(str(store), mode="r")["stats/daily/mean"][:].tolist() == [7.0, 8.0]
    assert len(grids._CubeHistory.read(store).sources) == 2


@pytest.mark.parametrize("zarr_format", [2, 3])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_backfill_keeps_the_format_of_the_store(tmp_path, zarr_format):
    """Rewritten in the default one, a v2 cube failed over its compressor, and stayed out of order for good."""
    import xarray as xr
    import zarr

    def stored():
        root = zarr.open_group(str(store), mode="r")
        return root.metadata.zarr_format, root["acrr"].compressors, root["acrr"].chunks

    late = [
        _composite(tmp_path, f"cpc26130{hour}009_00060.001.h5", f"{hour}0000", float(hour)) for hour in ("05", "06")
    ]
    store = tmp_path / "cube.zarr"
    with zarr.config.set({"default_zarr_format": zarr_format}):
        grids.cube_radar(late, store)
    xr.Dataset({"mean": ("y", [7.0, 8.0])}).to_zarr(store, group="stats", mode="a", zarr_format=zarr_format)
    before = stored()
    assert before[0] == zarr_format

    grids.cube_radar([_composite(tmp_path, "cpc2613002009_00060.001.h5", "020000", 2.0)], store, mode="a")

    assert _cube_values(store) == [2.0, 5.0, 6.0]
    assert stored() == before
    assert len(grids._CubeHistory.read(store).sources) == 3
    with xr.open_zarr(store, group="stats") as stats:
        assert stats["mean"].values.tolist() == [7.0, 8.0]


@pytest.mark.parametrize("mode", ["a", "w"])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_store_reached_through_a_link_is_rewritten_where_it_is(fetcher, tmp_path, mode):
    """The link became a store of its own, and the one it had led to was left behind."""
    base = tmp_path / "bronze" / "radar_precip"
    for hour in ("02", "05"):
        write_odim_composite(base / f"cpc26130{hour}00.h5", time=f"{hour}0000", values=[[float(hour)] * 3] * 2)
    store = tmp_path / "disk" / "real.zarr"
    link = tmp_path / "cube.zarr"
    fetcher.any_items = _items_for("cpc261300200.h5", "cpc261300500.h5")
    to_zarr("radar_precip", data_dir=tmp_path, match="cpc2613005", store=store, stack=True)
    link.symlink_to(store, target_is_directory=True)

    to_zarr("radar_precip", data_dir=tmp_path, match="cpc2613002", store=link, stack=True, mode=mode)

    assert link.is_symlink()
    assert _cube_values(store) == ([2.0, 5.0] if mode == "a" else [2.0])
    assert [path.name for path in store.parent.iterdir() if not path.name.startswith(".foehn-publish")] == ["real.zarr"]


# --- Writing over something that is not a store ---


@pytest.mark.parametrize("mode", ["w", "a"])
@pytest.mark.parametrize("stack", [False, True])
def test_a_directory_that_is_not_a_store_is_never_written_over(tmp_path, mode, stack):
    """``mode="w"`` replaced the directory, and everything in it was gone."""
    target = tmp_path / "Documents"
    (target / "sub").mkdir(parents=True)
    (target / "sub" / "thesis.txt").write_text("years of work")
    fake = _fake(_items_for("cpc26130000000.h5"))

    with patch("foehn.api.default_fetcher", return_value=fake), pytest.raises(ValueError, match="not a Zarr store"):
        to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", store=target, mode=mode, stack=stack)

    assert [path.name for path in target.rglob("*")] == ["sub", "thesis.txt"]
    assert fake.streams == []  # refused before the download


@pytest.mark.parametrize("name", ["zarr.json", ".zgroup", ".zarray", ".zmetadata"])
@pytest.mark.parametrize("content", ["{}", "[]", "not json", '{"zarr_format": 3}', None])
def test_a_file_named_like_zarr_metadata_does_not_make_a_store(tmp_path, name, content):
    """The name alone was enough for ``mode="w"`` to delete the directory around it."""
    target = tmp_path / "Documents"
    target.mkdir()
    (target / "thesis.txt").write_text("years of work")
    if content is None:
        (target / name).mkdir()
    else:
        (target / name).write_text(content)

    with pytest.raises(ValueError, match="not a Zarr store"):
        to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", store=target)

    assert (target / "thesis.txt").read_text() == "years of work"


@pytest.mark.parametrize(
    ("name", "content"),
    [
        (".zarray", {"zarr_format": 2}),
        (".zarray", {"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": None, "fill_value": 0, "order": "C"}),
        ("zarr.json", {"zarr_format": 3, "node_type": "array"}),
        ("zarr.json", {"zarr_format": 3, "node_type": "group", "attributes": 5}),
        ("zarr.json", {"zarr_format": 3, "node_type": ["group"]}),
        ("zarr.json", {"node_type": "group"}),
    ],
)
@requires("zarr")
def test_metadata_zarr_cannot_read_does_not_make_a_store(tmp_path, name, content):
    """Saying what it is was enough for the directory around it to be deleted, whatever was missing."""
    target = tmp_path / "Documents"
    target.mkdir()
    (target / "thesis.txt").write_text("years of work")
    (target / name).write_text(json.dumps(content))

    with pytest.raises(ValueError, match="not a Zarr store"):
        to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", store=target)

    assert (target / "thesis.txt").read_text() == "years of work"


@requires("zarr")
def test_a_store_with_a_damaged_summary_of_its_members_can_still_be_replaced(tmp_path):
    content = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": 5}
    (tmp_path / "zarr.json").write_text(json.dumps(content))

    assert grids._is_zarr_store(tmp_path)


@requires("zarr")
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("root", ["group", "array"])
def test_a_real_store_of_either_format_is_recognised(tmp_path, zarr_format, root):
    import zarr

    store = tmp_path / "x.zarr"
    if root == "group":
        zarr.open_group(str(store), mode="w", zarr_format=zarr_format)
    else:
        zarr.create_array(str(store), shape=(2,), dtype="f4", zarr_format=zarr_format)

    assert grids._is_zarr_store(store)


@pytest.mark.parametrize("mode", ["w", "a"])
@pytest.mark.parametrize("stack", [False, True])
@pytest.mark.parametrize("inside", [".", "bronze", "bronze/radar_precip"])
@pytest.mark.parametrize("existing", [False, True])
def test_a_store_never_takes_the_place_of_its_own_downloads(tmp_path, inside, stack, mode, existing):
    """Nothing was there when it was checked. Then the download filled it, and the store replaced that."""
    data = tmp_path / "new"
    if existing:
        (data / inside).mkdir(parents=True)
        (data / inside / "zarr.json").write_text('{"zarr_format": 3, "node_type": "group"}')
    fake = _fake(_items_for("cpc26130000000.h5"))

    with (
        patch("foehn.api.default_fetcher", return_value=fake),
        pytest.raises(ValueError, match="where the downloads for this store would go"),
    ):
        to_zarr("radar_precip", data_dir=data, match="cpc26130", store=data / inside, mode=mode, stack=stack)

    assert fake.streams == []


@pytest.mark.parametrize("stack", [False, True])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_files_that_arrive_while_a_store_is_built_are_kept(fetcher, tmp_path, stack):
    write_odim_composite(tmp_path / "bronze" / "radar_precip" / "cpc26130000000.h5")
    fetcher.any_items = _items_for("cpc26130000000.h5")
    target = tmp_path / "out"
    write = grids._write_zarr

    def filling(*args, **kwargs):
        write(*args, **kwargs)
        target.mkdir()
        (target / "thesis.txt").write_text("years of work")

    with patch.object(grids, "_write_zarr", filling), pytest.raises(ValueError, match="not a Zarr store"):
        to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", store=target, stack=stack)

    assert (target / "thesis.txt").read_text() == "years of work"


def test_a_file_is_never_written_over(tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("keep me")

    with pytest.raises(ValueError, match=r"is a file, not a Zarr store.*notes\.txt\.zarr"):
        to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", store=target)

    assert target.read_text() == "keep me"


@pytest.mark.parametrize("existing", ["empty directory", "store"])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_an_empty_directory_or_a_store_is_still_replaced(fetcher, tmp_path, existing):
    import xarray as xr

    write_odim_composite(tmp_path / "bronze" / "radar_precip" / "cpc26130000000.h5", time="000000")
    fetcher.any_items = _items_for("cpc26130000000.h5")
    target = tmp_path / "cube.zarr"
    if existing == "store":
        grids.write_zarr(_daily("2025-12-01", 2, value=1.0), target)
    else:
        target.mkdir()

    to_zarr("radar_precip", data_dir=tmp_path, match="cpc26130", store=target)

    with xr.open_zarr(target) as ds:
        assert set(ds.data_vars) == {"acrr"}


# --- One product, best revision ---


def _composite(tmp_path, name, stamp, value):
    path = tmp_path / name
    write_odim_composite(path, time=stamp, values=[[value] * 3] * 2)
    return path


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_cube_refuses_to_mix_accumulation_periods(tmp_path):
    """Hourly and five-minute sums at alternating timesteps read as one series."""
    hourly = _composite(tmp_path, "cpc2613000000_00060.001.h5", "000000", 1.0)
    short = _composite(tmp_path, "cpc2613000050_00005.001.h5", "000500", 1.0)
    store = tmp_path / "cube.zarr"

    with pytest.raises(ValueError, match=r"mix cpc_00005, cpc_00060"):
        grids.cube_radar([hourly, short], store)
    assert not store.exists()

    grids.cube_radar([hourly], store)
    with pytest.raises(ValueError, match=r"cube\.zarr holds cpc_00060"):
        grids.cube_radar([short], store, mode="a")


@requires("xarray", "h5py", "pyproj", "zarr")
def test_an_append_keeps_the_better_combiprecip_revision(tmp_path):
    """The quality code is in the name, and the listing can hold the poorer file last."""
    import xarray as xr

    good = _composite(tmp_path, "cpc2613000009_00060.001.h5", "000000", 42.0)
    poor = _composite(tmp_path, "cpc2613000000_00060.001.h5", "000000", 1.0)
    store = tmp_path / "cube.zarr"

    grids.cube_radar([poor], store)
    for source, expected in ((good, 42.0), (poor, 42.0)):
        grids.cube_radar([source], store, mode="a")
        with xr.open_zarr(store) as cube:
            assert cube["acrr"].values.ravel().tolist() == [expected] * 6


@requires("xarray", "h5py", "pyproj", "zarr")
@pytest.mark.parametrize("variables", [None, ["acrr", "x"]], ids=["whole", "decoded-to-select"])
def test_a_better_quality_code_counts_even_when_the_values_are_the_same(tmp_path, variables):
    """The identical file was skipped with its code, so a poorer revision replaced it later."""
    import xarray as xr

    first = _composite(tmp_path, "cpc2613000000_00060.001.h5", "000000", 42.0)
    best = tmp_path / "cpc2613000009_00060.001.h5"
    best.write_bytes(first.read_bytes())
    poorer = _composite(tmp_path, "cpc2613000001_00060.001.h5", "000000", 1.0)
    store = tmp_path / "cube.zarr"

    grids.cube_radar([first], store, variables=variables)
    for source in (best, poorer, first):
        grids.cube_radar([source], store, mode="a", variables=variables)

    assert list(grids._CubeHistory.read(store).qualities.values()) == [9]
    with xr.open_zarr(store) as cube:
        assert cube["acrr"].values.ravel().tolist() == [42.0] * 6


@requires("xarray", "h5py", "pyproj", "zarr")
@pytest.mark.parametrize("time", ["000500", "000000"], ids=["new-timestep", "revision"])
def test_a_composite_in_another_unit_is_refused(tmp_path, time):
    import xarray as xr

    values = [[1.0] * 3] * 2
    first, other = tmp_path / "cpc2613000001_00060.001.h5", tmp_path / f"cpc26130{time[:4]}2_00060.001.h5"
    write_odim_composite(first, unit="mm", values=values)
    write_odim_composite(other, unit="cm", values=values, time=time)
    store = tmp_path / "cube.zarr"
    grids.cube_radar([first], store)

    with pytest.raises(ValueError, match="holds 'acrr' in 'mm'"):
        grids.cube_radar([other], store, mode="a")
    if time != "000000":
        with pytest.raises(ValueError, match="holds 'acrr' in 'mm'"):
            grids.cube_radar([first, other], tmp_path / "new.zarr")

    with xr.open_zarr(store) as cube:
        assert cube.sizes["time"] == 1


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_cube_from_before_units_were_recorded_is_still_extended(tmp_path):
    """foehn 0.5.0 did not read a composite's unit, so its cubes state none."""
    import xarray as xr

    first, second = tmp_path / "cpc2613000001_00060.001.h5", tmp_path / "cpc2613000051_00060.001.h5"
    write_odim_composite(first)
    write_odim_composite(second, unit="mm", time="000500")
    store = tmp_path / "cube.zarr"
    grids.cube_radar([first], store)

    grids.cube_radar([first, second], store, mode="a")

    with xr.open_zarr(store) as cube:
        assert cube.sizes["time"] == 2


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_cube_written_before_its_history_was_recorded_is_still_extended(tmp_path):
    import xarray as xr
    import zarr

    first = _composite(tmp_path, "cpc2613000009_00060.001.h5", "000000", 1.0)
    second = _composite(tmp_path, "cpc2613000050_00060.001.h5", "000500", 2.0)
    store = tmp_path / "cube.zarr"
    grids.cube_radar([first], store)
    attrs = zarr.open_group(str(store), mode="r+").attrs
    for name in ("foehn_sources", "foehn_qualities", "foehn_series"):
        del attrs[name]

    grids.cube_radar([first, second], store, mode="a")

    with xr.open_zarr(store) as cube:
        assert cube["acrr"].values[:, 0, 0].tolist() == [1.0, 2.0]
    assert grids._CubeHistory.read(store).series == "cpc_00060"


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_call_reads_the_time_axis_once_however_many_timesteps_it_revises(tmp_path):
    names = [f"cpc26130000{minute}0_00060.001.h5" for minute in range(4)]
    stamps = [f"000{minute}00" for minute in range(4)]
    store = tmp_path / "cube.zarr"
    grids.cube_radar([_composite(tmp_path, *each, 1.0) for each in zip(names, stamps, strict=True)], store)
    revised = [_composite(tmp_path, *each, 2.0) for each in zip(names, stamps, strict=True)]

    with patch.object(grids, "_opened_store", wraps=grids._opened_store) as opened:
        grids.cube_radar(revised, store, mode="a")

    assert opened.call_count == 1


# --- Requests refused before anything is downloaded ---


@pytest.mark.parametrize("match", ["", " "])
@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_blank_match_is_refused_before_anything_is_listed(fetcher, tmp_path, match):
    """Every filename contains it. A radar cube has no file cap to stop the ~13,000 downloads."""

    with pytest.raises(ValueError, match="blank"):
        foehn.to_zarr("radar_precip", match=match, stack=True, data_dir=tmp_path)
    with pytest.raises(ValueError, match="blank"):
        foehn.open_dataset("surface_derived_grid", match=match, data_dir=tmp_path)

    assert fetcher.listings == fetcher.streams == []


def test_climate_normals_are_not_sent_to_load(tmp_path):
    with pytest.raises(ValueError, match="climate_normals") as refused:
        foehn.open_dataset("climate_normals", data_dir=tmp_path)

    assert "foehn.load()" not in str(refused.value)


@requires("xarray", "h5py", "pyproj", "zarr")
def test_a_radar_file_with_the_long_hdf5_suffix_opens(fetcher, tmp_path):
    source = _composite(tmp_path, "cpc2613000000_00060.001.hdf5", "000000", 1.0)
    href = f"https://data.geo.admin.ch/{source.name}"
    fetcher.add_items(COLLECTIONS["radar_precip"], [stac_item("day", href)])
    fetcher.add_body(href, source.read_bytes())

    assert float(foehn.open_dataset("radar_precip", match="cpc2613", data_dir=tmp_path / "data")["acrr"].max()) == 1.0


def test_the_lock_of_a_process_that_was_killed_is_reaped(tmp_path):
    """One was left behind per killed process, for good."""
    from foehn._locking import take_hold

    old = time.time() - 2 * grids._SNAPSHOT_STALE_AFTER
    abandoned, running, recent = (tmp_path / f"{grids._HOLD_PREFIX}{name}.lock" for name in "abc")
    hold = take_hold(running)
    for lock in (abandoned, recent):
        lock.touch()
    for lock in (abandoned, running):
        os.utime(lock, (old, old))

    try:
        grids._reap_stale_snapshots(tmp_path)

        assert sorted(tmp_path.iterdir()) == [running, recent]
    finally:
        hold.close()
