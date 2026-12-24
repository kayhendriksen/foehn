"""MeteoSwiss's ODIM-H5 radar composites, and what it takes to read one.

The OGD radar products are ODIM ``COMP`` images, not polar volumes, so xradar does not apply and
xarray has no engine for them. One file in, one Dataset out, and no network.

Takes ``xr`` as an argument because xarray is optional, and :mod:`foehn.grids` has the check that
reports a missing 'grids' extra.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import h5py
    import xarray as xr


def _attr(group: h5py.Group | h5py.Dataset, key: str, default: object = None) -> Any:  # noqa: ANN401 - an HDF5 attribute is whatever the file stores
    """Read an HDF5 attribute, decoding bytes to str."""
    val = group.attrs.get(key, default)
    return val.decode() if isinstance(val, bytes) else val


def _quantity(dwhat: h5py.Group) -> str:
    return str(_attr(dwhat, "quantity", "data"))


def composite_variable(data: bytes) -> str:
    """Read the data variable's name from a composite header without decoding the raster."""
    import h5py

    with h5py.File(io.BytesIO(data), "r") as f:
        return _quantity(f["dataset1/data1/what"]).lower()


# How far a grid origin may be from a whole number of cells: a hundredth of a cell, 10 m on the
# 1 km composites.
_SNAP_TOLERANCE = 0.01


def _snap(origin: float, step: float) -> float:
    """*origin* moved onto the nearest multiple of *step*, when it is that close to one.

    The corner is given in float32 degrees, so in LV95 it lands a few metres off MeteoSwiss's
    whole-kilometre grid, and the cells would not line up with the NetCDF grids. A corner that
    is further off is left as it is.
    """
    snapped = round(origin / step) * step
    return snapped if abs(snapped - origin) <= _SNAP_TOLERANCE * step else origin


def open_composite(xr: ModuleType, path: Path, *, data: bytes | None = None) -> xr.Dataset:
    """Read a MeteoSwiss ODIM-H5 Cartesian radar composite into an xarray Dataset.

    The OGD radar products (CombiPrecip precipitation, hail) are ODIM ``COMP``
    images, not polar volumes — a single 2-D grid at ``/dataset1/data1/data`` on
    the Swiss projection. We apply the ODIM ``gain``/``offset`` scaling, map the
    ``nodata`` sentinel (outside radar coverage) to NaN and ``undetect`` (nothing
    detected) to 0, and turn the ``/where`` projection metadata into LV95 x/y
    coordinates via pyproj so the result lines up with the NetCDF Swiss grids.
    """
    import h5py
    import numpy as np
    import pyproj

    # ``data`` is for a caller that has read the file already, since *path* can be replaced
    # meanwhile. Messages still name *path*.
    source = io.BytesIO(data) if data is not None else path
    with h5py.File(source, "r") as f:
        obj = _attr(f["what"], "object", "")
        if obj != "COMP":
            raise ValueError(f"{path.name}: expected an ODIM 'COMP' composite, got object={obj!r}.")

        node = f["dataset1"]["data1"]
        dwhat = node["what"]
        gain = float(_attr(dwhat, "gain", 1.0))
        offset = float(_attr(dwhat, "offset", 0.0))
        nodata = float(_attr(dwhat, "nodata", np.nan))
        undetect = float(_attr(dwhat, "undetect", np.nan))
        quantity = _quantity(dwhat)
        # Not ODIM, but MeteoSwiss states it (``mm`` for CombiPrecip and MESHS).
        unit = _attr(dwhat, "unit", "")
        raw = node["data"][:].astype("float64")

        where = f["where"]
        xsize, ysize = int(where.attrs["xsize"]), int(where.attrs["ysize"])
        xscale, yscale = float(where.attrs["xscale"]), float(where.attrs["yscale"])
        projdef = _attr(where, "projdef")
        ul_lon, ul_lat = float(where.attrs["UL_lon"]), float(where.attrs["UL_lat"])

        what = f["what"]
        date, time = _attr(what, "date", ""), _attr(what, "time", "")
        long_name = ""
        if "how" in f and "MeteoSwiss" in f["how"]:
            long_name = _attr(f["how"]["MeteoSwiss"], "long_name", "")

    # Scale, then replace the ODIM sentinels, nodata last so that it wins a tie. A NaN sentinel
    # equals nothing, but scaling keeps it NaN.
    values = offset + gain * raw
    values[raw == undetect] = 0.0
    values[raw == nodata] = np.nan

    # Swiss LV95 cell-centre coordinates. The grid is axis-aligned in the ODIM
    # projection, so transforming the upper-left corner gives the origin; row 0
    # is the northernmost row (y decreases with row index).
    transformer = pyproj.Transformer.from_crs("EPSG:4326", pyproj.CRS.from_proj4(projdef), always_xy=True)
    x0, y0 = transformer.transform(ul_lon, ul_lat)
    x0, y0 = _snap(x0, xscale), _snap(y0, yscale)
    x = x0 + (np.arange(xsize) + 0.5) * xscale
    y = y0 - (np.arange(ysize) + 0.5) * yscale

    var_attrs = {"quantity": quantity}
    if long_name:
        var_attrs["long_name"] = long_name
    if unit:
        var_attrs["units"] = str(unit)
    da = xr.DataArray(values, dims=("y", "x"), coords={"y": y, "x": x}, name=quantity.lower(), attrs=var_attrs)
    ds = da.to_dataset()
    ds.coords["x"].attrs.update({"units": "m", "long_name": "Swiss LV95 easting (CHX)"})
    ds.coords["y"].attrs.update({"units": "m", "long_name": "Swiss LV95 northing (CHY)"})
    ds.attrs.update({"projdef": projdef, "grid": "swiss_lv95", "odim_object": obj})
    if date and time:
        with contextlib.suppress(ValueError, IndexError):
            ts = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:8]}T{time[:2]}:{time[2:4]}:{time[4:6]}")
            ds = ds.assign_coords(time=ts)
    return ds


__all__ = ["composite_variable", "open_composite"]
