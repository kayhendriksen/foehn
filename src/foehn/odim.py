"""MeteoSwiss's ODIM-H5 radar composites, and what it takes to read one.

The radar half of what :mod:`foehn.meteocsv` is to the CSV path: upstream's file
conventions, below the reader that uses them. The OGD radar products are ODIM
``COMP`` images rather than polar volumes, so xradar does not apply and there is
no xarray engine for them — the whole format is this module.

Takes ``xr`` as an argument rather than importing it: xarray is an optional
dependency, and :mod:`foehn.grids` already owns the one guard that reports a
missing 'grids' extra. Nothing else here is optional to foehn, and nothing here
touches the network — one file in, one Dataset out.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import h5py
    import numpy as np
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


# How far a computed grid origin may sit from a whole number of cells and still
# be taken for one: a hundredth of a cell, 10 m on the 1 km composites.
_SNAP_TOLERANCE = 0.01


def _snap(origin: float, step: float) -> float:
    """*origin* moved onto the nearest multiple of *step*, when it is that close to one.

    The corner arrives as float32 degrees, and transformed back to LV95 it lands
    metres off the whole-kilometre corner of MeteoSwiss's grid — 0.2 m east and
    3 m north of 2'255'000 / 1'480'000 on the hail composites. Close enough to
    look right, far enough that the cell centres did not align with the NetCDF
    Swiss grids. A corner genuinely off the lattice is left where it was computed.
    """
    snapped = round(origin / step) * step
    return snapped if abs(snapped - origin) <= _SNAP_TOLERANCE * step else origin


def same_axis(ours: np.ndarray, theirs: np.ndarray) -> bool:
    """Whether two axes of cell centres belong to one grid.

    As closely as :func:`_snap` takes a corner for one on the lattice, not
    exactly: foehn 0.5.0 left it the few metres off, and its cubes are still
    extended.
    """
    if ours.shape != theirs.shape:
        return False
    cell = abs(theirs[1] - theirs[0]) if theirs.size > 1 else 0.0
    return bool((abs(ours - theirs) <= _SNAP_TOLERANCE * cell).all())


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

    # ``data`` decodes one revision the caller already holds, rather than
    # whatever is at *path* by the time we get there. ``path`` is still what the
    # messages name.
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

    # Physical values: scale, then replace the ODIM sentinels. Compared exactly,
    # which holds for either infinity; a NaN sentinel equals nothing and needs no
    # help, since scaling leaves NaN as it is. nodata last, so it wins a tie.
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


__all__ = ["composite_variable", "open_composite", "same_axis"]
