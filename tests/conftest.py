"""Shared fixtures for foehn tests."""

import io
import zipfile
from pathlib import Path

import pytest

import foehn.fetch
from tests.fakes import InMemoryFetcher

FIXTURES_DIR = Path(__file__).parent / "fixtures"

# A CH2025 climate-scenario CSV: the KEY;VALUE preamble, then the real DATE;
# header on nominal 30-year dates. Shared because three test modules parse one —
# the conventions, the convert stage, and the public load path.
CLIMATE_SCENARIOS_CSV = (
    "TITLE;Climate CH2025\n"
    "VARIABLE;Daily precipitation sum\n"
    "STATION_ABBR;ABE\n"
    "GWL;GWL1.5\n"
    "\n"
    "DATE;MODEL_A;MODEL_B\n"
    "0001-01-01;0;24.2\n"
    "0001-01-02;1.5;0\n"
)


@pytest.fixture
def fetcher(monkeypatch):
    """Install an :class:`InMemoryFetcher` as the process-wide default.

    The public functions (``foehn.load``, ``download``, ``open_dataset`` …) build
    their fetcher from ``foehn.fetch.default_fetcher()`` rather than taking one,
    so this is the single place the suite substitutes the network. Internal
    functions take a fetcher explicitly — pass this one straight in.
    """
    fake = InMemoryFetcher()
    monkeypatch.setattr(foehn.fetch, "_default_fetcher", fake)
    return fake


@pytest.fixture(autouse=True)
def _skip_without_required_modules(request):
    """Skip a test marked ``requires`` where one of the modules it names cannot be imported."""
    for marker in request.node.iter_markers("requires"):
        for module in marker.args:
            pytest.importorskip(module)


@pytest.fixture(autouse=True)
def _clear_process_caches():
    """Reset foehn's process-level memoisation between tests.

    ``icon`` memoises parsed cell coordinates for the life of the process. Left
    alone, one test's cached value is served to the next, which makes results
    depend on test order. (Listings are memoised on the fetcher itself, so a
    fresh fetcher per test already starts cold.)
    """
    from foehn import icon

    icon.clear_cache()
    yield
    icon.clear_cache()


def make_zip(files: dict[str, bytes]) -> bytes:
    """An in-memory ZIP of *files*. Shared by the archive guards and the ZIP download paths."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


_SWISS_PROJ = (
    "+proj=somerc +lat_0=46.95240555555556 +lon_0=7.439583333333333 +k_0=1 "
    "+x_0=2600000 +y_0=1200000 +ellps=bessel +towgs84=674.374,15.056,405.346,0,0,0,0 +units=m +no_defs"
)


def write_odim_composite(
    path,
    quantity="ACRR",
    nodata=float("nan"),
    undetect=float("inf"),
    date="20260510",
    time="000000",
    obj="COMP",
    long_name=None,
    values=None,
    unit=None,
    where=None,
):
    """Write a tiny ODIM-H5 Cartesian COMP composite (offline radar fixture).

    Shared because three test modules build one: the format itself, the grid
    reader that opens it, and the cube builder that stacks several.
    """
    import h5py
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    # ``values`` restates the payload under the same timestamp, which is what
    # MeteoSwiss does when it republishes a revised composite.
    data = np.array(values if values is not None else [[0.0, 1.5, nodata], [undetect, 2.0, 3.0]], dtype="float64")
    with h5py.File(path, "w") as f:
        f.attrs["Conventions"] = "ODIM_H5/V2_4"
        what = f.create_group("what")
        what.attrs["object"] = obj
        what.attrs["date"] = date
        what.attrs["time"] = time
        grid = {"xsize": data.shape[1], "ysize": data.shape[0], "xscale": 1000.0, "yscale": 1000.0}
        corner = {"UL_lon": 2.68942, "UL_lat": 49.3744, "projdef": _SWISS_PROJ}
        f.create_group("where").attrs.update({**grid, **corner, **(where or {})})
        d1 = f.create_group("dataset1").create_group("data1")
        d1.create_dataset("data", data=data)
        dwhat = d1.create_group("what")
        dwhat.attrs.update({"gain": 1.0, "offset": 0.0, "nodata": nodata, "undetect": undetect, "quantity": quantity})
        if unit is not None:
            dwhat.attrs["unit"] = unit
        if long_name is not None:
            f.create_group("how").create_group("MeteoSwiss").attrs["long_name"] = long_name


def write_grib2_members(path, members):
    """A tiny regular-grid GRIB2 file holding one field per ensemble member."""
    eccodes = pytest.importorskip("eccodes")
    import numpy as np

    with path.open("wb") as stream:
        for number in members:
            gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
            for key, value in {
                "Ni": 3,
                "Nj": 2,
                "latitudeOfFirstGridPointInDegrees": 47.0,
                "longitudeOfFirstGridPointInDegrees": 7.0,
                "latitudeOfLastGridPointInDegrees": 46.0,
                "longitudeOfLastGridPointInDegrees": 9.0,
                "iDirectionIncrementInDegrees": 1.0,
                "jDirectionIncrementInDegrees": 1.0,
                "shortName": "2t",
                "productDefinitionTemplateNumber": 1,
                "perturbationNumber": number,
                "numberOfForecastsInEnsemble": 3,
                "typeOfEnsembleForecast": 0 if number == 0 else 1,
            }.items():
                eccodes.codes_set(gid, key, value)
            eccodes.codes_set_values(gid, np.arange(6, dtype=float) + number)
            eccodes.codes_write(gid, stream)
            eccodes.codes_release(gid)


def daily_grid(first, days, *, value, name="rain", unit="days since 1961-01-01", **extra):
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
