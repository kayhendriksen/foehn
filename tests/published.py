"""One small publication per kind of Dataset, as MeteoSwiss would serve it.

For the tests that hold several stages to the same answer: a fixture each would
let the stages disagree without any test noticing. The tabular ones carry the
irregularities the stages have to agree on — a station with no rows, a value that
is missing, a point-time one parameter file lacks, a column they all share, an
archive with a folder.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import polars as pl
from conftest import CLIMATE_SCENARIOS_CSV, FIXTURES_DIR, make_zip, write_grib2_members, write_odim_composite

from foehn.collections import CLIMATE_NORMALS_ZIP_URL, COLLECTIONS
from tests.fakes import InMemoryFetcher, stac_collection, stac_item

HOST = "https://data.geo.admin.ch"

_INDOOR_CSV = "time.yy,time.mm,time.dd,time.hh,tre200h0\n2035,1,1,0,0.3\n2035,1,1,1,\n"

_TABLES: dict[str, dict[str, str | bytes]] = {
    "smn": {
        "ogd-smn_ber_d_recent.csv": (
            "station_abbr;reference_timestamp;tre200d0;rre150d0\nBER;01.01.2026 00:00;1.5;0\nBER;02.01.2026 00:00;;3\n"
        ),
        "ogd-smn_gve_d_recent.csv": "station_abbr;reference_timestamp;tre200d0\nGVE;01.01.2026 00:00;4\n",
        "ogd-smn_sma_d_recent.csv": "station_abbr;reference_timestamp;tre200d0;rre150d0\n",
    },
    "forecast_local": {
        "vnut12.lssw.202612210000.rre150h0.csv": "point_id;point_type_id;Date;flag;rre150h0\n1;1;202612210100;1;0.2\n",
        "vnut12.lssw.202612210000.sre000h0.csv": "point_id;point_type_id;Date;flag;sre000h0\n1;1;202612210200;3;60\n",
        "vnut12.lssw.202612210000.tre200h0.csv": (
            "point_id;point_type_id;Date;flag;tre200h0\n1;1;202612210100;2;10.5\n1;1;202612210200;2;11\n"
        ),
    },
    "climate_scenarios": {"ogd-climate-scenarios-ch2025_abe_pr_gwl1.5.csv": CLIMATE_SCENARIOS_CSV},
    "climate_scenarios_indoor": {
        "indoor.csv.zip": make_zip(
            {"ABE_2035_RCP85_DRY.csv": _INDOOR_CSV.encode(), "folder/BER_2035_RCP85_DRY.csv": _INDOOR_CSV.encode()}
        ),
    },
}

_PARAMETERS = "parameter_shortname;parameter_datatype\ntre200d0;Float\nrre150d0;Float\n"


def _netcdf(path: Path) -> None:
    import numpy as np
    import xarray as xr

    grid = xr.Dataset({"RhiresD": (("y", "x"), np.ones((2, 3)))}, coords={"y": [0, 1], "x": [0, 1, 2]})
    grid.to_netcdf(path, engine="h5netcdf")


_GRIDS: dict[str, tuple[str, Callable[[Path], None]]] = {
    "surface_derived_grid": ("ogd-surface-derived-grid_rhiresd_20260101.nc", _netcdf),
    "forecast_icon_ch1": (
        "icon-ch1-eps-202612210000-0-t_2m-ctrl.grib2",
        lambda path: write_grib2_members(path, [0]),
    ),
    "radar_precip": ("cpc2613000000_00060.001.h5", write_odim_composite),
}


def in_order(df: pl.DataFrame) -> pl.DataFrame:
    """The table without the order its rows and columns happen to come in."""
    df = df.select(sorted(df.columns))
    return df.sort(df.columns)


def publish(
    fetcher: InMemoryFetcher, dataset: str, scratch: Path, *, tables: dict[str, str | bytes] | None = None
) -> str:
    """Serve *dataset* from *fetcher*, and return a ``match`` for the one file a grid has.

    *tables* replaces the files a tabular one is published with.
    """
    collection = COLLECTIONS[dataset]
    parameters = f"{HOST}/{collection}/ogd-{dataset}_meta_parameters.csv"
    fetcher.add_body(parameters, _PARAMETERS, etag="parameters")
    fetcher.add_collection(collection, stac_collection(collection, *([parameters] if dataset == "smn" else [])))
    if dataset == "climate_normals":
        # The one Dataset at a fixed address, in no Collection.
        body = (FIXTURES_DIR / "climate_normals_sample.txt").read_bytes()
        fetcher.add_body(CLIMATE_NORMALS_ZIP_URL, make_zip({"sample.txt": body}))
        return ""
    if dataset in _GRIDS:
        name, write = _GRIDS[dataset]
        scratch.mkdir(parents=True, exist_ok=True)
        write(scratch / name)
        files: dict[str, str | bytes] = {name: (scratch / name).read_bytes()}
    else:
        files = tables or _TABLES[dataset]
    for name, body in files.items():
        fetcher.add_body(f"{HOST}/{collection}/{name}", body, etag=name)
    fetcher.add_items(collection, [stac_item(name, f"{HOST}/{collection}/{name}") for name in files])
    return next(iter(files)).rsplit(".", 1)[0]
