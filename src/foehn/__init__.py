"""foehn — MeteoSwiss Open Government Data as DataFrames, Parquet, xarray and Zarr."""

__version__ = "0.5.1"

try:
    import polars as pl

    pl.DataFrame({"_": [0]})
except Exception as exc:
    raise ImportError(
        "Polars failed to load. On systems without AVX2 support (e.g. Databricks), "
        "install the compatible build:\n\n"
        '  pip install "foehn[databricks]"   # or: pip install "polars[rtcompat]"\n'
    ) from exc

# Imported so that ``foehn.client.load_last_run(...)`` works after ``import foehn``, as it
# did in v0.4.0. The shim is deprecated: see foehn/client.py.
from foehn import client as client
from foehn.api import (
    download,
    inventory,
    list_datasets,
    load,
    metadata,
    open_dataset,
    parameters,
    points,
    stations,
    to_parquet,
    to_zarr,
)
from foehn.fetch import FetchError
from foehn.transfer import DownloadResult
from foehn.versions import show_versions

__all__ = [
    "DownloadResult",
    "FetchError",
    "__version__",
    "client",
    "download",
    "inventory",
    "list_datasets",
    "load",
    "metadata",
    "open_dataset",
    "parameters",
    "points",
    "show_versions",
    "stations",
    "to_parquet",
    "to_zarr",
]
