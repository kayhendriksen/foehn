"""What each :class:`~foehn.collections.DatasetKind` can do, and who does it.

One table, which callers ask instead of testing for dataset keys.

Layering: ``collections`` (dataset facts) → ``downloads``/``convert``/``readers``/
``gridfiles``/``grids`` (adapters) → this module → ``api``/``cli``/``mcp_server``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from foehn.bronze import group_csv_files, hold, is_present
from foehn.collections import (
    COLLECTION_META,
    COLLECTIONS,
    DEFAULT_TIME_SLICE,
    GRANULARITIES,
    KIND_OF,
    RADAR_SUFFIXES,
    TIME_SLICES,
    DatasetKind,
    kind,
)
from foehn.convert import convert_normals_to_parquet, convert_to_parquet
from foehn.downloads import (
    download_indoor_zip,
    download_normals_zip,
    other_runs,
    stac_download,
    unlisted_rolling,
)
from foehn.fetch import DEFAULT_WORKERS, Fetcher
from foehn.gridfiles import ensure_grid_files, list_forecast
from foehn.grids import (
    GridReader,
    cube_grib2,
    cube_radar,
    open_grib2,
    open_netcdf,
    open_radar,
    require_grib2,
    require_netcdf,
    require_radar,
)
from foehn.transfer import DownloadResult

if TYPE_CHECKING:
    import polars as pl
    import xarray as xr

from foehn.readers import (
    Filters,
    Reader,
    read_archive,
    read_forecast,
    read_preamble,
    read_standard,
)
from foehn.workspace import Workspace


class DownloadAdapter(Protocol):
    """The one call shape every download adapter has.

    Every adapter takes the same arguments and ignores those its kind does not use. A Protocol
    and not ``Callable[..., DownloadResult]``, so that the type checker sees the arguments.
    """

    def __call__(
        self,
        dataset: str,
        workspace: Workspace,
        *,
        time_slice: list[str],
        since: str | None,
        workers: int,
        force: bool,
        fetcher: Fetcher,
    ) -> DownloadResult: ...


ConvertAdapter = Callable[[str, Workspace], int]


# The CSV kinds share one listing configuration; only whether the assets are
# time-sliced or narrowed to the newest forecast run differs.
_download_csv = stac_download(
    suffixes=(".csv",),
    title="Collection",
    time_sliced=True,
    with_metadata=True,
    prune=unlisted_rolling,
)

_download_forecast_csv = stac_download(
    suffixes=(".csv",),
    title="Collection",
    # Forecast filenames carry no time slice; the newest run bounds them instead.
    latest_run=True,
    with_metadata=True,
    prune=other_runs,
)

_download_netcdf = stac_download(
    suffixes=(".nc", ".tif", ".zip"),
    title="NetCDF collection",
)

# MeteoSwiss overwrites these files in place (a CombiPrecip reanalysis comes ~8 days later under
# the same name), so timestamps decide what to skip, not whether a file exists.
#
# A forecast download is the control member of the newest complete run. The whole run is ~85 GB
# for ICON-CH1 and ~145 GB for ICON-CH2, and the control member a tenth to a twentieth of that.
# KENDA has nothing else.
_download_grib2 = stac_download(
    suffixes=(".grib2", ".grib"),
    title="GRIB2 collection",
    list_items=partial(list_forecast, cache=False),
    excludes="-perturb",
    latest_run=True,
)

# Radar items are days, ~16 of them, so the full listing is one page.
_download_radar = stac_download(
    suffixes=RADAR_SUFFIXES,
    title="Radar collection",
)


@dataclass(frozen=True)
class KindSpec:
    """Everything the routing needs to know about one kind.

    ``convert`` is None for the grid kinds, which have no Parquet path.
    """

    download: DownloadAdapter
    convert: ConvertAdapter | None
    load: Reader | None
    """How this kind becomes a DataFrame. None for the grid kinds (use open_dataset)."""

    grid: GridReader | None
    """How this kind becomes an xarray Dataset. None for the tabular kinds (use load).

    ``tabular`` and ``is_grid`` below are derived from the row, so they cannot disagree with it.
    """

    supports_granularity: bool
    """Whether ``frequency=`` applies — false where filenames carry no granularity."""

    supports_calendar_filters: bool
    """Whether year/month/date_from/date_to apply. False for nominal 30-year dates."""

    @property
    def tabular(self) -> bool:
        """Loadable as a Polars DataFrame — i.e. this kind has a reader."""
        return self.load is not None

    @property
    def is_grid(self) -> bool:
        """Read as an xarray Dataset — i.e. this kind has a grid reader."""
        return self.grid is not None


KINDS: dict[DatasetKind, KindSpec] = {
    DatasetKind.STANDARD_CSV: KindSpec(
        download=_download_csv,
        convert=convert_to_parquet,
        load=Reader(read_standard),
        grid=None,
        supports_granularity=True,
        supports_calendar_filters=True,
    ),
    DatasetKind.PREAMBLE_CSV: KindSpec(
        download=_download_csv,
        convert=convert_to_parquet,
        load=Reader(
            read_preamble,
            key_columns=("station_abbr", "variable", "gwl", "date"),
            # Nominal dates, so ``date`` is a lexically-ordered string, not a timestamp.
            sort_column="date",
        ),
        grid=None,
        supports_granularity=False,
        # Dates are nominal (0001..0030 on a 365-day calendar), so the calendar
        # filters would silently match nothing.
        supports_calendar_filters=False,
    ),
    DatasetKind.ARCHIVE_CSV: KindSpec(
        download=download_indoor_zip,
        convert=convert_to_parquet,
        load=Reader(
            read_archive,
            key_columns=("station_abbr", "reference_timestamp", "period", "scenario", "variant"),
        ),
        grid=None,
        supports_granularity=False,
        supports_calendar_filters=True,
    ),
    DatasetKind.FORECAST_CSV: KindSpec(
        download=_download_forecast_csv,
        convert=convert_to_parquet,
        load=Reader(read_forecast, key_columns=("point_id", "point_type_id", "reference_timestamp")),
        grid=None,
        supports_granularity=False,
        supports_calendar_filters=True,
    ),
    DatasetKind.DIRECT_ZIP: KindSpec(
        download=download_normals_zip,
        convert=convert_normals_to_parquet,
        # Neither loadable nor gridded: it converts to Parquet but has no reader,
        # so it is the one dataset ``tabular_datasets()`` and ``grid_datasets()``
        # both leave out. See DatasetKind.DIRECT_ZIP.
        load=None,
        grid=None,
        supports_granularity=False,
        supports_calendar_filters=False,
    ),
    DatasetKind.NETCDF_GRID: KindSpec(
        download=_download_netcdf,
        convert=None,
        load=None,
        grid=GridReader(
            acquire=ensure_grid_files,
            suffixes=(".nc",),
            require=require_netcdf,
            open=open_netcdf,
            # No cube builder: several files are combined on opening already.
            cube=None,
            # Without a cap, an unfiltered read could fetch a whole collection: about 3,800 files
            # and 30 GB for surface_derived_grid. The largest real uses are 170 files for one
            # parameter, and climate_scenarios_grid with all of its 512.
            max_files=1000,
        ),
        supports_granularity=False,
        supports_calendar_filters=False,
    ),
    DatasetKind.GRIB2_GRID: KindSpec(
        download=_download_grib2,
        convert=None,
        load=None,
        grid=GridReader(
            acquire=ensure_grid_files,
            suffixes=(".grib2", ".grib"),
            require=require_grib2,
            open=open_grib2,
            cube=cube_grib2,
            max_files=1,
            # The whole set is held in memory at once (no dask), so an over-broad
            # match is capped before anything is downloaded.
            cube_max_files=1000,
            match_example="YYYYMMDDHHMM-0-t_2m-ctrl",
            cube_match_example="-t_2m-ctrl",
            # A forecast item's STAC ``datetime`` is its valid time (run + lead),
            # so a match naming both narrows ~57,000 items to ~800 server-side.
            run_datetime=True,
        ),
        supports_granularity=False,
        supports_calendar_filters=False,
    ),
    DatasetKind.RADAR_GRID: KindSpec(
        download=_download_radar,
        convert=None,
        load=None,
        grid=GridReader(
            acquire=ensure_grid_files,
            suffixes=RADAR_SUFFIXES,
            require=require_radar,
            open=open_radar,
            cube=cube_radar,
            max_files=1,
            # No cap: the cube appends one timestep at a time.
            cube_max_files=None,
            match_example="cpcYYDDDHHMM",
            cube_match_example="cpcYYDDD",
        ),
        supports_granularity=False,
        supports_calendar_filters=False,
    ),
}


def spec(dataset: str) -> KindSpec:
    """Return the :class:`KindSpec` for *dataset*."""
    return KINDS[kind(dataset)]


def _check_time_slices(time_slices: list[str] | tuple[str, ...]) -> None:
    """Refuse a time-slice token outside the vocabulary, as load() and download() both must.

    Otherwise a mistyped slice would return the unsliced files alone.
    """
    if unknown := sorted(set(time_slices) - TIME_SLICES):
        raise ValueError(f"Invalid time_slice {unknown}. Valid options: {', '.join(sorted(TIME_SLICES))}.")


def download(
    dataset: str,
    workspace: Workspace,
    *,
    time_slice: str | list[str] | None = None,
    since: str | None = None,
    workers: int = DEFAULT_WORKERS,
    force: bool = False,
    fetcher: Fetcher,
) -> DownloadResult:
    """Download *dataset* by whichever path its kind uses.

    ``time_slice`` takes one token or a list, as ``load()`` does.
    """
    kind_spec = spec(dataset)
    time_slices = [time_slice] if isinstance(time_slice, str) else list(time_slice or [])
    time_slices = time_slices or [DEFAULT_TIME_SLICE]
    _check_time_slices(time_slices)
    return kind_spec.download(
        dataset,
        workspace,
        time_slice=time_slices,
        since=since,
        workers=workers,
        force=force,
        fetcher=fetcher,
    )


def unreadable_message(dataset: str) -> str:
    """Why *dataset* has no DataFrame, in terms of what the caller should do instead.

    Two reasons, not one: a grid dataset has ``open_dataset``, while the
    direct-ZIP kind has a Parquet path and no in-memory reader at all.
    """
    kind_spec = spec(dataset)
    if kind_spec.is_grid:
        fmt = COLLECTION_META[dataset]["format"]
        return f"Dataset {dataset!r} is a gridded ({fmt}) dataset. Use foehn.open_dataset() to get an xarray Dataset."
    return (
        f"Dataset {dataset!r} has no in-memory reader. Use foehn.download() and foehn.to_parquet() "
        "to materialise it, then read the Parquet."
    )


def validate_load(dataset: str, filters: Filters) -> Reader:
    """Refuse a query this dataset cannot answer, and return the reader for it.

    The messages name the public keywords, since that is what the caller typed.
    """
    filters.validate()
    kind_spec = spec(dataset)
    reader = kind_spec.load
    if reader is None:
        raise ValueError(unreadable_message(dataset))
    if filters.granularities is not None and not kind_spec.supports_granularity:
        raise ValueError(f"Dataset {dataset!r} does not support frequency filtering.")
    # Otherwise a mistyped frequency would be reported as "no CSV files found".
    if filters.granularities and (unknown := sorted(filters.granularities - GRANULARITIES)):
        raise ValueError(f"Invalid frequency {unknown}. Valid options: {', '.join(sorted(GRANULARITIES))}.")
    _check_time_slices(filters.time_slices)
    if not kind_spec.supports_calendar_filters and filters.has_calendar_filter:
        raise ValueError(
            f"Dataset {dataset!r} uses nominal 30-year dates (0001..0030); "
            "year/month/date_from/date_to filters are not supported."
        )
    return reader


def load(dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame:
    """Load *dataset* by whichever reader its kind uses, filters applied.

    Callers check ``spec(dataset).tabular`` first. The frame comes back finished, with every
    filter, sort and limit applied.
    """
    reader = validate_load(dataset, filters)
    return reader.finish(reader.read(dataset, filters, fetcher=fetcher), filters)


def _grid_reader(dataset: str) -> GridReader:
    """The dataset's :class:`~foehn.grids.GridReader`, or raise if it has none."""
    reader = spec(dataset).grid
    if reader is None and not spec(dataset).tabular:
        raise ValueError(unreadable_message(dataset))
    if reader is None:
        fmt = COLLECTION_META[dataset]["format"]
        raise ValueError(f"Dataset {dataset!r} is tabular ({fmt}). Use foehn.load() to get a Polars DataFrame instead.")
    return reader


def open_grid(
    dataset: str,
    *,
    match: str | None = None,
    variables: str | list[str] | None = None,
    workspace: Workspace,
    fetcher: Fetcher,
    engine: str | None = None,
) -> xr.Dataset:
    """Open *dataset* as an xarray Dataset, by whichever grid reader its kind uses.

    ``require`` runs before anything is fetched, since a download can be ~900 MB.
    """
    return _grid_reader(dataset).open_dataset(
        dataset,
        match=match,
        variables=variables,
        workspace=workspace,
        fetcher=fetcher,
        engine=engine,
    )


def write_zarr(
    dataset: str,
    store: Path,
    *,
    match: str | None = None,
    variables: str | list[str] | None = None,
    rechunk: dict[str, int] | None = None,
    mode: str = "w",
    stack: bool = False,
    workspace: Workspace,
    fetcher: Fetcher,
) -> None:
    """Write *dataset* to a Zarr store at *store*, by whichever method its kind uses.

    ``stack`` asks for a cube. NetCDF needs no builder for one, as it combines files on opening,
    so it is written like a single file.

    A link is followed once, here. A cube is read back while it is extended, and a link changed
    meanwhile would mix two stores.
    """
    _grid_reader(dataset).write_store(
        dataset,
        store.resolve(),
        match=match,
        variables=variables,
        rechunk=rechunk,
        mode=mode,
        stack=stack,
        workspace=workspace,
        fetcher=fetcher,
    )


def convert(dataset: str, workspace: Workspace) -> int:
    """Convert *dataset* to Parquet, or return 0 for a kind that has no Parquet path.

    Holds the Dataset's Bronze lock. Output is judged by mtime, so a source replaced while it is
    read would leave stale Parquet that looks current.
    """
    converter = spec(dataset).convert
    bronze = workspace.bronze(dataset)
    # Nothing downloaded means nothing to convert, and the lock would leave a file.
    if converter is None or not is_present(bronze):
        return 0
    with hold(bronze):
        return converter(dataset, workspace)


def has_sources(dataset: str, workspace: Workspace) -> bool:
    """Whether Bronze holds a data file to convert, metadata tables aside.

    Parquet on disk does not say so: it outlives the Bronze it was built from.
    """
    bronze = workspace.bronze(dataset)
    return bool(group_csv_files(bronze, dataset)) or any(bronze.glob("*.txt"))


def tabular_datasets() -> list[str]:
    """Every dataset loadable as a DataFrame, in declaration order."""
    return [key for key in COLLECTIONS if KINDS[KIND_OF[key]].tabular]


def grid_datasets() -> list[str]:
    """Every dataset read as a grid, in declaration order."""
    return [key for key in COLLECTIONS if KINDS[KIND_OF[key]].is_grid]


def non_grid_datasets() -> list[str]:
    """Every dataset that is not a grid, in declaration order.

    What is downloaded by default. Includes ``climate_normals``, which converts to Parquet but
    cannot be loaded.
    """
    return [key for key in COLLECTIONS if not KINDS[KIND_OF[key]].is_grid]
