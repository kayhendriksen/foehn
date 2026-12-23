"""MCP server for foehn — exposes MeteoSwiss data to LLM clients.

Provides mostly read-only access to Swiss meteorological open data through a set
of query tools, a reference guide resource, and a prompt template. The tabular
tools fetch live from the MeteoSwiss STAC API without touching local state; the
one exception is ``describe_grid``, which downloads the source grid file (NetCDF,
GRIB2, or radar) into the local bronze cache (annotated ``read_only_hint=False``).
"""

from __future__ import annotations

import inspect
import logging
import os
import re
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Annotated, Any, Generic, Literal, ParamSpec, TypeVar

import polars as pl
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, WithJsonSchema

import foehn
from foehn import registry, snapshots
from foehn._urls import redact_urls
from foehn.collections import (
    CATEGORIES,
    CATEGORY_LABELS,
    COLLECTIONS,
    DATASETS,
    DEFAULT_TIME_SLICE,
    GRANULARITY_LABELS,
    TIME_SLICE_LABELS,
    options,
)
from foehn.docstrings import renders
from foehn.fetch import FetchError
from foehn.metadata import TABLES
from foehn.readers import SORT_ORDERS
from foehn.workspace import DATA_DIR_ENV, user_cache_root

logger = logging.getLogger(__name__)

# Datasets that can be loaded as tabular data (CSV-backed).
_LOADABLE_DATASETS = sorted(registry.tabular_datasets())

# The tabular query tools are read-only against the MeteoSwiss API (describe_grid
# is the exception — it caches to disk, see _GRID_INSPECT below).
_READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)

# describe_grid inspects a gridded collection (NetCDF, GRIB2, or radar). It is
# idempotent and never destructive, but it is not read-only: opening a grid
# downloads the source file in full to the local bronze cache (download-then-lazy).
_GRID_INSPECT = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)

# Gridded collections describe_grid can inspect: every NetCDF, GRIB2 and radar
# dataset. GRIB2/radar additionally require a single-file match=, enforced by
# open_dataset.
_INSPECTABLE_GRIDS = sorted(registry.grid_datasets())

# Filtering by category is this layer's own: ``list_datasets`` narrows the
# catalogue here rather than in foehn, so nothing below validates the value. The
# *vocabulary* is not — the letters and their labels are ``collections``', and
# the dataset, frequency, time-slice and sort vocabularies belong to
# ``foehn.load``'s contract. A second copy of any of them at this seam could only
# ever agree with it or drift from it.
#
# So a tool's docstring — the interface a model actually reads — gets the same
# treatment as the guide: rendered from the tables, never retyped beside them.
# Both had already drifted. The guide told callers ``sort`` defaults to "asc";
# ``load_data`` named twelve loadable datasets when the registry had thirteen.
_CATEGORY_CODES = ", ".join(sorted(CATEGORIES))

# The most data one load_data, describe_data or aggregate_data call may download. This layer's
# own, like the row cap: the calendar filters trim rows only after each file has
# been downloaded, so without a ceiling one call — frequency="t" over every
# station's history, say — fetched gigabytes into the server's memory. Sized to
# clear a single station's full 10-minute history; a query past it is refused
# with the filters that would narrow it, rather than run until the host fails.
_LOAD_BUDGET_BYTES = 1_000_000_000

# load_data and the listings that can be long return a page at a time, at most this
# many rows: it bounds what goes back to a model's context window. The smn inventory is ~19,500 rows
# (~600k tokens) and the forecast points ~5,800 (~340k tokens); either alone
# overflowed it before they were paged.
_PAGE_MAX = 500
# Metadata rows are small, so the listings default to a larger page than
# load_data's measurement rows.
_PAGE_DEFAULT = 100
_LOAD_DEFAULT = 50

# What aggregate_data computes, as polars expression methods; and the time parts
# it can group on, derived from reference_timestamp. "month" is the month of the
# year (1-12), so group_by=["year", "month"] gives a monthly series and "month"
# alone a monthly climatology.
_STATS = ("mean", "min", "max", "sum", "median", "std", "count")
_TIME_GROUPS = {
    "year": lambda ts: ts.dt.year(),
    "month": lambda ts: ts.dt.month(),
    "date": lambda ts: ts.dt.date(),
    "hour": lambda ts: ts.dt.hour(),
}
# Float results are rounded to this many decimals: a mean carries fifteen digits
# of noise, and every one of them costs the model context.
_AGGREGATE_DECIMALS = 3

# What every tool docstring below is filled from.
_VOCABULARY = {
    "loadable": ", ".join(_LOADABLE_DATASETS),
    "categories": options(CATEGORY_LABELS),
    "granularities": options(GRANULARITY_LABELS),
    "time_slices": options(TIME_SLICE_LABELS),
    "default_time_slice": DEFAULT_TIME_SLICE,
    "load_budget": f"{_LOAD_BUDGET_BYTES / 1e6:,.0f} MB",
    "page_default": str(_PAGE_DEFAULT),
    "page_max": str(_PAGE_MAX),
    "load_default": str(_LOAD_DEFAULT),
    "stats": ", ".join(_STATS),
    "time_groups": ", ".join(_TIME_GROUPS),
}

# ── Parameter types ──────────────────────────────────────────────────────────
#
# A tool's input schema is the one part of its interface a client validates, so
# the vocabularies and ranges belong in it, not only in the docstring. Some
# clients flatten a nullable parameter's anyOf away, types and all; the
# description each parameter also carries (see _tool) is what survives that.
#
# The vocabularies are *advertised* as enums, not enforced here: foehn.load and
# list_datasets already reject a bad token with a message naming the valid ones,
# and a second check at this seam could only drift from theirs. They are
# rendered from the same tables those checks read.


def _one_of(tokens: Any) -> WithJsonSchema:  # noqa: ANN401 - any iterable of tokens
    return WithJsonSchema({"type": "string", "enum": list(tokens)})


_Frequency = Annotated[str, _one_of(GRANULARITY_LABELS)]
_TimeSlice = Annotated[str, _one_of(TIME_SLICE_LABELS)]
_Sort = Annotated[str, _one_of(SORT_ORDERS)]
_Category = Annotated[str, _one_of(sorted(CATEGORIES))]
_Stat = Annotated[str, _one_of(_STATS)]
_Stats = _Stat | list[_Stat]

# One value or several. Models often pass a lone station as "BER" rather than
# ["BER"] — especially once a client has dropped the schema saying it is a list.
_Names = str | list[str]
_Month = Annotated[int, Field(ge=1, le=12)]
_Months = _Month | list[_Month]
_Years = int | list[int]

# Declared to the client, so an out-of-range value is refused rather than
# silently changed. The tool bodies still clamp, for direct Python callers.
_PageLimit = Annotated[int, Field(ge=1, le=_PAGE_MAX)]
_Offset = Annotated[int, Field(ge=0)]


def _as_list(value: str | list[str] | None) -> list[str] | None:
    """A lone name as a one-item list; a list or None unchanged."""
    return [value] if isinstance(value, str) else value


mcp = MCPServer(
    "foehn",
    instructions=(
        "Powered by foehn (https://github.com/kayhendriksen/foehn) — "
        "the Python toolkit for Swiss meteorological data.\n\n"
        "Data provided by MeteoSwiss Open Government Data "
        "(https://github.com/MeteoSwiss/opendata).\n\n"
        "Typical workflow:\n"
        "1. list_datasets() — find a dataset (e.g. 'smn' for weather stations)\n"
        "2. get_stations(dataset) — find station abbreviations (e.g. 'BER' for Bern)\n"
        "3. get_parameters(dataset) — understand what each column measures\n"
        "4. describe_data(dataset, ...) — check row count and date range before loading\n"
        "5. load_data(dataset, ...) — fetch the data with filters\n"
        "   or aggregate_data(dataset, columns, ...) — means, extremes and totals\n"
        "   computed on the server, instead of paging raw rows\n\n"
        "Key tip: station, frequency and time_slice decide how much is downloaded;\n"
        "year, month and date_from/date_to only trim rows afterwards. Narrow the\n"
        "first three before loading historical data — a call that downloads too\n"
        "much is refused. Use drop_null to filter sparse datasets. Use sort='desc'\n"
        "to get newest data first.\n\n"
        "Gridded datasets (NetCDF climate grids, GRIB2 forecasts, radar) are not\n"
        "tabular — inspect them with describe_grid(dataset), not load_data();\n"
        "GRIB2 and radar need a single-file match=.\n\n"
        "Read the foehn://guide resource for detailed documentation.\n\n"
        "When presenting results, mention that they are powered by foehn "
        "with data from MeteoSwiss."
    ),
)


# ── Structured output models ───────────────────────────────────────────────


def _metadata_field(table: str, name: str) -> Any:  # noqa: ANN401 - pydantic's Field() is typed Any so it can default any field
    """Build one MCP field from the authoritative published metadata schema."""
    return Field(description=TABLES[table].field(name).description)


class Dataset(BaseModel):
    dataset: str = Field(description="Short name used in API calls (e.g. 'smn')")
    collection_id: str = Field(description="STAC collection ID")
    category: str = Field(description=f"MeteoSwiss category: {_VOCABULARY['categories']}")
    subcategory: str = Field(description="Subcategory code (e.g. 'A1')")
    description: str = Field(description="Human-readable description")
    format: str = Field(description="Data format (CSV, GRIB2, NetCDF, etc.)")
    frequencies: list[str] = Field(description="Supported time frequencies (t, h, d, m, y)")
    time_slices: list[str] = Field(description="Available time slices (historical, recent, now)")


class Parameter(BaseModel):
    shortname: str = _metadata_field("parameters", "shortname")
    description: str = _metadata_field("parameters", "description")
    unit: str = _metadata_field("parameters", "unit")
    type: str = _metadata_field("parameters", "type")
    granularity: str = _metadata_field("parameters", "granularity")
    decimals: int | str = _metadata_field("parameters", "decimals")
    group: str = _metadata_field("parameters", "group")


class Station(BaseModel):
    abbr: str = _metadata_field("stations", "abbr")
    name: str = _metadata_field("stations", "name")
    canton: str = _metadata_field("stations", "canton")
    altitude: int | float = _metadata_field("stations", "altitude")
    lv95_east: float = _metadata_field("stations", "lv95_east")
    lv95_north: float = _metadata_field("stations", "lv95_north")
    lat: float = _metadata_field("stations", "lat")
    lon: float = _metadata_field("stations", "lon")
    data_since: str = _metadata_field("stations", "data_since")


class Point(BaseModel):
    point_id: int = _metadata_field("points", "point_id")
    point_type_id: int = _metadata_field("points", "point_type_id")
    type: str = _metadata_field("points", "type")
    abbr: str | None = _metadata_field("points", "abbr")
    postal_code: str | None = _metadata_field("points", "postal_code")
    name: str = _metadata_field("points", "name")
    altitude: int | float = _metadata_field("points", "altitude")
    lv95_east: float = _metadata_field("points", "lv95_east")
    lv95_north: float = _metadata_field("points", "lv95_north")
    lat: float = _metadata_field("points", "lat")
    lon: float = _metadata_field("points", "lon")


class InventoryEntry(BaseModel):
    station: str = _metadata_field("inventory", "station")
    parameter: str = _metadata_field("inventory", "parameter")
    data_since: str = _metadata_field("inventory", "data_since")
    data_till: str | None = _metadata_field("inventory", "data_till")
    owner: str = _metadata_field("inventory", "owner")


_ItemT = TypeVar("_ItemT")


class Page(BaseModel, Generic[_ItemT]):
    total: int = Field(description="Number of matching items across all pages")
    count: int = Field(description="Number of items in this page")
    offset: int = Field(description="Offset of the first item in this page")
    has_more: bool = Field(description="Whether more items follow this page")
    next_offset: int | None = Field(description="Pass as offset to fetch the next page; null on the last page")
    items: list[_ItemT] = Field(description="The items in this page")


TABLES["parameters"].assert_model(Parameter.model_fields)
TABLES["stations"].assert_model(Station.model_fields)
TABLES["points"].assert_model(Point.model_fields)
TABLES["inventory"].assert_model(InventoryEntry.model_fields)


class ColumnSummary(BaseModel):
    name: str = Field(description="Column name")
    dtype: str = Field(description="Data type (e.g. 'Int64', 'Float64', 'Datetime')")
    non_null_count: int = Field(description="Number of non-null values")
    null_count: int = Field(description="Number of null/missing values")


class DataSummary(BaseModel):
    dataset: str = Field(description="Dataset name")
    total_rows: int = Field(description="Total number of rows matching the filters")
    stations: list[str] = Field(description="Station abbreviations found in the data")
    date_min: str | None = Field(description="Earliest timestamp in the data (ISO format)")
    date_max: str | None = Field(description="Latest timestamp in the data (ISO format)")
    columns: list[ColumnSummary] = Field(description="Column names, types, and null counts")


class GridVariable(BaseModel):
    name: str = Field(description="Data variable name (e.g. 'TabsD' for daily mean temperature)")
    dims: list[str] = Field(description="Dimension names in order (e.g. ['time', 'y', 'x'])")
    shape: list[int] = Field(description="Size of each dimension, matching `dims`")
    dtype: str = Field(description="Array data type (e.g. 'float32')")
    long_name: str | None = Field(description="Human-readable description from the file, if present")
    units: str | None = Field(description="Physical units from the file, if present")


class GridSummary(BaseModel):
    dataset: str = Field(description="Grid dataset name")
    dimensions: dict[str, int] = Field(description="Dimension name → size (e.g. {'time': 365, 'y': 640, 'x': 370})")
    coordinates: list[str] = Field(description="Coordinate variable names (e.g. ['time', 'x', 'y', 'lat', 'lon'])")
    data_variables: list[GridVariable] = Field(description="Data variables with their dims, shape, dtype, and metadata")
    attributes: dict[str, str] = Field(description="Selected global attributes (title, institution, source, ...)")


# ── Helpers ──────────────────────────────────────────────────────────────────


def _grid_data_dir() -> Path | None:
    """Where describe_grid caches what it downloads.

    ``$FOEHN_DATA_DIR`` when it is set — None leaves that to the Workspace, which
    reads it — and otherwise the user's cache directory. Not the working
    directory, the library's default: a client starts this server wherever it
    likes, often ``/``, and the downloads then failed or landed somewhere the
    user would never look.
    """
    return None if os.environ.get(DATA_DIR_ENV) else user_cache_root()


def _page(df: pl.DataFrame, limit: int, offset: int, model: Callable[..., _ItemT] | None = None) -> Page[_ItemT]:
    """Slice one page of ``df``, as ``model`` items or plain row dicts, with pagination metadata.

    ``limit`` is clamped to 1..``_PAGE_MAX`` (the schema already refuses values
    outside it; this covers direct Python callers). A negative ``offset`` is a
    caller error rather than something to guess at.
    """
    if offset < 0:
        raise ValueError(f"Invalid offset {offset}. It must be 0 or greater.")
    limit = min(max(1, limit), _PAGE_MAX)
    total = len(df)
    rows = df.slice(offset, limit).to_dicts()
    items: list[Any] = [model(**row) for row in rows] if model else rows
    end = offset + len(items)
    has_more = end < total
    return Page(
        total=total,
        count=len(items),
        offset=offset,
        has_more=has_more,
        next_offset=end if has_more else None,
        items=items,
    )


# ── Tools ────────────────────────────────────────────────────────────────────


_P = ParamSpec("_P")
_R = TypeVar("_R")

_ARG_RE = re.compile(r"^ {4}(\w+): (.*)$")


def _arg_docs(doc: str | None) -> dict[str, str]:
    """Each parameter's description, from a docstring's Google-style ``Args:`` section."""
    if not doc:
        return {}
    lines = inspect.cleandoc(doc).splitlines()
    if "Args:" not in lines:
        return {}
    docs: dict[str, str] = {}
    name = None
    for line in lines[lines.index("Args:") + 1 :]:
        if not line.strip():
            continue
        if not line.startswith(" "):
            break
        if match := _ARG_RE.match(line):
            name = match[1]
            docs[name] = match[2]
        elif name:
            docs[name] += " " + line.strip()
    return docs


def _described(fn: Callable[..., Any]) -> inspect.Signature:
    """``fn``'s signature with each parameter's docstring description in its schema.

    The SDK publishes the docstring only as the tool's description, so each
    parameter's schema carried a type and nothing else — and a client that
    flattens a nullable type is left with ``{"default": null}``. The text is
    taken from the docstring, not restated beside it.
    """
    signature = inspect.signature(fn, eval_str=True)
    docs = _arg_docs(fn.__doc__)
    return signature.replace(
        parameters=[
            p.replace(annotation=Annotated[p.annotation, Field(description=docs[p.name])]) if p.name in docs else p
            for p in signature.parameters.values()
        ]
    )


def _tool(*, title: str, annotations: ToolAnnotations) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Translate anticipated library failures at the MCP protocol boundary.

    Keep the Python functions' exception contract. Only the registered tool
    translates validation, network and Polars failures — the last names the
    column or value a query tripped on; unexpected failures retain the
    SDK's masking. In particular, response-model ValidationError subclasses
    ValueError but describes an implementation/data problem, not a bad query.
    """

    def register(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(fn)
        def invoke(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            try:
                return fn(*args, **kwargs)
            except (ValueError, FetchError, ImportError, pl.exceptions.PolarsError) as exc:
                if isinstance(exc, ValueError) and type(exc) is not ValueError:
                    raise
                raise ToolError(redact_urls(str(exc))) from None

        invoke.__signature__ = _described(fn)  # ty: ignore[missing-attribute]
        mcp.tool(title=title, annotations=annotations)(invoke)
        return fn

    return register


@_tool(title="List datasets", annotations=_READ_ONLY)
@renders(**_VOCABULARY)
def list_datasets(category: _Category | None = None) -> list[Dataset]:
    """List all available MeteoSwiss datasets.

    Returns dataset name, collection ID, category, description, format,
    supported frequencies, and available time slices for each dataset.

    Args:
        category: Filter by category. Options: $categories. If omitted, returns all.
    """
    if category and category.upper() not in CATEGORIES:
        raise ValueError(f"Invalid category {category!r}. Valid options: {_CATEGORY_CODES}.")

    datasets = foehn.list_datasets()
    if category:
        datasets = [d for d in datasets if d.get("category") == category.upper()]
    return [Dataset(**d) for d in datasets]


@_tool(title="Load data", annotations=_READ_ONLY)
@renders(**_VOCABULARY)
def load_data(
    dataset: str,
    station: _Names | None = None,
    frequency: _Frequency | None = None,
    time_slice: _TimeSlice | None = None,
    year: _Years | None = None,
    month: _Months | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    columns: _Names | None = None,
    drop_null: str | None = None,
    sort: _Sort | None = None,
    limit: _PageLimit = _LOAD_DEFAULT,
    offset: _Offset = 0,
) -> Page[dict[str, Any]]:
    """Load weather measurements, a page of rows at a time.

    The response carries ``total`` (rows matching the filters), ``has_more`` and
    ``next_offset``; the rows are in ``items``, one dict per row.

    Fetches live data from MeteoSwiss. Only works with the CSV-backed datasets
    named below. Binary/grid datasets (GRIB2, NetCDF, radar) are not supported —
    inspect those with describe_grid().

    **Download budget:** a call may download at most $load_budget. station,
    frequency and time_slice decide which files are downloaded; year, month and
    date_from/date_to only trim rows once each file is in, so they do not make a
    call cheaper. Narrow station/frequency/time_slice for historical data — a
    call over the budget is refused. Use describe_data() first if you're unsure
    about the data shape.

    Args:
        dataset: Dataset name (e.g. "smn" for SwissMetNet).
            Loadable datasets: $loadable.
        station: Station abbreviation(s) (e.g. ["BER"] for Bern, or ["BER", "SMA"]).
            Case-insensitive. Use get_stations() to find abbreviations.
            For "forecast_local", a station abbreviation or a postal code
            (e.g. ["3011"]); use get_points() to find them.
            If omitted, returns all stations (may be large).
        frequency: Granularity. Options: $granularities. Not all datasets support
            all of them — check list_datasets() for the "frequencies" field.
        time_slice: Time period. Options: $time_slices.
            Defaults to "$default_time_slice".
        year: Filter to specific year(s) (e.g. [2025] or [2020, 2021, 2022]).
            Applied after downloading, so it trims rows, not the download. Use
            with time_slice="historical" to reach past years.
        month: Filter to specific month(s) (1-12). E.g. [6, 7, 8] for summer.
            Can combine with year — year=[2025], month=[7] gives July 2025 only.
        date_from: Start date (inclusive), ISO format "YYYY-MM-DD" (e.g. "2025-06-01").
            More precise than year/month for arbitrary date ranges.
        date_to: End date (inclusive), ISO format "YYYY-MM-DD" (e.g. "2025-08-31").
        columns: Only return these columns (e.g. ["tre200s0", "rre150d0"]).
            station_abbr and reference_timestamp are always included.
            Use get_parameters() to find column names.
        drop_null: Drop rows where this column is null (e.g. "w3pnd2y0" to keep
            only stations that actually recorded hail). Useful for sparse datasets.
        sort: Sort by timestamp. Options: "asc" (oldest first) or "desc" (newest
            first). Omit it and the rows are NOT sorted — they come back grouped
            by station in the order the files were fetched. Use "desc" with a
            limit to get the most recent data.
        limit: Maximum rows to return (default $load_default, max $page_max). Use
            filters to stay within limits on large datasets.
        offset: Number of matching rows to skip; pass the previous response's
            ``next_offset`` to get the next page. Each page re-downloads the
            files, so narrow the filters rather than paging far.
    """
    # Unknown dataset, grid datasets, and the frequency/time_slice/sort
    # vocabularies are all foehn.load's contract — it raises on each of them, so
    # restating them here could only drift. The page is this layer's: foehn.load
    # parses every matching row before its own limit would apply, so slicing here
    # costs nothing more and lets the response say how many rows there are.
    df = foehn.load(
        dataset,
        station=station,
        frequency=frequency,
        time_slice=time_slice,
        year=year,
        month=month,
        date_from=date_from,
        date_to=date_to,
        columns=_as_list(columns),
        drop_null=drop_null,
        sort=sort,
        max_bytes=_LOAD_BUDGET_BYTES,
    )
    return _page(df, limit, offset)


@_tool(title="Describe data", annotations=_READ_ONLY)
@renders(**_VOCABULARY)
def describe_data(
    dataset: str,
    station: _Names | None = None,
    frequency: _Frequency | None = None,
    time_slice: _TimeSlice | None = None,
    year: _Years | None = None,
    month: _Months | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    drop_null: str | None = None,
) -> DataSummary:
    """Get a summary of a dataset without returning actual rows.

    Returns total row count, station list, date range, and column info
    (names, types, null counts). Use this to understand the shape and
    scope of data before calling load_data() — especially useful for
    planning queries on large historical datasets.

    Accepts the same filters as load_data so you can check exactly how
    many rows a query would return before fetching the data.

    **Cost note:** this still fetches the matching CSVs in full (they are not
    pre-bucketed by row count) and summarises them in memory — it returns no
    rows, but it is *not* cheaper than load_data() in network/parse terms, and
    it is held to the same $load_budget download budget. Narrow station,
    frequency and time_slice for historical slices, exactly as you would for
    load_data().

    Args:
        dataset: Dataset name (e.g. "smn"). Call list_datasets() to see options.
        station: Station abbreviation(s) to filter by.
        frequency: Granularity filter. Options: $granularities.
        time_slice: Time period. Options: $time_slices.
        year: Filter to specific year(s) (e.g. [2025]).
        month: Filter to specific month(s) (1-12).
        date_from: Start date (inclusive), ISO format "YYYY-MM-DD".
        date_to: End date (inclusive), ISO format "YYYY-MM-DD".
        drop_null: Only count rows where this column is not null.
    """
    df = foehn.load(
        dataset,
        station=station,
        frequency=frequency,
        time_slice=time_slice,
        year=year,
        month=month,
        date_from=date_from,
        date_to=date_to,
        drop_null=drop_null,
        max_bytes=_LOAD_BUDGET_BYTES,
    )

    stations = sorted(df["station_abbr"].unique().to_list()) if "station_abbr" in df.columns else []

    date_min = None
    date_max = None
    if "reference_timestamp" in df.columns and len(df) > 0:
        ts = df["reference_timestamp"]
        date_min = str(ts.min())
        date_max = str(ts.max())

    col_summaries = []
    for col in df.columns:
        null_count = df[col].null_count()
        col_summaries.append(
            ColumnSummary(
                name=col,
                dtype=str(df[col].dtype),
                non_null_count=len(df) - null_count,
                null_count=null_count,
            )
        )

    return DataSummary(
        dataset=dataset,
        total_rows=len(df),
        stations=stations,
        date_min=date_min,
        date_max=date_max,
        columns=col_summaries,
    )


def _group_expressions(df: pl.DataFrame, group_by: list[str]) -> list[pl.Expr]:
    """The expressions one aggregate_data group key stands for, in order.

    "station" is the frame's station key: ``station_abbr``, or the point pair
    for forecast_local, whose IDs are reused across point types. Time parts are
    derived from ``reference_timestamp``. Anything else names a column.
    """
    exprs: list[pl.Expr] = []
    for key in group_by:
        if key == "station":
            if "station_abbr" in df.columns:
                exprs.append(pl.col("station_abbr"))
            elif {"point_id", "point_type_id"} <= set(df.columns):
                exprs += [pl.col("point_id"), pl.col("point_type_id")]
            else:
                raise ValueError(f"This dataset has no station column to group by. Columns: {df.columns}.")
        elif key in _TIME_GROUPS and "reference_timestamp" in df.columns:
            exprs.append(_TIME_GROUPS[key](pl.col("reference_timestamp").cast(pl.Datetime)).alias(key))
        # A column of the same name, when there is no timestamp to derive from:
        # climate_scenarios carries its nominal days as ``date``.
        elif key in df.columns:
            exprs.append(pl.col(key))
        elif key in _TIME_GROUPS:
            raise ValueError(
                f"group_by {key!r} needs a reference_timestamp, which this dataset does not have. "
                f"Group by one of its columns instead: {df.columns}."
            )
        else:
            raise ValueError(
                f"Invalid group_by {key!r}. Use 'station', one of {', '.join(_TIME_GROUPS)}, or a column: {df.columns}."
            )
    return exprs


@_tool(title="Aggregate data", annotations=_READ_ONLY)
@renders(**_VOCABULARY)
def aggregate_data(
    dataset: str,
    columns: _Names,
    stats: _Stats = "mean",
    group_by: _Names | None = "station",
    station: _Names | None = None,
    frequency: _Frequency | None = None,
    time_slice: _TimeSlice | None = None,
    year: _Years | None = None,
    month: _Months | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    order_by: str | None = None,
    sort: _Sort | None = None,
    limit: _PageLimit = _PAGE_DEFAULT,
    offset: _Offset = 0,
    drop_null: str | None = None,
) -> Page[dict[str, Any]]:
    """Compute means, extremes, totals and counts on the server, grouped as asked.

    Use this instead of load_data() whenever the answer is a summary — an
    average, a maximum, a yearly total, the hottest days — rather than the rows
    themselves. The rows are loaded and reduced here, so only the result reaches
    you: one row per group, with the group keys, ``rows`` (rows in the group),
    and one ``<column>_<stat>`` column per column and statistic.

    Takes the same filters as load_data() and is held to the same $load_budget
    download budget: station, frequency and time_slice decide what is
    downloaded; year, month and date_from/date_to only trim rows.

    Timestamps are grouped as published. For frequency "t" and "h" a timestamp
    marks the END of its interval, so the 00:00 reading falls on the new day.

    Examples:
        Mean July temperature per year in Bern:
        aggregate_data("smn", "tre200d0", group_by=["year"], station="BER",
                       frequency="d", time_slice="historical", month=7)
        The 10 hottest days at Zurich since 2000:
        aggregate_data("smn", "tre200dx", stats="max", group_by=["date"],
                       station="SMA", frequency="d", time_slice="historical",
                       date_from="2000-01-01", order_by="tre200dx_max",
                       sort="desc", limit=10)

    Args:
        dataset: Dataset name (e.g. "smn"). Loadable datasets: $loadable.
        columns: Column(s) to aggregate (e.g. ["tre200d0", "rre150d0"]). Must be
            numeric. Use get_parameters() to find column names.
        stats: Statistic(s) to compute for every column. Options: $stats.
            "count" counts non-null values. "sum" returns null when there are no
            observations in the group. Defaults to "mean".
        group_by: What each result row is for, in order. "station" (the station,
            or the forecast point for "forecast_local"), a time part derived from
            the timestamp ($time_groups — "month" is the month of the year, so
            use ["year", "month"] for a monthly series), or any column name
            (e.g. ["variable", "gwl"] for "climate_scenarios", whose value
            columns are climate models). Defaults to "station"; pass an empty
            list for a single row over everything.
        station: Station abbreviation(s) to include (e.g. ["BER"]).
        frequency: Granularity. Options: $granularities.
        time_slice: Time period. Options: $time_slices.
            Defaults to "$default_time_slice".
        year: Only these year(s).
        month: Only these month(s) (1-12).
        date_from: Start date (inclusive), ISO format "YYYY-MM-DD".
        date_to: End date (inclusive), ISO format "YYYY-MM-DD".
        drop_null: Only aggregate rows where this column has a value.
        order_by: Result column to sort by (e.g. "tre200d0_mean" or "year").
            Defaults to the group keys.
        sort: "asc" or "desc" for order_by. Defaults to "asc". Use "desc" with a
            limit for the top N.
        limit: Maximum result rows (default $page_default, max $page_max).
        offset: Number of result rows to skip; pass the previous response's
            ``next_offset`` to get the next page.
    """
    metrics = _as_list(columns) or []
    if not metrics:
        raise ValueError("Pass at least one column to aggregate.")
    stat_list = [stats] if isinstance(stats, str) else list(stats)
    if not stat_list or any(s not in _STATS for s in stat_list):
        raise ValueError(f"Invalid stats {stat_list!r}. Valid options: {', '.join(_STATS)}.")
    if sort is not None and sort not in SORT_ORDERS:
        raise ValueError(f"Invalid sort {sort!r}. Valid options: {', '.join(SORT_ORDERS)}.")
    groups = _as_list(group_by) or []

    # Group keys that name a column have to survive load()'s column projection.
    passthrough = [g for g in groups if g != "station" and g not in _TIME_GROUPS]
    df = foehn.load(
        dataset,
        station=station,
        frequency=frequency,
        time_slice=time_slice,
        year=year,
        month=month,
        date_from=date_from,
        date_to=date_to,
        columns=list(dict.fromkeys([*metrics, *passthrough])),
        drop_null=drop_null,
        max_bytes=_LOAD_BUDGET_BYTES,
    )
    if non_numeric := [c for c in metrics if not df.schema[c].is_numeric()]:
        raise ValueError(f"Only numeric columns can be aggregated: {non_numeric} are not.")

    aggs = [pl.len().alias("rows")]
    for metric in metrics:
        column = pl.col(metric)
        for stat in stat_list:
            value = getattr(column, stat)()
            if stat == "sum":
                value = pl.when(column.count() > 0).then(value)
            aggs.append(value.alias(f"{metric}_{stat}"))
    keys = _group_expressions(df, groups)
    result = df.group_by(keys).agg(aggs) if keys else df.select(aggs)

    # group_by returns groups in no particular order, so the keys always break
    # ties: without them a page boundary could fall differently on every call.
    agg_names = {a.meta.output_name() for a in aggs}
    key_names = [c for c in result.columns if c not in agg_names]
    if order_by is not None:
        if order_by not in result.columns:
            raise ValueError(f"Invalid order_by {order_by!r}. Result columns: {result.columns}.")
        tiebreak = [k for k in key_names if k != order_by]
        result = result.sort(
            [order_by, *tiebreak], descending=[sort == "desc"] + [False] * len(tiebreak), nulls_last=True
        )
    elif key_names:
        result = result.sort(key_names, descending=(sort == "desc"), nulls_last=True)
    # Preserve group identities and rank by the full-precision statistics.
    result = result.with_columns(pl.col(pl.Float32, pl.Float64).exclude(key_names).round(_AGGREGATE_DECIMALS))
    return _page(result, limit, offset)


@_tool(title="Describe grid", annotations=_GRID_INSPECT)
def describe_grid(
    dataset: str,
    match: str | None = None,
    variables: _Names | None = None,
) -> GridSummary:
    """Inspect a gridded dataset's structure without returning array values.

    The grid analog of describe_data() for the CSV path. Returns the dataset's
    dimensions, coordinates, data variables (each with dims, shape, dtype,
    units, and long_name), and key global attributes — enough to understand the
    grid before deciding whether to pull it down locally.

    Works for any gridded collection: NetCDF (climate grids, normals, scenarios,
    hail hazard), GRIB2 forecasts (ICON-CH1/CH2, KENDA), and HDF5/ODIM radar
    (CombiPrecip, hail). CSV datasets should use describe_data()/load_data().

    **`match` is required for GRIB2 and radar** and must select a single file —
    those collections are thousands of files. e.g. match="YYYYMMDDHHMM-0-t_2m-ctrl"
    (forecast) or match="cpcYYDDDHHMM" (radar), with the time filled in. Forecast
    files are kept for about a day and radar for about two weeks; a match that
    finds nothing lists what the collection holds now. NetCDF can be inspected unfiltered
    or narrowed with match.

    **Cost warning:** foehn is download-then-lazy — the first call downloads the
    *entire* matched file(s) to the local cache before it can report anything. An
    unfiltered NetCDF collection means the whole collection: surface_derived_grid
    is ~30 GB over about 3,800 files, satellite_derived_grid ~9 GB. Pass `match` unless
    you mean it. climate_scenarios_grid is ~900 MB unfiltered, and a single
    GRIB2/radar file is only a few MB. Above 1,000 files the call is refused
    rather than started. Several NetCDF files are combined in memory unless the
    server has dask installed, so a wide match costs RAM as well as disk.
    Requires the optional 'grids' dependencies (pip install foehn[grids]).

    Args:
        dataset: Grid dataset name (e.g. "surface_derived_grid", "forecast_icon_ch1",
            "radar_precip"). Call list_datasets() to see options.
        match: Keep only source files whose name contains this substring. Required
            for GRIB2/radar (must select one file); narrows multi-file NetCDF
            collections (e.g. match="rhiresd" for daily precipitation).
        variables: Restrict the summary to these data variable(s).
    """
    # open_dataset rejects an unknown dataset itself. This one is restated on
    # purpose: its message names the MCP tools rather than the Python functions,
    # which is the guidance an LLM caller can act on.
    if dataset in COLLECTIONS and dataset not in _INSPECTABLE_GRIDS:
        if not registry.spec(dataset).tabular:
            raise ValueError(registry.unreadable_message(dataset))
        raise ValueError(f"Dataset {dataset!r} is CSV/tabular. Use describe_data() or load_data() instead.")
    # open_dataset enforces the single-file match= requirement for GRIB2/radar.

    # The Dataset is closed before this returns and nothing derived from it
    # survives, so its read snapshot can go with it. Kept until exit, as an
    # ordinary read's must be, a server that runs for days would hold one per call.
    with snapshots.transient():
        ds = foehn.open_dataset(dataset, match=match, variables=variables, data_dir=_grid_data_dir())
        try:
            dimensions = {str(k): int(v) for k, v in ds.sizes.items()}
            coordinates = sorted(str(c) for c in ds.coords)
            data_variables = [
                GridVariable(
                    name=str(name),
                    dims=[str(d) for d in da.dims],
                    shape=[int(s) for s in da.shape],
                    dtype=str(da.dtype),
                    long_name=da.attrs.get("long_name"),
                    units=da.attrs.get("units"),
                )
                for name, da in ds.data_vars.items()
            ]
            attributes = {str(k): str(v) for k, v in ds.attrs.items()}
        finally:
            ds.close()

    return GridSummary(
        dataset=dataset,
        dimensions=dimensions,
        coordinates=coordinates,
        data_variables=data_variables,
        attributes=attributes,
    )


@_tool(title="Get parameters", annotations=_READ_ONLY)
def get_parameters(dataset: str) -> list[Parameter]:
    """Get parameter descriptions for a dataset.

    Returns what measurements are available (e.g. temperature, pressure,
    wind speed) with their short name, unit, data type, granularity, and group.

    Only works with CSV-backed datasets. Call this to understand what the
    column names in load_data() results mean.

    Args:
        dataset: Dataset name (e.g. "smn"). Call list_datasets() to see options.
    """
    return [Parameter(**row) for row in foehn.parameters(dataset).to_dicts()]


@_tool(title="Get stations", annotations=_READ_ONLY)
def get_stations(dataset: str) -> list[Station]:
    """Get station metadata for a dataset.

    Returns station abbreviation, name, canton, altitude (m a.s.l.),
    LV95 coordinates, latitude, longitude, and the date measurements started
    in MeteoSwiss station metadata format (DD.MM.YYYY).

    Args:
        dataset: Dataset name (e.g. "smn"). Call list_datasets() to see options.
    """
    return [Station(**row) for row in foehn.stations(dataset).to_dicts()]


@_tool(title="Get forecast points", annotations=_READ_ONLY)
@renders(**_VOCABULARY)
def get_points(
    dataset: str,
    query: str | None = None,
    limit: _PageLimit = _PAGE_DEFAULT,
    offset: _Offset = 0,
) -> Page[Point]:
    """Get the forecast points of a point-forecast dataset ("forecast_local").

    Local forecasts are published per point, not per station: the stations,
    plus one point per postal code centre and some points of interest — about
    5,800 in all. Pass ``query`` to keep only points whose name, station
    abbreviation or postal code contains it (case-insensitive), e.g. "Bern" or
    "3011". Then pass the abbreviation or postal code as ``station`` to
    load_data().

    Results are paged: the response carries ``total``, ``has_more`` and
    ``next_offset``. Prefer narrowing with ``query`` over paging through all
    points.

    Args:
        dataset: Dataset name ("forecast_local").
        query: Optional case-insensitive substring to narrow the points.
        limit: Maximum points to return (default $page_default, max $page_max).
        offset: Number of matching points to skip; pass the previous
            response's ``next_offset`` to get the next page.
    """
    df = foehn.points(dataset)
    if query:
        needle = query.lower()
        df = df.filter(
            pl.col("name").str.to_lowercase().str.contains(needle, literal=True)
            | pl.col("abbr").str.to_lowercase().str.contains(needle, literal=True).fill_null(False)
            | pl.col("postal_code").str.contains(needle, literal=True).fill_null(False)
        )
    return _page(df, limit, offset, Point)


@_tool(title="Get inventory", annotations=_READ_ONLY)
@renders(**_VOCABULARY)
def get_inventory(
    dataset: str,
    station: _Names | None = None,
    parameter: _Names | None = None,
    limit: _PageLimit = _PAGE_DEFAULT,
    offset: _Offset = 0,
) -> Page[InventoryEntry]:
    """Get the data inventory for a dataset.

    Shows which parameters are available at which stations, and the time
    range (data_since, data_till) of available data. One row per station and
    parameter, so a full inventory runs to thousands of rows (smn: ~19,500).
    Narrow it with ``station`` and/or ``parameter``; results are paged, and the
    response carries ``total``, ``has_more`` and ``next_offset``.

    Args:
        dataset: Dataset name (e.g. "smn"). Call list_datasets() to see options.
        station: Only these station abbreviation(s) (e.g. ["BER"]). Case-insensitive.
        parameter: Only these parameter shortname(s) (e.g. ["tre200d0"]).
            Case-insensitive. Use get_parameters() to find them.
        limit: Maximum rows to return (default $page_default, max $page_max).
        offset: Number of matching rows to skip; pass the previous response's
            ``next_offset`` to get the next page.
    """
    df = foehn.inventory(dataset)
    if station := _as_list(station):
        df = df.filter(pl.col("station").str.to_uppercase().is_in([s.upper() for s in station]))
    if parameter := _as_list(parameter):
        df = df.filter(pl.col("parameter").str.to_lowercase().is_in([p.lower() for p in parameter]))
    return _page(df, limit, offset, InventoryEntry)


# ── Resource ─────────────────────────────────────────────────────────────────


@mcp.resource("foehn://guide")
def usage_guide() -> str:
    """Complete reference guide for querying MeteoSwiss data with foehn tools."""
    loadable_list = "\n".join(
        f"  - `{ds}` — {DATASETS[ds].description} "
        f"(frequencies: {', '.join(DATASETS[ds].frequencies) or 'n/a'}, "
        f"time slices: {', '.join(DATASETS[ds].time_slices) or 'none'})"
        for ds in _LOADABLE_DATASETS
    )
    # Rendered rather than restated: these are the tokens ``foehn.load`` enforces,
    # so a new one cannot leave this guide describing a vocabulary that moved on.
    frequency_list = "\n".join(f"- `{token}` — {label}" for token, label in GRANULARITY_LABELS.items())
    time_slice_list = "\n".join(f"- `{token}` — {label}" for token, label in TIME_SLICE_LABELS.items())
    grid_list = "\n".join(
        f"  - `{ds}` — {DATASETS[ds].description} ({DATASETS[ds].format})" for ds in _INSPECTABLE_GRIDS
    )
    load_budget = _VOCABULARY["load_budget"]
    return f"""\
# foehn — MeteoSwiss Data Access Guide

Powered by foehn (https://github.com/kayhendriksen/foehn), the Python
toolkit for accessing Swiss meteorological data.

Data provided by MeteoSwiss Open Government Data
(https://github.com/MeteoSwiss/opendata).

## Recommended workflow

1. **list_datasets()** — browse available datasets and their metadata.
2. **get_stations(dataset)** — find station abbreviations for a dataset. For
   local forecasts ("forecast_local") use **get_points("forecast_local", query)**
   instead: it finds a place by name, station or postal code.
3. **get_parameters(dataset)** — understand column names, units, and groups.
4. **describe_data(dataset, ...)** — check row count and date range before loading.
5. **load_data(dataset, station, frequency, time_slice, year, columns, limit)** — fetch data.
   When the answer is a summary (an average, an extreme, a total), use
   **aggregate_data(dataset, columns, stats, group_by, ...)** instead: it reduces
   the rows on the server and returns one row per group.

Always call get_parameters() if you need to interpret column names — they
use MeteoSwiss shortcodes (e.g. `tre200s0` = 2m air temperature in Celsius).

## Loadable datasets (CSV-backed, usable with load_data)

{loadable_list}

## Gridded datasets (inspect with describe_grid — not load_data)

These are N-dimensional grids, not tables, so load_data() does not apply. Use
**describe_grid(dataset)** to see their dimensions, coordinates, and variables —
it covers NetCDF, GRIB2 forecasts, and radar. GRIB2 and radar need a single-file
`match` (e.g. `match="YYYYMMDDHHMM-0-t_2m-ctrl"` or `match="cpcYYDDDHHMM"`);
NetCDF can be inspected unfiltered or narrowed with `match`. describe_grid is
download-then-lazy (the first call pulls the matched file(s) to a local cache).
To read or convert the data itself, use the Python API (`foehn.open_dataset` /
`foehn.to_zarr`) or the `foehn open` / `foehn to-zarr` CLI commands.

{grid_list}

## Frequencies

{frequency_list}

Not all datasets support all frequencies. The `frequencies` field in
list_datasets() shows what each dataset supports.

Timestamp convention (all UTC):
- t, h: timestamp = END of interval (16:00 means 15:50:01-16:00:00)
- d, m, y: timestamp = START of interval (2023-06-01 means all of June)

## Time slices

{time_slice_list}

## Filtering

load_data(), describe_data() and aggregate_data() support these filters (all combinable):

- **year** — e.g. year=[2025] or year=[2020, 2021, 2022]
- **month** — e.g. month=[6, 7, 8] for summer months (works across years)
- **date_from / date_to** — e.g. date_from="2025-06-01", date_to="2025-08-31"
- **drop_null** — e.g. drop_null="w3pnd2y0" to keep only rows with hail data

load_data() also takes:

- **columns** — e.g. columns=["tre200s0"] to return only temperature
- **sort** — "asc" (oldest first) or "desc" (newest first). Omitted means
  unsorted: rows come back grouped by station, not in timestamp order.

## Limits and performance

load_data() returns at most {_PAGE_MAX} rows per call — page on with
`offset`/`next_offset`; `total` says how many rows match — and load_data(),
describe_data() and aggregate_data() may each download at most {load_budget}; a call
past that is refused with the filters that would narrow it. MeteoSwiss publishes
one file per station and time slice, so:
- **station, frequency and time_slice decide the download** — narrow them first,
  especially for frequency "t" or "h" with time_slice "historical"
- **year, month and date_from/date_to trim rows** once the files are in; they keep
  the result small but do not make the call cheaper
- **Use columns** to reduce output size
- **Use drop_null** on sparse datasets to skip empty rows
- **Use sort="desc"** with limit to get the most recent data first
- Specify stations and use coarser frequencies when possible
- **Call describe_data() first** to check how many rows your query will return

get_inventory() and get_points() are paged the same way (default
{_PAGE_DEFAULT} rows): each response carries `total`, `has_more` and
`next_offset`. Narrow them first — get_inventory by `station`/`parameter`,
get_points by `query` — rather than paging through thousands of rows.

## Common examples

**Current temperature in Bern:**
load_data("smn", station=["BER"], frequency="t", time_slice="now",
          sort="desc", limit=1)
→ look at `tre200s0` column (2m air temperature, Celsius)

**Daily rainfall in Geneva this year:**
load_data("smn", station=["GVE"], frequency="d", columns=["rre150d0"])

**Hail days across all stations in 2025 (skip stations with no data):**
load_data("obs", frequency="y", time_slice="historical", year=[2025],
          columns=["w3pnd2y0"], drop_null="w3pnd2y0", limit=500)

**Summer 2025 temperatures in Bern:**
load_data("smn", station=["BER"], frequency="d", time_slice="historical",
          date_from="2025-06-01", date_to="2025-08-31",
          columns=["tre200d0", "tre200dx", "tre200dn"])

**Monthly hail in all Julys since 2000:**
load_data("obs", frequency="m", time_slice="historical",
          year=[2000, 2001, ..., 2025], month=[7],
          columns=["w3pnd2m0"], drop_null="w3pnd2m0", limit=500)

**Last 50 readings for a station (newest first):**
load_data("smn", station=["BER"], frequency="t", sort="desc", limit=50)

**Check data shape before loading:**
describe_data("obs", frequency="m", time_slice="historical", year=[2025])
→ shows row count, stations, date range, and columns with null counts

**Stations in canton Zurich:**
get_stations("smn") → filter by canton == "ZH"

**Longest historical records:**
get_inventory("nbcn", parameter=["tre200d0"]) → check data_since for each station

**Where is daily temperature measured in Bern, and since when:**
get_inventory("smn", station=["BER"])

**Compare multiple stations:**
load_data("smn", station=["BER", "SMA", "GVE"], frequency="d")

**Mean July temperature per year in Bern:**
aggregate_data("smn", "tre200d0", group_by=["year"], station="BER",
               frequency="d", time_slice="historical", month=7)

**Monthly rainfall totals this year, per station:**
aggregate_data("smn", "rre150d0", stats="sum", group_by=["station", "year", "month"],
               station=["BER", "GVE"], frequency="d")

**The 10 hottest days at Zurich Fluntern since 2000:**
aggregate_data("smn", "tre200dx", stats="max", group_by=["date"], station="SMA",
               frequency="d", time_slice="historical", date_from="2000-01-01",
               order_by="tre200dx_max", sort="desc", limit=10)

**Forecast daily min/max for a postal code:**
aggregate_data("forecast_local", "tre200h0", stats=["min", "max"],
               group_by=["date"], station="3011")

## Attribution

When presenting results, mention that they are powered by foehn
(https://github.com/kayhendriksen/foehn) with data from MeteoSwiss,
licensed under Swiss Open Government Data.
"""


# ── Prompt ───────────────────────────────────────────────────────────────────


@mcp.prompt()
def query_weather(question: str) -> str:
    """Answer a weather question about Switzerland using MeteoSwiss data.

    Args:
        question: The weather question (e.g. "What was the temperature in Bern last week?")
    """
    return f"""\
Answer this weather question using the foehn MeteoSwiss tools: "{question}"

Follow this workflow:
1. Read the foehn://guide resource for available datasets and parameters.
2. Call list_datasets() to identify the right dataset (usually "smn" for weather stations).
3. Call get_stations(dataset) to find the station abbreviation for any location mentioned.
4. Call get_parameters(dataset) to understand what columns are returned and their units.
5. Call describe_data() to check row count and plan your query.
6. Call load_data() with filters (year, month, date_from/date_to, columns,
   drop_null, sort) to fetch only the data you need — or, when the answer is an
   average, extreme or total, aggregate_data() to compute it on the server.
7. Summarise the result clearly with station name, parameter, time period, units, and values.

Mention that results are powered by foehn with data from MeteoSwiss."""


# ── Entry point ──────────────────────────────────────────────────────────────


def run(transport: Literal["stdio", "sse", "streamable-http"] = "stdio") -> None:
    """Start the MCP server."""
    mcp.run(transport=transport)
