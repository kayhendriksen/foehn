"""The three tabular read paths, and the query they all take.

``download`` and ``convert`` route through :mod:`foehn.registry`; loading used to
route through an if-ladder in ``api`` instead, because hoisting the readers into
the registry would have inverted ``registry → api``. The fix was not to hoist but
to drop: these readers depend on ``assets``, ``archives``, ``meteocsv`` and
``fetch``, never on ``api``, so they sit *below* the registry and
:class:`~foehn.registry.KindSpec` can carry a ``load`` adapter beside its
``download`` and ``convert`` ones. All three pipeline stages now route the
same way.

Each :class:`Reader` fetches, parses and then finishes its frame: the filters
that apply uniformly — ``drop_null``, ``columns``, ``sort``, ``limit`` and the
calendar predicates — run in :meth:`Reader.finish`. They used to run in
``api.load`` instead, which meant ``registry.load`` handed back a half-filtered
frame and the two schema facts that pass needs, ``key_columns`` and
``sort_column``, sat on ``KindSpec`` where only ``api`` ever read them.
"""

from __future__ import annotations

import io
import re
import threading
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

import polars as pl

from foehn._urls import asset_filename
from foehn.archives import check_zip_size
from foehn.assets import assets_of, collection_assets, hrefs, select
from foehn.collections import COLLECTIONS, DEFAULT_TIME_SLICE, forecast_parameter_from_filename
from foehn.fetch import DEFAULT_WORKERS, Fetcher, worker_pool
from foehn.meteocsv import (
    decode_meteoswiss_csv,
    derive_timestamp,
    indoor_station,
    parse_climate_scenarios_csv,
    parse_csv_bytes,
    parse_forecast_points,
    parse_indoor_csv,
    parse_metadata_types,
    source_columns_for,
    utf8_meteoswiss_csv,
)

# A ``date_to`` of exactly "YYYY-MM-DD" names a whole day, not its midnight.
_BARE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# The ``sort`` vocabulary ``Filters`` enforces, for every front end to render from.
SORT_ORDERS = ("asc", "desc")


@dataclass(frozen=True)
class Filters:
    """One load query, normalised.

    The eleven filter arguments used to be spelled out at every level: the public
    ``load``, each of the three readers, both shared filter passes, the CLI's
    kwargs ladder and both MCP tools. Packing them once — behind the public
    signature, which is unchanged — means the readers take one parameter, and the
    station/granularity normalisation that was written out three times happens
    here instead.
    """

    stations: frozenset[str] | None = None
    """Lowercased station abbreviations, or None for no filter."""

    granularities: frozenset[str] | None = None
    """Lowercased granularity codes, or None for no filter."""

    time_slices: tuple[str, ...] = (DEFAULT_TIME_SLICE,)
    year: tuple[int, ...] | None = None
    month: tuple[int, ...] | None = None
    date_from: str | None = None
    date_to: str | None = None
    columns: tuple[str, ...] | None = None
    drop_null: str | None = None
    sort: str | None = None
    limit: int | None = None
    workers: int = DEFAULT_WORKERS
    max_bytes: int | None = None
    """Refuse the query once its data files have downloaded more than this. None: no ceiling."""

    @classmethod
    def build(
        cls,
        *,
        station: str | list[str] | None = None,
        frequency: str | list[str] | None = None,
        time_slice: str | list[str] | None = None,
        year: int | list[int] | None = None,
        month: int | list[int] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        columns: str | list[str] | None = None,
        drop_null: str | None = None,
        sort: str | None = None,
        limit: int | None = None,
        workers: int = DEFAULT_WORKERS,
        max_bytes: int | None = None,
    ) -> Filters:
        """Normalise the public keyword arguments into one value.

        An empty list means "no filter", not "match nothing" — the latter is
        never what a caller wants, and the MCP layer used to strip empty lists on
        ``load()``'s behalf. The archive and preamble readers used to read an
        empty list the other way and error out; they now agree with the main path.
        """
        months = _as_tuple(month)
        start = _parse_date_bound(date_from, "date_from")
        end = _parse_date_bound(date_to, "date_to")
        filters = cls(
            stations=_lower_set(station),
            granularities=_lower_set(frequency),
            time_slices=_as_tuple(time_slice) or (DEFAULT_TIME_SLICE,),
            year=_as_tuple(year),
            month=months,
            date_from=_normalized_date_bound(date_from, start),
            date_to=_normalized_date_bound(date_to, end),
            columns=_as_tuple(columns or None),
            drop_null=drop_null,
            sort=sort,
            limit=limit,
            workers=workers,
            max_bytes=max_bytes,
        )
        filters.validate()
        return filters

    def validate(self) -> None:
        """Validate the query at any entry seam, including direct construction."""
        if self.month is not None and (
            invalid_months := sorted({value for value in self.month if not 1 <= value <= 12})
        ):
            raise ValueError(f"Invalid month {invalid_months}. Valid options: 1 through 12.")
        if self.sort is not None and self.sort not in SORT_ORDERS:
            raise ValueError(f"Invalid sort {self.sort!r}. Valid options: {', '.join(SORT_ORDERS)}.")
        if self.limit is not None and self.limit < 0:
            raise ValueError("limit must be zero or greater.")
        if self.workers < 1:
            raise ValueError("workers must be greater than zero.")
        if self.max_bytes is not None and self.max_bytes < 1:
            raise ValueError("max_bytes must be greater than zero, or None for no ceiling.")
        start = _parse_date_bound(self.date_from, "date_from")
        end = _parse_date_bound(self.date_to, "date_to")
        if start is not None and end is not None and self.date_to is not None:
            # A bare date_to is the whole of that day — apply_time_filters bounds
            # it at the next midnight — so a date_from later that day is inside
            # it. Compared against midnight, the valid query was refused.
            if _BARE_DATE_RE.match(self.date_to):
                end += timedelta(days=1)
                out_of_order = start >= end
            else:
                out_of_order = start > end
            if out_of_order:
                raise ValueError("date_from must be before or equal to date_to.")

    @property
    def has_calendar_filter(self) -> bool:
        """Whether any of the calendar predicates was asked for."""
        return any(x is not None for x in (self.year, self.month, self.date_from, self.date_to))


def _lower_set(value: str | list[str] | None) -> frozenset[str] | None:
    if not value:
        return None
    # Stripped: MeteoSwiss's station tables pad some codes ("NABZUE "), and a
    # code read from ``stations()`` has to match the item it names.
    return frozenset(v.strip().lower() for v in ([value] if isinstance(value, str) else value))


def _as_tuple(value: str | int | Iterable[str] | Iterable[int] | None) -> tuple[Any, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, int)):
        return (value,)
    return tuple(value) or None


def _parse_date_bound(value: str | None, label: str) -> datetime | None:
    """Validate an ISO date/datetime and return a comparable UTC-naive value."""
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{label} must be an ISO date or datetime, got {value!r}.") from None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def _normalized_date_bound(value: str | None, parsed: datetime | None) -> str | None:
    """Spell a whole day as YYYY-MM-DD; express datetimes as UTC-naive for Polars."""
    if value is None or parsed is None:
        return None
    try:
        # Every ISO spelling of a day, not only the dashed one: "20250831" read
        # as a datetime is that day's midnight, which drops the day's readings.
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return parsed.isoformat()


class ReadAdapter(Protocol):
    """How one :class:`~foehn.collections.DatasetKind` fetches and parses its frame."""

    def __call__(self, dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame: ...


def _require_columns(df: pl.DataFrame, names: list[str], label: str) -> None:
    """Raise ValueError naming any of *names* the loaded frame doesn't have.

    Silently ignoring an unknown column turns a mistyped MeteoSwiss shortcode
    (``tre200dO`` for ``tre200d0``) into a plausible-looking wrong answer: the
    ``columns`` filter returns only the always-kept key columns, and
    ``drop_null`` keeps every null row it was asked to remove. Both are worth an
    error, especially on the MCP surface where the caller is an LLM guessing
    parameter names.
    """
    missing = [n for n in names if n not in df.columns]
    if not missing:
        return
    available = ", ".join(sorted(df.columns))
    raise ValueError(f"Unknown column(s) {missing} in {label}=. This dataset has: {available}")


@dataclass(frozen=True)
class Reader:
    """How one tabular :class:`~foehn.collections.DatasetKind` becomes a DataFrame.

    Constructed in :data:`~foehn.registry.KINDS`, exactly as
    :class:`~foehn.grids.GridReader` is. ``key_columns`` and ``sort_column`` used
    to sit on :class:`~foehn.registry.KindSpec` instead — they are facts about
    the frame a reader produces, and they lived a layer above the reader only
    because the post-filter did. Both are here now, so the reader finishes its
    own frame and ``registry.load`` hands back a complete one.
    """

    read: ReadAdapter
    """Fetches and parses. The only part that differs between kinds."""

    key_columns: tuple[str, ...] = ("station_abbr", "reference_timestamp")
    """Columns an explicit ``columns=`` selection always keeps."""

    sort_column: str = "reference_timestamp"
    """What ``sort=`` orders by. The nominal-date kind has no real timestamp."""

    def finish(self, df: pl.DataFrame, filters: Filters) -> pl.DataFrame:
        """Apply the row/column filters that are the same for every kind.

        Uniform, which is why it is one method rather than part of each
        ``read``: ``read_standard`` applies the time filters per CSV to bound
        peak memory, and everything else happens once, here, on the concatenated
        frame. ``drop_null`` deliberately runs only here — a frame missing that
        column keeps every row, while after a diagonal concat the column exists
        as null across those rows and they are dropped.
        """
        df = apply_time_filters(df, filters)
        if filters.drop_null:
            _require_columns(df, [filters.drop_null], "drop_null")
            df = df.filter(pl.col(filters.drop_null).is_not_null())
        if filters.sort in ("asc", "desc"):
            df = df.sort(self.sort_column, descending=(filters.sort == "desc"))
        if filters.columns:
            _require_columns(df, list(filters.columns), "columns")
            keep = [c for c in self.key_columns if c in df.columns]
            keep += [c for c in filters.columns if c not in keep]
            df = df.select(keep)
        if filters.limit is not None:
            df = df.head(filters.limit)
        return df


# --- Shared row predicates ---


def apply_time_filters(df: pl.DataFrame, filters: Filters) -> pl.DataFrame:
    """Apply the timestamp row predicates, on one parsed CSV or on the concatenation.

    ``read_standard`` runs these on each CSV as it is parsed, instead of only on
    the concatenated result. These are all per-row predicates, so filtering early
    is equivalent — but it bounds peak memory by the largest single station file
    rather than by the whole matched set. ``drop_null`` deliberately stays in the
    post-filter: a frame missing that column keeps every row here, while after a
    diagonal concat the column exists as null across those rows and they are
    dropped.
    """
    ts = "reference_timestamp"
    if filters.year is not None:
        df = df.filter(pl.col(ts).dt.year().is_in(list(filters.year)))
    if filters.month is not None:
        df = df.filter(pl.col(ts).dt.month().is_in(list(filters.month)))
    # Cast the timestamp column to Datetime before comparing: some daily/monthly
    # files parse ``reference_timestamp`` as a Date, and comparing Date vs the
    # Datetime literal would raise. Date→Datetime and Datetime→Datetime are both safe.
    if filters.date_from is not None:
        df = df.filter(pl.col(ts).cast(pl.Datetime) >= pl.lit(filters.date_from).str.to_datetime())
    if filters.date_to is not None:
        bound = pl.lit(filters.date_to).str.to_datetime()
        if _BARE_DATE_RE.match(filters.date_to):
            # A bare "YYYY-MM-DD" means the whole of that day. Comparing <= the
            # parsed midnight is right for d/m/y (timestamps sit at 00:00) but
            # silently drops every 10-minute and hourly reading after 00:00, so
            # bound the day exclusively at the next midnight instead.
            df = df.filter(pl.col(ts).cast(pl.Datetime) < bound.dt.offset_by("1d"))
        else:
            df = df.filter(pl.col(ts).cast(pl.Datetime) <= bound)
    return df


class _Budget:
    """What one query may still download, shared by every worker fetching for it.

    MeteoSwiss's files are per station and slice, and the calendar filters only
    trim rows once a file has been parsed, so a query's network and memory cost
    is set by how many files it selects rather than by the rows it keeps. The
    STAC listing states no file sizes, so the ceiling cannot be checked up
    front: it is spent as files arrive, and every fetch asks first, so the files
    still queued behind the one that crossed it are never requested.
    """

    def __init__(self, dataset: str, limit: int | None) -> None:
        self._dataset = dataset
        self._limit = limit
        self._spent = 0
        self._lock = threading.Lock()

    def check(self) -> None:
        """Refuse before another fetch once the budget is gone."""
        if self._limit is not None and self._spent > self._limit:
            raise self._exceeded()

    def spend(self, body: bytes) -> bytes:
        """Count *body* against the budget and hand it back, or refuse if it crossed it."""
        if self._limit is None:
            return body
        with self._lock:
            self._spent += len(body)
            crossed = self._spent > self._limit
        if crossed:
            raise self._exceeded()
        return body

    def _exceeded(self) -> ValueError:
        limit = self._limit or 0
        return ValueError(
            f"Loading {self._dataset!r} stopped after downloading more than {limit / 1e6:,.1f} MB "
            f"(max_bytes={limit}). year, month and date_from/date_to only trim rows once each file is "
            "downloaded; to download less, narrow the files with station=, frequency= or time_slice=."
        )


def _fetch_frames(fetch_one: Callable[[str], pl.DataFrame], targets: list[str], workers: int) -> list[pl.DataFrame]:
    """Parse each target concurrently.

    The fetcher is safe to share across the pool: it hands each worker thread its
    own session.
    """
    if len(targets) == 1 or workers <= 1:
        return [fetch_one(t) for t in targets]
    with worker_pool(workers) as pool:
        return list(pool.map(fetch_one, targets))


# --- The readers ---


def _refuse_unknown_stations(dataset: str, wanted: frozenset[str] | None, available: set[str], hint: str) -> None:
    """Raise ValueError naming any requested station the dataset does not have.

    Dropped silently, a mistyped code beside a valid one returned the valid
    station alone, which reads like a complete answer. A station that exists but
    publishes nothing for the requested slice or frequency is not an error here.
    An empty listing says nothing about which stations exist, so it is left to
    the reader's own "nothing found" message.
    """
    if wanted is None or not available:
        return
    if unknown := sorted(wanted - available):
        raise ValueError(f"No such station in {dataset!r}: station={unknown}. {hint}")


def _items_for_stations(dataset: str, filters: Filters, fetcher: Fetcher) -> list[dict[str, Any]]:
    """The Collection's items, one per station, narrowed to the requested ones."""
    items = fetcher.items(COLLECTIONS[dataset])
    if filters.stations is None:
        return items
    by_id = [(item.get("id", "").lower(), item) for item in items]
    _refuse_unknown_stations(
        dataset,
        filters.stations,
        {item_id for item_id, _ in by_id},
        f"Use foehn.stations({dataset!r}) to find station abbreviations.",
    )
    return [item for item_id, item in by_id if item_id in filters.stations]


def _metadata_types(dataset: str, fetcher: Fetcher) -> dict[str, type[pl.DataType]]:
    """Read the Collection's dtype declarations once for either CSV Reader."""
    collection_id = COLLECTIONS[dataset]
    metadata_types: dict[str, type[pl.DataType]] = {}
    coll = fetcher.collection(collection_id)
    for asset in collection_assets(coll, suffixes=(".csv",), contains="_meta_parameters"):
        metadata_types = parse_metadata_types(decode_meteoswiss_csv(fetcher.get(asset.href, timeout=60).body))
        break
    return metadata_types


def _read_csv_hrefs(
    dataset: str,
    filters: Filters,
    csv_hrefs: list[str],
    *,
    fetcher: Fetcher,
    metadata_types: dict[str, type[pl.DataType]],
) -> pl.DataFrame:
    """Fetch and normalize already-selected Standard or Forecast CSV Assets."""
    if not csv_hrefs:
        described = (
            f"station={sorted(filters.stations) if filters.stations else None}, "
            f"frequency={sorted(filters.granularities) if filters.granularities else None}, "
            f"time_slice={list(filters.time_slices)}"
        )
        raise ValueError(f"No CSV files found for {dataset!r} with {described}.")

    wanted_columns: set[str] | None = None
    if filters.columns:
        wanted_columns = {"station_abbr", "reference_timestamp", *filters.columns}
        if filters.drop_null:
            wanted_columns.add(filters.drop_null)
        wanted_columns |= source_columns_for(dataset)

    budget = _Budget(dataset, filters.max_bytes)

    def _fetch(href: str) -> pl.DataFrame:
        budget.check()
        body = budget.spend(fetcher.get(href, timeout=60).body)
        frame = parse_csv_bytes(utf8_meteoswiss_csv(body), metadata_types, wanted_columns=wanted_columns)
        frame = derive_timestamp(frame, dataset)
        if "reference_timestamp" in frame.columns:
            frame = apply_time_filters(frame, filters)
        return frame

    df = pl.concat(_fetch_frames(_fetch, csv_hrefs, filters.workers), how="diagonal_relaxed")
    return derive_timestamp(df, dataset)


def read_standard(dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame:
    """Per-station CSVs split by Time slice and Granularity — the main path."""
    metadata_types = _metadata_types(dataset, fetcher)

    items = _items_for_stations(dataset, filters, fetcher)
    csv_hrefs = hrefs(
        select(
            assets_of(items, suffixes=(".csv",)),
            time_slices=list(filters.time_slices),
            granularities=filters.granularities,
        )
    )
    return _read_csv_hrefs(dataset, filters, csv_hrefs, fetcher=fetcher, metadata_types=metadata_types)


def _forecast_points(dataset: str, stations: frozenset[str], fetcher: Fetcher) -> pl.DataFrame:
    """The points a ``station`` filter names, by station abbreviation or postal code.

    Forecast rows carry a point and nothing else that says where they are, so the
    names a caller knows are looked up in the Collection's point table first. A
    point is ``(point_id, point_type_id)``: the ID alone is reused across types,
    and station 641 is not point of interest 641.
    """
    coll = fetcher.collection(COLLECTIONS[dataset])
    keys = ["point_id", "point_type_id"]
    points = pl.DataFrame(schema=dict.fromkeys(keys, pl.Int64))
    unknown = sorted(stations)
    for asset in collection_assets(coll, suffixes=(".csv",), contains="_meta_point"):
        table = parse_forecast_points(fetcher.get(asset.href, timeout=60).body)
        named = pl.col("station_abbr").str.to_lowercase().is_in(stations) | pl.col("postal_code").is_in(stations)
        matched = table.filter(named)
        found = {*matched["station_abbr"].str.to_lowercase(), *matched["postal_code"]}
        unknown = sorted(stations - found)
        points = matched.select(pl.col(keys).cast(pl.Int64))
        break
    if unknown:
        raise ValueError(
            f"No forecast points match station={unknown} in {dataset!r}. "
            f"Use foehn.points({dataset!r}) to find station abbreviations and postal codes."
        )
    return points


def read_forecast(dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame:
    """Newest Forecast run: one row per point and time, every parameter a column.

    Each file of a run is one parameter for every point, so the files are joined
    on point and time rather than stacked — stacked, every row held a single
    parameter and ~23 rows described each point-hour. Items are days, not
    stations, so ``station`` is resolved to points through the point table, and
    ``columns`` decides which parameter files are fetched at all.
    """
    collection_id = COLLECTIONS[dataset]
    metadata_types = _metadata_types(dataset, fetcher)
    items = fetcher.items(collection_id)

    # A forecast item is one day, not one Forecast run, and the newest day can be
    # empty while publication is in progress. Select the newest run by filename.
    items.sort(key=lambda item: item.get("id", ""))
    run = select(assets_of(items, suffixes=(".csv",)), latest_run=True)
    if not run:
        raise ValueError(f"No forecast CSV files found for {dataset!r}.")
    if filters.columns:
        wanted = {*filters.columns, *([filters.drop_null] if filters.drop_null else [])}
        # Narrow only when something is left: a column that names no parameter
        # is reported by the column check in ``finish``, not as a missing run.
        narrowed = [asset for asset in run if forecast_parameter_from_filename(asset.name) in wanted]
        run = narrowed or run
    points = _forecast_points(dataset, filters.stations, fetcher) if filters.stations is not None else None
    budget = _Budget(dataset, filters.max_bytes)

    def _fetch(href: str) -> pl.DataFrame:
        budget.check()
        body = budget.spend(fetcher.get(href, timeout=60).body)
        frame = parse_csv_bytes(utf8_meteoswiss_csv(body), metadata_types)
        if points is not None:
            frame = frame.join(points, on=list(points.columns), how="semi")
        return apply_time_filters(derive_timestamp(frame, dataset), filters)

    return pl.concat(_fetch_frames(_fetch, hrefs(run), filters.workers), how="align")


def read_preamble(dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame:
    """CH2025 climate-scenario CSVs (metadata preamble + wide model table).

    Dates are nominal (0001..0030 on a 365-day calendar), so the calendar-based
    year/month/date filters do not apply here — they are rejected before this is
    reached; ``sort`` orders lexically by the string ``date`` column.
    """
    items = _items_for_stations(dataset, filters, fetcher)
    csv_hrefs = hrefs(assets_of(items, suffixes=(".csv",), excludes="_meta_"))
    if not csv_hrefs:
        stations = sorted(filters.stations) if filters.stations else None
        raise ValueError(f"No climate-scenario CSVs found for {dataset!r} with station={stations}.")

    budget = _Budget(dataset, filters.max_bytes)

    def _fetch(href: str) -> pl.DataFrame:
        budget.check()
        return parse_climate_scenarios_csv(budget.spend(fetcher.get(href, timeout=120).body), asset_filename(href))

    return pl.concat(_fetch_frames(_fetch, csv_hrefs, filters.workers), how="diagonal_relaxed")


def read_archive(dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame:
    """A single ZIP of per-station CSVs (indoor scenarios).

    Unlike the per-station collections, this is a single archive, so the whole
    ZIP is fetched and parsed in memory; the station filter picks which member
    CSVs are parsed.
    """
    items = fetcher.items(COLLECTIONS[dataset])
    archives = assets_of(items, suffixes=(".zip",))
    if not archives:
        raise ValueError(f"No .zip asset found for {dataset!r}.")
    zip_href = archives[0].href

    # One file, so the budget can only refuse it after the fact — but before it
    # is decompressed and parsed, which is where the memory goes.
    archive = _Budget(dataset, filters.max_bytes).spend(fetcher.get(zip_href, timeout=300).body)

    frames: list[pl.DataFrame] = []
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        # Everything below is parsed in memory — refuse a decompression bomb.
        check_zip_size(zf, asset_filename(zip_href))
        # Asked of the names, before any member is read: an unwanted station's
        # CSV is never parsed, and the archive's metadata CSV has no station.
        members = {
            name: station.lower()
            for name in zf.namelist()
            if name.endswith(".csv") and (station := indoor_station(name)) is not None
        }
        available = set(members.values())
        _refuse_unknown_stations(
            dataset, filters.stations, available, f"It has: {', '.join(sorted(available)).upper()}."
        )
        for name, station in members.items():
            if filters.stations is not None and station not in filters.stations:
                continue
            with zf.open(name) as fh:
                frames.append(parse_indoor_csv(fh.read(), name))

    if not frames:
        stations = sorted(filters.stations) if filters.stations else None
        raise ValueError(f"No indoor data found for {dataset!r} with station={stations}.")

    return pl.concat(frames, how="diagonal_relaxed")


__all__ = [
    "SORT_ORDERS",
    "Filters",
    "ReadAdapter",
    "Reader",
    "apply_time_filters",
    "read_archive",
    "read_forecast",
    "read_preamble",
    "read_standard",
]
