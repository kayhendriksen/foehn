"""The three tabular read paths, and the query they all take.

Below :mod:`foehn.registry`, whose rows carry them. Each :class:`Reader` fetches and parses, and
:meth:`Reader.finish` applies the filters that are the same for every kind.
"""

from __future__ import annotations

import contextlib
import io
import threading
import zipfile
import zlib
from collections.abc import Callable, Collection, Generator, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Any, Protocol

import polars as pl

from foehn._urls import asset_filename
from foehn.archives import check_zip_size
from foehn.assets import assets_of, collection_assets, hrefs, select
from foehn.collections import COLLECTIONS, DEFAULT_TIME_SLICE, forecast_parameter_from_filename
from foehn.fetch import DEFAULT_WORKERS, Fetcher, worker_pool
from foehn.meteocsv import (
    decode_meteoswiss_csv,
    indoor_station,
    join_forecast_frames,
    parse_forecast_points,
    parse_metadata_types,
    scan_dataset_csv,
    utf8_meteoswiss_csv,
    with_wider_types,
)

# The ``sort`` vocabulary ``Filters`` enforces, for every front end to render from.
SORT_ORDERS = ("asc", "desc")


@dataclass(frozen=True)
class Filters:
    """One load query, normalised.

    Station and granularity codes are normalised here.
    """

    stations: frozenset[str] | None = None
    """Lowercased station abbreviations, or None for no filter."""

    granularities: frozenset[str] | None = None
    """Lowercased granularity codes, or None for no filter."""

    time_slices: tuple[str, ...] = (DEFAULT_TIME_SLICE,)
    year: tuple[int, ...] | None = None
    month: tuple[int, ...] | None = None
    date_from: datetime | None = None
    """The first instant to keep, UTC without an offset."""

    date_to: datetime | None = None
    """The last instant to keep, likewise. For a bare day, the last one of that day."""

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

        An empty list means "no filter", not "match nothing".
        """
        filters = cls(
            stations=_lower_set(station),
            granularities=_lower_set(frequency),
            time_slices=_as_tuple(time_slice) or (DEFAULT_TIME_SLICE,),
            year=_as_tuple(year),
            month=_as_tuple(month),
            date_from=_parse_date_bound(date_from, "date_from", bare_day=time.min),
            date_to=_parse_date_bound(date_to, "date_to", bare_day=time.max),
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
        if self.date_from is not None and self.date_to is not None and self.date_from > self.date_to:
            raise ValueError("date_from must be before or equal to date_to.")

    @property
    def has_calendar_filter(self) -> bool:
        """Whether any of the calendar predicates was asked for."""
        return any(x is not None for x in (self.year, self.month, self.date_from, self.date_to))


def _lower_set(value: str | list[str] | None) -> frozenset[str] | None:
    if not value:
        return None
    # Stripped, since MeteoSwiss pads some codes in its station tables ("NABZUE ").
    return frozenset(v.strip().lower() for v in ([value] if isinstance(value, str) else value))


def _as_tuple(value: str | int | Iterable[str] | Iterable[int] | None) -> tuple[Any, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, int)):
        return (value,)
    return tuple(value) or None


def _parse_date_bound(value: str | None, label: str, *, bare_day: time) -> datetime | None:
    """Parse an ISO date or datetime as UTC without an offset, as the timestamps are.

    A day on its own means all of it, so it is read at *bare_day*: midnight would cut off the
    readings of a ``date_to`` day.
    """
    if value is None:
        return None
    with contextlib.suppress(ValueError):
        return datetime.combine(date.fromisoformat(value), bare_day)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{label} must be an ISO date or datetime, got {value!r}.") from None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


class ReadAdapter(Protocol):
    """How one :class:`~foehn.collections.DatasetKind` fetches and parses its frame."""

    def __call__(self, dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame: ...


def _require_columns(available: Iterable[str], names: Iterable[str], label: str) -> None:
    """Raise ValueError naming any of *names* that are not among the *available* columns.

    Ignored, a mistyped shortcode (``tre200dO`` for ``tre200d0``) would give an answer that looks
    right: only the key columns, or every row ``drop_null`` should have removed.
    """
    known = set(available)
    missing = [n for n in names if n not in known]
    if missing:
        raise ValueError(f"Unknown column(s) {missing} in {label}=. This dataset has: {', '.join(sorted(known))}")


def _require_filter_columns(available: Iterable[str], filters: Filters) -> None:
    """Check every column *filters* names, for a reader that did not read them all.

    :meth:`Reader.finish` sees only the columns such a reader kept, and would
    list those as everything the dataset has.
    """
    known = set(available)
    if filters.drop_null:
        _require_columns(known, [filters.drop_null], "drop_null")
    _require_columns(known, filters.columns or (), "columns")


@dataclass(frozen=True)
class Reader:
    """How one tabular :class:`~foehn.collections.DatasetKind` becomes a DataFrame.

    Constructed in :data:`~foehn.registry.KINDS`.
    """

    read: ReadAdapter
    """Fetches and parses. The only part that differs between kinds."""

    key_columns: tuple[str, ...] = ("station_abbr", "reference_timestamp")
    """Columns an explicit ``columns=`` selection always keeps."""

    sort_column: str = "reference_timestamp"
    """What ``sort=`` orders by. The nominal-date kind has no real timestamp."""

    def finish(self, df: pl.DataFrame, filters: Filters) -> pl.DataFrame:
        """Apply the row/column filters that are the same for every kind.

        ``read_standard`` has applied the time filters per file already, to save memory.
        ``drop_null`` runs only here, once the frames are stacked: a file without that column
        keeps its rows, and stacking fills them with nulls.
        """
        df = apply_time_filters(df, filters)
        if filters.drop_null:
            _require_columns(df.columns, [filters.drop_null], "drop_null")
            df = df.filter(pl.col(filters.drop_null).is_not_null())
        if filters.sort in ("asc", "desc"):
            df = df.sort(self.sort_column, descending=(filters.sort == "desc"))
        if filters.columns:
            _require_columns(df.columns, filters.columns, "columns")
            keep = [c for c in self.key_columns if c in df.columns]
            keep += [c for c in filters.columns if c not in keep]
            df = df.select(keep)
        if filters.limit is not None:
            df = df.head(filters.limit)
        return df


# --- Shared row predicates ---


def apply_time_filters(df: pl.DataFrame, filters: Filters) -> pl.DataFrame:
    """Apply the timestamp row predicates, on one parsed CSV or on the concatenation.

    ``read_standard`` runs these on each CSV as it is parsed. They look at one row at a time, so
    the result is the same, and memory use stays at the largest file and not the whole set.
    """
    ts = "reference_timestamp"
    if filters.year is not None:
        df = df.filter(pl.col(ts).dt.year().is_in(list(filters.year)))
    if filters.month is not None:
        df = df.filter(pl.col(ts).dt.month().is_in(list(filters.month)))
    if filters.date_from is not None:
        df = df.filter(pl.col(ts) >= filters.date_from)
    if filters.date_to is not None:
        df = df.filter(pl.col(ts) <= filters.date_to)
    return df


class _Budget:
    """What one query may still download, shared by every worker fetching for it.

    The calendar filters only trim rows after a file is parsed, so the cost of a query is set by
    the files it selects. The listing states no sizes, so the budget is spent as files arrive.
    Every fetch asks first, so those still queued when it runs out are never requested.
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


def _read_csv(
    content: bytes,
    dataset: str,
    filename: str,
    *,
    types: dict[str, type[pl.DataType]] | None = None,
    narrow: Callable[[pl.LazyFrame], pl.LazyFrame] = lambda frame: frame,
) -> pl.DataFrame:
    """Read one downloaded data CSV, or what *narrow* leaves of it."""

    def read(widened: dict[str, type[pl.DataType]]) -> pl.DataFrame:
        return narrow(scan_dataset_csv(content, dataset, filename, types={**(types or {}), **widened})).collect()

    return with_wider_types(read, types)


def _refuse_unknown_stations(dataset: str, wanted: frozenset[str] | None, available: set[str], hint: str) -> None:
    """Raise ValueError naming any requested station the dataset does not have.

    Ignored, a mistyped code beside a valid one would give an answer that looks complete. A
    station with nothing for the requested slice or frequency is no error. An empty listing says
    nothing about stations, and is left to the reader's own message.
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
    """Fetch and read already-selected Standard CSV Assets."""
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

    budget = _Budget(dataset, filters.max_bytes)
    # Every column the files hold, read or not. Filled from the worker threads.
    published: set[str] = set()

    def _narrow(frame: pl.LazyFrame) -> pl.LazyFrame:
        """Parse only the wanted columns this file has: a station has about 42, and most queries want a few."""
        if wanted_columns is None:
            return frame
        columns = frame.collect_schema().names()
        published.update(columns)
        return frame.select([c for c in columns if c in wanted_columns] or pl.all())

    def _fetch(href: str) -> pl.DataFrame:
        budget.check()
        content = bytes(utf8_meteoswiss_csv(budget.spend(fetcher.get(href, timeout=60).body)))
        frame = _read_csv(content, dataset, asset_filename(href), types=metadata_types, narrow=_narrow)
        return apply_time_filters(frame, filters) if "reference_timestamp" in frame.columns else frame

    df = pl.concat(_fetch_frames(_fetch, csv_hrefs, filters.workers), how="diagonal_relaxed")
    if wanted_columns is not None:
        _require_filter_columns(published.union(df.columns), filters)
    return df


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

    Forecast rows hold only a point, so the names are looked up in the point table. A point is
    ``(point_id, point_type_id)``: the ID alone is used again for other types.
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


def _adds_any(parameter: str | None, columns: Collection[str]) -> bool:
    """Whether *parameter*'s file adds one of *columns*: its own, or an extra one named after it."""
    return parameter is not None and any(c == parameter or c.endswith(f"_{parameter}") for c in columns)


def read_forecast(dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame:
    """Newest Forecast run: one row per point and time, every parameter a column.

    Each file of a run is one parameter for every point, so the files are joined. ``station`` is
    resolved to points through the point table, and ``columns`` decides which files are fetched.
    """
    collection_id = COLLECTIONS[dataset]
    metadata_types = _metadata_types(dataset, fetcher)
    items = fetcher.items(collection_id)

    # A forecast item is a day and not a run, and the newest can still be empty. The filename
    # names the run.
    items.sort(key=lambda item: item.get("id", ""))
    run = select(assets_of(items, suffixes=(".csv",)), latest_run=True)
    if not run:
        raise ValueError(f"No forecast CSV files found for {dataset!r}.")
    parameters = {name for asset in run if (name := forecast_parameter_from_filename(asset.name)) is not None}
    if filters.columns:
        wanted = {*filters.columns, *([filters.drop_null] if filters.drop_null else [])}
        # Narrow only when something is left: a column that names no parameter
        # is reported by the column check below, not as a missing run.
        narrowed = [asset for asset in run if _adds_any(forecast_parameter_from_filename(asset.name), wanted)]
        run = narrowed or run
    points = _forecast_points(dataset, filters.stations, fetcher) if filters.stations is not None else None
    budget = _Budget(dataset, filters.max_bytes)

    def _fetch(href: str) -> pl.DataFrame:
        budget.check()
        content = bytes(utf8_meteoswiss_csv(budget.spend(fetcher.get(href, timeout=60).body)))
        frame = _read_csv(content, dataset, asset_filename(href), types=metadata_types)
        if points is not None:
            frame = frame.join(points, on=list(points.columns), how="semi")
        return apply_time_filters(frame, filters)

    frames = _fetch_frames(_fetch, hrefs(run), filters.workers)
    df = join_forecast_frames(frames, [asset.name for asset in run])
    _require_filter_columns(parameters.union(df.columns), filters)
    # The join derives the timestamp again, last. Leave it where each file has it.
    first = [column for column in frames[0].columns if column in df.columns]
    return df.select(*first, pl.exclude(first))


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
        content = bytes(utf8_meteoswiss_csv(budget.spend(fetcher.get(href, timeout=120).body)))
        return _read_csv(content, dataset, asset_filename(href))

    return pl.concat(_fetch_frames(_fetch, csv_hrefs, filters.workers), how="diagonal_relaxed")


@contextlib.contextmanager
def _readable_zip(archive: bytes, source: str) -> Generator[zipfile.ZipFile]:
    """Open a downloaded ZIP, reporting a damaged one as a ValueError that names it.

    Around the reads too, since a damaged member only shows when it is decompressed.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            yield zf
    except (zipfile.BadZipFile, zlib.error) as exc:
        raise ValueError(
            f"{source} is not a readable ZIP archive ({exc}). The download may be damaged; retry."
        ) from exc


def read_archive(dataset: str, filters: Filters, *, fetcher: Fetcher) -> pl.DataFrame:
    """A single ZIP of per-station CSVs (indoor scenarios).

    The whole ZIP is fetched, and the station filter picks which of its CSVs are parsed.
    """
    items = fetcher.items(COLLECTIONS[dataset])
    archives = assets_of(items, suffixes=(".zip",))
    if not archives:
        raise ValueError(f"No .zip asset found for {dataset!r}.")
    zip_href = archives[0].href

    # One file, so the budget can only refuse it once it is here, but before it is decompressed.
    archive = _Budget(dataset, filters.max_bytes).spend(fetcher.get(zip_href, timeout=300).body)

    frames: list[pl.DataFrame] = []
    with _readable_zip(archive, asset_filename(zip_href)) as zf:
        # Everything below is parsed in memory — refuse a decompression bomb.
        check_zip_size(zf, asset_filename(zip_href))
        # By name, before anything is read. The metadata CSV has no station.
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
                frames.append(_read_csv(fh.read(), dataset, name))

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
