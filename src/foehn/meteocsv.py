"""How MeteoSwiss writes a CSV, and everything foehn needs to read one back.

The encoding, the separator, the types from a collection's ``_meta_parameters.csv``, the
``KEY;VALUE`` preamble, and what a filename says about station, granularity, scenario or forecast
run. Below every pipeline that reads the files, and knows nothing of Parquet.
"""

from __future__ import annotations

import codecs
import io
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from functools import reduce
from itertools import islice
from pathlib import Path
from typing import TypeVar, cast

import polars as pl

from foehn.collections import (
    DERIVED_TIMESTAMP_KINDS,
    NO_GRANULARITY_KINDS,
    DatasetKind,
    forecast_parameter_from_filename,
    forecast_run_from_filename,
    granularity_from_filename,
    kind,
    newest_complete_run,
    time_slice_from_filename,
)

logger = logging.getLogger(__name__)

# Polars decompresses gzip, zlib and zstd input transparently — in read_csv and
# scan_csv alike, from bytes or from a path, and in memory. MeteoSwiss publishes
# plain CSV, so compressed bytes where a CSV belongs are refused rather than
# inflated: a small payload can expand to gigabytes before any check runs, and
# the ZIP bomb cap in ``foehn.archives`` never sees it. Most compressed streams
# are mangled by the UTF-8 normalisation below, but one made only of ASCII bytes
# behind a zlib header survives it unchanged. Found by fuzz/fuzz_csv.py.
_COMPRESSED_MAGIC = (
    b"\x1f\x8b",  # gzip
    b"\x78\x01",  # zlib, by compression level
    b"\x78\x5e",
    b"\x78\x9c",
    b"\x78\xda",
    b"\x28\xb5\x2f\xfd",  # zstd
)


def refuse_compressed(head: bytes, source: str) -> None:
    """Raise ValueError if *head* starts like a stream Polars would decompress."""
    if head.startswith(_COMPRESSED_MAGIC):
        raise ValueError(f"{source}: compressed data where a plain CSV was expected — refusing to decompress it.")


def _head(source: bytes | bytearray | memoryview | io.BytesIO | Path | str) -> bytes:
    # Any bytes-like value, not only bytes: utf8_meteoswiss_csv hands back a
    # zero-copy memoryview for input that starts with a BOM.
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(memoryview(source)[:4])
    if isinstance(source, io.BytesIO):
        return source.getbuffer()[:4].tobytes()
    with Path(source).open("rb") as handle:
        return handle.read(4)


def _read_csv(source: bytes | bytearray | memoryview | io.BytesIO | Path | str, **options: object) -> pl.DataFrame:
    """``pl.read_csv``, refusing compressed input first. Every eager CSV read in foehn goes through here.

    Some malformed input makes Polars panic rather than raise (``slice index
    starts at 1 but ends at 0``, found by fuzz/fuzz_csv.py on Polars 1.44 and
    2.0). A panic is a ``BaseException``, so it slipped past every
    ``except Exception`` that keeps one bad file from failing a whole run. It is
    re-raised as the ComputeError a parse failure is everywhere else.
    """
    label = str(source) if isinstance(source, (str, Path)) else "CSV"
    refuse_compressed(_head(source), label)
    if isinstance(source, (bytearray, memoryview)):
        source = bytes(source)  # Polars reads bytes, a file or a path, not a buffer view
    try:
        # Pass-through options: Polars types each keyword, and object cannot satisfy them.
        return pl.read_csv(source, **options)  # ty: ignore[invalid-argument-type]
    except pl.exceptions.PanicException as exc:
        raise pl.exceptions.ComputeError(f"Polars failed to parse {label}: {exc}") from exc


def _scan_csv(source: bytes | bytearray | memoryview | Path | str, **options: object) -> pl.LazyFrame:
    """``pl.scan_csv``, refusing compressed input first. Every lazy CSV scan in foehn goes through here.

    A scan panics when it is collected, and :func:`with_wider_types` turns that into a ComputeError.
    """
    label = str(source) if isinstance(source, (str, Path)) else "CSV"
    refuse_compressed(_head(source), label)
    if isinstance(source, (bytearray, memoryview)):
        source = bytes(source)
    return pl.scan_csv(source, **options)  # ty: ignore[invalid-argument-type]


_T = TypeVar("_T")
_Frame = TypeVar("_Frame", pl.DataFrame, pl.LazyFrame)
# The helpers typed with it return the kind of frame they were given. ty cannot follow that
# through polars' methods, so they ``cast``.

_TIMESTAMP = "reference_timestamp"

# Polars names the column in its dtype errors.
_COL_RE = re.compile(r"at column '([^']+)'")


def with_wider_types(
    read: Callable[[dict[str, type[pl.DataType]]], _T],
    declared: Mapping[str, type[pl.DataType]] | None = None,
) -> _T:
    """Call *read* with the columns to read as Float64, again whenever one more turns out to hold decimals.

    Polars finds those only while it reads the rows, so *read* has to do that and not just
    return a scan. *declared* are the types *read* uses for the other columns.
    """
    widened: dict[str, type[pl.DataType]] = {}
    while True:
        try:
            return read(dict(widened))
        except pl.exceptions.PanicException as exc:
            # A BaseException, so it would get past every ``except Exception`` that keeps one bad
            # file from failing a whole run.
            raise pl.exceptions.ComputeError(f"Polars failed to read a CSV: {exc}") from exc
        except (pl.exceptions.ComputeError, pl.exceptions.SchemaError) as exc:
            found = _COL_RE.search(str(exc))
            column = found.group(1) if found else None
            # Float64 is as wide as it goes, so a second failure is not a matter of width.
            if column is None or column in {_TIMESTAMP, *widened} or (declared or {}).get(column) == pl.Float64:
                raise
            widened[column] = pl.Float64


def decode_meteoswiss_csv(content: bytes) -> str:
    """Decode MeteoSwiss CSV bytes to text.

    MeteoSwiss CSVs are usually UTF-8 (often with a BOM) but some legacy files
    are Windows-1252. Try UTF-8 (BOM-aware) first, falling back to Windows-1252.
    The fallback replaces the five bytes cp1252 leaves unmapped (0x81, 0x8D,
    0x8F, 0x90, 0x9D) rather than raising, so the decode is total.
    """
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("windows-1252", errors="replace")


_UTF8_BOM = b"\xef\xbb\xbf"

# Checked in steps of 1 MiB, so that the whole file is never decoded at once.
_UTF8_VALIDATE_STEP = 1 << 20


def utf8_meteoswiss_csv(content: bytes) -> bytes | memoryview:
    """Return *content* as UTF-8 bytes, re-encoding only when it isn't already.

    Most files are UTF-8 already, and are checked without a copy. A BOM is skipped with a
    ``memoryview`` over *content*. Files can be 80 MB with eight at a time, so copies add up.
    """
    view = memoryview(content)
    has_bom = content.startswith(_UTF8_BOM)
    if has_bom:
        view = view[len(_UTF8_BOM) :]

    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        for i in range(0, len(view), _UTF8_VALIDATE_STEP):
            decoder.decode(view[i : i + _UTF8_VALIDATE_STEP])
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return content.decode("windows-1252", errors="replace").encode("utf-8")
    # The bytes themselves if there is no BOM: io.BytesIO shares them, but copies a memoryview.
    return content if not has_bom else view


_DTYPE_MAP: dict[str, type[pl.DataType]] = {
    "float": pl.Float64,
    "integer": pl.Int64,
}


def parse_metadata_types(content: bytes | str) -> dict[str, type[pl.DataType]]:
    """Build a parameter→Polars dtype mapping from metadata CSV content.

    Works with both raw bytes (in-memory) and string content.
    Returns an empty dict if the expected columns are missing.
    """
    try:
        if isinstance(content, str):
            content = content.encode("utf-8")
        meta = _read_csv(io.BytesIO(content), separator=";", infer_schema_length=0)
    except Exception:  # noqa: BLE001 - declared types only refine inference
        return {}

    if "parameter_shortname" not in meta.columns or "parameter_datatype" not in meta.columns:
        return {}

    type_map: dict[str, type[pl.DataType]] = {}
    for row in meta.select("parameter_shortname", "parameter_datatype").iter_rows():
        shortname, datatype = row
        if shortname and datatype:
            dtype = _DTYPE_MAP.get(datatype.strip().lower())
            if dtype is not None:
                type_map[shortname] = dtype
    return type_map


def load_metadata_types(csv_dir: Path) -> dict[str, type[pl.DataType]]:
    """Build a parameter→Polars dtype mapping from a *_meta_parameters.csv file.

    Returns an empty dict if no metadata file is found or if the expected
    columns (``parameter_shortname``, ``parameter_datatype``) are missing.

    Reads a file for :func:`parse_metadata_types`.
    """
    # Sorted, since the order of glob depends on the filesystem.
    meta_files = sorted(csv_dir.glob("*_meta_parameters.csv"))
    if not meta_files:
        return {}

    meta_path = meta_files[0]
    try:
        return parse_metadata_types(meta_path.read_bytes())
    except Exception:  # noqa: BLE001 - declared types only refine inference
        return {}


def _scan_standard_csv(source: Path | bytes, types: Mapping[str, type[pl.DataType]]) -> pl.LazyFrame:
    """Scan one Standard or Forecast CSV, with *types* for the columns it has.

    The timestamp is declared and not guessed: polars is slow at guessing dates, and a file
    without rows gives it nothing to go by.
    """
    header = _scan_csv(source, separator=";", infer_schema_length=0).collect_schema().names()
    # Only for columns in the file: older polars adds the others to a file without rows.
    overrides = {column: dtype for column, dtype in types.items() if column in header}
    if _TIMESTAMP in header:
        overrides[_TIMESTAMP] = pl.Datetime
    return _scan_csv(source, separator=";", schema_overrides=overrides, infer_schema_length=10_000)


def read_metadata_csv(path: Path) -> pl.DataFrame:
    """Read one Collection Metadata table with the shared CSV conventions."""
    return _read_csv(path, separator=";", infer_schema_length=10_000, try_parse_dates=True)


def parse_forecast_points(content: bytes) -> pl.DataFrame:
    """Read forecast_local's ``_meta_point.csv`` as text, every column a string.

    ``postal_code`` is empty for many points, so its inferred type would depend on row order.
    """
    return _read_csv(decode_meteoswiss_csv(content).encode("utf-8"), separator=";", infer_schema_length=0)


_NORMALS_EN_FILENAME = re.compile(r"^climate-reports-normtables_([^_]+)_(\d{4}-\d{4})_en\.txt$")


def read_normals_txt(path: Path, *, with_identity: bool = False) -> pl.DataFrame:
    """Read one Direct ZIP climate-normal table from Bronze.

    One Parquet file per source needs no more than the columns. A combined table asks for
    *with_identity*, which adds the parameter, unit and normal period from the filename and
    preamble, and refuses a file where they cannot be read.
    """
    frame = _read_csv(
        path,
        separator="\t",
        skip_rows=8,
        encoding="latin1",
        infer_schema_length=None,
        try_parse_dates=True,
        truncate_ragged_lines=True,
    )
    if not with_identity:
        return frame
    match = _NORMALS_EN_FILENAME.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Cannot identify English climate-normal table {path.name!r}.")
    parameter, period = match.groups()
    with path.open(encoding="latin1") as source:
        preamble = list(islice(source, 8))
    header = preamble[6].strip() if len(preamble) > 6 else ""
    parts = header.rsplit(" / ", 2)
    if len(parts) != 3 or not parts[1].strip() or parts[2] != f"Normals {period}":
        raise ValueError(f"Cannot identify unit and normal period in {path.name!r}.")
    # The files contain blank rows. Dropped before the identity columns fill them.
    return frame.filter(~pl.all_horizontal(pl.all().is_null())).with_columns(
        pl.lit(parameter).alias("parameter"),
        pl.lit(parts[1].strip()).alias("unit"),
        pl.lit(period).alias("normal_period"),
        pl.lit(path.name).alias("source_file"),
    )


def add_forecast_local_timestamp(frame: _Frame) -> _Frame:
    """Add a parsed reference_timestamp from forecast_local's compact Date column.

    forecast_local CSVs carry ``point_id;point_type_id;Date;<param>`` where Date
    is ``YYYYMMDDHHMM`` (e.g. 202605202100) and there is no reference_timestamp.
    Works on both a LazyFrame and a DataFrame; a no-op if Date is absent or a
    reference_timestamp already exists.
    """
    cols = frame.collect_schema().names() if isinstance(frame, pl.LazyFrame) else frame.columns
    if "Date" not in cols or "reference_timestamp" in cols:
        return frame
    return cast(
        "_Frame",
        frame.with_columns(
            pl.col("Date").cast(pl.Utf8).str.to_datetime("%Y%m%d%H%M", strict=False).alias("reference_timestamp")
        ),
    )


def derive_timestamp(frame: _Frame, dataset: str) -> _Frame:
    """Give *frame* a ``reference_timestamp`` if its kind has to derive one.

    Does nothing for the other kinds, so callers need not ask. Takes a LazyFrame or a DataFrame.
    """
    if kind(dataset) not in DERIVED_TIMESTAMP_KINDS:
        return frame
    return add_forecast_local_timestamp(frame)


# What one forecast_local row is about. A point is the (point_id, point_type_id)
# pair — IDs are reused across point types — and each file of a run holds one
# parameter for every point and time, so these are what the files join on.
FORECAST_JOIN_KEYS = ("point_id", "point_type_id", "Date")


def _under_its_parameter(frame: _Frame, filename: str) -> _Frame:
    """Name a forecast file's extra columns after its parameter: ``flag`` becomes ``flag_tre200h0``.

    Every file of a run can have such a column, with its own meaning. Always renamed, so that a
    column's name does not depend on which files are joined.
    """
    parameter = forecast_parameter_from_filename(filename)
    columns = frame.collect_schema().names()
    if parameter not in columns:
        return frame
    extra = [column for column in columns if column not in {*FORECAST_JOIN_KEYS, parameter}]
    return cast("_Frame", frame.rename({column: f"{column}_{parameter}" for column in extra}))


def join_forecast_frames(frames: Sequence[_Frame], filenames: Sequence[str]) -> _Frame:
    """Join one Forecast run's per-parameter files: a row per point and time.

    Shared by loading, Parquet and Delta. A full join keeps a point and time that one file lacks,
    and stays lazy for LazyFrames. ``reference_timestamp`` is dropped from each file and derived
    once at the end. *filenames*, in the order of the frames, say which parameter each holds.
    """
    keys = list(FORECAST_JOIN_KEYS)
    stripped = [
        _under_its_parameter(cast("_Frame", frame.drop("reference_timestamp", strict=False)), filename)
        for frame, filename in zip(frames, filenames, strict=True)
    ]
    joined = reduce(lambda left, right: left.join(right, on=keys, how="full", coalesce=True), stripped)
    return add_forecast_local_timestamp(cast("_Frame", joined.sort(keys)))


def combine_frames(frames: Sequence[_Frame], dataset: str, filenames: Sequence[str]) -> _Frame:
    """Combine one group's per-file frames into the group's table.

    Shared by Parquet and Delta. A forecast run's files are columns of one table and are joined.
    Every other kind's are rows and are stacked.
    """
    if kind(dataset) is DatasetKind.FORECAST_CSV:
        return join_forecast_frames(frames, filenames)
    return pl.concat(frames, how="diagonal_relaxed")


def group_csv_paths(csv_files: list[Path], collection_key: str) -> dict[tuple[str, ...], list[Path]]:
    """Group a collection's data CSVs by (frequency, time_slice), read out of their names.

    MeteoSwiss names standard CSV assets
    ``ogd-{key}_{station}_{granularity}[_{timeslice}].csv``, so
    ``ogd-smn_ber_d_recent.csv`` → ``("d", "recent")``. Metadata CSVs are
    excluded, and collections whose filenames carry no granularity segment
    collapse into a single unkeyed group.

    Names only, so a remote listing groups as well as a directory does; for what
    Bronze holds, use :func:`foehn.bronze.group_csv_files`.
    """
    csv_files = [f for f in csv_files if "_meta_" not in f.name]
    if kind(collection_key) is DatasetKind.ARCHIVE_CSV:
        csv_files = [path for path in csv_files if indoor_station(path.name) is not None]
    groups: dict[tuple[str, ...], list[Path]] = {}

    # No granularity in the filename (forecast_local, climate_scenarios), nor the prefix that is
    # removed below.
    if kind(collection_key) in NO_GRANULARITY_KINDS:
        if kind(collection_key) is DatasetKind.FORECAST_CSV:
            csv_files = _newest_forecast_run(csv_files)
        if csv_files:
            groups[()] = csv_files
        return groups

    for csv_path in csv_files:
        segments = (granularity_from_filename(csv_path.name), time_slice_from_filename(csv_path.name))
        groups.setdefault(tuple(segment for segment in segments if segment), []).append(csv_path)

    return groups


def _newest_forecast_run(csv_files: list[Path]) -> list[Path]:
    """Keep the newest complete Forecast run's files out of everything Bronze holds.

    Bronze can hold several runs, which cannot be joined: they share points and times. The newest
    can be partial, after a failed download. The newest complete one is also what the download
    fetches and ``foehn.load`` returns.
    """
    newest = newest_complete_run(forecast_run_from_filename(path.name) for path in csv_files)
    if newest is None:
        return []
    return [path for path in csv_files if forecast_run_from_filename(path.name) == newest]


_INDOOR_TIME_COLS = ["time.yy", "time.mm", "time.dd", "time.hh"]


def indoor_station(filename: str) -> str | None:
    """Whose data an indoor archive member is, or None if it is not data at all.

    Data files are ``{station}_{period}_{scenario}_{variant}`` with a 4-digit
    year as the period. The archive has a metadata CSV beside them.
    """
    parsed = _parse_indoor_filename(filename)
    return None if parsed is None else parsed[0]


def _parse_indoor_filename(filename: str) -> tuple[str, str, str, str] | None:
    """Split a member's stem into (station, period, scenario, variant), or None."""
    parts = Path(filename).name.removesuffix(".csv").split("_")
    if len(parts) < 4 or not parts[1].isdigit():
        return None
    return parts[0], parts[1], parts[2], "_".join(parts[3:])


def _scan_indoor_csv(source: Path | bytes, filename: str) -> pl.LazyFrame:
    """Scan one indoor archive member, tagged from its filename.

    Comma-separated, with the timestamp split across four integer columns.
    """
    frame = _scan_csv(source, separator=",", infer_schema_length=10_000, truncate_ragged_lines=True)
    return _add_indoor_columns(frame, _indoor_identity(filename))


def _indoor_identity(filename: str) -> tuple[str, str, str, str]:
    parsed = _parse_indoor_filename(filename)
    if parsed is None:
        raise ValueError(f"{filename!r} is not an indoor data CSV — check indoor_station() before reading it.")
    return parsed


def _add_indoor_columns(frame: pl.LazyFrame, identity: tuple[str, str, str, str]) -> pl.LazyFrame:
    """Add reference_timestamp and the filename-derived columns, dropping the raw time columns."""
    station, period, scenario, variant = identity
    return frame.with_columns(
        pl.datetime(
            pl.col("time.yy"),
            pl.col("time.mm"),
            pl.col("time.dd"),
            hour=pl.col("time.hh"),
        ).alias("reference_timestamp"),
        pl.lit(station).alias("station_abbr"),
        pl.lit(period).alias("period"),
        pl.lit(scenario).alias("scenario"),
        pl.lit(variant).alias("variant"),
    ).drop(_INDOOR_TIME_COLS)


_CS_HEADER_PREFIX = "DATE;"


def _parse_climate_scenarios_filename(filename: str) -> tuple[str, str, str]:
    """Parse a climate-scenario filename into (station, variable, gwl).

    Files are named ``ogd-climate-scenarios-ch2025_{station}_{variable}_{gwl}``.
    """
    stem = filename.rsplit("/", 1)[-1]
    stem = stem.removesuffix(".csv")
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(
            f"Unexpected climate-scenario filename {filename!r}: expected "
            "'..._{station}_{variable}_{gwl}', cannot extract station/variable/gwl."
        )
    return parts[-3], parts[-2], parts[-1]


def _climate_scenarios_preamble_lines(source: Path | bytes, filename: str) -> int:
    """Count the metadata preamble lines before the ``DATE;`` header.

    Stops at the header, so the size of the file does not matter.
    """
    with io.BytesIO(source) if isinstance(source, bytes) else source.open("rb") as fh:
        for i, raw in enumerate(fh):
            if raw.decode("utf-8-sig", errors="replace").startswith(_CS_HEADER_PREFIX):
                return i
    raise ValueError(f"No 'DATE;' data header found in {filename!r}")


def _scan_climate_scenarios_csv(source: Path | bytes, filename: str) -> pl.LazyFrame:
    """Scan a CH2025 climate-scenario CSV into a wide model table.

    A ``KEY;VALUE`` metadata preamble comes before the real ``DATE;<model>;<model>;...`` header.
    Skipped with ``skip_lines`` and not ``skip_rows``, which minds CSV quoting: a stray quote in
    the preamble would shift the header.

    The date stays a string, because it is a nominal one: 0001-01-01 … 0030-12-31 on a 365-day
    calendar. Station, variable and gwl come from the filename and go in front.
    """
    station, variable, gwl = _parse_climate_scenarios_filename(filename)
    frame = _scan_csv(
        source,
        separator=";",
        skip_lines=_climate_scenarios_preamble_lines(source, filename),
        infer_schema_length=20_000,
        truncate_ragged_lines=True,
    )
    keys = [
        pl.lit(station).alias("station_abbr"),
        pl.lit(variable).alias("variable"),
        pl.lit(gwl).alias("gwl"),
        pl.col("DATE").alias("date"),
    ]
    return frame.select(*keys, pl.exclude("DATE"))


def scan_dataset_csv(
    source: Path | bytes,
    dataset: str,
    filename: str,
    *,
    types: Mapping[str, type[pl.DataType]] | None = None,
) -> pl.LazyFrame:
    """Scan one data CSV according to its Dataset kind: the one way foehn reads them.

    Args:
        source: The file in Bronze, or its content as UTF-8.
        dataset: Whose file it is.
        filename: Its name at MeteoSwiss, which says what some kinds leave out of the file.
        types: Column types to use instead of guessing. Only for the kinds that declare any.
    """
    dataset_kind = kind(dataset)
    if dataset_kind is DatasetKind.PREAMBLE_CSV:
        return _scan_climate_scenarios_csv(source, filename)
    if dataset_kind is DatasetKind.ARCHIVE_CSV:
        return _scan_indoor_csv(source, filename)
    if dataset_kind in (DatasetKind.STANDARD_CSV, DatasetKind.FORECAST_CSV):
        return derive_timestamp(_scan_standard_csv(source, types or {}), dataset)
    raise ValueError(f"Dataset {dataset!r} does not contain CSV data.")
