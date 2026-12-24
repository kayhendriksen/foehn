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
from collections.abc import Sequence
from functools import reduce
from itertools import islice
from pathlib import Path
from typing import TypedDict, TypeVar, cast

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


def _scan_csv(path: Path | str, **options: object) -> pl.LazyFrame:
    """``pl.scan_csv``, refusing compressed input first. Every lazy CSV scan in foehn goes through here."""
    refuse_compressed(_head(path), str(path))
    return pl.scan_csv(path, **options)  # ty: ignore[invalid-argument-type]


_Frame = TypeVar("_Frame", pl.DataFrame, pl.LazyFrame)
# The helpers typed with it return the kind of frame they were given. ty cannot follow that
# through polars' methods, so they ``cast``.

# Polars names the column in its dtype errors. The parse here and the lazy tables of
# ``foehn.tablegroups`` both widen it to Float64 and try again.
_COL_RE = re.compile(r"at column '([^']+)'")


def column_from_dtype_error(message: str) -> str | None:
    """Return the column polars blamed in a dtype error, or None if it named none."""
    found = _COL_RE.search(message)
    return found.group(1) if found else None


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


def csv_columns(content: bytes | memoryview) -> list[str] | None:
    """The column names in a CSV's header, or None if it cannot be read.

    Parses only the header line, since wrapping the whole payload would copy it.
    """
    data = content if isinstance(content, bytes) else bytes(content)
    end = data.find(b"\n")
    try:
        return _read_csv(data[: end + 1] if end != -1 else data, separator=";", n_rows=0, infer_schema_length=0).columns
    except Exception as exc:  # noqa: BLE001 - the header only narrows the parse
        logger.debug("Could not read CSV header (%s) — parsing every column, inferring types", exc)
        return None


def parse_csv_bytes(
    content: bytes | memoryview,
    metadata_types: dict[str, type[pl.DataType]] | None = None,
    wanted_columns: set[str] | None = None,
) -> pl.DataFrame:
    """Parse CSV bytes into a Polars DataFrame, applying metadata type overrides.

    Args:
        content: Raw CSV bytes (UTF-8 encoded); a memoryview is accepted so
            callers can pass a zero-copy view from ``utf8_meteoswiss_csv``.
        metadata_types: Optional parameter→dtype mapping from metadata.
        wanted_columns: Only parse these columns (intersected with the file's own
            header, so a station can lack one). A station file has ~42 columns and most queries
            want two or three, which saves time and much memory.

    Returns:
        Parsed Polars DataFrame.
    """
    # Polars reads bytes without a copy, but has to copy a memoryview. Once here, not per read.
    data = content if isinstance(content, bytes) else bytes(content)

    header = csv_columns(data) if metadata_types or wanted_columns else None

    # In header order. Everything if nothing matches, since read_csv(columns=[]) is an error.
    use_columns: list[str] | None = None
    if wanted_columns and header is not None:
        use_columns = [c for c in header if c in wanted_columns] or None

    # Only for the columns being read: polars refuses an override for any other.
    overrides: dict[str, type[pl.DataType]] = {}
    if metadata_types and header is not None:
        for col in use_columns if use_columns is not None else header:
            if col in metadata_types:
                overrides[col] = metadata_types[col]

    while True:
        try:
            frame = _read_csv(
                data,
                separator=";",
                infer_schema_length=100,
                try_parse_dates=True,
                schema_overrides=overrides or None,
                columns=use_columns,
            )
            break
        except (pl.exceptions.ComputeError, pl.exceptions.SchemaError) as exc:
            # Widen the column polars named and parse again. One that is Float64 already, or that
            # is not being read, cannot be.
            bad_col = column_from_dtype_error(str(exc))
            if bad_col is None or overrides.get(bad_col) == pl.Float64:
                raise
            if use_columns is not None and bad_col not in use_columns:
                raise
            overrides[bad_col] = pl.Float64
    return _with_typed_timestamp(frame) if frame.is_empty() else frame


def _with_typed_timestamp(frame: _Frame) -> _Frame:
    """Give a file with a header and no rows the timestamp type its siblings have.

    With no date to go by, polars reads the column as text, and so would every station it is
    stacked with.
    """
    timestamp = pl.col("^reference_timestamp$").cast(pl.Datetime("us"), strict=False)
    return cast("_Frame", frame.with_columns(timestamp))


def scan_standard_csv(path: Path, *, schema_overrides: dict[str, type[pl.DataType]] | None = None) -> pl.LazyFrame:
    """Lazily scan one standard MeteoSwiss CSV, without reading it.

    The lazy counterpart of :func:`parse_csv_bytes`. :mod:`foehn.tablegroups` retries with wider
    types, passed in as *schema_overrides*.

    Infers types from more rows than the eager path, which costs little in a scan.
    """
    overrides: dict[str, type[pl.DataType]] = {}
    has_rows = True
    try:
        head = _read_csv(path, separator=";", n_rows=1, infer_schema_length=0)
    except Exception as exc:  # noqa: BLE001 - the header only narrows the parse
        logger.debug("Could not read the header of %s (%s) — inferring every type", path.name, exc)
    else:
        overrides = {column: dtype for column, dtype in (schema_overrides or {}).items() if column in head.columns}
        has_rows = not head.is_empty()
    frame = _scan_csv(
        path,
        separator=";",
        try_parse_dates=True,
        schema_overrides=overrides or None,
        infer_schema_length=10_000,
    )
    return frame if has_rows else _with_typed_timestamp(frame)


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


def source_columns_for(dataset: str) -> set[str]:
    """Extra source columns :func:`derive_timestamp` needs, beyond what was asked for.

    An explicit ``columns=`` narrows the parse, and without ``Date`` a forecast frame would have no
    timestamp.
    """
    return {"Date"} if kind(dataset) in DERIVED_TIMESTAMP_KINDS else set()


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


class _IndoorCsvOptions(TypedDict):
    """How MeteoSwiss writes the indoor archive's member CSVs.

    A TypedDict, so that the type checker can check the two ``**`` unpackings below.
    """

    separator: str
    infer_schema_length: int
    truncate_ragged_lines: bool


# Comma-separated, with the timestamp split across four integer columns. Stated
# once, for both the eager read and the lazy scan.
_INDOOR_CSV_OPTIONS: _IndoorCsvOptions = {
    "separator": ",",
    "infer_schema_length": 10_000,
    "truncate_ragged_lines": True,
}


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


def parse_indoor_csv(content: bytes, filename: str) -> pl.DataFrame:
    """Read one indoor archive member from memory, tagged from its filename.

    The in-memory path, used when the ZIP is streamed rather than extracted; the
    converter uses :func:`scan_indoor_csv`. Both are given a member the caller
    has already accepted via :func:`indoor_station`.
    """
    return _add_indoor_columns(_read_csv(content, **_INDOOR_CSV_OPTIONS), _indoor_identity(filename))


def scan_indoor_csv(path: Path) -> pl.LazyFrame:
    """Lazily scan one extracted indoor archive member, tagged from its filename."""
    return _add_indoor_columns(_scan_csv(path, **_INDOOR_CSV_OPTIONS), _indoor_identity(path.name))


def _indoor_identity(filename: str) -> tuple[str, str, str, str]:
    parsed = _parse_indoor_filename(filename)
    if parsed is None:
        raise ValueError(f"{filename!r} is not an indoor data CSV — check indoor_station() before reading it.")
    return parsed


def _add_indoor_columns(frame: _Frame, identity: tuple[str, str, str, str]) -> _Frame:
    """Add reference_timestamp and the filename-derived columns, dropping the raw time columns.

    Works on both a LazyFrame (scan_csv) and a DataFrame (read_csv).
    """
    station, period, scenario, variant = identity
    return cast(
        "_Frame",
        frame.with_columns(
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
        ).drop(_INDOOR_TIME_COLS),
    )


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


def _add_climate_scenarios_columns(frame: _Frame, station: str, variable: str, gwl: str) -> _Frame:
    """Add filename-derived columns and move the key columns to the front.

    Works on both a LazyFrame (scan_csv) and a DataFrame (read_csv).
    """
    labelled = frame.rename({"DATE": "date"}).with_columns(
        pl.lit(station).alias("station_abbr"),
        pl.lit(variable).alias("variable"),
        pl.lit(gwl).alias("gwl"),
    )
    cols = labelled.collect_schema().names() if isinstance(labelled, pl.LazyFrame) else labelled.columns
    front = ["station_abbr", "variable", "gwl", "date"]
    return cast("_Frame", labelled.select(front + [c for c in cols if c not in front]))


def parse_climate_scenarios_csv(content: bytes | str, filename: str) -> pl.DataFrame:
    """Parse a CH2025 climate-scenario CSV into a wide model table.

    These files carry a multi-row ``KEY;VALUE`` metadata preamble before the
    real ``DATE;<model>;<model>;...`` header. We skip the preamble, read the
    table, and tag rows with station/variable/gwl parsed from the filename
    (``ogd-climate-scenarios-ch2025_{station}_{variable}_{gwl}``). The DATE
    column is kept as a string because it encodes a nominal 30-year period
    (0001-01-01 … 0030-12-31 on a 365-day calendar), not real calendar dates.

    This is the in-memory path (used when streaming a download); the file-based
    converter uses :func:`scan_climate_scenarios_csv` instead.
    """
    text = content.decode("utf-8-sig", errors="replace") if isinstance(content, bytes) else content
    lines = text.splitlines()
    header_idx = next((i for i, line in enumerate(lines) if line.startswith(_CS_HEADER_PREFIX)), None)
    if header_idx is None:
        raise ValueError(f"No 'DATE;' data header found in {filename!r}")

    station, variable, gwl = _parse_climate_scenarios_filename(filename)

    table = "\n".join(lines[header_idx:])
    df = _read_csv(
        io.BytesIO(table.encode("utf-8")),
        separator=";",
        infer_schema_length=20_000,
        truncate_ragged_lines=True,
    )
    return _add_climate_scenarios_columns(df, station, variable, gwl)


def _climate_scenarios_preamble_lines(path: Path) -> int:
    """Count the metadata preamble lines before the ``DATE;`` header.

    Stops at the header, so the size of the file does not matter.
    """
    with path.open("rb") as fh:
        for i, raw in enumerate(fh):
            if raw.decode("utf-8-sig", errors="replace").startswith(_CS_HEADER_PREFIX):
                return i
    raise ValueError(f"No 'DATE;' data header found in {path.name!r}")


def scan_climate_scenarios_csv(path: Path) -> pl.LazyFrame:
    """Lazily scan a CH2025 climate-scenario CSV, skipping its metadata preamble.

    ``skip_lines`` and not ``skip_rows``, which minds CSV quoting: a stray quote in the preamble
    would shift the header.
    """
    station, variable, gwl = _parse_climate_scenarios_filename(path.name)
    lf = _scan_csv(
        path,
        separator=";",
        skip_lines=_climate_scenarios_preamble_lines(path),
        infer_schema_length=20_000,
        truncate_ragged_lines=True,
    )
    return _add_climate_scenarios_columns(lf, station, variable, gwl)


def scan_dataset_csv(
    path: Path,
    dataset: str,
    *,
    metadata_types: dict[str, type[pl.DataType]] | None = None,
) -> pl.LazyFrame:
    """Lazily normalize one Bronze CSV according to its Dataset kind."""
    dataset_kind = kind(dataset)
    if dataset_kind is DatasetKind.PREAMBLE_CSV:
        return scan_climate_scenarios_csv(path)
    if dataset_kind is DatasetKind.ARCHIVE_CSV:
        return scan_indoor_csv(path)
    if dataset_kind in (DatasetKind.STANDARD_CSV, DatasetKind.FORECAST_CSV):
        return derive_timestamp(scan_standard_csv(path, schema_overrides=metadata_types), dataset)
    raise ValueError(f"Dataset {dataset!r} does not contain CSV data.")
