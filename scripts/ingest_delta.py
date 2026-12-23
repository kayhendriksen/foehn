"""Ingest MeteoSwiss CSVs directly into Delta tables via Polars + Spark.

Reads bronze CSV files from a Unity Catalog Volume, lazily scans them with
Polars (scan_csv → LazyFrame), concatenates per group, and collects with
engine="streaming" to keep peak memory low — even for collections that
exceed RAM (e.g. SMN historical ~20 GB of 10-minute data).

The resulting DataFrame is converted to a Spark DataFrame via Arrow
(zero-copy) and written to a Delta table.  The historical time slice is
only ingested in historical mode (``--historical``), where station files of
the large collections are chunked so that each Arrow→Spark transfer stays
manageable; the daily pass leaves those tables alone.

After writing each table, column comments are set from the English
metadata descriptions in _meta_parameters.csv.

A table is replaced only once all of its input has been read and written:
chunked groups are built in a staging table first. A failed table is counted
apart from one that simply had no input, and any failure makes the script exit
non-zero, so a scheduled run cannot report success over stale tables.

Run by the Databricks job after foehn finishes downloading.

Usage (local testing with spark-submit):
    spark-submit scripts/ingest_delta.py --catalog main --schema meteoswiss --volume landing
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import polars.selectors as cs

from foehn import registry
from foehn.bronze import group_csv_files, hold, is_present
from foehn.collections import GRANULARITY_LABELS, RADAR_SUFFIXES, ROLLING_TIME_SLICES, DatasetKind, kind
from foehn.meteocsv import (
    combine_frames,
    load_metadata_types,
    read_dataset_csv,
    read_metadata_csv,
    read_normals_txt,
    scan_dataset_csv,
)
from foehn.retention import retired_groups
from foehn.workspace import Workspace

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

# Every dataset that is not a grid — climate_normals included, which converts to
# Parquet without being loadable.
INGESTED_DATASETS = registry.non_grid_datasets()

# Collections where historical data can exceed available memory.
# Chunked ingestion is used for these when --historical is set.
LARGE_COLLECTIONS = {"smn", "smn_precip", "smn_tower"}

DEFAULT_CHUNK_SIZE = 50


@dataclass
class Tally:
    """What one ingestion pass did with its tables."""

    written: int = 0
    skipped: int = 0
    """No input to ingest. Not an error."""
    failed: int = 0
    """Input was there and could not be read or written. Fails the run."""

    def __add__(self, other: Tally) -> Tally:
        return Tally(self.written + other.written, self.skipped + other.skipped, self.failed + other.failed)

    def __iter__(self) -> Iterator[int]:
        return iter((self.written, self.skipped, self.failed))


def _report_failure(name: str, exc: Exception) -> None:
    """Name the table and the reason: the exception type alone said nothing."""
    print(f"  FAIL {name:25s}   {type(exc).__name__}: {exc}", flush=True)


_IDENTIFIER_RE = re.compile(r"^[a-zA-Z0-9_\-]+$")


def _validate_identifier(value: str, label: str) -> str:
    if not _IDENTIFIER_RE.match(value):
        raise ValueError(f"Invalid {label} {value!r} — only alphanumerics, underscores, and hyphens are allowed")
    return f"`{value}`"


def _table_suffix(group_key: tuple[str, ...]) -> str:
    if group_key:
        return f"_{'_'.join(group_key)}"
    return ""


def _scan_and_collect(dataset: str, files: list[Path], metadata_types: dict[str, type[pl.DataType]]) -> pl.DataFrame:
    """Normalize a Dataset's CSV files and collect with the streaming engine.

    Files are combined the way the Parquet converter combines them: stacked, or
    for forecast_local joined into one row per point and time.

    Falls back to eager parse_csv_bytes (with retry logic) if streaming
    collect fails — e.g. when a column has mixed types that only the
    fallback's per-column Float64 override can handle.
    """
    names = [path.name for path in files]
    lazy_frames = [scan_dataset_csv(path, dataset, metadata_types=metadata_types) for path in files]
    try:
        return combine_frames(lazy_frames, dataset, names).collect(engine="streaming")
    except (pl.exceptions.ComputeError, pl.exceptions.SchemaError):
        frames = [read_dataset_csv(path, dataset, metadata_types=metadata_types) for path in files]
        return combine_frames(frames, dataset, names)


# What a Delta column name may not contain unless the table maps its columns by name.
_DELTA_INVALID_NAME_CHARACTERS = frozenset(" ,;{}()\n\t=")


def _needs_column_mapping(columns: Iterable[str]) -> bool:
    """Whether a table with these columns can only be written with Delta column mapping.

    The climate normals publish ``Altitude [m asl]``, ``CH coordinates`` and
    ``Reference period``, and Delta refuses those names outright — so that table
    was never written, and since a failed table fails the run, the daily ingest
    exited 1 over it. Renaming them would part Delta from the Parquet and load
    paths, which publish the same names; mapping by name keeps them. Applied only
    where a name needs it, because it raises the table's reader protocol.
    """
    return any(_DELTA_INVALID_NAME_CHARACTERS & set(name) for name in columns)


def _write_to_delta(spark: SparkSession, polars_df: pl.DataFrame, table: str, mode: str = "overwrite") -> None:
    """Convert a Polars DataFrame to Spark via Arrow and write to a Delta table."""
    # foehn's timestamps are UTC and do not say so. Spark reads one that does not in
    # the session's time zone, and stored another instant wherever that is not UTC.
    polars_df = polars_df.with_columns(cs.datetime(time_zone=None).dt.replace_time_zone("UTC"))
    spark_df = spark.createDataFrame(polars_df.to_arrow())
    writer = spark_df.write.mode(mode)
    if mode == "overwrite":
        writer = writer.option("overwriteSchema", "true")
    else:
        writer = writer.option("mergeSchema", "true")
    if _needs_column_mapping(polars_df.columns):
        writer = writer.option("delta.columnMapping.mode", "name")
    writer.saveAsTable(table)


def _staging_table(table: str) -> str:
    """A sibling, unique to this run, that a chunked group is built in before it replaces *table*.

    Unique because two overlapping ingests shared one fixed name: each
    overwrote, appended to, published and dropped the other's chunks, and both
    reported a table neither had built. A run killed outright leaves its own
    ``<table>__foehn_staging_<id>`` behind; nothing publishes it, and it can be
    dropped by hand.
    """
    return f"{table[:-1]}__foehn_staging_{uuid.uuid4().hex[:12]}`"


def _publish_staged(spark: SparkSession, staging: str, table: str) -> None:
    """Replace *table* with the finished *staging* table in one overwrite."""
    staged = spark.table(staging)
    writer = staged.write.mode("overwrite").option("overwriteSchema", "true")
    if _needs_column_mapping(staged.columns):
        writer = writer.option("delta.columnMapping.mode", "name")
    writer.saveAsTable(table)
    spark.sql(f"DROP TABLE IF EXISTS {staging}")


def _apply_column_comments(spark: SparkSession, table: str, csv_dir: Path) -> None:
    """Set Delta column comments from the English metadata descriptions.

    Reads _meta_parameters.csv and applies comments like:
        "Daily mean air temperature 2 m above ground [°C]"
    """
    meta_files = sorted(csv_dir.glob("*_meta_parameters.csv"))
    if not meta_files:
        return

    try:
        meta = read_metadata_csv(meta_files[0])
    except Exception:  # noqa: BLE001 - column comments are best effort
        return

    required = {"parameter_shortname", "parameter_description_en", "parameter_unit"}
    if not required.issubset(meta.columns):
        return

    try:
        table_cols = {f.name for f in spark.table(table).schema.fields}
    except Exception:  # noqa: BLE001 - column comments are best effort
        return

    for row in meta.select("parameter_shortname", "parameter_description_en", "parameter_unit").iter_rows():
        shortname, desc_en, unit = row
        if not shortname or not desc_en or shortname not in table_cols:
            continue
        comment = f"{desc_en} [{unit}]" if unit else desc_en
        # Escape backslashes before quotes — a trailing ``\'`` in the metadata
        # would otherwise escape the escape and close the SQL string literal.
        comment_escaped = comment.replace("\\", "\\\\").replace("'", "\\'")
        # A backtick inside a quoted identifier is written twice; one of its own
        # closed the identifier early. The name comes from upstream's CSV header.
        column = shortname.replace("`", "``")
        with contextlib.suppress(Exception):
            spark.sql(f"ALTER TABLE {table} ALTER COLUMN `{column}` COMMENT '{comment_escaped}'")


def _ingest_metadata(
    spark: SparkSession,
    key: str,
    csv_dir: Path,
    catalog: str,
    schema: str,
) -> Tally:
    """Ingest *_meta_*.csv files (stations, parameters, datainventory, ...) into Delta.

    Each meta CSV becomes its own table: ``{collection}_meta_{suffix}``. Always
    overwrites — these files are small, authoritative, and refreshed each run.
    """
    meta_files = sorted(csv_dir.glob("*_meta_*.csv"))
    tally = Tally()

    for meta_path in meta_files:
        # "ogd-smn_meta_stations.csv" → suffix "stations"
        suffix = meta_path.stem.split("_meta_", 1)[1]
        tbl_name = f"{key}_meta_{suffix}"
        table = f"{catalog}.{schema}.`{tbl_name}`"

        try:
            df = read_metadata_csv(meta_path)
            _write_to_delta(spark, df, table)
            print(f"  OK  {tbl_name:25s} → {table} ({df.height} rows)", flush=True)
            tally.written += 1
        except Exception as e:  # noqa: BLE001 - any failure fails this table and is reported, never the run
            _report_failure(tbl_name, e)
            tally.failed += 1

    return tally


def _retire_delta(spark: SparkSession, key: str, csv_dir: Path, catalog: str, schema: str) -> Tally:
    """Empty retired rolling tables in the pipeline's managed table namespace.

    Keep schemas, comments and grants so consumers can still query an empty
    table. Only exact dataset/frequency/rolling-slice names qualify; metadata,
    historical tables, temporary views and unrelated names are untouched.
    """
    candidates = [(frequency, time_slice) for frequency in GRANULARITY_LABELS for time_slice in ROLLING_TIME_SLICES]
    retired = retired_groups(csv_dir, key, candidates)
    if not retired:
        return Tally()
    tally = Tally()
    try:
        names = {
            row.tableName for row in spark.sql(f"SHOW TABLES IN {catalog}.{schema}").collect() if not row.isTemporary
        }
        for group in sorted(retired):
            name = f"{key}{_table_suffix(group)}"
            if name in names:
                # catalog/schema are validated identifiers; key and group come from the registry vocabularies.
                spark.sql(f"DELETE FROM {catalog}.{schema}.`{name}`")  # noqa: S608  # nosec B608
                print(f"  OK  {name:25s}   emptied (no longer published)", flush=True)
                tally.written += 1
    except Exception as exc:  # noqa: BLE001 - failed reconciliation must fail the scheduled run
        _report_failure(f"{key} rolling reconciliation", exc)
        tally.failed += 1
    return tally


def _ingest_collection(
    spark: SparkSession,
    key: str,
    csv_dir: Path,
    catalog: str,
    schema: str,
    *,
    historical: bool = False,
    chunked: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Tally:
    """Ingest a single collection's CSVs into Delta tables.

    The historical groups are only ingested when *historical* is set: Bronze
    keeps them after a backfill, and they change once a year.

    Returns how many tables were written, skipped, and failed.
    """
    metadata_types = load_metadata_types(csv_dir)
    groups = group_csv_files(csv_dir, key)

    tally = _ingest_metadata(spark, key, csv_dir, catalog, schema)
    tally += _retire_delta(spark, key, csv_dir, catalog, schema)

    if not groups:
        print(f"  --  {key:25s}   skipped (no CSVs)", flush=True)
        return tally + Tally(skipped=1)

    for group_key, files in sorted(groups.items()):
        tbl_name = f"{key}{_table_suffix(group_key)}"
        table = f"{catalog}.{schema}.`{tbl_name}`"

        if "historical" in group_key and not historical:
            # A backfill leaves these in Bronze, and the daily pass must not
            # rebuild them every day — SMN's alone is ~20 GB of 10-minute
            # values, read in one piece because only --historical chunks it.
            print(f"  --  {tbl_name:25s}   skipped (historical; ingested by --historical)", flush=True)
            tally.skipped += 1
            continue

        try:
            if chunked and key in LARGE_COLLECTIONS and len(files) > chunk_size:
                # Large historical: chunk station files to keep Arrow transfer manageable.
                # Polars streaming handles CSV parsing; chunking bounds the Spark write.
                # The chunks go to a staging table: overwriting the published table
                # with the first chunk and appending the rest left only the chunks
                # done so far behind whenever a later one failed, with the previous
                # complete table already gone.
                staging = _staging_table(table)
                total_chunks = (len(files) + chunk_size - 1) // chunk_size
                try:
                    for i in range(0, len(files), chunk_size):
                        chunk = files[i : i + chunk_size]
                        polars_df = _scan_and_collect(key, chunk, metadata_types)
                        mode = "overwrite" if i == 0 else "append"
                        _write_to_delta(spark, polars_df, staging, mode=mode)
                        chunk_num = i // chunk_size + 1
                        print(
                            f"  ... {tbl_name:25s}   chunk {chunk_num}/{total_chunks} ({len(chunk)} files, staged)",
                            flush=True,
                        )
                    _publish_staged(spark, staging, table)
                except Exception:
                    with contextlib.suppress(Exception):
                        spark.sql(f"DROP TABLE IF EXISTS {staging}")
                    raise
            else:
                polars_df = _scan_and_collect(key, files, metadata_types)
                _write_to_delta(spark, polars_df, table)

            print(f"  OK  {tbl_name:25s} → {table} ({len(files)} files)", flush=True)
            tally.written += 1
            _apply_column_comments(spark, table, csv_dir)

        # PanicException too: Polars can panic on a malformed source while it
        # collects, and a panic is a BaseException that would end the whole job.
        except (Exception, pl.exceptions.PanicException) as e:  # noqa: BLE001 - any failure fails this table and is reported, never the run
            _report_failure(tbl_name, e)
            tally.failed += 1

    return tally


RADAR_COLLECTIONS = ("radar_precip", "radar_hail")

# The product prefix of a radar filename, matched in either case and reported in
# upper case: MeteoSwiss names the files ``cpc2630112000_00060.001.h5``, so an
# uppercase-only pattern matched nothing and every product came back empty.
RADAR_PRODUCT_PATTERN = "^[A-Za-z]+"


def _ingest_radar(
    spark: SparkSession,
    bronze_base: Path,
    cat: str,
    sch: str,
    keys: tuple[str, ...] = RADAR_COLLECTIONS,
) -> Tally:
    """Index radar HDF5 files into per-collection Delta catalog tables.

    Scans each collection's landing dir via Spark's binaryFile reader and
    MERGEs by path, so repeated 5-min runs only insert newly-arrived files.
    The HDF5 payload itself stays in the volume — the table just holds
    (path, modification_time, size_bytes).
    """
    tally = Tally()

    for key in keys:
        h5_dir = bronze_base / key
        if not h5_dir.exists() or not any(path.name.endswith(RADAR_SUFFIXES) for path in h5_dir.iterdir()):
            print(f"  --  {key:25s} skipped (no data)", flush=True)
            tally.skipped += 1
            continue

        new_df = (
            spark.read.format("binaryFile")
            .option("pathGlobFilter", f"*{{{','.join(RADAR_SUFFIXES)}}}")
            .load(str(h5_dir))
            .selectExpr(
                "path",
                # Product code from the filename prefix (RZC, TZC, CPC, BZC, MZC, ...).
                # CombiPrecip reanalysis (CPCH) shares CPC's filename, so it stays "CPC"
                # here — distinguish reanalysis via modification_time, which trails the
                # product time embedded in the filename by ~8 days.
                f"upper(regexp_extract(element_at(split(path, '/'), -1), '{RADAR_PRODUCT_PATTERN}', 0)) as product",
                "modificationTime as modification_time",
                "length as size_bytes",
            )
        )

        table = f"{cat}.{sch}.`{key}`"
        spark.sql(
            f"CREATE TABLE IF NOT EXISTS {table} "
            "(path STRING, product STRING, modification_time TIMESTAMP, size_bytes BIGINT) "
            "USING DELTA"
        )

        view = f"_{key}_new"
        new_df.createOrReplaceTempView(view)
        # WHEN MATCHED: pick up reanalysis overwrites (local mtime bumped, row should too),
        # and rows whose product an earlier version left empty — it matched only
        # uppercase names, and MeteoSwiss's are lowercase.
        # The interpolated names are not user-controlled SQL: `table` is built from
        # `cat`/`sch`, which both passed _validate_identifier (alphanumerics, underscore,
        # hyphen; backtick-quoted), and from `key`, which the caller constrains to
        # RADAR_COLLECTIONS literals. `view` derives from that same literal. Hence the
        # suppression on the MERGE below.
        merge_sql = (
            f"MERGE INTO {table} t USING {view} s ON t.path = s.path "  # nosec B608
            "WHEN MATCHED AND (s.modification_time > t.modification_time "
            "  OR t.product IS DISTINCT FROM s.product) THEN UPDATE SET "
            "  product = s.product, modification_time = s.modification_time, size_bytes = s.size_bytes "
            "WHEN NOT MATCHED THEN INSERT *"
        )
        spark.sql(merge_sql)

        count = new_df.count()
        print(f"  OK  {key:25s} → {table} ({count} files indexed)", flush=True)
        tally.written += 1

    return tally


def _ingest_climate_normals(spark: SparkSession, bronze_base: Path, catalog: str, schema: str) -> Tally:
    """Ingest English climate normals, retaining each measurement's identity.

    All or nothing, like the chunked groups: one unreadable file fails the
    table rather than replacing it with the files that happened to parse.
    The archive repeats each table in four languages; the English variant is
    the published one, matching the other curated metadata tables.
    """
    txt_dir = bronze_base / "climate_normals"
    if not bronze_base.is_dir():
        print("  --  climate_normals           skipped (no data)", flush=True)
        return Tally(skipped=1)

    table = f"{catalog}.{schema}.`climate_normals`"
    try:
        # Archive refreshes replace the entire directory. List and read it
        # under one lock, including the gap between the two publication renames.
        with hold(txt_dir):
            txt_files = sorted(txt_dir.glob("*.txt"))
            if not txt_files:
                print("  --  climate_normals           skipped (no TXT files)", flush=True)
                return Tally(skipped=1)
            english_files = [path for path in txt_files if path.name.endswith("_en.txt")]
            if not english_files:
                raise ValueError("No English climate-normal TXT tables found; the existing table is kept.")
            # scan_csv doesn't support encoding="latin1", so use eager read_csv.
            frames = [read_normals_txt(txt_path, with_identity=True) for txt_path in english_files]
            _write_to_delta(spark, pl.concat(frames, how="diagonal_relaxed"), table)
    except Exception as e:  # noqa: BLE001 - any failure fails this table and is reported, never the run
        _report_failure("climate_normals", e)
        return Tally(failed=1)
    print(f"  OK  {'climate_normals':25s} → {table} ({len(english_files)} English files)", flush=True)
    return Tally(written=1)


def _chunk_size(value: str) -> int:
    """``--chunk-size``, refused below 1 before Spark starts or a table is touched.

    Zero stopped ``range()`` part-way through a run, and a negative size skipped
    the chunk loop and went straight to publishing a staging table it had never
    written.
    """
    size = int(value)
    if size < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {size}")
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest MeteoSwiss CSVs → Delta tables via Polars + Spark.")
    parser.add_argument("--catalog", default="main")
    parser.add_argument("--schema", default="meteoswiss")
    parser.add_argument("--volume", default="landing")
    parser.add_argument(
        "--historical",
        action="store_true",
        help="Also ingest the historical time slice, with chunked writes for large collections (SMN, etc.)",
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--radar",
        nargs="*",
        default=None,
        metavar="COLLECTION",
        help="Only index radar HDF5 files into Delta catalogs. Pass one or more "
        "collection keys (radar_precip, radar_hail) to restrict; bare --radar ingests all.",
    )
    subset.add_argument(
        "--climate-normals-only",
        action="store_true",
        help="Rebuild only the climate_normals table from existing Bronze; missing input fails the run.",
    )
    parser.add_argument(
        "--chunk-size",
        type=_chunk_size,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Station files per chunk for large historical collections (default: {DEFAULT_CHUNK_SIZE})",
    )
    args = parser.parse_args()

    cat = _validate_identifier(args.catalog, "catalog")
    sch = _validate_identifier(args.schema, "schema")
    vol = _validate_identifier(args.volume, "volume")

    # Imported once the arguments are known to be good, so a bad one is
    # refused without pyspark being importable at all.
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("foehn-ingest").getOrCreate()

    # Unity Catalog DDL — only available on Databricks, skip for local spark-submit.
    on_databricks = "DATABRICKS_RUNTIME_VERSION" in os.environ
    if on_databricks:
        spark.sql(f"CREATE CATALOG IF NOT EXISTS {cat}")
        spark.sql(f"USE CATALOG {cat}")
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {cat}.{sch}")
        spark.sql(f"CREATE VOLUME IF NOT EXISTS {cat}.{sch}.{vol}")

    workspace = Workspace(Path(f"/Volumes/{args.catalog}/{args.schema}/{args.volume}"))

    if args.climate_normals_only:
        tally = _ingest_climate_normals(spark, workspace.bronze(), cat, sch)
        if tally.skipped:
            print("  FAIL climate_normals: no input to rebuild; download climate_normals first.", flush=True)
            tally = Tally(failed=1)
        _finish(tally)
        return

    if args.radar is not None:
        keys = tuple(args.radar) if args.radar else RADAR_COLLECTIONS
        invalid = [k for k in keys if k not in RADAR_COLLECTIONS]
        if invalid:
            raise SystemExit(f"Unknown radar collection(s): {invalid}. Valid: {list(RADAR_COLLECTIONS)}")
        _finish(_ingest_radar(spark, workspace.bronze(), cat, sch, keys))
        return

    total = Tally()
    for key in INGESTED_DATASETS:
        # The one dataset whose bronze files are TXT rather than CSV.
        if kind(key) is DatasetKind.DIRECT_ZIP:
            total += _ingest_climate_normals(spark, workspace.bronze(), cat, sch)
            continue

        csv_dir = workspace.bronze(key)
        if not is_present(csv_dir):
            print(f"  --  {key:25s}   skipped (no data)", flush=True)
            total += Tally(skipped=1)
            continue

        with hold(csv_dir):
            total += _ingest_collection(
                spark,
                key,
                csv_dir,
                cat,
                sch,
                historical=args.historical,
                chunked=args.historical,
                chunk_size=args.chunk_size,
            )

    _finish(total)


def _finish(total: Tally) -> None:
    """Print the summary, and exit non-zero if any table failed.

    Returning normally would have the scheduled job report success over stale or
    incomplete tables.
    """
    print(f"\nDone — {total.written} tables written, {total.skipped} skipped, {total.failed} failed.")
    if total.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
