"""Bronze → Parquet: one output per group, written atomically, skipped when current.

The convert stage of the pipeline, and nothing else. How a group's CSVs become one
table is :mod:`foehn.tablegroups`, and how MeteoSwiss writes a normals TXT is
:mod:`foehn.meteocsv`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl

from foehn.atomicwrite import staged
from foehn.meteocsv import read_normals_txt
from foehn.retention import retired_groups
from foehn.tablegroups import TableGroup, table_groups
from foehn.workspace import Workspace

logger = logging.getLogger(__name__)

# The two codecs the converters below actually use. Narrower than polars'
# ParquetCompression on purpose: a bare ``str`` is wider than the literal
# polars accepts, which the type checker rejects at the call site.
_ParquetCompression = Literal["zstd", "snappy"]


# The footer key naming the Bronze files an output was built from.
_SOURCES_KEY = "foehn_sources"
_PARAMETER_TYPES_KEY = "foehn_parameter_types"


@dataclass(frozen=True)
class ConversionGroup:
    """One Parquet output and the source files it is built from."""

    out_path: Path
    sources: list[Path]
    parameter_types: str | None = None
    """Canonical JSON of the declared CSV types. None for converters that do not use them."""


def _source_names(sources: Iterable[Path]) -> list[str]:
    return sorted(path.name for path in sources)


def _write_parquet_atomic(
    frame: pl.LazyFrame | pl.DataFrame,
    group: ConversionGroup,
    compression: _ParquetCompression = "zstd",
) -> None:
    """Write a frame to the group's output via a sibling temp file + Path.replace.

    A write that dies part-way (disk full, a source read error, OOM mid-stream)
    creates the output file before it fails. Writing straight to the final path
    would leave that truncated Parquet behind *with a fresh mtime* — which the
    up-to-date checks in the converters below read as "already converted" and
    skip from then on, so the next run reports success over a corrupt file.
    Staging into a temp file means a failed write leaves nothing at all.

    The footer records which *sources* the output was built from, so a source
    deleted from Bronze is noticed: every one left behind is older than the
    output, and by mtime alone the stale table was current.
    """
    metadata = {_SOURCES_KEY: json.dumps(_source_names(group.sources))}
    if group.parameter_types is not None:
        metadata[_PARAMETER_TYPES_KEY] = group.parameter_types
    with staged(group.out_path) as tmp:
        if isinstance(frame, pl.LazyFrame):
            frame.sink_parquet(tmp, compression=compression, metadata=metadata)
        else:
            frame.write_parquet(tmp, compression=compression, metadata=metadata)


ConvertOne = Callable[[ConversionGroup], None]


def _built_from(group: ConversionGroup) -> bool:
    """Whether the footer agrees with the current input files and declared types."""
    try:
        metadata = pl.read_parquet_metadata(group.out_path)
    except Exception:  # noqa: BLE001 - an unreadable footer is a reason to rebuild, never to fail
        return False
    if group.parameter_types is not None and metadata.get(_PARAMETER_TYPES_KEY) != group.parameter_types:
        # An older CSV output does not say which declarations it used. Even
        # an empty mapping today may mean a previous float override was removed.
        return False
    recorded = metadata.get(_SOURCES_KEY)
    if recorded is None:
        # Only a converter without declared types can accept an mtime-only
        # legacy output. A current CSV footer must also identify its sources.
        return group.parameter_types is None
    try:
        return json.loads(recorded) == _source_names(group.sources)
    except json.JSONDecodeError:
        return False


def _is_up_to_date(group: ConversionGroup) -> bool:
    """True when the output exists, is as new as every source, and was built from exactly them."""
    if not group.out_path.exists():
        return False
    out_mtime = group.out_path.stat().st_mtime
    if not all(f.stat().st_mtime <= out_mtime for f in group.sources):
        return False
    return _built_from(group)


def run_conversions(groups: Iterable[ConversionGroup], convert_one: ConvertOne, *, label: str) -> int:
    """Run each group's conversion, skipping outputs that are already current.

    Shared by the two converters below: the mtime up-to-date check, the
    converted/skipped/failed counters, the per-group try/except and the summary
    line. What differs between them is how a table is built — which is
    ``convert_one``.

    Returns:
        How many groups raised. Zero means everything succeeded, which is what
        gates ``_last_run.json``.
    """
    groups = list(groups)
    if not groups:
        return 0

    logger.info("Converting %s to Parquet:", label)
    converted = skipped = failed = 0
    for group in sorted(groups, key=lambda g: g.out_path.name):
        if _is_up_to_date(group):
            skipped += 1
            continue
        group.out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            convert_one(group)
        # PanicException too: a malformed source can make Polars panic while the
        # lazy scan streams, and a panic is a BaseException that would otherwise
        # end the whole run here instead of failing this one group.
        except (Exception, pl.exceptions.PanicException) as e:  # noqa: BLE001 - one group's failure is counted, not allowed to stop the rest
            failed += 1
            logger.warning("  %s (%d files)... FAIL: %s", group.out_path.name, len(group.sources), e)
            continue
        converted += 1

    logger.info("  Done: %d converted, %d skipped (up-to-date), %d failed", converted, skipped, failed)
    return failed


def _retire_parquet(dataset: str, workspace: Workspace) -> int:
    """Remove only foehn-authored rolling outputs after an authoritative refresh."""
    candidates = {
        tuple(path.stem.removeprefix(f"{dataset}_").split("_")): path
        for path in workspace.parquet(dataset).glob(f"{dataset}_*.parquet")
    }
    failed = 0
    for group in retired_groups(workspace.bronze(dataset), dataset, candidates):
        path = candidates[group]
        try:
            sources = json.loads(pl.read_parquet_metadata(path).get(_SOURCES_KEY, "null"))
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            # Not a failure: its source is gone, so no run could ever repair it,
            # and counting it would hold the Dataset's cursor back for good.
            logger.warning("  Keeping retired output %s: cannot read its source footer (%s)", path.name, exc)
            continue
        # An unrelated/legacy file without our source footer is not ours to remove.
        if not (isinstance(sources, list) and sources):
            continue
        try:
            path.unlink()
        except OSError as exc:
            failed += 1
            logger.warning("  Could not remove retired output %s: %s", path.name, exc)
        else:
            logger.info("  Removed retired rolling output %s", path.name)
    return failed


def _type_record(group: TableGroup) -> str | None:
    """The declared types as the footer records them."""
    if group.declared_types is None:
        return None
    return json.dumps({name: dtype.__name__ for name, dtype in group.declared_types.items()}, sort_keys=True)


def convert_to_parquet(dataset: str, workspace: Workspace) -> int:
    """Convert the CSVs in a Dataset's Bronze directory, one Parquet file per Table group.

    For example, all ``ogd-smn_*_d_recent.csv`` files become ``smn_d_recent.parquet``.
    Stays streaming the whole way: materialising every CSV blew up the driver on
    historical groups.

    Args:
        dataset: Key of a CSV Dataset (e.g. "smn").
        workspace: Where the CSVs are read from and the Parquet is written.

    Returns:
        Number of groups that failed to convert. Zero means everything succeeded;
        non-zero lets callers gate downstream state writes (e.g. ``_last_run.json``).
    """
    failed = _retire_parquet(dataset, workspace)
    tables = {
        workspace.parquet(dataset) / f"{group.name}.parquet": group
        for group in table_groups(workspace.bronze(dataset), dataset)
    }

    def convert_one(output: ConversionGroup) -> None:
        def sink(parts: Iterable[pl.LazyFrame]) -> None:
            (table,) = parts
            _write_parquet_atomic(table, output)

        tables[output.out_path].write(sink)
        logger.info("  %s (%d files)... OK", output.out_path.name, len(output.sources))

    outputs = [ConversionGroup(path, group.files, _type_record(group)) for path, group in tables.items()]
    return failed + run_conversions(outputs, convert_one, label=dataset)


def convert_normals_to_parquet(dataset: str, workspace: Workspace) -> int:
    """Convert C6 climate normals TXT files to Parquet.

    These files use tab separators, latin1 encoding, and have 8 header rows
    to skip before the actual data begins.
    """
    txt_files = sorted(workspace.bronze(dataset).glob("*.txt"))
    if not txt_files:
        return 0

    def convert_one(group: ConversionGroup) -> None:
        source = group.sources[0]
        df = read_normals_txt(source)
        _write_parquet_atomic(df, group, compression="snappy")
        logger.info("  %s... Converted", source.name)

    out_dir = workspace.parquet(dataset)
    groups = [ConversionGroup(out_dir / txt.with_suffix(".parquet").name, [txt]) for txt in txt_files]
    return run_conversions(groups, convert_one, label=dataset)
