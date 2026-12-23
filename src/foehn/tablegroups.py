"""From a :term:`Table group`'s Bronze files to its one table.

What Parquet and Delta share: which files become which table, how they are read and
combined, and what type each column has. Where the table goes is the caller's, as a
function that writes it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from foehn.bronze import group_csv_files
from foehn.collections import DatasetKind, kind
from foehn.meteocsv import column_from_dtype_error, combine_frames, load_metadata_types, scan_dataset_csv

logger = logging.getLogger(__name__)

Sink = Callable[[Iterable[pl.LazyFrame]], None]
"""Writes a table, given as one or more parts with the same columns and types.

Called again from the first part when a column has to be widened, so it has to
replace whatever an earlier call left. An error polars raises must reach the caller
of :meth:`TableGroup.write` as it is: it names the column.
"""

# The kinds whose Collections declare a type per parameter. The scenario files are
# typed by reading each of them in full.
_DECLARED_KINDS = frozenset({DatasetKind.STANDARD_CSV, DatasetKind.FORECAST_CSV})


@dataclass(frozen=True)
class TableGroup:
    """The Bronze files of one table. Read and written with the Dataset's Bronze lock held."""

    dataset: str

    key: tuple[str, ...]
    """Granularity and Time slice, as far as the Dataset's files have them."""

    files: list[Path]

    declared_types: dict[str, type[pl.DataType]] | None
    """The parameter types the Collection declares. None for a kind that declares none."""

    @property
    def name(self) -> str:
        """The table's name: ``smn_d_recent``, ``smn_d`` or ``smn``."""
        return "_".join((self.dataset, *self.key))

    def write(self, sink: Sink, *, files_per_part: int | None = None) -> None:
        """Hand the table to *sink*, again from the start whenever a column turns out wider.

        A column has one type in the whole group: the declared one, or Float64 when
        any file holds decimals. Polars finds those only while *sink* reads the rows,
        which is why the retry is here, around it.

        Args:
            sink: Writes the table.
            files_per_part: How many files one part is built from. None for a single
                part, and a Forecast run is always one: its files are columns.

        Raises:
            ValueError: If any file cannot be opened. It names all of them, and
                *sink* has not been called.
        """
        if files_per_part is not None and files_per_part < 1:
            raise ValueError(f"files_per_part must be at least 1, got {files_per_part}")
        widened: dict[str, type[pl.DataType]] = {}
        while True:
            frames = self._open(widened)
            try:
                sink(self._parts(frames, files_per_part))
            except (pl.exceptions.ComputeError, pl.exceptions.SchemaError) as exc:
                column = column_from_dtype_error(str(exc))
                # Float64 is as wide as it goes, so a second failure is not a matter of width.
                if column is None or column in widened or (self.declared_types or {}).get(column) == pl.Float64:
                    raise
                widened[column] = pl.Float64
                logger.info("  %s: %s holds decimals, starting again with it as Float64", self.name, column)
            else:
                return

    def _open(self, widened: dict[str, type[pl.DataType]]) -> list[pl.LazyFrame]:
        types = {**(self.declared_types or {}), **widened}
        frames: list[pl.LazyFrame] = []
        unreadable: list[str] = []
        for path in self.files:
            try:
                frame = scan_dataset_csv(path, self.dataset, metadata_types=types)
                frame.collect_schema()  # a scan opens nothing by itself
            except Exception as exc:  # noqa: BLE001 - every unreadable file is named, not just the first
                reason = next(iter(str(exc).splitlines()), "")
                unreadable.append(f"{path.name}: {reason or type(exc).__name__}")
            else:
                frames.append(frame)
        if unreadable:
            # A table of the files that did open would be newer than every source, and
            # so pass for complete on every later run.
            raise ValueError(
                f"{len(unreadable)} of {len(self.files)} file(s) unreadable, so nothing is written:\n    "
                + "\n    ".join(unreadable)
            )
        return frames

    def _parts(self, frames: list[pl.LazyFrame], files_per_part: int | None) -> Iterator[pl.LazyFrame]:
        names = [path.name for path in self.files]
        whole = combine_frames(frames, self.dataset, names)
        if files_per_part is None or files_per_part >= len(frames) or kind(self.dataset) is DatasetKind.FORECAST_CSV:
            yield whole
            return
        # A part alone would be typed by its own files: whole numbers here, decimals there.
        schema = whole.collect_schema()
        for start in range(0, len(frames), files_per_part):
            stop = start + files_per_part
            part = combine_frames(frames[start:stop], self.dataset, names[start:stop])
            present = part.collect_schema()
            yield part.select(
                (pl.col(column) if column in present else pl.lit(None)).cast(dtype).alias(column)
                for column, dtype in schema.items()
            )


def table_groups(csv_dir: Path, dataset: str) -> list[TableGroup]:
    """The Table groups in a CSV Dataset's Bronze directory, by name. Empty when it holds no data files."""
    declared = load_metadata_types(csv_dir) if kind(dataset) in _DECLARED_KINDS else None
    groups = [TableGroup(dataset, key, files, declared) for key, files in group_csv_files(csv_dir, dataset).items()]
    return sorted(groups, key=lambda group: group.name)


__all__ = ["Sink", "TableGroup", "table_groups"]
