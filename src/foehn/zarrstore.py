"""The Zarr store: what may be written to one, and how.

Everything foehn writes as Zarr goes through here: :func:`write` takes a whole Dataset,
:func:`growing` takes a cube one timestep at a time, in any order. Both decide what may
share a store. What the values mean is the caller's.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import shutil
import warnings
from collections.abc import Callable, Collection, Generator, Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from foehn import atomicwrite

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr


# --- What a caller sees ----------------------------------------------------


# Every write mode xarray accepts. Checked first, or an unknown one would pass for an append.
_ZARR_MODES = ("w", "w-", "a", "a-", "r+")
ZarrMode = Literal["w", "w-", "a", "a-", "r+"]


# The modes that build a store from nothing. The others extend one.
_CREATING = frozenset({"w", "w-"})


def check_target(store: Path, mode: str) -> None:
    """Refuse a write that cannot go to *store*: an unknown mode, or a place that holds something else.

    For before a download, which can be hundreds of MB. Writing asks again.
    """
    _check_mode(mode)
    _refuse_a_foreign_target(store)


def write(ds: xr.Dataset, store: Path, mode: str = "w", *, rechunk: dict[str, int] | None = None) -> None:
    """Write a whole Dataset to *store*.

    Args:
        ds: What to write.
        store: Where to.
        mode: ``"w"`` replaces the store once the new one is complete. ``"a"`` and
            ``"a-"`` extend it in place, with later timesteps or another variable, and
            raise ValueError before touching it for anything that would change what it
            holds. ``"r+"`` overwrites values in place. ``"w-"`` only creates.
        rechunk: Chunk sizes by dimension. Needs dask.
    """
    check_target(store, mode)
    with _destination(store, mode) as path:
        ds = _sanitize_noncf_time_units(ds)
        append_dim = None
        if mode not in _CREATING and _is_zarr_store(path):
            ds, append_dim = _plan_append(ds, path, mode)
        if rechunk:
            ds = ds.chunk(rechunk)
        _to_zarr(ds, path, mode, append_dim=append_dim)


@contextlib.contextmanager
def growing(store: Path, mode: str = "w") -> Generator[GrowingCube]:
    """A cube to put timesteps into, one at a time and in any order.

    The modes are :func:`write`'s. A replacement is published when the block ends, and
    dropped if it raises. An extended cube keeps every timestep that was put, and is
    in time order after a block that ends well.
    """
    check_target(store, mode)
    with _destination(store, mode) as path:
        cube = GrowingCube(store, path, mode)
        with cube._record_kept():  # noqa: SLF001 - its other half, in this module
            yield cube
        if mode not in {*_CREATING, "r+"}:
            _restore_time_order(path, list(cube.times))


class GrowingCube:
    """A cube being extended. Made by :func:`growing`."""

    record: dict[str, Any]
    """The caller's own notes on what the cube holds, by attribute name: each starts with ``foehn_``.

    Saved with every timestep and when the block ends, also when an error or Ctrl-C
    ends it. So change it only after the :meth:`put` it describes.
    """

    def __init__(self, store: Path, path: Path, mode: str) -> None:
        self._store = store
        self._path = path
        self._mode = mode
        extending = mode not in _CREATING
        # Read once and kept up to date by put, rather than read again for every timestep.
        self._axis, self._layout = _held(path, store) if extending else ({}, None)
        self._exists = self._layout is not None
        self.record = _read_record(path) if self._exists else {}

    @property
    def times(self) -> Collection[int]:
        """The timesteps the cube holds, as :func:`timestamps` counts them."""
        return self._axis.keys()

    def put(self, ds: xr.Dataset, source: str) -> None:
        """Add the one timestep *ds* holds, or replace the values the cube has for it.

        Args:
            ds: A Dataset with one ``time``, as a dimension or a lone coordinate.
            source: What to call it if it is refused, such as its filename.

        Raises:
            ValueError: It cannot share the cube: another grid, unit or set of fields.
        """
        if "time" not in ds.dims:
            ds = ds.expand_dims("time")
        ds["time"].encoding.update(_STACK_TIME_ENCODING)
        (stamp,) = timestamps(ds)
        if self._layout is None:
            self._layout = _Layout.of(ds)
        else:
            ds = _on_axes(ds, self._layout.axes)
            self._layout.refuse_another(ds, source, self._store)
        position = self._axis.get(stamp)
        if position is not None:
            _revise_in_place(ds, self._path, position)
            return
        # xarray replaces the store's attributes on every append, so the record goes along.
        ds = _sanitize_noncf_time_units(ds.assign_attrs(self.record))
        _to_zarr(ds, self._path, self._mode, append_dim="time" if self._exists else None)
        self._axis[stamp] = len(self._axis)
        # There is a store now. The rest extend it, whatever the mode was.
        self._exists, self._mode = True, "a"

    @contextlib.contextmanager
    def _record_kept(self) -> Generator[None]:
        """Save what changes in the record in here, also when it ends in an error."""
        before = copy.deepcopy(self.record)
        try:
            yield
        except BaseException:
            # The caller has to see what stopped it, not a failure to save the record.
            if self.record != before:
                try:
                    _write_record(self._path, self.record)
                except Exception as exc:  # noqa: BLE001 - the error on its way out matters more
                    logger.warning("Could not record what %s holds (%s)", self._store.name, exc)
            raise
        if self.record != before:
            _write_record(self._path, self.record)


# What the attributes that hold a cube's record start with. The rest are its files'.
_RECORD_PREFIX = "foehn_"


def _read_record(path: Path) -> dict[str, Any]:
    import zarr

    attrs = zarr.open_group(str(path), mode="r").attrs
    return {name: value for name, value in attrs.items() if name.startswith(_RECORD_PREFIX)}


def _write_record(path: Path, record: dict[str, Any]) -> None:
    import zarr

    zarr.open_group(str(path), mode="r+").attrs.update(record)


def timestamps(ds: xr.Dataset) -> list[int]:
    """The timestamps *ds* carries, in order, as integer nanoseconds.

    In one unit, because a radar file opens in seconds and a store in nanoseconds, and those
    two never compare equal.
    """
    return ds["time"].values.ravel().astype("datetime64[ns]").astype("int64").tolist()


# --- What is there, and where a write goes ---------------------------------


def _check_mode(mode: str) -> None:
    if mode not in _ZARR_MODES:
        raise ValueError(f"mode={mode!r} is not a Zarr write mode. Use one of: {', '.join(_ZARR_MODES)}.")


# How every refused append ends: what the caller can do instead.
REBUILD = 'Write to another store, or pass mode="w" to replace this one.'


def _is_zarr_store(path: Path) -> bool:
    """Whether *path* is the root of a Zarr group or array, and Zarr can read it as one.

    Has to be sure, since ``mode="w"`` deletes a directory that is one. A file named
    ``zarr.json`` is not enough.
    """

    def metadata(name: str) -> dict[str, Any]:
        try:
            found = json.loads((path / name).read_bytes())
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}

    v3 = metadata("zarr.json")
    kind = v3.get("node_type") if v3.get("zarr_format") == 3 else None
    if kind not in ("group", "array"):
        in_v2 = {".zgroup": "group", ".zarray": "array"}
        kind = next((kind for name, kind in in_v2.items() if metadata(name).get("zarr_format") == 2), None)
    if kind is None:
        return False
    try:
        import zarr
    except ImportError:
        return True  # nothing can be written without it, so nothing is replaced either
    try:
        if kind == "group":
            # Without the summary of its members: a store with a damaged one can be replaced.
            zarr.open_group(str(path), mode="r", use_consolidated=False)
        else:
            zarr.open_array(str(path), mode="r")
    except Exception:  # noqa: BLE001 - it raises whatever the missing or odd entry trips up
        return False
    return True


def _refuse_a_foreign_target(store: Path) -> None:
    """Refuse a target holding something other than a Zarr store.

    Replacing a store deletes the directory that was there, so a mistyped path
    (``store="~/Documents"``) would take everything in it along.
    """
    if not store.exists() or _is_zarr_store(store):
        return
    if store.is_dir() and not any(store.iterdir()):
        return
    what = "a directory with other files in it" if store.is_dir() else "a file"
    raise ValueError(
        f"{store} is {what}, not a Zarr store, and writing there could destroy it. "
        f"Choose a path that does not exist yet, e.g. {store / 'grid.zarr' if store.is_dir() else f'{store}.zarr'}."
    )


@contextlib.contextmanager
def _destination(store: Path, mode: str) -> Generator[Path]:
    """Where a write goes: a stage that replaces *store* once complete, or *store* itself to extend it."""
    if mode != "w":
        yield store
        return
    with atomicwrite.staged_directory(store, check=_refuse_a_foreign_target) as staged:
        yield staged


@contextlib.contextmanager
def _opened_store(store: Path, *, dask: bool = True) -> Generator[xr.Dataset]:
    """Open a Zarr store to read it back, closing it afterwards. Without dask even where there is one, if asked."""
    import xarray as xr

    with warnings.catch_warnings():
        # The store may have been written by something else, without consolidated metadata.
        warnings.filterwarnings("ignore", message=".*consolidated metadata.*", category=RuntimeWarning)
        opened = xr.open_zarr(store) if dask else xr.open_zarr(store, chunks=None)
    with opened:
        yield opened


# --- What xarray would get wrong -------------------------------------------


# The time units xarray can decode. The climate normals use others, such as "years".
_CF_TIME_UNITS = frozenset(
    {"microseconds", "milliseconds", "seconds", "minutes", "hours", "days", "us", "ms", "s", "min", "hr", "h", "d"}
)


def _sanitize_noncf_time_units(ds: xr.Dataset) -> xr.Dataset:
    """Rename non-CF temporal unit attrs so the dataset can be re-decoded later.

    xarray cannot open a store whose units say ``years since ...``. The values are unchanged.
    """
    for var in ds.variables.values():
        units = var.attrs.get("units")
        if isinstance(units, str) and " since " in units:
            head = units.split(" since ", 1)[0].strip().lower()
            if head not in _CF_TIME_UNITS:
                var.attrs["units_noncf"] = var.attrs.pop("units")
                if "calendar" in var.attrs:
                    var.attrs["calendar_noncf"] = var.attrs.pop("calendar")
                var.encoding.pop("units", None)
                var.encoding.pop("calendar", None)
    return ds


def _reads_back(new: xr.Variable, stored: xr.Variable) -> bool:
    """Whether *new*'s times survive being written in the unit *stored* counts in.

    Where that unit cannot hold them, xarray switches to a finer one without saying so in
    the store: five minutes, in a store that counts days, read back as five days.
    """
    import xarray as xr

    units = stored.encoding.get("units")
    if not isinstance(units, str) or " since " not in units:
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # xarray warns of the switch; the answer below is what counts
        encoded = xr.conventions.encode_cf_variable(xr.Variable(new.dims, new.values, encoding=stored.encoding))
        attrs = {**encoded.attrs, "units": units}
        decoded = xr.conventions.decode_cf_variable("time", xr.Variable(encoded.dims, encoded.values, attrs))
        return bool(decoded.equals(xr.Variable(new.dims, new.values)))


def _to_zarr(
    ds: xr.Dataset,
    path: Path,
    mode: str,
    *,
    append_dim: str | None = None,
    zarr_format: int | None = None,
) -> None:
    """Hand *ds* to xarray. Checks nothing: what may join a store is settled before this."""
    # Not earlier: a refused write must not leave an empty directory behind.
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        # Consolidated metadata is not in the Zarr v3 specification, but it makes opening a
        # store fast, and the ordinary metadata is written as well.
        warnings.filterwarnings(
            "ignore",
            message="Consolidated metadata is currently not part in the Zarr format 3 specification",
        )
        zarr_mode = cast("ZarrMode", mode)
        if append_dim is not None:
            ds.to_zarr(path, mode=zarr_mode, append_dim=append_dim)
        else:
            ds.to_zarr(path, mode=zarr_mode, zarr_format=zarr_format)


# --- What may share a store ------------------------------------------------


# How MeteoSwiss writes "no dimension". One satellite series can use both 1.0 and 1.
_DIMENSIONLESS = frozenset({"1.0", "1", "-"})


def _units(ds: xr.Dataset) -> dict[Hashable, str]:
    """The unit of each variable that states one, also where it was moved aside as non-CF.

    A time counts from its unit: the monthly grids of two months both hold 0, in "months
    since" each its own month.
    """
    units = {name: str(var.attrs.get("units", var.attrs.get("units_noncf", ""))) for name, var in ds.variables.items()}
    return {name: "1" if unit in _DIMENSIONLESS else unit for name, unit in units.items() if unit}


def _refuse_other_units(ds: xr.Dataset, stored: Mapping[Hashable, str], store: Path) -> None:
    """Raise ValueError if *store* would state another unit for *ds*'s values than they are in.

    xarray keeps the store's unit and converts nothing, so 2 cm written into a store of
    millimetres read back as 2 mm. Data without a unit is refused there too. A store that
    states no unit is extended, as the radar cubes of foehn 0.5.0 have none.
    """
    ours = _units(ds)
    for name, unit in stored.items():
        if name in ds.variables and ours.get(name) != unit:
            raise ValueError(
                f"{store.name} holds {str(name)!r} in {unit!r} and the data being written has it in "
                f"{ours.get(name, 'no stated unit')!r}, which would read back as {unit!r}. {REBUILD}"
            )


def _along_time(ds: xr.Dataset) -> set[str]:
    """The variables that have a value per timestep, the time axis itself among them."""
    return {str(name) for name, var in ds.variables.items() if "time" in var.dims}


# How far apart two cell centres may lie and still be taken for one: a hundredth of
# a cell, 10 m on the 1 km radar composites.
_AXIS_TOLERANCE = 0.01


def _same_axis(ours: np.ndarray, theirs: np.ndarray) -> bool:
    """Whether two axes of cell centres belong to one grid.

    Not exactly, because the radar cubes of foehn 0.5.0 are a few metres off. Labels and
    lead times have to be equal.
    """
    import numpy as np

    if ours.shape != theirs.shape:
        return False
    if ours.dtype.kind not in "iuf" or theirs.dtype.kind not in "iuf":
        return np.array_equal(ours, theirs)
    ours, theirs = ours.astype("float64"), theirs.astype("float64")
    # The narrowest cell, for an axis that is not evenly spaced.
    cell = abs(np.diff(theirs)).min() if theirs.size > 1 else 0.0
    return bool((abs(ours - theirs) <= _AXIS_TOLERANCE * cell).all())


def _axes(ds: xr.Dataset) -> dict[str, np.ndarray]:
    """The coordinates that place a field, by dimension. Not time, which a store grows along."""
    return {str(name): index.to_numpy() for name, index in ds.indexes.items() if name != "time"}


def _on_axes(ds: xr.Dataset, held: Mapping[str, np.ndarray]) -> xr.Dataset:
    """*ds* on the axes a store holds, where its own are the same grid. Any other axis is left to be refused.

    Decides here what the same grid is, so that later checks can compare exactly. The store's
    axes are kept because xarray would replace them with those appended last.
    """
    ours = _axes(ds)
    same = [name for name, axis in held.items() if name in ours and _same_axis(ours[name], axis)]
    return ds.assign_coords({name: (name, held[name], ds[name].attrs) for name in same})


def _plan_append(ds: xr.Dataset, store: Path, mode: str) -> tuple[xr.Dataset, str | None]:
    """*ds* as it can join *store*, and the dimension to append it along, or None if it only adds variables.

    xarray's append mode overwrites every variable the two share, so writing January to a
    store of December would leave January alone. A write that would change what the store
    holds is refused here instead, before anything is touched. ``r+`` is meant to overwrite,
    and is refused only what would change the meaning of other values.
    """
    with _opened_store(store) as existing:
        ds = _on_axes(ds, _axes(existing))
        shared = sorted((name for name in ds.variables if name in existing.variables), key=lambda n: ds[n].size)

        def unchanged(name: Hashable) -> bool:
            return ds.variables[name].equals(existing.variables[name])

        _refuse_other_units(ds, _units(existing), store)
        garbled = [n for n in shared if not _reads_back(ds.variables[n], existing.variables[n])]
        if mode == "r+":
            _refuse_moving_others(ds, existing, store, unchanged)
        else:
            # xarray would write a variable of another size, and the store would not open again.
            resized = any(existing.sizes.get(dim, size) != size for dim, size in ds.sizes.items())
            # Smallest first, so that a differing time axis settles it before fields are read.
            if not resized and all(unchanged(name) for name in shared):
                return ds, None
            _refuse_unless_later(ds, existing, store, unchanged)
        if garbled:
            unit = existing[garbled[0]].encoding["units"]
            raise ValueError(
                f"{store.name} counts {garbled[0]!r} in {unit!r}, which cannot hold the times being written; "
                f"they would read back wrong. {REBUILD}"
            )
    return ds, None if mode == "r+" else "time"


def _refuse_moving_others(
    ds: xr.Dataset, existing: xr.Dataset, store: Path, unchanged: Callable[[Hashable], bool]
) -> None:
    """Raise ValueError if writing *ds* over *existing* would place or date a variable *ds* does not hold anew."""
    changed = {name for name in ds.coords if name in existing.coords and not unchanged(name)}
    moved = sorted(
        str(name) for name, var in existing.data_vars.items() if name not in ds.variables and changed & set(var.coords)
    )
    if moved:
        raise ValueError(
            f"{sorted(map(str, changed))} of the data being written differ from {store.name}'s, which would move "
            f"{moved} there as well. {REBUILD}"
        )


def _refuse_unless_later(
    ds: xr.Dataset, existing: xr.Dataset, store: Path, unchanged: Callable[[Hashable], bool]
) -> None:
    """Raise ValueError unless *ds* continues *existing* along ``time`` and changes nothing else."""
    ours, theirs = _along_time(ds), _along_time(existing)
    overwritten = sorted(
        str(name)
        for name in ds.variables
        if name in existing.variables and str(name) not in ours & theirs and not unchanged(name)
    )
    if overwritten:
        single = "time" in overwritten and not existing["time"].dims
        hint = " It holds one timestep; to collect several, build a new store with stack=True." if single else ""
        raise ValueError(f'mode="a" would overwrite {overwritten} in {store.name}, not add to them.{hint} {REBUILD}')
    sizes = {
        str(dim): (existing.sizes[dim], size)
        for dim, size in ds.sizes.items()
        if dim != "time" and existing.sizes.get(dim, size) != size
    }
    if sizes:
        differing = ", ".join(f"{dim} ({held} in the store, {new} here)" for dim, (held, new) in sorted(sizes.items()))
        raise ValueError(f"The data being appended is on another grid than {store.name}: {differing}. {REBUILD}")
    if ours != theirs or "time" not in ours:
        raise ValueError(
            f"{store.name} holds {sorted(theirs)} along time and the data being appended "
            f"{sorted(ours)}; appending would leave them different lengths. {REBUILD}"
        )
    new, stored = ds.indexes["time"], existing.indexes["time"]
    if new.dtype.kind != stored.dtype.kind:
        raise ValueError(
            f"{store.name} counts time in {stored.dtype} and the data being appended in {new.dtype}, "
            f"so they cannot share an axis. {REBUILD}"
        )
    if not (new.is_monotonic_increasing and new.is_unique and new[0] > stored.max()):
        known = len(new.intersection(stored))
        raise ValueError(
            f'{store.name} already reaches {stored.max()}, and mode="a" only adds later timesteps: of the '
            f"{len(new)} being appended (from {new.min()}), {known} are already in it. "
            f"Narrow match= to the new files. {REBUILD}"
        )


@dataclass(frozen=True)
class _Layout:
    """What all timesteps of a cube share, and one that is added or revised has to match.

    xarray checks none of it: an append would move every earlier timestep to its own grid.
    """

    units: dict[Hashable, str]
    fields: set[str]
    axes: dict[str, np.ndarray]

    @classmethod
    def of(cls, ds: xr.Dataset) -> _Layout:
        return cls(_units(ds), _along_time(ds), _axes(ds))

    def refuse_another(self, ds: xr.Dataset, source: str, store: Path) -> None:
        """Raise ValueError unless *ds*, read from *source*, can share the cube in *store*."""
        import numpy as np

        _refuse_other_units(ds, self.units, store)
        theirs = _Layout.of(ds)
        if theirs.fields != self.fields:
            # One would grow without the other, and the store then no longer opens.
            raise ValueError(
                f"{store.name} holds {sorted(self.fields)} along time and {source} has {sorted(theirs.fields)}, "
                f"so they cannot share a cube. {REBUILD}"
            )
        for name, new in theirs.axes.items():
            held = self.axes.get(name, new)
            if not np.array_equal(new, held):
                raise ValueError(
                    f"{source} is on another grid than {store.name}: {name} has {new.size} cells from {new[0]} "
                    f"to {new[-1]}, and {held.size} from {held[0]} to {held[-1]} in the store. {REBUILD}"
                )


def _held(path: Path, store: Path) -> tuple[dict[int, int], _Layout | None]:
    """Where each timestep sits on an existing cube's time axis, and what they share. Nothing if there is no cube.

    Read from *path*; *store* is what the cube is called.

    Refuses an axis that repeats a timestamp, as an older foehn could write when a radar
    observation had two revisions. Which one is right cannot be told from the store.
    """
    if not _is_zarr_store(path):
        return {}, None
    with _opened_store(path) as existing:
        stamps = timestamps(existing) if "time" in existing.coords else []
        layout = _Layout.of(existing)
    axis = {stamp: position for position, stamp in enumerate(stamps)}
    if len(axis) < len(stamps):
        raise ValueError(
            f"{store.name} repeats {len(stamps) - len(axis)} timestamp(s) on its time axis, left by a foehn "
            "version that appended two revisions of one radar observation. Extending it would keep "
            'whichever copy came first. Rebuild it with mode="w" (the default), e.g. '
            'foehn.to_zarr(dataset, match=..., stack=True, mode="w").'
        )
    return axis, layout


# --- Cubes that grow -------------------------------------------------------


# Fixed, because xarray would choose a unit for each append and the time axis would be wrong.
_STACK_TIME_ENCODING = {"units": "seconds since 1970-01-01", "calendar": "proleptic_gregorian", "dtype": "int64"}


def _revise_in_place(ds: xr.Dataset, store: Path, position: int) -> None:
    """Overwrite the timestep at *position* with *ds*, leaving the rest of the cube alone.

    An append would add the timestamp a second time.
    """
    # The coordinates are there already, and a region write does not take them.
    payload = ds.drop_vars([name for name in ds.coords if name in ds.variables])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*consolidated metadata.*", category=RuntimeWarning)
        payload.to_zarr(store, region={"time": slice(position, position + 1)})
    logger.debug("Revised timestep %d of %s in place", position, store.name)


# Timesteps held in memory at once while a cube is rewritten.
_REORDER_BLOCK = 16


def _restore_time_order(store: Path, stamps: list[int]) -> None:
    """Rewrite *store* in time order, if *stamps*, its axis, is out of order.

    An append adds at the end, so a timestep published late lands after newer ones, and a
    time range can no longer be selected. Rewritten from the store itself, since MeteoSwiss
    may no longer hold the files, and a few timesteps at a time.
    """
    order = sorted(range(len(stamps)), key=stamps.__getitem__)
    if order == list(range(len(stamps))):
        return
    logger.info("Rewriting %s in time order: it holds timesteps added after later ones", store.name)
    import zarr

    # In the format it has: the compressors of one are not valid in the other.
    zarr_format = zarr.open_group(str(store), mode="r").metadata.zarr_format
    with atomicwrite.staged_directory(store) as staged, _opened_store(store, dask=False) as cube:
        for start in range(0, len(order), _REORDER_BLOCK):
            block = cube.isel(time=order[start : start + _REORDER_BLOCK]).load()
            if start:
                _to_zarr(block, staged, "a", append_dim="time")
            else:
                _to_zarr(block, staged, "w", zarr_format=zarr_format)
        _carry_over(store, staged)


# The metadata of a Zarr store's root, in either format.
_ROOT_METADATA = frozenset({"zarr.json", ".zgroup", ".zattrs", ".zmetadata"})


def _carry_over(store: Path, staged: Path) -> None:
    """Take along into *staged* what *store* holds beside the cube: other groups, or any file.

    The rewritten store has only the cube, and the directory is replaced whole.
    """
    beside = [path for path in store.iterdir() if path.name not in _ROOT_METADATA and not (staged / path.name).exists()]
    if not beside:
        return
    for path in beside:
        if path.is_dir() and not path.is_symlink():
            shutil.copytree(path, staged / path.name, symlinks=True)
        else:
            shutil.copy2(path, staged / path.name, follow_symlinks=False)
    import zarr

    with warnings.catch_warnings():
        # It warns about files that are not Zarr's, and that the v3 specification has no
        # consolidated metadata.
        warnings.simplefilter("ignore")
        zarr.consolidate_metadata(str(staged))


__all__ = ["REBUILD", "GrowingCube", "check_target", "growing", "timestamps", "write"]
