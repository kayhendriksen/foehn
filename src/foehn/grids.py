"""How one gridded :class:`~foehn.collections.DatasetKind` becomes an xarray Dataset.

The grid counterpart to :mod:`foehn.readers`, and placed the same way: below
:mod:`foehn.registry`, so :class:`~foehn.registry.KindSpec` can carry a
:class:`GridReader` beside its ``download``, ``convert`` and ``load`` adapters.
The public ``open_dataset`` and ``to_zarr`` live in :mod:`foehn.api`, exactly as
``load`` does.

Upstream's file conventions are not here: ODIM's gain/offset/nodata scaling is
:mod:`foehn.odim`, ICON's unstructured cell coordinates are :mod:`foehn.icon`,
and getting a match's files onto disk is an injected acquisition adapter. What
is left is the readers themselves — the same split the tabular path has between
``readers``, ``meteocsv``, ``assets`` and ``transfer``.

Supported formats
-----------------
* NetCDF (climate grids, normals, scenarios) — xarray auto-detects the engine.
* GRIB2 (ICON-CH1/CH2 forecasts, KENDA analysis) — cfgrib engine.
* HDF5/ODIM radar composites (CombiPrecip, hail) — bespoke ODIM reader. These are
  Cartesian ``COMP`` grids (not polar volumes, so not xradar): read via h5py with
  ODIM gain/offset scaling onto Swiss LV95 x/y coordinates.

All formats install via the single optional 'grids' extra (``pip install
"foehn[grids]"``). GRIB2 and radar collections hold thousands of single-field
files, so opening one requires a ``match`` that resolves to a single file (the
cap is enforced before downloading). ICON GRIB2 comes back on a 1-D ``values``
dimension; cell ``lat``/``lon`` are joined from the collection's horizontal-
constants file (best-effort), so the unstructured grid is geo-referenced.

Opening reads a single file; a kind's :attr:`GridReader.cube` assembles the
matched set into one store using the best method for that kind — radar stacks
timesteps into ``(time, y, x)`` incrementally, GRIB2 promotes its varying
forecast axes into an N-D cube via combine_by_coords. Both paths download to the
local bronze cache and read from disk (the tabular ``to_parquet()`` analog). A
cloud-lazy GRIB2 path (kerchunk/VirtualiZarr, to avoid loading the whole set
into memory) is future work.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Generator, Hashable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import IO, TYPE_CHECKING, Any, Literal, Protocol, cast

from foehn import atomicwrite, coherence, icon, odim
from foehn._locking import is_held, take_hold
from foehn.collections import COLLECTION_META
from foehn.fetch import Fetcher
from foehn.workspace import Workspace

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr
    from xarray import Dataset as XrDataset  # for scopes where a parameter named ``xr`` hides the module


# --- Optional dependencies -------------------------------------------------


def _require_xarray() -> ModuleType:
    """Import xarray, or raise a helpful error pointing at the optional extra."""
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "Reading gridded data requires the optional 'grids' dependencies "
            "(xarray + h5netcdf). Install them with:\n\n"
            '  pip install "foehn[grids]"\n'
        ) from exc
    return xr


def require_netcdf() -> None:
    """A :data:`Require`: NetCDF needs only xarray."""
    _require_xarray()


def require_grib2() -> None:
    """A :data:`Require`: GRIB2 needs xarray plus cfgrib + eccodes."""
    _require_xarray()
    try:
        import cfgrib  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Reading GRIB2 forecasts requires cfgrib + eccodes, part of the optional "
            "'grids' dependencies. Install them with:\n\n"
            '  pip install "foehn[grids]"\n'
        ) from exc


def _require_dask() -> None:
    """dask is *not* part of the 'grids' extra, and ``rechunk=`` needs it.

    Named here with the other three so every optional-import message foehn can
    raise sits in one place. Private, unlike them: nothing in ``KINDS`` carries
    it — rechunking is a caller's request, not a property of a kind — so
    :meth:`GridReader.write_store` checks it before anything is fetched, and
    :func:`_write_zarr` where the rechunk happens.
    """
    if not _dask_available():
        raise ImportError(
            "to_zarr(rechunk=...) requires dask, which is not part of the "
            "'grids' extra. Install it with:\n\n  pip install dask\n"
        )


def _dask_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("dask") is not None


def require_radar() -> None:
    """A :data:`Require`: ODIM composites need xarray plus h5py + pyproj."""
    _require_xarray()
    try:
        import h5py  # noqa: F401
        import pyproj  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Reading HDF5/ODIM radar composites requires h5py + pyproj, part of the optional "
            "'grids' dependencies. Install them with:\n\n"
            '  pip install "foehn[grids]"\n'
        ) from exc


# --- A stable set of files to read from ------------------------------------

_SNAPSHOT_PREFIX = ".foehn-snapshot-"
_HOLD_PREFIX = ".foehn-hold-"
_SNAPSHOT_STALE_AFTER = 24 * 60 * 60

# One id for this process, for its whole life. It names both the hold and the
# snapshots the hold speaks for, so another process can ask "is the owner of
# this snapshot still running?" with a single lock file rather than one per
# snapshot. A hold per snapshot would cost a descriptor per read, and enough
# reads would exhaust the process's descriptors even with every Dataset closed.
_HOLD_ID = uuid.uuid4().hex

_holds: dict[Path, IO[bytes]] = {}
"""The one open hold per bronze directory this process has snapshotted into."""

_InodeKey = tuple[str, tuple[tuple[int, int], ...]]
"""A directory, and the ``(device, inode)`` of each file read from it."""

_reusable: dict[_InodeKey, list[Path]] = {}
"""Snapshots keyed by the inodes they link, so repeated reads share one."""

_made: list[Path] = []
"""Snapshot directories to remove on the way out."""

_pinned: set[Path] = set()
"""Snapshots an ordinary read was handed. Kept until exit: see _clean_snapshots."""

_users: dict[Path, int] = {}
"""How many open :func:`transient_snapshots` scopes are reading through each snapshot."""

_registry_lock = threading.Lock()
"""Guards the four registries above: the MCP server reads grids from many threads."""

_scope = threading.local()


def _hold_id_of(snapshot: Path) -> str:
    return snapshot.name[len(_SNAPSHOT_PREFIX) :].split("-", 1)[0]


def _take_process_hold(out_dir: Path) -> None:
    """Say, once per directory, that this process has live snapshots here."""
    if out_dir in _holds:
        return
    _holds[out_dir] = take_hold(out_dir / f"{_HOLD_PREFIX}{_HOLD_ID}.lock")


def _reap_stale_snapshots(out_dir: Path) -> None:
    """Remove snapshots whose owner is gone.

    Age alone is not abandonment. A process can outlive the lifetime below and
    still be reading through its snapshot, and deleting one out from under a
    live Dataset turns a stale directory into a FileNotFoundError mid-read — so
    the owner's hold is asked first.
    """
    cutoff = time.time() - _SNAPSHOT_STALE_AFTER
    for candidate in out_dir.glob(f"{_SNAPSHOT_PREFIX}*"):
        try:
            if candidate.stat().st_mtime >= cutoff:
                continue
            if is_held(out_dir / f"{_HOLD_PREFIX}{_hold_id_of(candidate)}.lock"):
                logger.debug("%s is old but its owner is still running; leaving it", candidate.name)
                continue
            shutil.rmtree(candidate, ignore_errors=True)
        except OSError:
            continue
    # A process that is killed leaves its hold's file behind too. Only the
    # process that made one ever locks it, so an old one nobody holds is done with.
    for lock in out_dir.glob(f"{_HOLD_PREFIX}*.lock"):
        with contextlib.suppress(OSError):
            if lock.stat().st_mtime < cutoff and not is_held(lock):
                lock.unlink()


def _inode_key(out_dir: Path, files: list[Path]) -> _InodeKey | None:
    """What makes two reads the same read: the very inodes they would link."""
    try:
        return (str(out_dir), tuple(sorted((f.stat().st_dev, f.stat().st_ino) for f in files)))
    except OSError:
        return None


def _snapshot(files: list[Path], out_dir: Path) -> list[Path]:
    """Give the reader a set of files that cannot change underneath it.

    Holding the refresh lock until the files were open is not enough. xarray
    keeps a bounded cache of open files and *closes* the ones it evicts, then
    reopens them **by path** on the next lazy read — so a Dataset opened from a
    coherent set still returned a later generation once its handle had been
    evicted and the file replaced underneath.

    A hard link names the inode, not the path. Publication replaces a file by
    renaming over it, which leaves the inode this link holds untouched, so a
    reopen through the snapshot reads the bytes it opened. Nothing is copied.

    Reads of the same inodes share one snapshot: a loop that opens the same
    unchanged files would otherwise leave a directory per pass, each pinning the
    generation it linked.

    Where the filesystem has no hard links, the files are *copied* instead:
    falling back to the originals would silently bring the race back. The copy
    is announced because it is slow.

    Resolved once, here, before it names anything: ``out_dir`` reaches this
    function as whatever spelling its caller used, and the ownership hold and
    the reuse cache both key on it directly. Two spellings of one directory
    otherwise look like two directories — worse, a second hold on the same
    real directory opens a fresh handle on the same lock file and flocks it
    against the handle this process already holds, so ``take_hold`` raises
    ``BlockingIOError`` locking against itself rather than recognizing it
    already owns the directory.
    """
    out_dir = out_dir.resolve()
    _reap_stale_snapshots(out_dir)

    key = _inode_key(out_dir, files)
    if key is not None:
        with _registry_lock:
            existing = _reusable.get(key)
        if existing and all(link.exists() for link in existing):
            _claim(existing[0].parent)
            return existing

    snapshot = out_dir / f"{_SNAPSHOT_PREFIX}{_HOLD_ID}-{uuid.uuid4().hex}"
    snapshot.mkdir(mode=0o700)
    try:
        _take_process_hold(out_dir)
        linked = [_link_or_copy(source, snapshot / source.name) for source in files]
    except BaseException:
        shutil.rmtree(snapshot, ignore_errors=True)
        raise
    with _registry_lock:
        _made.append(snapshot)
        if key is not None:
            _reusable[key] = linked
    _claim(snapshot)
    return linked


def _claim(snapshot: Path) -> None:
    """Record who reads through *snapshot*: the innermost transient scope, or a pinned read."""
    stack = getattr(_scope, "stack", None)
    with _registry_lock:
        if stack:
            stack[-1].append(snapshot)
            _users[snapshot] = _users.get(snapshot, 0) + 1
        else:
            _pinned.add(snapshot)


@contextlib.contextmanager
def transient_snapshots() -> Generator[None]:
    """Remove the read snapshots taken inside this block once it ends.

    For a caller that closes every Dataset it opens before leaving the block —
    the MCP server's ``describe_grid``. Snapshots are otherwise kept until the
    process exits (see :func:`_clean_snapshots`), so a long-running server kept
    one per call, each pinning the generation of the files it linked long after
    upstream had replaced them. A snapshot also handed to a read outside any
    scope stays pinned, since that Dataset may still be reading through it.
    """
    stack = getattr(_scope, "stack", None)
    if stack is None:
        stack = _scope.stack = []
    taken: list[Path] = []
    stack.append(taken)
    try:
        yield
    finally:
        stack.pop()
        for snapshot in taken:
            _release(snapshot)


def _release(snapshot: Path) -> None:
    """Give back one scope's use of *snapshot*, removing it when nothing else reads through it.

    Under the directory's refresh lock: a read decides to reuse a snapshot under
    that lock, so it cannot claim this one in the middle of its removal.
    """
    with coherence.refresh_lock(snapshot.parent):
        with _registry_lock:
            remaining = _users.get(snapshot, 0) - 1
            if remaining > 0:
                _users[snapshot] = remaining
                return
            _users.pop(snapshot, None)
            if snapshot in _pinned:
                return
            if snapshot in _made:
                _made.remove(snapshot)
            for key in [key for key, links in _reusable.items() if links and links[0].parent == snapshot]:
                del _reusable[key]
        shutil.rmtree(snapshot, ignore_errors=True)


def _link_or_copy(source: Path, destination: Path) -> Path:
    try:
        os.link(source, destination)
    except OSError as exc:
        logger.warning(
            "Could not hard-link %s into a read snapshot (%s); copying instead. This is slower, and "
            "happens on filesystems without hard links.",
            source.name,
            exc,
        )
        shutil.copy2(source, destination)
    return destination


def _clean_snapshots() -> None:
    """Drop this process's snapshots and release its holds.

    Not tied to a Dataset's lifetime: a Dataset derived from another shares its
    file handles but not its identity, so collecting the original would pull the
    files out from under the derived one. Released at exit instead, and reaped
    later by a process that finds them old and their owner gone.
    """
    for snapshot in _made:
        shutil.rmtree(snapshot, ignore_errors=True)
    _made.clear()
    _reusable.clear()
    _pinned.clear()
    _users.clear()
    for out_dir, hold in _holds.items():
        with contextlib.suppress(Exception):
            hold.close()
        with contextlib.suppress(OSError):
            (out_dir / f"{_HOLD_PREFIX}{_HOLD_ID}.lock").unlink()
    _holds.clear()


atexit.register(_clean_snapshots)


# --- The adapter -----------------------------------------------------------


Require = Callable[[], None]
"""Raise ImportError if this kind's optional dependencies are missing.

A separate field rather than the first line of :data:`OpenAdapter` on purpose:
the registry calls it *before* fetching anything, so a missing cfgrib fails in
milliseconds instead of after a 900 MB download.
"""


class OpenAdapter(Protocol):
    """How one grid kind opens a matched set of local files.

    Every adapter takes the same arguments and ignores what its kind does not
    use — the same convention as :class:`~foehn.registry.DownloadAdapter`, and
    for the same reason: with a per-kind call shape, every caller would have to
    know the kinds.
    """

    def __call__(
        self,
        files: list[Path],
        *,
        dataset: str,
        workspace: Workspace,
        fetcher: Fetcher,
        engine: str | None = None,
    ) -> xr.Dataset: ...


class CubeAdapter(Protocol):
    """How one grid kind assembles a matched set into a single Zarr store.

    Writes rather than returns, which is not symmetry for its own sake: the
    radar cube appends one timestep at a time so peak memory stays at a single
    file however many timesteps the match spans. An adapter that returned a
    Dataset would have to materialise the lot first.
    """

    def __call__(
        self,
        files: list[Path],
        store: Path,
        *,
        dataset: str,
        workspace: Workspace,
        fetcher: Fetcher,
        variables: str | list[str] | None,
        mode: str,
    ) -> None: ...


class AcquireAdapter(Protocol):
    """Materialize the grid files selected by one read request."""

    def __call__(
        self,
        dataset: str,
        workspace: Workspace,
        *,
        suffixes: tuple[str, ...],
        match: str | None,
        max_files: int | None,
        run_datetime: bool,
        fetcher: Fetcher,
    ) -> list[Path]: ...


@dataclass(frozen=True)
class GridReader:
    """How one grid kind is read. Constructed in :data:`~foehn.registry.KINDS`.

    The per-kind functions live here beside the implementation they call; the
    configuration is stated in the registry row, exactly as ``key_columns`` and
    ``sort_column`` are for the tabular readers.
    """

    acquire: AcquireAdapter
    """Injected file-acquisition boundary; implemented above this read layer."""

    suffixes: tuple[str, ...]
    """Asset extensions this kind reads. Other payloads (GeoTIFF/ZIP copies) are ignored."""

    require: Require
    """Checked before anything is fetched."""

    open: OpenAdapter
    """Opens the matched files as one Dataset."""

    cube: CubeAdapter | None = None
    """Assembles the matched set into one store, or None for a kind that needs no
    cube builder — NetCDF combines a multi-file ``match`` on read already."""

    max_files: int | None = None
    """How many matched files one open may combine.

    None for NetCDF, which combines cleanly via combine_by_coords. GRIB2 and HDF5
    are capped at 1: ICON forecasts are on an unstructured grid combine_by_coords
    can't stack, and radar is one Cartesian composite per timestep (thousands per
    collection). The cap is checked against the *remote* listing before
    downloading, so an over-broad match is rejected even when one matching file
    already happens to be cached.
    """

    cube_max_files: int | None = None
    """The same cap for the cube path, which is a different number per kind.

    GRIB2 holds the whole set in memory at once, so it is capped; radar appends
    incrementally and deliberately wants every timestep the match spans.
    """

    match_example: str | None = None
    """Seeds the "narrow your match" guidance for the capped kinds."""

    cube_match_example: str | None = None
    """The same seed for the cube path, where a useful match is a wider one.

    A single radar file is ``cpcYYDDDHHMM``; a radar cube wants the day prefix
    ``cpcYYDDD``. Different advice, so a different field. Both are patterns, not
    real names: real ones roll off within days, and an example that has expired
    sends the caller to a match that cannot succeed.
    """

    run_datetime: bool = False
    """Whether a STAC item's ``datetime`` is the valid time its filename encodes.

    True for GRIB2 only, where it is the model run plus the lead time. The CSV
    and radar collections set ``datetime`` to a catalog-refresh timestamp
    unrelated to the data, where filtering on a real data date matches nothing.
    """

    def open_dataset(
        self,
        dataset: str,
        *,
        match: str | None,
        variables: str | list[str] | None,
        workspace: Workspace,
        fetcher: Fetcher,
        engine: str | None = None,
    ) -> xr.Dataset:
        """Validate, materialize, and open one Grid Dataset."""
        _check_match(match)
        if self.max_files == 1 and match is None:
            fmt = COLLECTION_META[dataset]["format"]
            raise ValueError(
                f"Dataset {dataset!r} is a {fmt} collection of many single-field files; opening it "
                "unfiltered would download them all. Narrow to one file with match=, e.g. "
                f'foehn.open_dataset({dataset!r}, match="{self.match_example}") with the time filled in. '
                "A match that finds nothing lists the times the collection holds now."
            )
        self.require()
        # The acquisition validates the set and then hands back paths. Letting go
        # of its lock at that point left the reader holding names, not files: a
        # refresh could land between the check and the open, and the Dataset came
        # back mixing generations that had each been coherent when checked. Held
        # until the files are open, after which each reader has its own handles
        # and a later replacement cannot reach them.
        out_dir = workspace.bronze(dataset)
        with coherence.refresh_lock(out_dir):
            files = self.acquire(
                dataset,
                workspace,
                suffixes=self.suffixes,
                match=match,
                max_files=self.max_files,
                run_datetime=self.run_datetime,
                fetcher=fetcher,
            )
            # Snapshotted, not merely opened: see _snapshot. The lock covers
            # taking it, so the set it links is the set that was validated.
            opened = self.open(
                _snapshot(files, out_dir), dataset=dataset, workspace=workspace, fetcher=fetcher, engine=engine
            )
        return select_variables(opened, variables)

    def write_store(
        self,
        dataset: str,
        store: Path,
        *,
        match: str | None,
        variables: str | list[str] | None,
        rechunk: dict[str, int] | None,
        mode: str,
        stack: bool,
        workspace: Workspace,
        fetcher: Fetcher,
    ) -> None:
        """Write a Zarr store behind the Grid reader seam."""
        if stack and rechunk:
            raise ValueError("rechunk= is not supported with stack= (the cube is written separately).")
        # Asked before anything is fetched: the source can be hundreds of MB.
        _check_mode(mode)
        _check_match(match)
        _refuse_a_foreign_target(store)
        if workspace.bronze(dataset).resolve().is_relative_to(store.resolve()):
            raise ValueError(
                f"{store} is where the downloads for this store would go, and it would replace them. "
                f"Choose a path beside them, e.g. {workspace.root / 'zarr' / 'grid.zarr'}."
            )
        if rechunk:
            self.require()
            _require_dask()

        if stack and self.cube is not None:
            if match is None:
                raise ValueError(
                    f'stack= needs match= to scope the cube for {dataset!r}, e.g. match="{self.cube_match_example}".'
                )
            self.require()
            # Held across the cube as well as the acquisition: a cube reads every
            # matched file, so a refresh landing part-way through builds a store
            # from two generations exactly as a plain read would.
            with coherence.refresh_lock(workspace.bronze(dataset)):
                files = self.acquire(
                    dataset,
                    workspace,
                    suffixes=self.suffixes,
                    match=match,
                    max_files=self.cube_max_files,
                    run_datetime=self.run_datetime,
                    fetcher=fetcher,
                )
                with _destination(store, mode) as target:
                    self.cube(
                        files,
                        target,
                        dataset=dataset,
                        workspace=workspace,
                        fetcher=fetcher,
                        variables=variables,
                        mode=mode,
                    )
            return

        # No Dataset escapes a conversion: close its files before releasing
        # the snapshots, on failed writes/rechunking as well as successful ones.
        with (
            transient_snapshots(),
            self.open_dataset(
                dataset,
                match=match,
                variables=variables,
                workspace=workspace,
                fetcher=fetcher,
            ) as ds,
        ):
            write_zarr(ds, store, mode, rechunk=rechunk)


# --- Writing ---------------------------------------------------------------


# CF-compliant temporal base units that xarray/cftime can decode. Anything else
# in a "<unit> since <ref>" string (notably "years"/"months", used by MeteoSwiss
# climate normals) breaks CF decoding.
_CF_TIME_UNITS = frozenset(
    {"microseconds", "milliseconds", "seconds", "minutes", "hours", "days", "us", "ms", "s", "min", "hr", "h", "d"}
)


def _sanitize_noncf_time_units(ds: xr.Dataset) -> xr.Dataset:
    """Rename non-CF temporal unit attrs so the dataset can be re-decoded later.

    A store written with a ``years since ...`` units attribute throws on every
    subsequent ``xr.open_zarr``. We move such units/calendar attrs aside (raw
    values are untouched) so the artifact opens cleanly.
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


# How every refused append ends: what the caller can do instead.
_REBUILD = 'Write to another store, or pass mode="w" to replace this one.'


def _is_zarr_store(path: Path) -> bool:
    """Whether *path* is the root of a Zarr group or array, and Zarr can read it as one.

    Not by a file's name, nor by what it claims to be: this is what lets
    ``mode="w"`` delete a directory, and any folder can hold a ``zarr.json``.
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
            # Its own metadata is what counts. A damaged summary of its members does
            # not make it any less of a store, and replacing it repairs that.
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
def _opened_store(xr: ModuleType, store: Path, **kwargs: object) -> Generator[xr.Dataset]:
    """Open a Zarr store to read it back, closing it afterwards."""
    with warnings.catch_warnings():
        # foehn writes consolidated metadata, but the store may be something
        # else's. The slower path is fine here and the advice is not for us.
        warnings.filterwarnings("ignore", message=".*consolidated metadata.*", category=RuntimeWarning)
        opened = xr.open_zarr(store, **kwargs)
    with opened:
        yield opened


def _reads_back(xr: ModuleType, new: xr.Variable, stored: xr.Variable) -> bool:
    """Whether *new*'s times survive being written in the unit *stored* counts in.

    xarray encodes them with the store's encoding, and where that cannot hold
    them — five minutes, in a store counting whole days — it switches to a finer
    unit without restating the unit in the store: 5 minutes read back as 5 days.
    """
    units = stored.encoding.get("units")
    if not isinstance(units, str) or " since " not in units:
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # xarray warns of the switch; the answer below is what counts
        encoded = xr.conventions.encode_cf_variable(xr.Variable(new.dims, new.values, encoding=stored.encoding))
        attrs = {**encoded.attrs, "units": units}
        decoded = xr.conventions.decode_cf_variable("time", xr.Variable(encoded.dims, encoded.values, attrs))
        return bool(decoded.equals(xr.Variable(new.dims, new.values)))


# How MeteoSwiss writes "no dimension". Its satellite products went from the number
# 1.0 to the text "1", so one series carries both.
_DIMENSIONLESS = frozenset({"1.0", "1", "-"})


def _units(ds: xr.Dataset) -> dict[Hashable, str]:
    """The unit of each variable that states one, also where it was moved aside as non-CF.

    That covers what a time counts from: every monthly grid counts "months since"
    its own month, so two different months both read 0.
    """
    units = {name: str(var.attrs.get("units", var.attrs.get("units_noncf", ""))) for name, var in ds.variables.items()}
    return {name: "1" if unit in _DIMENSIONLESS else unit for name, unit in units.items() if unit}


def _refuse_other_units(ds: xr.Dataset, stored: Mapping[Hashable, str], store: Path) -> None:
    """Raise ValueError if *store* would state another unit for *ds*'s values than they are in.

    xarray keeps the attributes a store has and converts nothing, so 2 cm written
    into a store of millimetres read back as 2 mm. Numbers that state no unit are
    refused there too. A store that states none claims nothing, and is left to be
    extended: radar cubes written by foehn 0.5.0 are like that.
    """
    ours = _units(ds)
    for name, unit in stored.items():
        if name in ds.variables and ours.get(name) != unit:
            raise ValueError(
                f"{store.name} holds {str(name)!r} in {unit!r} and the data being written has it in "
                f"{ours.get(name, 'no stated unit')!r}, which would read back as {unit!r}. {_REBUILD}"
            )


def _plan_append(ds: xr.Dataset, store: Path, mode: str) -> str | None:
    """The dimension to append *ds* to *store* along, or None if it only adds variables.

    Left to itself, xarray's append mode overwrites every variable the two share:
    writing January to a store of December left January alone. So a write that
    would change what the store holds is refused here, before anything is
    touched. ``r+`` exists to overwrite values, so it is refused only what would
    change the meaning of others: a unit, or a coordinate they are placed by.
    """
    xr = _require_xarray()
    with _opened_store(xr, store) as existing:
        shared = sorted((name for name in ds.variables if name in existing.variables), key=lambda n: ds[n].size)

        def unchanged(name: Hashable) -> bool:
            return ds.variables[name].equals(existing.variables[name])

        _refuse_other_units(ds, _units(existing), store)
        garbled = [n for n in shared if not _reads_back(xr, ds.variables[n], existing.variables[n])]
        if mode == "r+":
            _refuse_moving_others(ds, existing, store, unchanged)
        else:
            # A dimension without coordinates has only its size to compare, and
            # xarray writes a variable of another size without complaint: the
            # store then no longer opens.
            resized = any(existing.sizes.get(dim, size) != size for dim, size in ds.sizes.items())
            # Smallest first, so a differing time axis settles it before any field is read.
            if not resized and all(unchanged(name) for name in shared):
                return None
            _refuse_unless_later(ds, existing, store, unchanged)
        if garbled:
            unit = existing[garbled[0]].encoding["units"]
            raise ValueError(
                f"{store.name} counts {garbled[0]!r} in {unit!r}, which cannot hold the times being written; "
                f"they would read back wrong. {_REBUILD}"
            )
    return None if mode == "r+" else "time"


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
            f"{moved} there as well. {_REBUILD}"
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
        raise ValueError(f'mode="a" would overwrite {overwritten} in {store.name}, not add to them.{hint} {_REBUILD}')
    sizes = {
        str(dim): (existing.sizes[dim], size)
        for dim, size in ds.sizes.items()
        if dim != "time" and existing.sizes.get(dim, size) != size
    }
    if sizes:
        differing = ", ".join(f"{dim} ({held} in the store, {new} here)" for dim, (held, new) in sorted(sizes.items()))
        raise ValueError(f"The data being appended is on another grid than {store.name}: {differing}. {_REBUILD}")
    if ours != theirs or "time" not in ours:
        raise ValueError(
            f"{store.name} holds {sorted(theirs)} along time and the data being appended "
            f"{sorted(ours)}; appending would leave them different lengths. {_REBUILD}"
        )
    new, stored = ds.indexes["time"], existing.indexes["time"]
    if new.dtype.kind != stored.dtype.kind:
        raise ValueError(
            f"{store.name} counts time in {stored.dtype} and the data being appended in {new.dtype}, "
            f"so they cannot share an axis. {_REBUILD}"
        )
    if not (new.is_monotonic_increasing and new.is_unique and new[0] > stored.max()):
        known = len(new.intersection(stored))
        raise ValueError(
            f'{store.name} already reaches {stored.max()}, and mode="a" only adds later timesteps: of the '
            f"{len(new)} being appended (from {new.min()}), {known} are already in it. "
            f"Narrow match= to the new files. {_REBUILD}"
        )


def _write_zarr(
    ds: xr.Dataset,
    store: Path,
    mode: str = "w",
    *,
    rechunk: dict[str, int] | None = None,
    append_dim: str | None = None,
    zarr_format: int | None = None,
) -> None:
    """Write inside a staged replacement or directly into an append target.

    Everything a Dataset needs on its way to a store, so a caller learns one
    call rather than three. The non-CF time units have to be moved aside or the
    store throws on every later ``open_zarr``; ``rechunk`` needs dask, which the
    'grids' extra does not install.
    """
    ds = _sanitize_noncf_time_units(ds)
    if append_dim is None and mode not in {"w", "w-"} and _is_zarr_store(store):
        append_dim = _plan_append(ds, store, mode)
    if rechunk:
        _require_dask()
        ds = ds.chunk(rechunk)
    # Created here, at the first write, rather than by the caller up front: a
    # refused request must not leave an empty directory behind.
    store.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        # xarray writes consolidated metadata by default. zarr-python 3 warns that
        # this is outside the Zarr v3 spec, but we keep it on purpose: it's purely
        # additive (every per-array zarr.json is still written), makes the common
        # open_zarr() path fast and warning-free, and zarr-python reads it back
        # natively. Suppress only that one deliberate warning — nothing else.
        warnings.filterwarnings(
            "ignore",
            message="Consolidated metadata is currently not part in the Zarr format 3 specification",
        )
        # xarray validates the mode itself; the str is passed through as given.
        zarr_mode = cast("ZarrMode", mode)
        if append_dim is not None:
            ds.to_zarr(store, mode=zarr_mode, append_dim=append_dim)
        else:
            ds.to_zarr(store, mode=zarr_mode, zarr_format=zarr_format)


def write_zarr(
    ds: xr.Dataset,
    store: Path,
    mode: str = "w",
    *,
    rechunk: dict[str, int] | None = None,
    append_dim: str | None = None,
) -> None:
    """Stage replacement stores; append to existing stores without copying them."""
    with _destination(store, mode) as target:
        _write_zarr(ds, target, mode, rechunk=rechunk, append_dim=append_dim)


def _unknown_variables(ds: xr.Dataset, wanted: list[str]) -> list[str]:
    """Identify failed selectors without counting virtual coordinates as missing."""
    missing = []
    for name in wanted:
        if name in ds.variables:
            continue
        try:
            ds[[name]]
        except (KeyError, AttributeError):
            missing.append(name)
    return missing


def _refuse_colliding_selectors(ds: xr.Dataset, wanted: list[str]) -> None:
    """Refuse selectors xarray stores under one name, where the last silently wins.

    A derived field is stored without its source: ``time.hour`` and
    ``valid_time.hour`` both become ``hour``.
    """
    selectors: dict[str, str] = {}
    for selector in wanted:
        derived = selector not in ds.variables and "." in selector
        name = selector.split(".", 1)[1] if derived else selector
        if (other := selectors.setdefault(name, selector)) != selector:
            raise ValueError(
                f"variables= names both {other!r} and {selector!r}, which would both be stored as {name!r}. "
                "Select one at a time."
            )


def select_variables(ds: xr.Dataset, variables: str | list[str] | None) -> xr.Dataset:
    """Restrict a Dataset to the requested data variable(s), or return it whole.

    Uniform across kinds, so the registry applies it once to whatever an open
    adapter returned rather than each adapter restating it.
    """
    if variables is None:
        return ds
    wanted = [variables] if isinstance(variables, str) else list(variables)
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(ds.close)
        try:
            selected = ds[wanted]
        except (KeyError, AttributeError) as exc:
            # xarray resolves implicit dimensions and derived fields such as
            # time.year. Only check names individually after selection fails.
            if not (missing := _unknown_variables(ds, wanted)):
                raise
            available = ", ".join(sorted(str(name) for name in ds.data_vars))
            raise ValueError(f"Unknown variable(s) {missing} in variables=. This dataset has: {available}") from exc
        _refuse_colliding_selectors(ds, wanted)
        # xarray does not transfer the source's closer to the selected Dataset.
        selected.set_close(ds.close)
        cleanup.pop_all()
        return selected


# --- xarray-backed opens ---------------------------------------------------


# Above this, combining files without dask is worth a warning: every value is
# read into memory as the Dataset is built, before the caller touches any.
_IN_MEMORY_COMBINE_WARN_BYTES = 1 << 30


def _close_each(datasets: list[xr.Dataset]) -> None:
    for opened in datasets:
        with contextlib.suppress(Exception):
            opened.close()


def _open_grid(
    xr: ModuleType, files: list[Path], engine: str | None, backend_kwargs: dict[str, Any] | None = None
) -> xr.Dataset:
    """Open one or many grid files (NetCDF or GRIB2) into a single Dataset.

    Multiple files are opened individually and merged with ``combine_by_coords``
    rather than ``open_mfdataset``, which needs dask. Combining is only lazy
    with dask, though: without it, concatenation reads every value of every
    file into memory before anything is returned — four 67 MB files cost
    382 MB on open. With dask installed each file is opened as dask arrays and
    the combined Dataset stays lazy; without it, a combine over 1 GiB warns.

    ``combine_attrs="drop_conflicts"`` keeps global attributes shared by every
    file (title, institution, …) but drops those that legitimately differ
    between files (history, source, creation date). The default ("no_conflicts")
    raises a MergeError on any such difference, even when the arrays combine
    cleanly — which is common across a real multi-file MeteoSwiss set.

    Retries with ``decode_times=False`` when the source uses non-CF time units
    that xarray/cftime cannot decode — MeteoSwiss climate normals, for example,
    label their time axis "years since 1991-01-01", which is not CF-compliant.
    """
    kwargs: dict[str, Any] = {"engine": engine, "decode_times": True}
    if backend_kwargs:
        kwargs["backend_kwargs"] = backend_kwargs
    lazy = len(files) > 1 and _dask_available()
    if lazy:
        kwargs["chunks"] = {}

    def _open_one(source: Path) -> XrDataset:
        try:
            return xr.open_dataset(source, **kwargs)
        except ValueError as exc:
            # xarray's CF decoder wraps unsupported units and out-of-range
            # dates in this diagnostic. Other file errors must not change how
            # time is interpreted; combination errors never enter this handler.
            if "unable to decode time units" not in str(exc):
                raise
            logger.debug("CF time decoding failed (%s); retrying %s with decode_times=False", exc, source)
            try:
                return xr.open_dataset(source, **(kwargs | {"decode_times": False}))
            except Exception as retry_exc:
                raise retry_exc from exc

    if len(files) == 1:
        return _open_one(files[0])
    # Open one at a time so any failed open or combine closes the partial set.
    datasets: list[xr.Dataset] = []
    try:
        for source in files:
            datasets.append(_open_one(source))  # noqa: PERF401
        if not lazy and (size := sum(ds.nbytes for ds in datasets)) > _IN_MEMORY_COMBINE_WARN_BYTES:
            warnings.warn(
                f"Combining these {len(datasets)} files reads about {size / 1e9:.1f} GB into memory: "
                "xarray combines files lazily only with dask, which the 'grids' extra does not "
                "install. Install dask (pip install dask) or narrow match=.",
                stacklevel=2,
            )
        combined = xr.combine_by_coords(datasets, combine_attrs="drop_conflicts")
    except BaseException:
        _close_each(datasets)
        raise
    if lazy:
        combined.set_close(partial(_close_each, datasets))
    else:
        _close_each(datasets)
    return combined


# --- The open adapters -----------------------------------------------------


def open_netcdf(files: list[Path], *, dataset: str, engine: str | None = None, **_: object) -> xr.Dataset:
    """Open one or more NetCDF files, combining them on their coordinates.

    ``engine`` is passed to xarray, for a caller who needs to name a backend —
    ``h5netcdf`` where netCDF4 chokes on a particular file. Left unset, xarray
    picks.
    """
    xr = _require_xarray()
    try:
        return _open_grid(xr, files, engine=engine)
    except OSError:
        # An unreadable file is not a heterogeneous set, and telling its owner
        # to narrow the match sends them somewhere the fix cannot be. The
        # underlying error already names the file that would not open, so it is
        # more use unchanged — a corrupt entry in the cache is deleted, not
        # matched around.
        raise
    except Exception as exc:
        if len(files) > 1:
            fmt = COLLECTION_META[dataset]["format"]
            raise ValueError(
                f"Could not combine the {len(files)} {fmt} files for {dataset!r} into one Dataset "
                f"({type(exc).__name__}: {exc}). This set mixes parameters/levels/resolutions — "
                "narrow to a coherent set with match=, e.g. "
                f'foehn.open_dataset({dataset!r}, match="<parameter>").'
            ) from exc
        raise


def open_grib2(
    files: list[Path],
    *,
    dataset: str,
    workspace: Workspace,
    fetcher: Fetcher,
    engine: str | None = None,
    **_: object,
) -> xr.Dataset:
    """Open one GRIB2 field via cfgrib, geo-referenced onto the ICON cell grid.

    ``engine`` defaults to cfgrib, which is the only backend that reads these
    files today. An explicit one is honoured rather than silently replaced: a
    caller who names a backend and gets a different one has no way to tell.
    """
    xr = _require_xarray()
    # ``is None``, not falsiness: an explicit engine="" is a caller saying
    # something, and quietly substituting cfgrib for it hides the mistake.
    with icon.quiet_cfgrib():
        ds = _open_grid(xr, files, engine="cfgrib" if engine is None else engine, backend_kwargs={"indexpath": ""})
    return icon.attach_lonlat(
        ds,
        dataset,
        workspace,
        fetcher=fetcher,
        what="returning the unstructured grid without coordinates.",
    )


def open_radar(files: list[Path], **_: object) -> xr.Dataset:
    """Open one ODIM-H5 Cartesian composite."""
    xr = _require_xarray()
    return odim.open_composite(xr, files[0])


# --- The cube adapters -----------------------------------------------------


# Fixed time encoding for stacked writes. Incremental Zarr appends must share one
# epoch — otherwise xarray re-infers per-frame units on each append and the time
# axis is silently corrupted (e.g. 5-minute steps decoded as 5-day steps).
_STACK_TIME_ENCODING = {"units": "seconds since 1970-01-01", "calendar": "proleptic_gregorian", "dtype": "int64"}


def _timestamps(ds: xr.Dataset) -> list[int]:
    """The timestamps *ds* carries, in order, as integer nanoseconds.

    Normalised to one unit because the two sides of a comparison do not share
    one: an ODIM composite opens at ``datetime64[s]`` while the same instant read
    back out of a Zarr store is ``datetime64[ns]``. Worse, ``.tolist()`` on those
    two returns different *types* — ``datetime`` for seconds, ``int`` for
    nanoseconds — so they never compare equal and every timestep looks new.
    """
    return ds["time"].values.ravel().astype("datetime64[ns]").astype("int64").tolist()


# Every Zarr write mode xarray accepts. Validated before anything branches on
# it: an unrecognised value would fall through to the extending path, where it
# could skip a file as already stored or take the in-place region update.
_ZARR_MODES = ("w", "w-", "a", "a-", "r+")
ZarrMode = Literal["w", "w-", "a", "a-", "r+"]


def _check_match(match: str | None) -> None:
    """Refuse a blank ``match``: every name contains it, so it selects the whole collection.

    A radar cube has no file cap, and downloaded ~13,000 files for one.
    """
    if match is not None and not match.strip():
        raise ValueError("match= is blank, which would select every file. Give part of the filenames you want.")


def _check_mode(mode: str) -> None:
    if mode not in _ZARR_MODES:
        raise ValueError(f"mode={mode!r} is not a Zarr write mode. Use one of: {', '.join(_ZARR_MODES)}.")


def _source_fingerprint(data: bytes) -> str:
    """Identify the exact source bytes, including the composite's observation time."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _along_time(ds: xr.Dataset) -> set[str]:
    """The variables that have a value per timestep, the time axis itself among them."""
    return {str(name) for name, var in ds.variables.items() if "time" in var.dims}


@dataclass(frozen=True)
class _Layout:
    """What all timesteps of a cube share, and one that is added or revised has to match.

    xarray checks none of it. It overwrites the axes on an append, which moved
    every earlier timestep onto the new one's grid, and ignores them on a revision.
    """

    units: dict[Hashable, str]
    fields: set[str]
    axes: dict[str, np.ndarray]

    @classmethod
    def of(cls, ds: xr.Dataset) -> _Layout:
        axes = {str(name): index.to_numpy() for name, index in ds.indexes.items() if name != "time"}
        return cls(_units(ds), _along_time(ds), axes)

    def refuse_another(self, ds: xr.Dataset, path: Path, store: Path) -> None:
        """Raise ValueError unless *ds*, read from *path*, can share the cube in *store*."""
        _refuse_other_units(ds, self.units, store)
        theirs = _Layout.of(ds)
        if theirs.fields != self.fields:
            # One would grow without the other, and the store then no longer opens.
            raise ValueError(
                f"{store.name} holds {sorted(self.fields)} along time and {path.name} has {sorted(theirs.fields)}, "
                f"so they cannot share a cube. {_REBUILD}"
            )
        for name, new in theirs.axes.items():
            held = self.axes.get(name, new)
            if not odim.same_axis(new, held):
                raise ValueError(
                    f"{path.name} is on another grid than {store.name}: {name} has {new.size} cells from {new[0]} "
                    f"to {new[-1]}, and {held.size} from {held[0]} to {held[-1]} in the store. {_REBUILD}"
                )


def _held(xr: ModuleType, store: Path) -> tuple[dict[int, int], _Layout | None]:
    """Where each timestep sits on an existing cube's time axis, and what they share. Nothing if there is no cube.

    Refuses an axis that repeats a timestamp. Stores written before revisions
    were resolved per observation can hold the same instant twice — once per
    CombiPrecip quality code — and extending one cannot tell which copy is the
    correction. It is rebuilt, not guessed at.
    """
    if not _is_zarr_store(store):
        return {}, None
    with _opened_store(xr, store) as existing:
        stamps = _timestamps(existing) if "time" in existing.coords else []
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


@dataclass
class _CubeHistory:
    """What produced each timestep of a radar cube, kept in the store's own attributes.

    There, so it survives the process. Without it an append can only ask whether
    a timestamp is present, and MeteoSwiss restates a timestamp's *values* under
    the same name — CombiPrecip reanalysis replaces the original hourly file
    about eight days later. Presence alone would skip that file forever and leave
    the cube on the superseded numbers.
    """

    sources: dict[str, str] = field(default_factory=dict)
    """Timestamp to the fingerprint of the file it was read from."""

    qualities: dict[str, int] = field(default_factory=dict)
    """Timestamp to CombiPrecip's quality code. Absent where a product has none."""

    series: str | None = None
    """The product the cube holds, or None if it was written before that was recorded."""

    def record(self, key: str, fingerprint: str, quality: int | None, series: str | None) -> None:
        """Note that the timestep *key* holds the file with *fingerprint*, of *series*.

        For a file found to be there already as well: a better quality code can come
        with the very same bytes, and a cube from before its product was recorded
        learns it that way. Never before that is known, or a file that is refused
        would leave its own product behind as the cube's.
        """
        self.series = series
        self.sources[key] = fingerprint
        if quality is not None:
            self.qualities[key] = max(quality, self.qualities.get(key, quality))

    @classmethod
    def read(cls, store: Path) -> _CubeHistory:
        """The recorded history. Empty where there is no store, or an older foehn recorded none.

        One that is there and makes no sense is refused. Taken for an empty one, it
        let a poorer revision or another product into a cube it was protecting.
        """
        if not _is_zarr_store(store):
            return cls()
        import zarr

        attrs: dict[str, Any] = dict(zarr.open_group(str(store), mode="r").attrs)
        sources, qualities = attrs.get("foehn_sources", {}), attrs.get("foehn_qualities", {})
        series = attrs.get("foehn_series")
        readable = {
            "foehn_sources": isinstance(sources, dict) and all(isinstance(v, str) for v in sources.values()),
            "foehn_qualities": isinstance(qualities, dict) and all(type(v) is int for v in qualities.values()),
            "foehn_series": series is None or isinstance(series, str),
        }
        if damaged := [name for name, fine in readable.items() if not fine]:
            raise ValueError(
                f"{store.name} has a damaged record of what it holds ({', '.join(damaged)} in its attributes), so "
                f"nothing would stop a poorer or foreign file from replacing good data. {_REBUILD} "
                "To extend it without that record, delete the attribute."
            )
        return cls(sources, qualities, series)

    def attributes(self) -> dict[str, Any]:
        """This history as it is kept in a store. A copy, to be compared with later."""
        return {
            "foehn_sources": dict(self.sources),
            "foehn_qualities": dict(self.qualities),
            "foehn_series": self.series,
        }

    def write(self, store: Path) -> None:
        """Record this history in *store*."""
        import zarr

        zarr.open_group(str(store), mode="r+").attrs.update(self.attributes())

    @contextlib.contextmanager
    def kept_in(self, store: Path) -> Generator[None]:
        """Record in *store* what changes in here, also when it ends in an error."""
        before = self.attributes()
        try:
            yield
        except BaseException:
            # What stopped it is what the caller has to hear about, Ctrl-C above all.
            if self.attributes() != before:
                try:
                    self.write(store)
                except Exception as exc:  # noqa: BLE001 - the error on its way out matters more
                    logger.warning("Could not record what %s holds (%s)", store.name, exc)
            raise
        if self.attributes() != before:
            self.write(store)


# Radar composites are named product, observation time, then a per-product code:
# CPCyyjjjHHMMQ_nnnnn.XYZ.h5 for CombiPrecip, where Q is a quality code from 0 to
# 9 (9 best), and e.g. RZCyyjjjHHMMKK.XYZ.h5 elsewhere, where KK is reserved and
# changes with the radar sites available. When CombiPrecip's quality changes,
# MeteoSwiss publishes a second file beside the first instead of overwriting it.
_RADAR_NAME_RE = re.compile(
    r"^(?P<product>[A-Za-z]+)(?P<time>\d{9})(?P<code>[0-9A-Za-z]{1,2})(?P<accumulation>_\d{5})?\."
)


@dataclass(frozen=True)
class _RadarName:
    """What a radar composite's filename says about it."""

    series: str
    """Product and accumulation period, e.g. ``cpc_00060``: what makes two files comparable."""

    time: str
    quality: int | None

    @classmethod
    def parse(cls, name: str) -> _RadarName | None:
        found = _RADAR_NAME_RE.match(name)
        if found is None:
            return None
        product, code = found["product"].lower(), found["code"]
        quality = int(code) if product == "cpc" and code.isdigit() else None
        return cls(product + (found["accumulation"] or ""), found["time"], quality)


def _one_file_per_observation(files: list[Path]) -> list[Path]:
    """Keep one revision of each observation: the best quality, then the newest file.

    Names that do not follow the convention are kept as they are; the
    unique-axis rule in :func:`cube_radar` still applies to them.
    """
    best: dict[tuple[str, str], tuple[tuple[int, float, str], Path]] = {}
    unnamed: list[Path] = []
    for path in files:
        name = _RadarName.parse(path.name)
        if name is None:
            unnamed.append(path)
            continue
        rank = (-1 if name.quality is None else name.quality, path.stat().st_mtime, path.name)
        observation = (name.series, name.time)
        if observation not in best or rank > best[observation][0]:
            best[observation] = (rank, path)
    return sorted([*(path for _, path in best.values()), *unnamed])


def _single_series(files: list[Path], store: Path, recorded: str | None) -> str | None:
    """The one product *files* and the cube hold, refusing a mixture before anything is written.

    Five-minute and hourly sums at alternating timesteps would read as one
    series, and two products fail part-way through with an xarray error that
    names neither.
    """
    found = {name.series for path in files if (name := _RadarName.parse(path.name)) is not None}
    if recorded is not None:
        found.add(recorded)
    if len(found) > 1:
        holds = f" ({store.name} holds {recorded})" if recorded is not None else ""
        raise ValueError(
            f"A radar cube holds one product, and this one would mix {', '.join(sorted(found))}{holds}. "
            "Start match= with the letters of the product you want, or write to another store."
        )
    return next(iter(found), None)


def cube_radar(
    files: list[Path],
    store: Path,
    *,
    variables: str | list[str] | None = None,
    mode: str = "w",
    **_: object,
) -> None:
    """Stack matched radar composites into one ``(time, y, x)`` Zarr cube.

    Written incrementally — one timestep appended at a time along ``time`` — so
    peak memory stays at a single file no matter how many timesteps the match
    spans, and no dask is needed.

    On an extending write, a timestep already in the store is skipped when the
    file that produced it has not changed, and rewritten in place when it has.
    Both matter: a ``match``'s listing is cumulative, so the same files come back
    every time, and MeteoSwiss restates a timestamp's values under its original
    name days later — or under a second name, when CombiPrecip's quality code
    changes, in which case only the best revision is used, whether the other is
    in this match or already in the store. The time axis stays unique within a
    call too: a timestep this call already wrote is revised in place rather than
    appended again.
    """
    xr = _require_xarray()

    _check_mode(mode)

    # "w" and "w-" build a store from nothing; everything else extends one, and
    # so has to reckon with what is already there. The caller's mode is passed
    # through untouched — coercing anything that was not "a" into "w" turned
    # "w-" (create, never clobber) and "r+" (modify, never truncate) into a
    # silent overwrite of the store they were chosen to protect.
    extending = mode not in {"w", "w-"}
    # Read once and kept in step below, so a call costs one pass over the axis
    # however many timesteps it revises.
    axis, layout = _held(xr, store) if extending else ({}, None)
    history = _CubeHistory.read(store) if extending else _CubeHistory()
    chosen = _one_file_per_observation(files)
    series = _single_series(chosen, store, history.series)

    # An exact file fingerprint also identifies the timestamp inside its header.
    # Ignore orphaned records for timestamps the current store no longer holds.
    known_times = {history.sources[key]: key for key in map(str, axis) if key in history.sources}
    requested = {variables} if isinstance(variables, str) else set(variables or ())
    requested_fields = requested - {"time", "x", "y"}

    written = False
    with history.kept_in(store):
        # Radar filenames embed a zero-padded timestamp, so lexical order is chronological.
        for path in chosen:
            name = _RadarName.parse(path.name)
            quality = name.quality if name is not None else None
            data = path.read_bytes()
            fingerprint = _source_fingerprint(data)
            known_time = known_times.get(fingerprint)
            # A previous file in this call may already have revised this timestamp.
            if known_time is not None and history.sources[known_time] != fingerprint:
                known_time = None
            # Each composite has one data variable. Let xarray resolve other names,
            # including virtual coordinates such as time.year.
            if known_time is not None and (not requested_fields or requested_fields == {odim.composite_variable(data)}):
                history.record(known_time, fingerprint, quality, series)
                continue
            ds = odim.open_composite(xr, path, data=data)
            if "time" not in ds.coords:
                raise ValueError(f"{path.name}: no time coordinate — cannot stack along time.")
            # Narrowed per file rather than once at the end: only one timestep is ever
            # in memory. Same rule as everywhere else, hence the same call.
            ds = select_variables(ds, variables).expand_dims("time")
            ds["time"].encoding.update(_STACK_TIME_ENCODING)
            # A composite is one instant.
            (stamp,) = _timestamps(ds)
            key = str(stamp)
            position = axis.get(stamp)
            if position is not None:
                if history.sources.get(key) == fingerprint:
                    history.record(key, fingerprint, quality, series)
                    logger.debug("%s: already in %s and unchanged, not appending again", path.name, store.name)
                    continue
                if quality is not None and quality < history.qualities.get(key, quality):
                    logger.debug("%s: %s already holds a better revision", path.name, store.name)
                    continue
            if layout is None:
                layout = _Layout.of(ds)
            else:
                layout.refuse_another(ds, path, store)
            if position is not None:
                _revise_in_place(ds, store, position)
            else:
                write_mode = "a" if written else mode
                # "a" against a path that does not exist yet creates the store, and there
                # is no axis to extend on that first write.
                creating = write_mode in {"w", "w-"} or not store.exists()
                # xarray replaces the store's attributes with these on every append, so
                # they carry the history: a run killed here must not leave the other
                # timesteps unprotected. Without this one, which is not written yet.
                ds.attrs.update(history.attributes())
                _write_zarr(ds, store, write_mode, append_dim=None if creating else "time")
                axis[stamp] = len(axis)
                written = True
            history.record(key, fingerprint, quality, series)

    if extending and mode != "r+":
        _restore_time_order(xr, store, list(axis))


# Timesteps held in memory at once while a cube is rewritten.
_REORDER_BLOCK = 16


def _restore_time_order(xr: ModuleType, store: Path, stamps: list[int]) -> None:
    """Rewrite *store* in time order, if *stamps*, its axis, is out of order.

    An append can only add at the end, so a timestep older than the cube's last
    one — a backfill, or a file published late — lands after it, and selecting a
    time range then raises. Rebuilding from the listing would lose what upstream
    no longer holds, so the store is reordered from itself: staged, a few
    timesteps at a time, and only when it has to be.
    """
    order = sorted(range(len(stamps)), key=stamps.__getitem__)
    if order == list(range(len(stamps))):
        return
    logger.info("Rewriting %s in time order: it holds timesteps added after later ones", store.name)
    import zarr

    # In the format it has: the compressors of one are not valid in the other.
    zarr_format = zarr.open_group(str(store), mode="r").metadata.zarr_format
    with atomicwrite.staged_directory(store) as staged, _opened_store(xr, store, chunks=None) as cube:
        for start in range(0, len(order), _REORDER_BLOCK):
            block = cube.isel(time=order[start : start + _REORDER_BLOCK]).load()
            if start:
                _write_zarr(block, staged, "a", append_dim="time")
            else:
                _write_zarr(block, staged, "w", zarr_format=zarr_format)
        _carry_over(store, staged)


# The metadata of a Zarr store's root, in either format.
_ROOT_METADATA = frozenset({"zarr.json", ".zgroup", ".zattrs", ".zmetadata"})


def _carry_over(store: Path, staged: Path) -> None:
    """Take along into *staged* what *store* holds beside the cube: other groups, or any file.

    The cube is all that xarray reads from the root, and the directory is replaced
    whole.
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
        # The staged root lists its members, and these were not among them yet. The
        # warnings are about that listing not being in the v3 specification, and
        # about files that are not Zarr's.
        warnings.simplefilter("ignore")
        zarr.consolidate_metadata(str(staged))


def _revise_in_place(ds: xr.Dataset, store: Path, position: int) -> None:
    """Overwrite the timestep at *position* with *ds*, leaving the rest of the cube alone.

    A region write rather than an append: the timestamp already exists, so
    appending it would duplicate the axis instead of correcting it.
    """
    # Coordinates are not part of a region write — they already exist and must
    # not be restated.
    payload = ds.drop_vars([name for name in ds.coords if name in ds.variables])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*consolidated metadata.*", category=RuntimeWarning)
        payload.to_zarr(store, region={"time": slice(position, position + 1)})
    logger.debug("Revised timestep %d of %s in place", position, store.name)


def cube_grib2(
    files: list[Path],
    store: Path,
    *,
    dataset: str,
    workspace: Workspace,
    fetcher: Fetcher,
    variables: str | list[str] | None = None,
    mode: str = "w",
) -> None:
    """Combine matched GRIB2 files into one N-D cube over their varying axes.

    Each ICON/KENDA file is a single (variable, member, lead time, reference time)
    field on the unstructured ``values`` grid. Whichever of ``number``/``time``/
    ``step`` differ across the matched set are promoted to dimensions and merged
    with ``combine_by_coords`` into a cube (e.g. ``(time, step, values)``). The
    derived ``valid_time`` is dropped before combining (it conflicts on concat)
    and recomputed afterwards. The whole set is loaded into memory at once.
    """
    xr = _require_xarray()

    # Closed on every exit, the way _open_grid closes its per-file opens: a cube
    # is up to 1000 files, and leaving each one open until garbage collection
    # can run a process out of descriptors before the write is reached.
    datasets: list[xr.Dataset] = []
    try:
        with icon.quiet_cfgrib():
            for source in sorted(files):
                # Not a comprehension: the finally below needs the partial list.
                datasets.append(xr.open_dataset(source, engine="cfgrib", backend_kwargs={"indexpath": ""}))  # noqa: PERF401
        # Promote whichever independent axes actually differ across the matched files.
        varying = [
            coord
            for coord in ("number", "time", "step")
            if len({ds[coord].values.tobytes() for ds in datasets if coord in ds.coords}) > 1
        ]
        if not varying:
            raise ValueError(
                f"The match selected files that don't differ in number/time/step for {dataset!r} — "
                "nothing to assemble into a cube (open it as a single field instead)."
            )
        # Only where the axis is still a scalar: a control file carries ``number=0``,
        # but a perturbed file holds every member and already has ``number`` as a
        # dimension, which expanding again refused outright.
        prepared = [
            ds.drop_vars("valid_time", errors="ignore").expand_dims(
                [coord for coord in varying if coord not in ds.dims]
            )
            for ds in datasets
        ]
        cube = xr.combine_by_coords(prepared, combine_attrs="drop_conflicts")
        if "time" in cube.coords and "step" in cube.coords:
            cube = cube.assign_coords(valid_time=cube["time"] + cube["step"])

        cube = select_variables(cube, variables)
        cube = icon.attach_lonlat(
            cube,
            dataset,
            workspace,
            fetcher=fetcher,
            what="the cube is on the bare unstructured grid.",
        )
        _write_zarr(cube, store, mode)
    finally:
        _close_each(datasets)


__all__ = [
    "AcquireAdapter",
    "CubeAdapter",
    "GridReader",
    "OpenAdapter",
    "Require",
    "cube_grib2",
    "cube_radar",
    "open_grib2",
    "open_netcdf",
    "open_radar",
    "require_grib2",
    "require_netcdf",
    "require_radar",
    "select_variables",
    "transient_snapshots",
    "write_zarr",
]
