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

This module used to sit *above* the registry and keep a second table of its own,
keyed by the same ``DatasetKind`` — and test that enum by hand eight more times
on top of it: which optional import to require, which reader opens a file,
whether the STAC ``datetime`` is a model run, whether to attach ICON
coordinates, which cube builder ``stack=`` meant, and twice more inside the cube
builders re-checking the kind they had just been routed to. All of it is a row
now, and the routing is the registry's, as it already was for the other three
pipeline stages.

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
import logging
import os
import re
import shutil
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Generator
from dataclasses import dataclass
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
# snapshot. A hold per snapshot cost a descriptor per read and never gave it
# back: ninety-odd reads exhausted the process's descriptors even though every
# Dataset had been closed.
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

    Where the filesystem has no hard links, the files are *copied* instead.
    Falling back to the originals was silent and put the race straight back;
    paying for a copy is the honest price of the same guarantee, and it is
    announced because it is slow.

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
    for the same reason: the alternative is a per-kind call shape, which is the
    ladder this replaces.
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
                if mode == "w":
                    with atomicwrite.staged_directory(store) as staged:
                        self.cube(
                            files,
                            staged,
                            dataset=dataset,
                            workspace=workspace,
                            fetcher=fetcher,
                            variables=variables,
                            mode=mode,
                        )
                else:
                    self.cube(
                        files,
                        store,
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
            if mode == "w":
                with atomicwrite.staged_directory(store) as staged:
                    _write_zarr(ds, staged, mode, rechunk=rechunk)
            else:
                _write_zarr(ds, store, mode, rechunk=rechunk)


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


def _write_zarr(
    ds: xr.Dataset,
    store: Path,
    mode: str = "w",
    *,
    rechunk: dict[str, int] | None = None,
    append_dim: str | None = None,
) -> None:
    """Write inside a staged replacement or directly into an append target.

    Everything a Dataset needs on its way to a store, so a caller learns one
    call rather than three. The non-CF time units have to be moved aside or the
    store throws on every later ``open_zarr``; ``rechunk`` needs dask, which the
    'grids' extra does not install. Both used to be the registry's to sequence —
    which meant the routing table knew the recipe, and ``cube_grib2`` stated
    half of it a second time on its own way out.
    """
    ds = _sanitize_noncf_time_units(ds)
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
            ds.to_zarr(store, mode=zarr_mode)


def write_zarr(
    ds: xr.Dataset,
    store: Path,
    mode: str = "w",
    *,
    rechunk: dict[str, int] | None = None,
    append_dim: str | None = None,
) -> None:
    """Stage replacement stores; append to existing stores without copying them."""
    if mode == "w":
        with atomicwrite.staged_directory(store) as staged:
            _write_zarr(ds, staged, mode, rechunk=rechunk, append_dim=append_dim)
    else:
        _write_zarr(ds, store, mode, rechunk=rechunk, append_dim=append_dim)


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
    picks. This was a documented keyword at v0.4.0 and its removal broke calls
    that named a backend, so it stays.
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


def _time_keys(ds: xr.Dataset) -> frozenset[int]:
    """The timestamps *ds* carries, as integer nanoseconds.

    Normalised to one unit because the two sides of the comparison do not share
    one: an ODIM composite opens at ``datetime64[s]`` while the same instant read
    back out of a Zarr store is ``datetime64[ns]``. Worse, ``.tolist()`` on those
    two returns different *types* — ``datetime`` for seconds, ``int`` for
    nanoseconds — so the sets never intersected and every timestep looked new.
    """
    return frozenset(ds["time"].values.ravel().astype("datetime64[ns]").astype("int64").tolist())


# Every Zarr write mode xarray accepts. Validated before anything branches on
# it: an unrecognised value used to fall through to the extending path, where it
# could skip a file as already stored or take the in-place region update.
_ZARR_MODES = ("w", "w-", "a", "a-", "r+")
ZarrMode = Literal["w", "w-", "a", "a-", "r+"]


def _check_mode(mode: str) -> None:
    if mode not in _ZARR_MODES:
        raise ValueError(f"mode={mode!r} is not a Zarr write mode. Use one of: {', '.join(_ZARR_MODES)}.")


def _source_fingerprint(data: bytes) -> str:
    """Identify the exact source bytes, including the composite's observation time."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _cube_times(xr: ModuleType, store: Path) -> frozenset[int]:
    """The timestamps an existing cube already holds, or nothing if it has none.

    A store that cannot be opened is treated as holding nothing: the append then
    behaves exactly as it did before this check existed, rather than failing on
    the way to a write that would have worked.
    """
    if not store.exists():
        return frozenset()
    try:
        with warnings.catch_warnings():
            # foehn writes consolidated metadata, but this may be reading a store
            # written by something that did not. Only the time coordinate is
            # wanted, so the slower path is fine and the advice is not for us.
            warnings.filterwarnings("ignore", message=".*consolidated metadata.*", category=RuntimeWarning)
            with xr.open_zarr(store) as existing:
                if "time" not in existing.coords:
                    return frozenset()
                return _time_keys(existing)
    except Exception as exc:  # noqa: BLE001 - an unreadable store means "unknown", not "fail"
        logger.debug("Could not read existing times from %s (%s); appending without de-duplication", store, exc)
        return frozenset()


def _refuse_a_duplicated_axis(xr: ModuleType, store: Path) -> None:
    """Refuse to extend a cube whose time axis already repeats a timestamp.

    Stores written before revisions were resolved per observation can hold the
    same instant twice — once per CombiPrecip quality code — and extending one
    cannot tell which copy is the correction. It is rebuilt, not guessed at.
    """
    if not store.exists():
        return
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*consolidated metadata.*", category=RuntimeWarning)
            with xr.open_zarr(store) as existing:
                if "time" not in existing.coords:
                    return
                stamps = existing["time"].values.ravel().astype("datetime64[ns]")
    except Exception as exc:  # noqa: BLE001 - unreadable: the append path reports it, as before
        logger.debug("Could not check the time axis of %s (%s)", store, exc)
        return
    unique = len(set(stamps.astype("int64").tolist()))
    if unique == len(stamps):
        return
    raise ValueError(
        f"{store.name} repeats {len(stamps) - unique} timestamp(s) on its time axis, left by a foehn "
        "version that appended two revisions of one radar observation. Extending it would keep "
        'whichever copy came first. Rebuild it with mode="w" (the default), e.g. '
        'foehn.to_zarr(dataset, match=..., stack=True, mode="w").'
    )


def _cube_time_index(xr: ModuleType, store: Path) -> dict[int, int]:
    """Map each stored timestamp to its position on the cube's time axis."""
    if not store.exists():
        return {}
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*consolidated metadata.*", category=RuntimeWarning)
            with xr.open_zarr(store) as existing:
                if "time" not in existing.coords:
                    return {}
                stamps = existing["time"].values.ravel().astype("datetime64[ns]").astype("int64").tolist()
        return {stamp: position for position, stamp in enumerate(stamps)}
    except Exception as exc:  # noqa: BLE001 - an unindexable axis is reported by the write that needs it
        logger.debug("Could not index the time axis of %s (%s)", store, exc)
        return {}


def _stored_sources(store: Path) -> dict[str, str]:
    """Which revision of which file produced each stored timestep.

    Kept in the store's own attributes so it survives the process. Without it an
    append can only ask whether a timestamp is present, and MeteoSwiss restates
    a timestamp's *values* under the same name — CombiPrecip reanalysis replaces
    the original hourly file about eight days later. Presence alone would skip
    that file forever and leave the cube on the superseded numbers.
    """
    try:
        import zarr

        recorded = zarr.open_group(str(store), mode="r").attrs.get("foehn_sources")
        return {str(key): str(value) for key, value in recorded.items()} if isinstance(recorded, dict) else {}
    except Exception as exc:  # noqa: BLE001 - fingerprints only save work; without them a timestep is rewritten
        logger.debug("Could not read source fingerprints from %s (%s)", store, exc)
        return {}


def _record_sources(store: Path, recorded: dict[str, str]) -> None:
    """Note which file revision produced the timesteps just written."""
    try:
        import zarr

        group = zarr.open_group(str(store), mode="a")
        existing = group.attrs.get("foehn_sources")
        merged = {str(key): str(value) for key, value in existing.items()} if isinstance(existing, dict) else {}
        merged.update(recorded)
        group.attrs["foehn_sources"] = merged
    except Exception as exc:  # noqa: BLE001 - never worth failing a good write over  # pragma: no cover
        logger.debug("Could not record source fingerprints in %s (%s)", store, exc)


# Radar composites are named product, observation time, then a per-product code:
# CPCyyjjjHHMMQ_nnnnn.XYZ.h5 for CombiPrecip, where Q is a quality code from 0 to
# 9 (9 best), and e.g. RZCyyjjjHHMMKK.XYZ.h5 elsewhere, where KK is reserved and
# changes with the radar sites available. When CombiPrecip's quality changes,
# MeteoSwiss publishes a second file beside the first instead of overwriting it.
_RADAR_NAME_RE = re.compile(
    r"^(?P<product>[A-Za-z]+)(?P<time>\d{9})(?P<code>[0-9A-Za-z]{1,2})(?P<accumulation>_\d{5})?\."
)


def _one_file_per_observation(files: list[Path]) -> list[Path]:
    """Keep one revision of each observation: the best quality, then the newest file.

    Two files for one observation used to be appended as two equal timestamps,
    and the next append then "revised" the pair with whichever came first —
    putting the superseded values back over the correction. Names that do not
    follow the convention are kept as they are; the unique-axis rule in
    :func:`cube_radar` still applies to them.
    """
    best: dict[tuple[str, str, str], tuple[tuple[int, float, str], Path]] = {}
    unnamed: list[Path] = []
    for path in files:
        found = _RADAR_NAME_RE.match(path.name)
        if found is None:
            unnamed.append(path)
            continue
        product = found["product"].lower()
        code = found["code"]
        quality = int(code) if product == "cpc" and code.isdigit() else -1
        rank = (quality, path.stat().st_mtime, path.name)
        observation = (product, found["time"], found["accumulation"] or "")
        if observation not in best or rank > best[observation][0]:
            if observation in best:
                logger.debug("%s supersedes %s for the same observation", path.name, best[observation][1].name)
            best[observation] = (rank, path)
        else:
            logger.debug("%s superseded by %s for the same observation", path.name, best[observation][1].name)
    return sorted([*(path for _, path in best.values()), *unnamed])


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
    changes, in which case only the best revision is used. The time axis stays
    unique within a call too: a timestep this call already wrote is revised in
    place rather than appended again.
    """
    xr = _require_xarray()

    _check_mode(mode)

    # "w" and "w-" build a store from nothing; everything else extends one, and
    # so has to reckon with what is already there. The caller's mode is passed
    # through untouched — coercing anything that was not "a" into "w" turned
    # "w-" (create, never clobber) and "r+" (modify, never truncate) into a
    # silent overwrite of the store they were chosen to protect.
    extending = mode not in {"w", "w-"}
    if extending:
        _refuse_a_duplicated_axis(xr, store)
    stored_times = _cube_times(xr, store) if extending else frozenset()
    stored_sources = _stored_sources(store) if extending else {}
    # An exact file fingerprint also identifies the timestamp inside its header.
    # Ignore orphaned records for timestamps the current store no longer holds.
    known_times = {stored_sources[key]: key for key in map(str, stored_times) if key in stored_sources}
    requested = {variables} if isinstance(variables, str) else set(variables or ())
    requested_fields = requested - {"time", "x", "y"}

    written = 0
    # Collected and written once at the end: xarray restates the group's
    # attributes on every append, so recording them per file left only the last.
    recorded: dict[str, str] = {}
    # Radar filenames embed a zero-padded timestamp, so lexical order is chronological.
    for path in _one_file_per_observation(files):
        data = path.read_bytes()
        fingerprint = _source_fingerprint(data)
        known_time = known_times.get(fingerprint)
        # A previous file in this call may already have revised this timestamp.
        unchanged = known_time is not None and stored_sources[known_time] == fingerprint
        # Each composite has one data variable. Let xarray resolve other names,
        # including virtual coordinates such as time.year.
        if unchanged and (not requested_fields or requested_fields == {odim.composite_variable(data)}):
            continue
        ds = odim.open_composite(xr, path, data=data)
        if "time" not in ds.coords:
            raise ValueError(f"{path.name}: no time coordinate — cannot stack along time.")
        # Narrowed per file rather than once at the end: only one timestep is ever
        # in memory. Same rule as everywhere else, hence the same call.
        ds = select_variables(ds, variables).expand_dims("time")
        ds["time"].encoding.update(_STACK_TIME_ENCODING)

        keys = _time_keys(ds)
        if keys and keys <= stored_times:
            if all(stored_sources.get(str(key)) == fingerprint for key in keys):
                logger.debug("%s: already in %s and unchanged, not appending again", path.name, store.name)
                continue
            _revise_in_place(xr, ds, store, keys)
            recorded.update({str(key): fingerprint for key in keys})
            stored_sources = {**stored_sources, **{str(key): fingerprint for key in keys}}
            continue

        write_mode = "a" if written else mode
        # "a" against a path that does not exist yet creates the store, and there
        # is no axis to extend on that first write.
        creating = write_mode in {"w", "w-"} or not store.exists()
        _write_zarr(ds, store, write_mode, append_dim=None if creating else "time")
        recorded.update({str(key): fingerprint for key in keys})
        written += 1
        # What this call wrote is "stored" for the rest of it. Captured only at
        # the start, a second file for the same instant was appended beside the
        # first instead of revising it.
        stored_times = stored_times | keys
        stored_sources = {**stored_sources, **{str(key): fingerprint for key in keys}}

    if recorded:
        # Merged over what the store held when this call started: an append
        # restates the group's attributes, so recording only this call's entries
        # dropped every earlier one — and the next incremental write then had no
        # history to skip against and rewrote regions that had not changed.
        _record_sources(store, {**stored_sources, **recorded})


def _revise_in_place(xr: ModuleType, ds: xr.Dataset, store: Path, keys: frozenset[int]) -> None:
    """Overwrite the timesteps *ds* covers, leaving the rest of the cube alone.

    A region write rather than an append: the timestamps already exist, so
    appending them would duplicate the axis instead of correcting it.
    """
    positions = _cube_time_index(xr, store)
    missing = sorted(key for key in keys if key not in positions)
    if missing:
        raise ValueError(f"Cannot revise {store.name}: its time axis no longer holds the timestep being rewritten.")

    ordered = sorted(positions[key] for key in keys)
    if ordered != list(range(ordered[0], ordered[0] + len(ordered))):
        raise ValueError(f"Cannot revise {store.name}: the timesteps being rewritten are not contiguous.")

    region = {"time": slice(ordered[0], ordered[0] + len(ordered))}
    # Coordinates are not part of a region write — they already exist and must
    # not be restated.
    payload = ds.drop_vars([name for name in ds.coords if name in ds.variables])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*consolidated metadata.*", category=RuntimeWarning)
        payload.to_zarr(store, region=region)
    logger.debug("Revised %d timestep(s) in %s in place", len(ordered), store.name)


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
