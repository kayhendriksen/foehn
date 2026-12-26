"""How one gridded :class:`~foehn.collections.DatasetKind` becomes an xarray Dataset.

The grid counterpart to :mod:`foehn.readers`. ODIM's scaling is in :mod:`foehn.odim`,
ICON's cell coordinates in :mod:`foehn.icon`, and fetching the files is injected.

* NetCDF (climate grids, normals, scenarios): xarray picks the engine.
* GRIB2 (ICON-CH1/CH2 forecasts, KENDA analysis): cfgrib. Fields are on a 1-D
  ``values`` dimension, with ``lat``/``lon`` joined from the collection's constants file.
* HDF5/ODIM radar composites (CombiPrecip, hail): Cartesian grids on Swiss LV95 x/y,
  not polar volumes, so not xradar.

GRIB2 and radar collections hold thousands of single-field files, so opening one needs
a ``match`` that selects one file. :attr:`GridReader.cube` puts many into one store.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import warnings
from collections.abc import Callable, Generator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

from foehn import icon, odim, snapshots, zarrstore
from foehn.bronze import hold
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
    """Raise ImportError if dask, which the 'grids' extra leaves out, is missing."""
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


# --- The adapter -----------------------------------------------------------


Require = Callable[[], None]
"""Raise ImportError if this kind's optional dependencies are missing.

Its own field, so that it can be checked before a large download.
"""


class OpenAdapter(Protocol):
    """How one grid kind opens a matched set of local files.

    Every adapter takes the same arguments and ignores those its kind does not use, so
    callers need not know the kinds.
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

    Writes rather than returns, so that radar can append one timestep at a time and
    never hold them all in memory.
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
    """How one grid kind is read. Constructed in :data:`~foehn.registry.KINDS`."""

    acquire: AcquireAdapter
    """Puts the matched files on disk. Injected, since it belongs to a layer above."""

    suffixes: tuple[str, ...]
    """Asset extensions this kind reads. Other payloads (GeoTIFF/ZIP copies) are ignored."""

    require: Require
    """Checked before anything is fetched."""

    open: OpenAdapter
    """Opens the matched files as one Dataset."""

    cube: CubeAdapter | None = None
    """Assembles the matched set into one store. None for NetCDF, which combines files on opening."""

    max_files: int | None = None
    """How many matched files one open may combine.

    None for NetCDF, which combines on its coordinates. 1 for GRIB2, whose unstructured
    grid does not, and for radar, which has thousands of files. Checked against the
    listing, before anything is downloaded.
    """

    cube_max_files: int | None = None
    """The same cap for a cube: GRIB2 holds the whole set in memory, radar one file at a time."""

    match_example: str | None = None
    """Seeds the "narrow your match" guidance for the capped kinds."""

    cube_match_example: str | None = None
    """The same for a cube, where a wider match is useful: a day, not a minute.

    Both are patterns, because a real file name is gone from the listing within days.
    """

    run_datetime: bool = False
    """Whether a STAC item's ``datetime`` is the valid time its filename encodes.

    True for GRIB2 only. For radar it is when the catalogue was refreshed, so filtering on
    it would match nothing.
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
        # Held until the files are open, so a refresh cannot replace some of them in between.
        out_dir = workspace.bronze(dataset)
        with hold(out_dir):
            files = self.acquire(
                dataset,
                workspace,
                suffixes=self.suffixes,
                match=match,
                max_files=self.max_files,
                run_datetime=self.run_datetime,
                fetcher=fetcher,
            )
            # xarray can reopen a file by its path later, so it gets paths no refresh replaces.
            opened = self.open(
                snapshots.take(files, out_dir), dataset=dataset, workspace=workspace, fetcher=fetcher, engine=engine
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
        """Write the matched files to a Zarr store, as a cube with *stack*."""
        if stack and rechunk:
            raise ValueError("rechunk= is not supported with stack= (the cube is written separately).")
        # Before anything is fetched: the source can be hundreds of MB.
        _check_match(match)
        zarrstore.check_target(store, mode)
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
            # A cube reads every file as it goes, so the lock is held until it is written.
            with hold(workspace.bronze(dataset)):
                files = self.acquire(
                    dataset,
                    workspace,
                    suffixes=self.suffixes,
                    match=match,
                    max_files=self.cube_max_files,
                    run_datetime=self.run_datetime,
                    fetcher=fetcher,
                )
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

        # The Dataset is closed before its snapshot is removed, also when the write fails.
        with (
            snapshots.transient(),
            self.open_dataset(
                dataset,
                match=match,
                variables=variables,
                workspace=workspace,
                fetcher=fetcher,
            ) as ds,
        ):
            zarrstore.write(ds, store, mode, rechunk=rechunk)


def _unknown_variables(ds: xr.Dataset, wanted: list[str]) -> list[str]:
    """The names in *wanted* that *ds* cannot select. A virtual one such as ``time.year`` it can."""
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
    """Restrict a Dataset to the requested data variable(s), or return it whole."""
    if variables is None:
        return ds
    wanted = [variables] if isinstance(variables, str) else list(variables)
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(ds.close)
        try:
            selected = ds[wanted]
        except (KeyError, AttributeError) as exc:
            # Names are checked one by one only now, since xarray also accepts time.year.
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


# Combining more than this without dask, which reads it all into memory, is worth a warning.
_IN_MEMORY_COMBINE_WARN_BYTES = 1 << 30


def _close_each(datasets: list[xr.Dataset]) -> None:
    for opened in datasets:
        with contextlib.suppress(Exception):
            opened.close()


@contextlib.contextmanager
def _reading(path: Path) -> Generator[None]:
    """Report a grid file that cannot be read as an OSError that names it in Bronze.

    The libraries name the read snapshot's copy, or no file. cfgrib raises EOFError.
    """
    try:
        yield
    except (OSError, EOFError) as exc:
        source = snapshots.original(path)
        reason = str(exc).replace(str(path), source.name)
        raise OSError(f"Could not read {source} ({reason}). If the file is damaged, delete it and try again.") from exc


def _open_grid(
    xr: ModuleType, files: list[Path], engine: str | None, backend_kwargs: dict[str, Any] | None = None
) -> xr.Dataset:
    """Open one or many grid files (NetCDF or GRIB2) into a single Dataset.

    Combines with ``combine_by_coords`` because ``open_mfdataset`` needs dask. The result
    is lazy only if dask is installed. Without it every value is read into memory.

    ``combine_attrs="drop_conflicts"`` because history and creation date differ between
    the files of a set, which is an error by default.

    Times xarray cannot decode are left as they are: the climate normals count in
    "years since 1991-01-01", which CF does not allow.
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
            # Any other error is about the file, and must not change how its times are read.
            if "unable to decode time units" not in str(exc):
                raise
            logger.debug("CF time decoding failed (%s); retrying %s with decode_times=False", exc, source)
            try:
                return xr.open_dataset(source, **(kwargs | {"decode_times": False}))
            except Exception as retry_exc:
                raise retry_exc from exc

    if len(files) == 1:
        with _reading(files[0]):
            return _open_one(files[0])
    # Open one at a time so any failed open or combine closes the partial set.
    datasets: list[xr.Dataset] = []
    try:
        for source in files:
            with _reading(source):
                datasets.append(_open_one(source))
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

    ``engine`` names an xarray backend. xarray picks one if it is None.
    """
    xr = _require_xarray()
    try:
        return _open_grid(xr, files, engine=engine)
    except OSError:
        # One file cannot be read, and the error names it. Narrowing match= would not help.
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

    ``engine`` names an xarray backend, cfgrib if it is None.
    """
    xr = _require_xarray()
    # ``is None``: an engine="" is a mistake to report, not to replace with cfgrib.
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
    with _reading(files[0]):
        return odim.open_composite(xr, files[0])


# --- The cube adapters -----------------------------------------------------


def _check_match(match: str | None) -> None:
    """Refuse a blank ``match``: every name contains it, so it selects the whole collection.

    Nothing else would stop a radar cube, which has no cap on files.
    """
    if match is not None and not match.strip():
        raise ValueError("match= is blank, which would select every file. Give part of the filenames you want.")


def _source_fingerprint(data: bytes) -> str:
    """Identify a file by its bytes, which include the observation time."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


@dataclass
class _CubeHistory:
    """What produced each timestep of a radar cube, kept in the cube's own record.

    MeteoSwiss restates a timestep under the same file name: a CombiPrecip reanalysis
    comes about eight days later. So an append has to know which file a timestep came
    from, not only that it is there.
    """

    kept: dict[str, Any]
    """The cube's record, which :meth:`record` keeps up to date: see :class:`~foehn.zarrstore.GrowingCube`."""

    sources: dict[str, str]
    """Timestamp to the fingerprint of the file it was read from."""

    qualities: dict[str, int]
    """Timestamp to CombiPrecip's quality code. Absent where a product has none."""

    series: str | None
    """The product the cube holds, or None if it was written before that was recorded."""

    @classmethod
    def read(cls, kept: dict[str, Any], store: Path) -> _CubeHistory:
        """The history in *kept*, the record of the cube in *store*. Empty where an older foehn recorded none.

        A damaged one is refused: as an empty one it would let a poorer revision or
        another product replace good data.
        """
        sources, qualities = kept.get("foehn_sources", {}), kept.get("foehn_qualities", {})
        series = kept.get("foehn_series")
        readable = {
            "foehn_sources": isinstance(sources, dict) and all(isinstance(v, str) for v in sources.values()),
            "foehn_qualities": isinstance(qualities, dict) and all(type(v) is int for v in qualities.values()),
            "foehn_series": series is None or isinstance(series, str),
        }
        if damaged := [name for name, fine in readable.items() if not fine]:
            raise ValueError(
                f"{store.name} has a damaged record of what it holds ({', '.join(damaged)} in its attributes), so "
                f"nothing would stop a poorer or foreign file from replacing good data. {zarrstore.REBUILD} "
                "To extend it without that record, delete the attribute."
            )
        return cls(kept, sources, qualities, series)

    def record(self, key: str, fingerprint: str, quality: int | None, series: str | None) -> None:
        """Note that the timestep *key* holds the file with *fingerprint*, of *series*.

        Also for a file that was there already: its quality code can have changed, or the
        cube can be from before the product was recorded. Only once the file is accepted,
        or a refused one would leave its product as the cube's.
        """
        self.series = series
        self.sources[key] = fingerprint
        if quality is not None:
            self.qualities[key] = max(quality, self.qualities.get(key, quality))
        self.kept.update(foehn_sources=self.sources, foehn_qualities=self.qualities, foehn_series=self.series)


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

    Sums over five minutes and over an hour would read as one series.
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

    Appends one timestep at a time, so memory use stays at one file and dask is not needed.

    When extending a store, a timestep is skipped if the file it came from is unchanged,
    and rewritten in place if not. A match selects the same files again each time, and
    MeteoSwiss restates a timestep days later, under the same name or, when CombiPrecip's
    quality code changes, under a second one. Of those only the best is used, whether it
    is in this match or in the store.
    """
    xr = _require_xarray()

    chosen = _one_file_per_observation(files)
    requested = {variables} if isinstance(variables, str) else set(variables or ())
    requested_fields = requested - {"time", "x", "y"}

    with zarrstore.growing(store, mode) as cube:
        history = _CubeHistory.read(cube.record, store)
        series = _single_series(chosen, store, history.series)
        # The same bytes hold the same timestamp, so a known file need not be decoded.
        # The record can name timestamps the store no longer has.
        known_times = {history.sources[key]: key for key in map(str, cube.times) if key in history.sources}

        # Radar filenames embed a zero-padded timestamp, so lexical order is chronological.
        for path in chosen:
            name = _RadarName.parse(path.name)
            quality = name.quality if name is not None else None
            data = path.read_bytes()
            fingerprint = _source_fingerprint(data)
            known_time = known_times.get(fingerprint)
            # An earlier file of this call may have revised the timestep.
            if known_time is not None and history.sources[known_time] != fingerprint:
                known_time = None
            # A composite has one data variable. Any other name is for xarray to resolve.
            if known_time is not None and (not requested_fields or requested_fields == {odim.composite_variable(data)}):
                history.record(known_time, fingerprint, quality, series)
                continue
            with _reading(path):
                ds = odim.open_composite(xr, path, data=data)
            if "time" not in ds.coords:
                raise ValueError(f"{path.name}: no time coordinate — cannot stack along time.")
            ds = select_variables(ds, variables)
            # A composite is one instant.
            (stamp,) = zarrstore.timestamps(ds)
            key = str(stamp)
            if stamp in cube.times:
                if history.sources.get(key) == fingerprint:
                    history.record(key, fingerprint, quality, series)
                    logger.debug("%s: already in %s and unchanged, not appending again", path.name, store.name)
                    continue
                if quality is not None and quality < history.qualities.get(key, quality):
                    logger.debug("%s: %s already holds a better revision", path.name, store.name)
                    continue
            cube.put(ds, path.name)
            history.record(key, fingerprint, quality, series)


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

    Each file is one field on the unstructured ``values`` grid. Those of ``number``,
    ``time`` and ``step`` that differ between the files become dimensions. The derived
    ``valid_time`` conflicts when combining, so it is dropped and computed again after.
    The whole set is in memory at once.
    """
    xr = _require_xarray()

    # Closed on every exit: up to 1000 files, which could run out of descriptors.
    datasets: list[xr.Dataset] = []
    try:
        with icon.quiet_cfgrib():
            for source in sorted(files):
                # Not a comprehension: the finally below needs the partial list.
                with _reading(source):
                    datasets.append(xr.open_dataset(source, engine="cfgrib", backend_kwargs={"indexpath": ""}))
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
        # A control file has ``number`` as a scalar, a perturbed one as a dimension already.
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
        zarrstore.write(cube, store, mode)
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
]
