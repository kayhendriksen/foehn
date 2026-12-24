"""ICON's unstructured grid, and where its coordinates come from.

ICON/KENDA GRIB2 fields have a 1-D ``values`` dimension and no lat/lon. The cell centres are in
a separate constants file of the collection. The parsed coordinates are kept per revision of
that file, and :func:`clear_cache` lets the tests forget them.
"""

from __future__ import annotations

import contextlib
import logging
import warnings
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

from foehn.assets import Asset, collection_assets
from foehn.bronze import hold
from foehn.collections import COLLECTIONS
from foehn.fetch import Fetcher
from foehn.refresh import refresh_to_read
from foehn.workspace import Workspace

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr

# Parsed cell lat/lon. The constants file is ~11 MB and the same for every field. Keyed by
# (dataset, workspace root), since each workspace has its own copy, and stored with that file's
# path, size and mtime, which say whether it still applies.
_COORDS_CACHE: dict[tuple[str, str], tuple[tuple[str, int, int], tuple[np.ndarray, np.ndarray]]] = {}


def _is_constants(name: str) -> bool:
    return name.startswith("horizontal_constants") and name.endswith(".grib2")


def constants_file(dataset: str, workspace: Workspace, *, fetcher: Fetcher) -> Path | None:
    """Locate (or download) a GRIB2 collection's horizontal-constants file.

    Returns the local path, or None if the collection exposes no such asset.
    The constants file is a collection-level STAC asset (not a per-item one).
    """

    def listing() -> list[Asset]:
        return collection_assets(fetcher.collection(COLLECTIONS[dataset]), key_contains="horizontal_constants")[:1]

    found = refresh_to_read(
        dataset, workspace, listing, cached=_is_constants, label="ICON constants file", fetcher=fetcher
    )
    if not found:
        # No longer listed. The grid it describes is still the one on disk.
        found = sorted(path for path in workspace.bronze(dataset).glob("*") if _is_constants(path.name))
    return found[0] if found else None


class _DropUnstructuredNotice(logging.Filter):
    """Drop cfgrib's notice that an ICON field carries no lat/lon.

    foehn attaches the coordinates right after, so the notice would be wrong.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("ecCodes provides no latitudes/longitudes")


@contextlib.contextmanager
def quiet_cfgrib() -> Generator[None]:
    """Silence the noise cfgrib makes reading an ICON/KENDA GRIB, and nothing else.

    Two sources, both cfgrib's rather than the caller's: the lat/lon notice
    above, and xarray's FutureWarning about ``merge``'s ``compat`` default, which
    cfgrib's own ``open_datasets`` triggers once per variable group.
    """
    notice = _DropUnstructuredNotice()
    cfgrib_log = logging.getLogger("cfgrib.dataset")
    cfgrib_log.addFilter(notice)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="In a future version of xarray the default value for compat",
                category=FutureWarning,
            )
            yield
    finally:
        cfgrib_log.removeFilter(notice)


def unstructured_lonlat(
    dataset: str, workspace: Workspace, *, fetcher: Fetcher
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (lat, lon) cell-centre arrays for an ICON/KENDA grid, or (None, None).

    Read from the collection's horizontal-constants GRIB (``tlat``/``tlon`` on
    the same ``values`` dimension as the forecast fields). Cached per revision
    of that file: :func:`constants_file` checks it against the collection on every call, since a
    long-running process can outlive a revision.
    """
    # Held until the file is read: a refresh could replace it once it is found.
    with hold(workspace.bronze(dataset)):
        return _read_lonlat(dataset, workspace, fetcher=fetcher)


def _read_lonlat(
    dataset: str, workspace: Workspace, *, fetcher: Fetcher
) -> tuple[np.ndarray | None, np.ndarray | None]:
    path = constants_file(dataset, workspace, fetcher=fetcher)
    if path is None:
        # With no constants there is nothing for cfgrib to do, and the grid is
        # returned without coordinates.
        return None, None
    stat = path.stat()
    revision = (str(path), stat.st_size, stat.st_mtime_ns)
    cache_key = (dataset, str(workspace.root))
    cached = _COORDS_CACHE.get(cache_key)
    if cached is not None and cached[0] == revision:
        return cached[1]

    import cfgrib

    lat = lon = None
    with quiet_cfgrib():
        constants = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    try:
        for ds in constants:
            if "tlat" in ds.variables:
                lat = ds["tlat"].values
            if "tlon" in ds.variables:
                lon = ds["tlon"].values
    finally:
        # ``.values`` has read the arrays; the open files are not needed past here.
        for ds in constants:
            with contextlib.suppress(Exception):
                ds.close()
    # Not a failure, which can be temporary: every later open would lack coordinates.
    if lat is not None and lon is not None:
        _COORDS_CACHE[cache_key] = (revision, (lat, lon))
    return lat, lon


def attach_lonlat(ds: xr.Dataset, dataset: str, workspace: Workspace, *, fetcher: Fetcher, what: str) -> xr.Dataset:
    """Attach ICON cell lat/lon to an unstructured Dataset, best-effort.

    ICON/KENDA are on an unstructured grid (1-D ``values``, no lat/lon in the
    GRIB), so the coordinates come from the collection's constants file. Warn and
    continue if it is unavailable (e.g. offline) rather than failing an
    otherwise-good read.
    """
    if "values" not in ds.dims or "lat" in ds.coords:
        return ds
    try:
        lat, lon = unstructured_lonlat(dataset, workspace, fetcher=fetcher)
    except Exception as exc:  # noqa: BLE001 - coordinates are best effort; the field still opens, with a warning
        warnings.warn(
            f"Could not attach ICON lat/lon for {dataset!r} ({type(exc).__name__}); {what}",
            stacklevel=2,
        )
        return ds
    if lat is None or lon is None:
        return ds
    if not lat.size == lon.size == ds.sizes["values"]:
        # A constants file for another grid. Without a warning the field would just lack
        # coordinates.
        warnings.warn(
            f"Could not attach ICON lat/lon for {dataset!r}: the constants file has {lat.size} cells and "
            f"the field {ds.sizes['values']}; {what}",
            stacklevel=2,
        )
        return ds
    attached = ds.assign_coords(
        # Copies: the arrays are shared by every later open, and a Dataset is its caller's to edit.
        lat=("values", lat.copy(), {"units": "degrees_north", "standard_name": "latitude"}),
        lon=("values", lon.copy(), {"units": "degrees_east", "standard_name": "longitude"}),
    )
    # A new Dataset, which xarray does not hand the source's closer.
    attached.set_close(ds.close)
    return attached


def clear_cache() -> None:
    """Forget every memoised grid. For tests, which must not inherit each other's."""
    _COORDS_CACHE.clear()


__all__ = ["attach_lonlat", "clear_cache", "constants_file", "quiet_cfgrib", "unstructured_lonlat"]
