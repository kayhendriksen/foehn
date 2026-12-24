"""Getting a grid kind's matched files onto disk.

Lists the collection, keeps the assets a ``match`` selects, refuses more than the kind can
hold, and has :mod:`foehn.refresh` bring them up to date. :mod:`foehn.grids` opens the files
and knows nothing about where they came from. What differs between kinds comes from the
:class:`~foehn.grids.GridReader` on the kind's row in :mod:`foehn.registry`.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from foehn.assets import Asset, assets_of, other_extensions
from foehn.collections import COLLECTIONS
from foehn.fetch import Fetcher, FetchError, worker_pool
from foehn.refresh import refresh_to_read
from foehn.workspace import Workspace

logger = logging.getLogger(__name__)


# Every open lists the collection, also when the file is cached, to check the match against it.
# So a recent listing may be reused here, unlike for a download, which looks for what is new.


# A GRIB2 forecast filename has its run as YYYYMMDDHHMM, then its lead time in hours
# (icon-ch1-eps-202605231500-0-t_2m-ctrl.grib2).
_RUN_STAMP_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
_RUN_LEAD_RE = re.compile(r"(?<!\d)(\d{12})-(\d+)-")

# The forecast collections have one STAC item per file, at most 100 to a page: the ~57,000 of
# forecast_icon_ch1 take about three minutes one after another. So they are listed in windows of
# this width at the same time, unless the match names one instant.
_LISTING_WINDOW = timedelta(hours=1)
_LISTING_WORKERS = 16
# A collection that would need more windows than this is listed in one walk.
_MAX_LISTING_WINDOWS = 400


def _as_utc(moment: datetime) -> datetime:
    """*moment* in UTC, which is what STAC means by a time that names no offset."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _stac_instant(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_datetime_filter(match: str | None) -> str | None:
    """Map a ``match`` onto the STAC ``datetime`` of the one field it names.

    A forecast item's ``datetime`` is the run plus the lead time. So only a match with both
    (``<run>-<lead>-``) names one instant, which narrows forecast_icon_ch1 to ~800 items. With
    the run alone, :func:`_list_by_window` is used: sent as an instant, the run would find only
    lead 0.

    Only for a kind whose :attr:`GridReader.run_datetime` says so. The other listings are small.
    """
    if match is None:
        return None
    found = _RUN_LEAD_RE.search(match)
    if not found:
        return None
    try:
        run = datetime.strptime(found.group(1), "%Y%m%d%H%M").replace(tzinfo=UTC)
    except ValueError:
        return None
    return _stac_instant(run + timedelta(hours=int(found.group(2))))


def _temporal_extent(collection: dict[str, Any]) -> tuple[datetime, datetime] | None:
    """The collection's published ``[start, end]``, or None if it states none."""
    try:
        start, end = collection["extent"]["temporal"]["interval"][0]
        bounds = (_as_utc(datetime.fromisoformat(start)), _as_utc(datetime.fromisoformat(end)))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None
    return bounds if bounds[0] <= bounds[1] else None


def _list_by_window(collection_id: str, fetcher: Fetcher, *, cache: bool = True) -> list[dict[str, Any]] | None:
    """Every item of a forecast collection, listed in parallel time windows.

    None when the collection's extent is unknown or implausibly wide, so the
    caller walks it the plain way. Windows share their boundary instants (STAC
    ranges are closed), so an item on a boundary arrives twice and is kept once.
    """
    try:
        bounds = _temporal_extent(fetcher.collection(collection_id))
    except FetchError:
        return None
    if bounds is None:
        return None
    start, end = bounds
    windows: list[str] = []
    while start <= end and len(windows) <= _MAX_LISTING_WINDOWS:
        windows.append(f"{_stac_instant(start)}/{_stac_instant(min(start + _LISTING_WINDOW, end))}")
        start += _LISTING_WINDOW
    if len(windows) > _MAX_LISTING_WINDOWS:
        return None

    def _window(window: str) -> list[dict[str, Any]]:
        return fetcher.items(collection_id, cache=cache, datetime_filter=window)

    with worker_pool(min(_LISTING_WORKERS, len(windows))) as pool:
        pages = list(pool.map(_window, windows))

    seen: set[object] = set()
    items: list[dict[str, Any]] = []
    for page in pages:
        for item in page:
            key = item.get("id") or tuple(sorted(a.get("href", "") for a in item.get("assets", {}).values()))
            if key not in seen:
                seen.add(key)
                items.append(item)
    return items


def list_forecast(collection_id: str, fetcher: Fetcher, *, cache: bool = True) -> list[dict[str, Any]]:
    """A forecast collection's full listing: by window when possible, else in one walk.

    Also used by the download path, with ``cache=False`` to notice a new run. The API lists the
    oldest first, so only the full listing reaches the newest run.
    """
    by_window = _list_by_window(collection_id, fetcher, cache=cache)
    return by_window if by_window is not None else fetcher.items(collection_id, cache=cache)


def _available_runs_hint(assets: list[Asset]) -> str:
    """Name the runs a forecast collection holds now, for a match that found none.

    Runs are gone after about a day, so a ``match`` copied from documentation finds nothing.
    """
    runs = sorted({found.group(1) for a in assets if (found := _RUN_STAMP_RE.search(a.name))})
    if not runs:
        return ""
    newest = [a.name for a in assets if runs[-1] in a.name]
    example = next((name for name in newest if "-0-t_2m-ctrl" in name), min(newest))
    return (
        f" Forecast runs are only kept for about a day; the collection holds runs {runs[0]} to {runs[-1]} "
        f"now (e.g. {example})."
    )


def _product_range_hint(assets: list[Asset], match: str) -> str:
    """Name the first and last file of the product a single-file ``match`` reaches for.

    Radar files are named by product (``cpc``, ``bzc``, …) and then time, and are gone after a
    couple of weeks.
    """
    product = re.match(r"[A-Za-z]+", match)
    if product is None:
        return ""
    names = sorted(a.name for a in assets if a.name.startswith(product.group(0)))
    if not names:
        return ""
    return f" The collection holds {product.group(0)} files from {names[0]} to {names[-1]} now."


def _raise_if_too_many(dataset: str, match: str | None, names: list[str], max_files: int | None) -> None:
    """Refuse a match that resolves to more files than the caller can handle at once."""
    if max_files is None or len(names) <= max_files:
        return
    examples = "\n".join(f"  {n}" for n in sorted(names)[:4])
    more = "" if len(names) <= 4 else f"\n  ... and {len(names) - 4} more"
    if max_files == 1:
        detail = "but this collection is read one file at a time. Narrow match= to pick a single file"
    else:
        detail = (
            f"which exceeds the {max_files}-file cap (the whole set is opened at once, and downloading "
            "a collection this size is rarely what was meant). Narrow match= to a smaller set"
        )
    raise ValueError(
        f"match={match!r} matched {len(names)} files for {dataset!r}, {detail}. Matches include:\n{examples}{more}"
    )


def _grid_assets(
    items: list[dict[str, Any]], suffixes: tuple[str, ...], match: str | None
) -> tuple[list[Asset], set[str]]:
    """Pick the grid assets out of a STAC listing.

    Returns the matching assets plus the other extensions seen, which feed the
    "available asset types" hint when nothing matches.
    """
    # A file listed under two keys counts once, with the later revision of the two: by the
    # other, an outdated local copy would pass for current.
    newest: dict[str, tuple[datetime, Asset]] = {}
    for asset in assets_of(items, suffixes=suffixes, contains=match):
        revision = asset.updated_at or datetime.min.replace(tzinfo=UTC)
        if asset.href not in newest or revision > newest[asset.href][0]:
            newest[asset.href] = (revision, asset)
    matched = [asset for _, asset in newest.values()]
    other_exts = {ext for ext in other_extensions(items) if not ext.endswith(suffixes)}
    return matched, other_exts


def ensure_grid_files(
    dataset: str,
    workspace: Workspace,
    *,
    suffixes: tuple[str, ...] = (".nc",),
    match: str | None = None,
    max_files: int | None = None,
    run_datetime: bool = False,
    fetcher: Fetcher,
) -> list[Path]:
    """Return local grid files for a collection, downloading them if absent.

    Only assets whose name ends in one of ``suffixes`` are fetched (``.nc`` for
    NetCDF, ``.grib2``/``.grib`` for GRIB2); other payloads (GeoTIFF/ZIP copies)
    are ignored. ``match`` keeps only files whose name contains the given
    substring, which is how callers narrow a heterogeneous multi-file collection
    to a coherent set.

    Asks the remote listing first, to check that a single-file match (GRIB2/radar) finds one
    file in the *collection* and not just in the cache, and that no file of a set is missing.
    How files are replaced, and when local ones are used instead, is
    :func:`~foehn.refresh.refresh_to_read`'s. The file cap holds for those too.
    """
    sfx = "/".join(suffixes)
    collection_id = COLLECTIONS[dataset]

    def listing() -> list[Asset]:
        datetime_filter = _run_datetime_filter(match) if run_datetime else None
        if datetime_filter is not None:
            items = fetcher.items(collection_id, cache=True, datetime_filter=datetime_filter)
        elif run_datetime:
            items = list_forecast(collection_id, fetcher)
        else:
            items = fetcher.items(collection_id, cache=True)
        matched, other_exts = _grid_assets(items, suffixes, match)

        if not matched and datetime_filter is not None:
            # The narrowed listing found nothing usable. Before calling a file missing, look at
            # the full one.
            logger.debug("No %s assets for %r under datetime=%s; retrying unfiltered", sfx, match, datetime_filter)
            items = list_forecast(collection_id, fetcher)
            matched, other_exts = _grid_assets(items, suffixes, match)

        if not matched:
            if match is not None:
                candidates = assets_of(items, suffixes=suffixes)
                if run_datetime:
                    hint = _available_runs_hint(candidates)
                elif max_files == 1:
                    hint = _product_range_hint(candidates, match)
                else:
                    hint = ""
                raise ValueError(f"No {sfx} assets matching {match!r} found for {dataset!r}.{hint}")
            found = ", ".join(sorted(other_exts)) or "none"
            raise ValueError(f"No {sfx} assets found for {dataset!r} (available asset types: {found}).")

        # Before downloading, so that a wide match cannot fetch hundreds of files.
        _raise_if_too_many(dataset, match, [asset.name for asset in matched], max_files)
        return matched

    def cached(name: str) -> bool:
        return name.endswith(suffixes) and (match is None or match in name)

    files = refresh_to_read(dataset, workspace, listing, cached=cached, label="grid file", fetcher=fetcher)
    # Again for local files used unlisted: an over-broad match must not slip through.
    _raise_if_too_many(dataset, match, [path.name for path in files], max_files)
    return files


__all__ = ["ensure_grid_files", "list_forecast"]
