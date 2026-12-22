"""Getting a grid kind's matched files onto disk.

What :mod:`foehn.transfer` and :mod:`foehn.assets` are to the download paths,
for the one path that reads what it fetches: list the collection, keep the
assets a ``match`` selects, refuse a match wider than the kind can hold, fetch
whatever is missing. :mod:`foehn.grids` opens the files this hands back and
knows nothing about where they came from.

Called from :mod:`foehn.registry`, configured by the :class:`~foehn.grids.GridReader`
on the kind's row — the suffixes, the file caps and whether a STAC ``datetime``
means a model run are all facts about the kind, stated there.
"""

from __future__ import annotations

import logging
import re
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from foehn import coherence
from foehn.assets import Asset, assets_of, other_extensions
from foehn.collections import COLLECTIONS
from foehn.fetch import Fetcher, FetchError, worker_pool
from foehn.transfer import already_current, fetch_all, skip_except, upstream_revision
from foehn.workspace import Workspace

logger = logging.getLogger(__name__)


# Grid collections are listed on *every* open, including repeat opens of an
# already-cached file: ensure_grid_files deliberately verifies the match against
# the collection rather than the local cache. That is why this path lists with
# cache=True while the download paths do not — noticing what changed upstream is
# their job. How long a cached listing stays valid is derived from what the walk
# cost, which only the fetcher can measure, so it lives there (see
# foehn.fetch._LISTING_TTL_FACTOR).


# A GRIB2 forecast filename carries its model run as a bare YYYYMMDDHHMM stamp
# and its lead time in hours right after it
# (icon-ch1-eps-202605231500-0-t_2m-ctrl.grib2), which is also what a caller's
# ``match`` must contain to select a single field.
_RUN_STAMP_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
_RUN_LEAD_RE = re.compile(r"(?<!\d)(\d{12})-(\d+)-")

# The forecast collections are one STAC item *per file* and the API caps a page
# at 100 items, so forecast_icon_ch1's ~57,000 items are ~570 requests in a row
# — about three minutes. Item ``datetime`` is the valid time, and the
# collection's temporal extent bounds it, so a walk that cannot be narrowed to
# one instant is split into windows of this width and fetched side by side.
_LISTING_WINDOW = timedelta(hours=1)
_LISTING_WORKERS = 16
# A sanity bound on the split: an extent wider than this many windows is not
# the rolling forecast window this is for, so it is walked the plain way.
_MAX_LISTING_WINDOWS = 400


def _as_utc(moment: datetime) -> datetime:
    """*moment* in UTC, which is what STAC means by a time that names no offset."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _stac_instant(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_datetime_filter(match: str | None) -> str | None:
    """Map a ``match`` onto the STAC ``datetime`` of the one field it names.

    A forecast item's ``datetime`` is its *valid* time — the run plus the lead
    time — not the run. So only a match carrying both (``<run>-<lead>-``) pins
    one instant, narrowing forecast_icon_ch1 to the ~800 items valid then. A
    match with the run alone walks by window instead (see
    :func:`_list_by_window`): sent as an instant, the run time finds the field
    only at lead 0.

    Only reached for a kind whose :attr:`GridReader.run_datetime` says its
    ``datetime`` means that. The other listings are small anyway (radar_precip is
    16 items), so they lose nothing by walking in full.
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

    Also the download path's listing for these collections, which passes
    ``cache=False``: noticing a new run is that path's whole job. The API lists
    oldest first, so nothing short of the full listing reaches the newest run.
    """
    by_window = _list_by_window(collection_id, fetcher, cache=cache)
    return by_window if by_window is not None else fetcher.items(collection_id, cache=cache)


def _available_runs_hint(assets: list[Asset]) -> str:
    """Name the runs a forecast collection holds now, for a match that found none.

    The runs roll off after about a day, so a ``match`` copied from documentation
    or an older session is the usual way to reach this — and the bare "nothing
    matched" left the caller guessing which stamps would.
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

    Radar composites are named product-first (``cpc``, ``bzc``, …) with the time
    after it and roll off after a couple of weeks, so the range of that product
    is what tells the caller which timestamps exist.
    """
    product = re.match(r"[A-Za-z]+", match)
    if product is None:
        return ""
    names = sorted(a.name for a in assets if a.name.startswith(product.group(0)))
    if not names:
        return ""
    return f" The collection holds {product.group(0)} files from {names[0]} to {names[-1]} now."


def _absent(out_dir: Path, suffixes: tuple[str, ...], match: str | None) -> set[str]:
    """The files a ``match`` selects that a stopped refresh recorded and never fetched."""
    pending = coherence.missing(out_dir)
    return {name for name in pending if name.endswith(suffixes) and (match is None or match in name)}


# A refresh that fails part-way can leave a set where some files are the new
# generation and the rest the old one. That fact has to outlive the process: the
# next attempt would otherwise measure the mixed cache it inherited, find nothing
# changed since *it* started, and hand it back as complete — and an attempt that
# cannot reach the listing at all has no Asset metadata to judge coherence with.
def _raise_if_incoherent(dataset: str, out_dir: Path, names: list[str], absent: set[str] | None = None) -> None:
    """Refuse to *hand back* files a previous run recorded as mixed, or a set it left short.

    Checked where the cache would be returned, never before the fetch: a marker
    that blocked the refresh too would make the mix permanent, since finishing
    the download is exactly what repairs it.

    *absent* are the pending files of the set that are not on disk. The ones that
    did arrive are no longer pending themselves, so nothing else says they are
    not all of it.
    """
    stuck = coherence.blocked(out_dir, names)
    if not stuck and not absent:
        return
    problem = "mixes file generations" if stuck else "is incomplete"
    raise FetchError(
        f"The local cache for {dataset!r} {problem}: a previous refresh failed part-way "
        f"through and {len(stuck | (absent or set()))} of these file(s) were never completed. It is not safe to read. "
        f"Re-run with the collection reachable to finish the refresh, or delete {out_dir} to start clean."
    )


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
    # One file listed under two keys is one file, or it would exceed a one-file cap.
    # Of what the two say, the latest revision counts: by the other one, a local
    # copy from before it would pass for current.
    newest: dict[str, tuple[datetime, Asset]] = {}
    for asset in assets_of(items, suffixes=suffixes, contains=match):
        revision = upstream_revision(asset) or datetime.min.replace(tzinfo=UTC)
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

    Always consults the remote listing first (when reachable), so it can (a)
    verify a single-file (GRIB2/radar) match resolves to exactly one file in the
    *collection* — not merely one file in a sparse local cache — and (b) avoid
    handing back a partial multi-file cache left by an interrupted download. Only
    files missing or older than their Asset's STAC ``updated`` value are
    downloaded. If the listing is
    unreachable, it falls back to the cache (with a warning), still enforcing the
    per-format file cap on whatever is cached.
    """
    out_dir = workspace.bronze(dataset)

    # Everything from here — the coherence check, the listing, the download, the
    # marker, and the decision to hand paths back — happens under one lock. The
    # checks are only worth anything if the set cannot change between making them
    # and returning.
    with coherence.refresh_lock(out_dir):
        return _refresh(
            dataset,
            out_dir,
            suffixes=suffixes,
            match=match,
            max_files=max_files,
            run_datetime=run_datetime,
            fetcher=fetcher,
        )


def _refresh(
    dataset: str,
    out_dir: Path,
    *,
    suffixes: tuple[str, ...],
    match: str | None,
    max_files: int | None,
    run_datetime: bool,
    fetcher: Fetcher,
) -> list[Path]:
    """One dataset's refresh, with :func:`coherence.refresh_lock` held throughout."""
    local = sorted(f for s in suffixes for f in out_dir.glob(f"*{s}"))

    sfx = "/".join(suffixes)
    collection_id = COLLECTIONS[dataset]
    datetime_filter = _run_datetime_filter(match) if run_datetime else None
    try:
        if datetime_filter is not None:
            items = fetcher.items(collection_id, cache=True, datetime_filter=datetime_filter)
        elif run_datetime:
            items = list_forecast(collection_id, fetcher)
        else:
            items = fetcher.items(collection_id, cache=True)
    except FetchError as exc:
        cached = [f for f in local if match is None or match in f.name]
        if cached:
            # Offline: can't check the collection, but still enforce the cap on
            # what's cached so an over-broad match can't slip through silently.
            # The marker is the only thing that can speak for coherence here —
            # there is no Asset metadata to compare the files against.
            _raise_if_incoherent(dataset, out_dir, [f.name for f in cached], _absent(out_dir, suffixes, match))
            _raise_if_too_many(dataset, match, [f.name for f in cached], max_files)
            warnings.warn(
                f"Could not reach the STAC API to verify the {dataset!r} cache "
                f"({type(exc).__name__}); using {len(cached)} locally cached file(s) without "
                "checking the collection for a complete/unique match.",
                stacklevel=2,
            )
            return cached
        raise

    matched, other_exts = _grid_assets(items, suffixes, match)

    if not matched and datetime_filter is not None:
        # The run-narrowed listing came back with nothing usable. Rather than
        # report a file as missing on the strength of an optimisation, fall back
        # to the full walk — slow, but it is exactly what happened before.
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

    # Enforce the per-format file cap before downloading so an over-broad match
    # (e.g. a whole forecast run) can't pull hundreds of files off the network.
    _raise_if_too_many(dataset, match, [a.name for a in matched], max_files)

    names = [asset.name for asset in matched]
    cached = [out_dir / name for name in names]

    # Files a previous run left at an unknown generation are fetched again
    # whatever the freshness rule says.
    skip = skip_except(already_current, coherence.blocked(out_dir, names))

    # Marked before a byte moves. A process killed outright between publishing
    # one file and the next never reaches an exception handler, so a marker
    # written only on failure was never there when it mattered most. Only the
    # files being replaced are marked: the rest keep their generation, and
    # marking them made one failed file cost the whole set on the next open.
    refreshing = [asset.name for asset in matched if not skip(asset, out_dir / asset.name)]
    marked = len(matched) > 1 and bool(refreshing)
    if marked:
        coherence.mark(out_dir, refreshing)

    # ``on_error="raise"`` rather than the download paths' count-and-continue: a
    # grid read cannot proceed on a partial set, so the first failure is fatal.
    # Destination de-duplication and the worker pool are the transfer module's.
    #
    # What finished is released on its own, so the next open fetches only the rest.
    # Only with a date to compare: without one that open could not tell the file
    # from a later generation.
    dated = [asset.name for asset in matched if upstream_revision(asset) is not None]
    try:
        with coherence.releasing(out_dir, dated) as finished:
            fetch_all(
                matched,
                out_dir,
                fetcher=fetcher,
                skip=skip,
                on_error="raise",
                finished=finished,
                label="grid file",
            )
    except BaseException as exc:
        # A refresh that did not finish cannot say whether it left the set mixed,
        # so the files it did not reach stay marked. Detecting "nothing was
        # replaced" by size and mtime looked like a safe exception and was not: a
        # file can be rewritten with different bytes at the same length and its
        # mtime put back, and both signals then say nothing happened.
        if not isinstance(exc, FetchError):
            raise  # the mark is on disk; propagate the real cause unchanged
        if marked:
            raise FetchError(
                f"Could not refresh {dataset!r} ({type(exc).__name__}: {exc}). The refresh did not "
                "complete, so this set may now mix file generations and is not safe to read; re-run "
                "to finish it."
            ) from exc
        if not all(path.exists() for path in cached):
            raise

        # Nothing needed refreshing in the first place, so there was never
        # anything to leave half-done — but an earlier run's mix still stands.
        _raise_if_incoherent(dataset, out_dir, names)
        warnings.warn(
            f"Could not refresh {dataset!r} ({type(exc).__name__}); using the complete local cache.",
            stacklevel=2,
        )
        return sorted(cached)

    # Every file in *this* set is now at one generation. Files outside it stay
    # marked: finishing ``tabs`` says nothing about whether ``rhiresd`` ever
    # completed. All of this set has arrived, so one that is still absent is no longer
    # listed, and nothing will deliver it.
    coherence.clear(out_dir, [*names, *_absent(out_dir, suffixes, match)])
    return sorted(set(cached))


__all__ = ["ensure_grid_files", "list_forecast"]
