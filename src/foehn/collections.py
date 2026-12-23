"""MeteoSwiss STAC collection IDs, routing sets, and constants.

TIME SLICES
-----------
MeteoSwiss slices the higher-volume CSV data by time, encoded in the filename.
Which slices exist depends on the granularity — the split tracks data volume and
update rate, so the finer the granularity, the more it is sliced:

  granularity    historical  recent  now
  ---------------------------------------
  t  (10-min)        y         y      y
  h  (hourly)        y         y      y
  d  (daily)         y         y      -
  m  (monthly)       -         -      -    single unsliced file
  y  (yearly)        -         -      -    single unsliced file

  "historical"  — From start of measurement → Dec 31 of last year.
                   Updated once a year (early January). t, h, d.
                   The t and h series are additionally chunked per decade
                   (ogd-smn_ber_t_historical_2000-2009.csv), so the slice is not
                   always the trailing filename segment — see
                   time_slice_from_filename below.

  "recent"      — From Jan 1 of this year → yesterday.
                   Rebuilt daily at 12:00 UTC. t, h, d.

  "now"          — From yesterday 12:00 UTC → now.
                   Refreshed every 10 minutes. t and h only.
                   It exists to bridge the gap between daily rebuilds of
                   "recent", which is why daily has none: a daily aggregate is
                   not complete until the day is over, and by then the next
                   "recent" rebuild already carries it. A "d_now" file would be
                   permanently empty or a duplicate.

  (no slice)     — m and y granularities, plus whole collections (phenology,
                   totaliser): one file per station, no time-slice suffix.

DATA GRANULARITY (suffix in filename: _t, _h, _d, _m, _y)
----------------------------------------------------------
  _t  10-minute values   — raw realtime data from SwissMetNet (SMN)
  _h  Hourly values      — aggregated from 10min or from instrument (e.g. pollen)
  _d  Daily values       — aggregated per WMO guidelines
  _m  Monthly values     — used in climatology, homogeneous series, normals
  _y  Yearly values      — used in climate scenarios

All timestamps are in UTC.
  t, h: timestamp = END of interval   (16:00 means 15:50:01–16:00:00)
  d, m, y: timestamp = START of interval (01.06.2023 means the whole of June)

CSV FORMAT
----------
  Separator:   semicolon (;)
  Encoding:    Windows-1252 (re-encoded to UTF-8 on download)
  Decimals:    full stop (.)
  Missing:     empty field

DATA CATEGORIES (per MeteoSwiss documentation)
----------------------------------------------
Named in CATEGORY_LABELS below — the four foehn carries. What each ships:
  A  CSV, time-sliced (historical/recent/now)
  C  CSV + NetCDF + TXT (varies by sub-type)
  D  HDF5 (binary grid data)
  E  GRIB2 (ICON models + KENDA analysis) + CSV (local forecasts)
  B  Atmosphere measurements — NOT YET RELEASED (radio soundings etc.), so it has
     no CATEGORY_LABELS row and nothing offers it as a filter.

WHERE COLLECTION METADATA LIVES (by format)
-------------------------------------------
A STAC collection exposes two asset levels: collection-level assets (one shared
set, at GET /collections/<id> -> "assets") and item-level assets (the per-item
data files, at /collections/<id>/items). Where the *metadata* sits differs by
format — this is what each foehn reader relies on:

  CSV     — Collection-level assets: <key>_meta_parameters.csv (column names,
            units, descriptions), <key>_meta_stations.csv (station name, canton,
            LV95 + WGS84 coords), <key>_meta_datainventory.csv (per-station date
            ranges). Surfaced by foehn.parameters() / stations() / inventory().
            The data CSVs themselves are item-level assets.

  NetCDF  — No collection-level metadata; everything is embedded as CF
            attributes inside each .nc item asset: per-variable ``units`` /
            ``long_name`` / ``grid_mapping`` (-> a CRS variable, e.g.
            ``swiss_lv95_coordinates`` with the projection WKT), plus ``lon``/
            ``lat`` coordinate variables. xarray surfaces these directly; foehn
            only special-cases non-CF time units ("months/years since ...",
            handled via a decode_times=False fallback + sanitise-on-write).

  GRIB2   — Per-field metadata (units, long_name, GRIB_* keys) lives in each
            message and is surfaced by cfgrib. Collection-level assets add:
            params_<model>.csv (the full parameter catalogue),
            horizontal_constants_<model>.grib2 (cell tlat/tlon on the unstructured
            ``values`` grid — foehn joins these as lat/lon), and
            vertical_constants_<model>.grib2 (level/height geometry; not used yet).

  HDF5    — ODIM-H5 attributes inside each item file: /what (object, date/time,
   (radar)  product), /where (projdef, xsize/ysize/xscale/yscale, corner lat/lon),
            /how (+ /how/MeteoSwiss: long_name, versions, gauge counts), and
            /dataset1/data1/what (quantity, gain/offset/nodata/undetect). foehn's
            ODIM reader extracts these to build the scaled, LV95-georeferenced grid.
"""

import difflib
import re
from collections import Counter
from collections.abc import Iterable

from foehn.catalog import COLLECTION_META as COLLECTION_META
from foehn.catalog import COLLECTIONS as COLLECTIONS
from foehn.catalog import DATASETS as DATASETS
from foehn.catalog import KIND_OF as KIND_OF
from foehn.catalog import DatasetKind as DatasetKind
from foehn.catalog import DatasetSpec as DatasetSpec

STAC_API_BASE = "https://data.geo.admin.ch/api/stac/v1"

# Dataset facts are declared once in :mod:`foehn.catalog`.
#
# Kinds whose filenames do not carry the standard
# ogd-{key}_{station}_{granularity}[_{timeslice}].csv pattern, so there is no
# granularity to filter on. Derived from the kind rather than listed separately.
NO_GRANULARITY_KINDS = frozenset({DatasetKind.PREAMBLE_CSV, DatasetKind.ARCHIVE_CSV, DatasetKind.FORECAST_CSV})

# Kinds whose files have no ``reference_timestamp`` column and derive it from the row. Here,
# since the code that needs it is below the registry.
DERIVED_TIMESTAMP_KINDS = frozenset({DatasetKind.FORECAST_CSV})


def collection_id(dataset: str) -> str:
    """Return a dataset's **Collection**, or raise a message the caller can act on.

    The layers below would raise a bare ``KeyError``.
    """
    try:
        return COLLECTIONS[dataset]
    except KeyError:
        message = f"Unknown dataset: {dataset!r}. Use list_datasets() to see available datasets."
        suggestion = suggest_dataset(dataset)
        if suggestion is not None:
            message += f" Did you mean {suggestion!r}?"
        raise ValueError(message) from None


def suggest_dataset(name: object) -> str | None:
    """The known **Dataset** closest to a mistyped *name*, or None if nothing is close.

    Shared by the Python API, the command line and the MCP tools.
    """
    if not isinstance(name, str):
        return None
    matches = difflib.get_close_matches(name.lower(), COLLECTIONS, n=1, cutoff=0.6)
    return matches[0] if matches else None


def kind(dataset: str) -> DatasetKind:
    """Return a dataset's :class:`DatasetKind`, or raise for an unknown dataset."""
    collection_id(dataset)
    return KIND_OF[dataset]


# Whether a dataset is a grid is ``registry.spec(dataset).is_grid``, not a list here.


# C6 climate normals — separate ZIP from opendata.swiss (not on STAC API).
# Contains 112 TXT files (tab-separated, Latin-1 encoding) with monthly/yearly
# station normals for periods 1961-1990 and 1991-2020. Converted to Parquet.
CLIMATE_NORMALS_ZIP_URL = "https://data.geo.admin.ch/ch.meteoschweiz.klima/normwerte/normwerte.zip"


# Time-slice tokens that appear as the trailing filename segment of standard
# CSV assets (ogd-{key}_{station}_{granularity}_{timeslice}.csv), each with what
# it covers. The MCP guide is rendered from these.
TIME_SLICE_LABELS: dict[str, str] = {
    "now": "last ~24 hours, updated every 10 minutes — t and h only",
    "recent": "this calendar year through yesterday, updated daily",
    "historical": "start of measurements through Dec 31 of last year",
}

TIME_SLICES = frozenset(TIME_SLICE_LABELS)

# The slices upstream rebuilds in place. One that is no longer listed is outdated, and is
# removed from Bronze. "historical" is a record and is kept.
ROLLING_TIME_SLICES = frozenset({"now", "recent"})

DEFAULT_TIME_SLICE = "recent"
"""What a caller who names no time slice gets."""

# Every granularity: the ``_t``/``_h``/``_d``/``_m``/``_y`` described at the top of this module.
# Which of them a dataset has is ``COLLECTION_META[...]["frequencies"]``.
GRANULARITY_LABELS: dict[str, str] = {
    "t": "10-minute, near real-time",
    "h": "hourly",
    "d": "daily",
    "m": "monthly",
    "y": "yearly",
}

GRANULARITIES = frozenset(GRANULARITY_LABELS)

# MeteoSwiss's own A–E classification. foehn reports and filters on it, but never routes on it.
# Category B is not released yet, so it has no row.
CATEGORY_LABELS: dict[str, str] = {
    "A": "Ground-based measurements",
    "C": "Climate data",
    "D": "Radar data",
    "E": "Forecast data",
}

CATEGORIES = frozenset(CATEGORY_LABELS)


def options(labels: dict[str, str]) -> str:
    """One of the label tables as inline prose: ``"t" (10-minute, near real-time), …``.

    For a docstring's Args block. The MCP guide renders the same tables as bullets.
    """
    return ", ".join(f'"{token}" ({label})' for token, label in labels.items())


# What a radar composite's filename may end in. Shared by the download, the reader and the
# Delta index, which have to accept the same files.
RADAR_SUFFIXES = (".h5", ".hdf5")

# MeteoSwiss splits the high-frequency historical series by decade:
# ``ogd-smn_ber_t_historical_2000-2009.csv``. Only a decade range may follow the slice.
_DECADE_RANGE_RE = re.compile(r"^\d{4}-\d{4}$")


def time_slice_from_filename(filename: str) -> str | None:
    """Return the time slice of a standard CSV asset, or None if it has none.

    Read from the last ``_``-separated segment (``ogd-smn_ber_d_recent.csv`` → ``"recent"``),
    not from anywhere in the name, where ``"now"`` could turn up by chance. The ``t`` and ``h``
    historical series are split by decade, which puts it one segment further back
    (``..._historical_2000-2009.csv``).
    """
    stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    parts = stem.rsplit("_", 2)
    last = parts[-1]
    if last in TIME_SLICES:
        return last
    if len(parts) >= 2 and _DECADE_RANGE_RE.match(last) and parts[-2] in TIME_SLICES:
        return parts[-2]
    return None


def granularity_from_filename(filename: str) -> str | None:
    """Return the granularity segment of a standard CSV asset, or None.

    Standard assets are ``ogd-{key}_{station}_{granularity}[_{timeslice}].csv``,
    so the granularity is the third underscore-separated segment
    (``ogd-smn_ber_d_recent.csv`` -> ``"d"``). Returns None for the kinds whose
    filenames do not carry one, rather than guessing at whatever sits in that
    position.
    """
    stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    parts = stem.split("_")
    return parts[2] if len(parts) > 2 else None


# Forecast CSV assets are named ``vnut12.lssw.<YYYYMMDDHHMM>.<param>.csv``, where
# the middle field is the model run time — i.e. when the forecast was issued. Note
# this is NOT the "reference timestamp" of MeteoSwiss's docs, which is the ``Date``
# column inside the file (the end of each forecast step's aggregation interval).
_FORECAST_RUN_RE = re.compile(r"^vnut\d+\.lssw\.(\d{12})\.(.+)\.csv$")

# GRIB2 forecast and analysis files carry the run the same way, after the model
# name and before the lead time in hours:
# ``icon-ch1-eps-<YYYYMMDDHHMM>-<lead>-<param>-<member>.grib2``.
_GRIB2_RUN_RE = re.compile(r"^[a-z][a-z0-9-]*?-(\d{12})-\d+-[^/]+\.grib2?$")


def forecast_run_from_filename(filename: str) -> str | None:
    """Return the run timestamp of a forecast CSV or GRIB2 asset, or None if unrecognised.

    e.g. ``vnut12.lssw.202607210600.dkl010h0.csv`` and
    ``icon-ch1-eps-202607210600-0-t_2m-ctrl.grib2`` → ``"202607210600"``. The
    zero-padded ``YYYYMMDDHHMM`` form sorts lexicographically, so callers can
    pick the newest run by ``max()`` without parsing it into a datetime.
    """
    name = filename.rsplit("/", 1)[-1]
    match = _FORECAST_RUN_RE.match(name) or _GRIB2_RUN_RE.match(name)
    return match.group(1) if match else None


def newest_complete_run(runs: Iterable[str | None]) -> str | None:
    """The newest **Forecast run** that is fully published, from one run per file.

    A run is published file by file, so the newest one is often incomplete. Runs also differ in
    size on purpose: the 03 UTC ICON-CH1 run reaches 45 h, the others 33 h. So complete means
    at least the size that most listed runs share, and the larger size on a tie. If upstream
    drops a file for good, the smaller runs count as complete once they are the majority.
    """
    sizes = Counter(run for run in runs if run is not None)
    if not sizes:
        return None
    frequency = Counter(sizes.values())
    typical = max(frequency, key=lambda size: (frequency[size], size))
    return max(run for run, size in sizes.items() if size >= typical)


def forecast_parameter_from_filename(filename: str) -> str | None:
    """Return the parameter a forecast CSV asset holds, or None if unrecognised.

    e.g. ``vnut12.lssw.202607210600.dkl010h0.csv`` → ``"dkl010h0"``. Each file of a
    run is that one parameter for every point, so this is also the column it adds.
    """
    match = _FORECAST_RUN_RE.match(filename.rsplit("/", 1)[-1])
    return match.group(2) if match else None
