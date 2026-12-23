# foehn

A Python toolkit for MeteoSwiss Open Government Data: it downloads what MeteoSwiss
publishes, and hands it back as Polars DataFrames, Parquet, xarray Datasets or Zarr.
This is the language foehn uses for MeteoSwiss's concepts and for its own. How the
modules work, and why they are split the way they are, is in
[`ARCHITECTURE.md`](ARCHITECTURE.md).

## Language

### Datasets

**Dataset**:
foehn's short key for one body of MeteoSwiss data — `smn`, `radar_precip`,
`climate_scenarios`. The unit every public function takes.
_Avoid_: collection (that is the STAC id), source, feed, product

**Dataset catalogue**:
The immutable descriptive declaration of every **Dataset** and its **Collection**,
**Dataset kind**, **Category**, **Format**, known granularities and known time
slices. Known granularities and slices inform discovery but do not veto an
upstream **Asset**: MeteoSwiss can publish a new one before foehn's catalogue is
updated.
_Avoid_: collection table, registry (the registry carries executable adapters)

**Collection**:
The upstream identifier a **Dataset** maps to, e.g. `ch.meteoschweiz.ogd-smn`.
A STAC collection id for every **Dataset kind** but **Direct ZIP**, which has no
STAC collection and whose identifier is the geo.admin path its ZIP lives under.
One **Dataset** is exactly one **Collection**.
_Avoid_: dataset, endpoint

**Dataset kind**:
Which pipeline handles a **Dataset** — its download path, convert path and load
path. Eight values, listed below. Internal to foehn, and deliberately distinct
from **Format**.
_Avoid_: type, format, category, class

**Format**:
The wire format of a **Dataset**'s files — `CSV`, `NetCDF`, `GRIB2`, `HDF5`.
Public: it appears in `list_datasets()` and tells a caller whether they need the
`foehn[grids]` extra. Several **Dataset kinds** can share one **Format**.
_Avoid_: kind, type

**Category**:
MeteoSwiss's own A–E classification of its data (A ground-based, C climate,
D radar, E forecast). Public, and theirs — foehn reports it but never routes on it.
_Avoid_: kind, group, class

### The eight dataset kinds

**Standard CSV** (10 datasets):
Per-station CSV assets split by **Time slice** and **Granularity**. The main path:
`smn`, `nbcn`, `pollen`, and the rest of category A plus C1/C2.

**Preamble CSV** (`climate_scenarios`):
CSV carrying a `KEY;VALUE` metadata preamble before the real `DATE;<model>;…`
header, on nominal 30-year dates rather than calendar dates.

**Archive CSV** (`climate_scenarios_indoor`):
A single ZIP of per-station CSVs rather than per-station STAC assets.
_Avoid_: zip CSV — the archive-ness is what routes, not the compression.

**Forecast CSV** (`forecast_local`):
Point-forecast CSVs named by **Forecast run**, with no **Time slice** and no
`reference_timestamp` column of their own.

**NetCDF grid** (5 datasets):
Static gridded climate analyses, normals and scenarios. Combines across files.

**GRIB2 grid** (3 datasets):
ICON-CH1/CH2 forecasts and KENDA analysis, on an unstructured `values` grid. One
variable at one time per file: a control file holds one member, a perturbed file
all the others.

**Radar grid** (`radar_precip`, `radar_hail`):
ODIM-H5 Cartesian composites, one per timestep.
_Avoid_: HDF5 grid, GRIB2 collection — lumping radar with GRIB2 was the original
routing mistake.

**Direct ZIP** (`climate_normals`):
A ZIP fetched from a fixed URL rather than listed on the STAC API. Its TXT files
are a wide per-parameter table keyed by station *name*, with twelve month columns
and no timestamp. The only kind with neither a **Reader** nor a **Grid reader**.
_Avoid_: normals kind (the kind is the shipping shape, not the subject matter)

### Assets

**Item**:
One STAC entry inside a **Collection**. What an item *is* varies by **Dataset
kind**: a station for **Standard CSV**, a whole day of runs for **Forecast CSV**.

**Asset**:
One downloadable file, hanging off an **Item** or off the **Collection** itself.
Collection-level assets carry metadata (parameters, stations, inventory);
item-level assets carry the data.

**Time slice**:
Which span of a series an **Asset** holds: `historical` (start of record to the
end of last year), `recent` (this year to yesterday), `now` (last ~24h). Some
**Datasets** have none.
_Avoid_: data type, period, range

**Granularity**:
The aggregation interval of an **Asset**: `t` (10-minute), `h`, `d`, `m`, `y`.
MeteoSwiss's word, and foehn's. The public parameter is spelled `frequency` for
backwards compatibility; prefer granularity everywhere else.
_Avoid_: resolution, interval

**Table group**:
All the **Bronze** files of a tabular **Dataset** that become one table: those of
one **Granularity** and **Time slice**, the newest complete **Forecast run**, or,
for a **Dataset** with neither, every data file. Each column has one type across the
whole group.
_Avoid_: conversion group, batch, chunk (a chunk is a part of one)

**Rolling group**:
A **Table group** of `recent` or `now` files.

**Forecast run**:
The `YYYYMMDDHHMM` issue time embedded in a forecast **Asset**'s filename — when
the forecast was made. Sorts lexicographically, so the newest run is `max()`.
A run is published file by file, so "the latest run" means the newest *complete*
one: the newest run with at least as many files as most listed runs have.
_Avoid_: reference timestamp, forecast time

**Reference timestamp**:
The timestamp of a measurement or of a forecast step's interval, inside the file.
Not the **Forecast run**.

**Revision**:
One published state of the same data. MeteoSwiss restates an **Asset** under its
old name, or a radar timestep under a better quality code.
_Avoid_: version, edition, correction

**Radar product**:
What one radar file measures: the letters its name starts with and, where it has
one, the accumulation period in minutes, e.g. `cpc` over 60 minutes. A **Dataset**
can hold several.
_Avoid_: product (unqualified), series

### Storage and transport

**Workspace**:
One data directory and every path foehn derives from it — **Bronze**, Parquet,
Zarr and the **Run state**.
_Avoid_: data dir (that is the argument, not the concept), root, storage

**Bronze**:
The local cache of raw downloaded files, one directory per **Dataset**. What
`download()` writes and what the grid readers read from.
_Avoid_: raw, landing (the Databricks ingest script's word for the same place)

**Refresh**:
Bringing a **Dataset**'s **Bronze** files up to MeteoSwiss's current listing. It
either finishes or leaves **Pending files**.
_Avoid_: sync, update

**Pruner**:
The rule that says which files in a CSV **Dataset kind**'s **Bronze** are superseded.
A clean **Refresh** removes those. Grid kinds have none.

**Generation**:
The state one finished refresh leaves a set of **Bronze** files in. A set at one
generation is coherent; a refresh that stops part-way leaves it mixing two. Files
at one generation can hold **Revisions** of different dates.
_Avoid_: version

**Pending file**:
A **Bronze** file recorded as needing another download before it can be trusted,
because the last attempt did not finish.

**Read snapshot**:
The set of files one read uses, which a later **Refresh** cannot change.
_Avoid_: copy, cache

**Retired**:
Said of a **Rolling group** whose table foehn has removed or emptied, because
MeteoSwiss stopped listing all its files at least seven days ago.
_Avoid_: withdrawn (MeteoSwiss withdraws a file; foehn retires a table)

**Fetcher**:
What makes every HTTP call foehn sends to MeteoSwiss: STAC listing and metadata,
and file downloads. One call.
_Avoid_: client, session, transport

**Transfer**:
What turns a set of **Assets** into files and counts them in a **Download
result**. Many calls, where the **Fetcher** is one.
_Avoid_: downloader, batch, pool

**Download result**:
What a download reports: `total_assets`, `downloaded`, `skipped`, `failed` and
the new filenames. The first is every **Asset** the call was given, and the
other three sum to it.

**MeteoSwiss CSV**:
How MeteoSwiss writes a CSV: its encoding, separator, preamble, column types and
filename rules. Upstream's conventions, not foehn's.
_Avoid_: parsing, format (a **Format** is a value; this is the rules for one)

**Staging**:
Writing a complete replacement file or directory beside its target, verifying it,
then moving it onto the target. A failed replacement preserves the old complete
target.
_Avoid_: atomic (it is not atomic on every filesystem; the move is what matters)

**Metadata table**:
One collection-level **Asset** — parameters, stations, inventory — and the
fixed curated columns foehn publishes from it. The suffix is MeteoSwiss's, the
published schema is foehn's.
_Avoid_: metadata (unqualified — the convert stage means dtypes by it)

**Run state**:
What foehn remembers between runs, in the **Workspace**: the ETag of each
downloaded **Asset**, and a last-run cursor that advances only after a fully
clean run.
_Avoid_: cache (the **Fetcher**'s listing memo is a cache; this is not)

**Reader**:
How one tabular **Dataset kind** becomes a Polars DataFrame.
_Avoid_: loader, parser (parsing is one step inside a reader)

**Grid reader**:
How one gridded **Dataset kind** becomes an xarray Dataset. A **Dataset kind** has
a **Reader** or a **Grid reader**, never both.
_Avoid_: engine, backend (those are xarray's, and one grid reader uses no xarray
engine at all), format reader

**Zarr store**:
One Zarr directory foehn writes, holding a **Cube** or a single Dataset. It is
replaced whole, or extended in place.
_Avoid_: store (unqualified — the **Run state** keeps an ETag store), output

**Cube**:
Radar or GRIB2 files stacked along the axes they differ in — time, lead time or
member — and written as one **Zarr store**. A radar cube holds one **Radar product**,
and can start with one timestep and grow. NetCDF files combine when they are read,
so they never form a **Cube**.
_Avoid_: stack (that is the verb: files are stacked into a **Cube**), cubing, data
cube

**Filters**:
One load query, normalised: stations and granularities lowercased, scalars
widened to tuples, an empty list read as "no filter".
_Avoid_: query, params, options

## Relationships

- A **Dataset** maps to exactly one **Collection** and has exactly one **Dataset kind**.
- A **Dataset kind** determines a **Format**; a **Format** does not determine a **Dataset kind**.
- A **Collection** holds many **Items**; an **Item** holds many **Assets**.
- A **Standard CSV** **Asset** is identified by its station, **Granularity** and **Time slice**.
- A **Forecast CSV** **Asset** is identified by its **Forecast run**.

## Flagged ambiguities

- "Coherent" was used both for files at one **Generation** and for files that can be
  combined into one Dataset. Resolved: it means one **Generation**; the others are
  files that combine.
- "Collection" was used for both foehn's short key and the STAC id. Resolved: the
  short key is a **Dataset**; the STAC id is a **Collection**.
- "Frequency" and "granularity" both refer to the aggregation interval. Resolved:
  the concept is **Granularity**; `frequency` survives only as a public parameter name.
