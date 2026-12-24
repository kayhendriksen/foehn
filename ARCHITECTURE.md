# Architecture

How foehn's modules work, and why they are split the way they are. Words in
**bold** are defined in [`GLOSSARY.md`](GLOSSARY.md). The table of layers is in
[`CONTRIBUTING.md`](CONTRIBUTING.md#architecture), and `tests/test_layering.py`
enforces it.

## How each part works

### Dataset catalogue

Public catalogue rows and the legacy `COLLECTIONS`, `COLLECTION_META` and
`KIND_OF` mappings are derived views; none is another source of facts.

### Direct ZIP

The only kind with a download path and a convert path but neither a **Reader** nor
a **Grid reader**. What a normals DataFrame should look like is an open question
rather than a missing adapter.

### Workspace

Resolved once, by one rule: the caller's `data_dir`, else `$FOEHN_DATA_DIR`, else
`./data/meteoswiss`. The public functions still take `data_dir=`; everything
inside foehn takes the **Workspace**, so no module derives one path from another.

### Bronze

Raw files live at `<workspace>/bronze/<dataset>/`. A clean download of a CSV kind
prunes it with the kind's **Pruner**: rolling-slice files the listing no longer
holds, and **Forecast runs** older than the one just selected. Grid kinds are
never pruned: their Bronze is the `open_dataset` cache, and radar's is an archive
upstream does not keep.

Successful station refreshes also record their full filename listing in
`.foehn-rolling-listing.json`, and when each dropped file first went missing. The
`retention` module uses that evidence to retire **Rolling groups** in Parquet and
Delta once they have stayed unlisted for seven days, so one incomplete listing
cannot retire an output. Nor can missing local files alone; historical and
unsliced groups are kept.

The `bronze` module is for code that only reads, converts or removes these files.
Its `hold` is the lock a refresh and a reader share, and it puts back a ZIP
**Dataset** whose publication was killed half-way. It imports no transfer code.

The `refresh` module is for code that replaces them, and sits above **Transfer**. It
owns the order that keeps a **Refresh** safe: lock, list, read what is pending,
decide what to skip, record what is about to be replaced, transfer, release what
succeeded, prune. `downloads` only says which files of a listing each **Dataset
kind** wants. The file type decides how a file is known to be current: the ETag for a
CSV, the listing's `updated` for anything else. The metadata files are part of the
same refresh. A grid read goes through the same order (`refresh_to_read`), but needs
its whole set, so its first failure ends it. When MeteoSwiss cannot be reached it has
one rule, whichever request failed: complete local files are used with a warning, and
**Pending files** never are. The ICON coordinates file follows it too. A ZIP
**Dataset** (`refresh_archive`) replaces its whole directory at once, so only a forced
refresh of one leaves anything pending.

Only these two modules touch the record of **Pending files**: `refresh` writes it, and
`bronze` reads it to leave an unfinished **Forecast run** out of a conversion. The
marker, `.foehn-incoherent.json`, and the lock beside each directory keep the names
and format of 0.5.x, which may share a **Workspace**.

### Fetcher

The module that owns every HTTP call foehn makes to MeteoSwiss. Retry policy,
per-thread sessions, URL validation and pagination live behind it.

### Transfer

The module that owns the worker pool, destination de-duplication, per-asset
failure isolation, ETag bookkeeping, atomic writes and the counts in a **Download
result**. Every download path goes through it.

### MeteoSwiss CSV

What foehn needs to read these files back: the UTF-8/Windows-1252 fallback, the
semicolon separator, the dtypes named in a **Collection**'s `_meta_parameters.csv`, the
`KEY;VALUE` preamble, and the filename rules that carry station, **Granularity**,
**Time slice** and **Forecast run**. The timestamp of a **Standard CSV** is declared
rather than guessed, so it has one type in every file. The module sits below every
pipeline that reads them — the load path, the convert stage and the Databricks ingest
script alike.

### Table groups

`tablegroups` turns a **Table group**'s files into its table: it reads and combines
them, and gives each column one type in the whole group, the declared one or Float64
where any file holds decimals. The caller passes the function that writes the table,
because polars finds such a decimal only while the rows are being written. The module
then calls that function again from the start with the wider type, so a write has to
replace what an earlier call left. The table comes in one or more parts with the same
columns and types. A group with unreadable files names all of them and writes nothing.

What a destination needs beyond the table stays with it: for Parquet, the skip rule,
the footer, **Staging** and removing what is **Retired**; for Delta, the chunks, their
staging table and the column comments. A chunk of whole numbers and a later one with
decimals get the same type, since Delta would store the decimals cut off. A column that
is not declared and is blank in a whole file still becomes text.

### Staging

A failed replacement preserves the old complete target rather than leaving a
truncated file or partial archive/Zarr directory that a skip rule could read as
"already done". One rule, under the **Fetcher**, **Transfer**, convert stage, grid
writer and **Run state** alike. In-flight builds use unique sibling paths in a
reaped namespace; directory publication serializes only its short final exchange,
so processes sharing a **Workspace** never share partial output. Zarr append mode
is the deliberate exception: it writes in place to stay O(delta), so it does not
promise rollback of an interrupted append.

### Metadata tables

The schema declares source and published names, Python type, nullability and
model-facing description; upstream additions are ignored. Not a **Dataset kind**
thing: nothing about it varies by kind, so it is reached directly rather than
through a registry row.

### Run state

The ETag store keyed by asset href, and the last-run cursor the CLI advances only
after a fully clean run. Both reads are total — a corrupt file is treated as
absent, because a lost cursor costs one redundant download and a raised exception
costs the run. Short read/merge/write transitions are locked across processes;
network work is not. The cursor records the run's pre-listing watermark so a
concurrent upstream item cannot fall into the gap between listing and commit.

Explicitly forced repairs also use the dataset's pending-file marker, so a failed
replacement cannot be hidden by an older successful cursor. **Pending files**
bypass freshness checks until they have actually been repaired. A CSV's ETag is
saved before the file is released, so a released file always has one to vouch for it.

A refresh of a grid set records the files it will replace in the same marker, and
releases each one as it finishes, saved every few seconds for a process that is
killed. So a refresh that stops costs only the files it had not reached. That needs
the listing to state when a file was updated, which is how the next run tells a
finished file from a later **Generation**. Without that date, one failure keeps
every replaced file pending. A set with a pending file is refused offline, whether
that file is an old copy or never arrived.

### Readers

One per tabular kind, selected from the registry exactly as its download and
convert paths are. Owns what its frame looks like as well as how it is fetched:
which columns an explicit `columns=` always keeps, and what `sort=` orders by.
Hands back a finished frame, so nothing above the registry filters it further.

### Grid readers

One per grid kind, selected from the registry exactly as a **Reader** is. Carries
what its kind needs opened and owns the sequence from requirement validation
through an injected fresh-file acquisition Adapter, single/cube selection and Zarr
writing. Replacement stores are staged; append stores are updated in place. Where
the kind has one, it also carries how matched files are stacked into a **Cube**.

### Read snapshots

xarray closes the files it uses least and reopens them by path, so a Dataset opened
before a **Refresh** could go on to read the files that replaced its own. `snapshots`
gives each grid read a **Read snapshot** instead: hard links in a directory beside the
files, or copies where the filesystem has no hard links. Reads of the same files share
one. A hard link keeps the file's inode number, so the number is enough to tell that a
file is the same. A copy does not, and the next file can get that number, so for copies
the size and dates have to match too.

`take` makes a snapshot under the lock a refresh uses. It is kept until the process
exits, because a Dataset derived from another shares its files, and nothing says when
the last one is done. A caller that closes everything it opened wraps the read in
`transient`, which removes the snapshot at the end of the block; `describe_grid` in the
MCP server and `to_zarr` do. A process that was killed leaves its snapshots behind.
Later reads remove those once they are a day old and nobody holds the lock of the
process that made them. A forked child starts without any: its parent's snapshots are
not its to remove, and what it takes is its own. A **Cube** takes no snapshot: it holds the refresh lock until
it is written.

### Zarr store

`zarrstore` owns every **Zarr store** on disk: what counts as one, what may join it,
staging, units and time order. It is written in two ways. `write` takes a whole
Dataset, and extends a store only with later timesteps. `growing` takes a **Cube** one
timestep at a time, corrects one the cube already holds, and rewrites the store in time
order when one came late. A caller sees neither the stage nor the dimension appended
along, because passing that dimension used to skip every check.

Both share one rule for the same grid: numeric axes within a hundredth of a cell are
one, and the store keeps its own, so appends cannot make it drift. Time, labels, lead
times and coordinates that are not axes have to be equal.

A growing cube carries a record for its caller, in the store's `foehn_*` attributes.
xarray replaces the attributes on every append, so the record goes along with each one,
and is saved again when the block ends, also on an error or Ctrl-C. What it means is
the caller's: for radar, which file and **Revision** each timestep came from.

`check_target` refuses a wrong mode or a folder that is not a store, for a caller to
ask before a download. Both ways of writing ask again.

### Filters

The public `load()` keywords are packed into one of these at the seam, so nothing
below restates the arguments. Invalid months, ISO dates, date ordering, sort
tokens, negative limits, non-positive worker counts and non-positive byte budgets
fail at every registry entry seam, including for directly constructed **Filters**;
`limit=0` is a valid empty result. `max_bytes` is spent as files arrive, because
the STAC listing states no sizes; the calendar predicates trim rows only after a
file is downloaded, so they bound the result, never the download.

## Rules between modules

- Every network read of a **Collection**, **Item** or **Asset** goes through the **Fetcher**.
- Every **Asset** written to **Bronze** goes through **Transfer**, which calls the **Fetcher**.
- Every path foehn reads or writes comes from a **Workspace**.
- Every module that reads a MeteoSwiss file goes through **MeteoSwiss CSV**; only
  the convert stage depends on the Parquet one.
- Reader, Parquet and Delta paths use the same **MeteoSwiss CSV** normalisation
  for every tabular **Dataset kind**.
- A **Dataset kind** has one download path and one convert path, and at most one
  of a **Reader** (tabular) or a **Grid reader** (gridded) — never both, and
  neither for **Direct ZIP**.

## Why the modules are split this way

Each entry gives the problem, then what resolved it.

### Names and vocabulary

- "Collection" was used for both foehn's short key and the STAC id — including in
  the names `GRIB2_COLLECTIONS`, `NETCDF_COLLECTIONS` and friends, which are keyed
  by **Dataset**. Resolved: the short key is a **Dataset**; the STAC id is a
  **Collection**. Those sets are superseded by **Dataset kind**.
- `GRIB2_COLLECTIONS` contained the two **Radar grid** datasets, whose **Format**
  is HDF5. Resolved: **Radar grid** is its own **Dataset kind**.
- The valid **Granularity** and **Time slice** tokens were listed twice — once in
  `collections`, once again in the MCP layer, which could only agree or drift.
  Resolved: `collections.GRANULARITIES` and `collections.TIME_SLICES` are the
  vocabulary, `load()` enforces it, and the MCP tools restate nothing.
- `climate_normals` was a **Dataset** in the docs and in three callers' special
  cases, but not in the dataset table — so `foehn.list_datasets()` did not show
  it and `foehn.download("climate_normals")` raised "Unknown dataset". Resolved:
  it is a **Direct ZIP** **Dataset** like any other. What "download everything"
  means is now *not gridded* rather than *tabular*, which is what it always meant.
- The **Category** letters and their labels were written out in three modules —
  prose in `collections`, a dict in `cli.cmd_list`, a set in the MCP layer — plus
  a fourth time in the MCP catalogue's field description. Resolved:
  `collections.CATEGORY_LABELS` is the vocabulary and `CATEGORIES` its keys, the
  way `GRANULARITY_LABELS` and `TIME_SLICE_LABELS` already were. Category B is
  MeteoSwiss's and unreleased, so it has no row: a letter in the table is a
  letter something will offer as a filter.
- The default **Time slice** was the token `"recent"`, written at four code sites
  — the `Filters` field, its builder, `registry.download` and the CLI — and again
  as prose in four docstrings. Resolved: `collections.DEFAULT_TIME_SLICE` is the
  fact and every site reads it.
- A **Dataset** was declared independently in `COLLECTIONS`, `COLLECTION_META`
  and `KIND_OF`, with no type connecting a Collection's kind to its valid
  granularities or time slices. Resolved: the immutable **Dataset catalogue** is
  one `DatasetSpec` row per Dataset; those three names are immutable compatibility
  views, and public catalogue rows are detached copies.

### Docs rendered from the tables

- The MCP guide restated `load()`'s filter vocabulary as prose and had drifted:
  it told callers `sort` defaults to `"asc"` when an omitted `sort` does not sort
  at all. Resolved: the granularity and time-slice tokens carry their own labels
  in `collections` and the guide renders them. The worked examples stay prose —
  they are guidance for an LLM, not a vocabulary that can drift.
- Which **Datasets** are loadable was rendered from the registry in the MCP
  guide but hand-typed in `load_data`'s docstring, which had fallen a dataset
  behind — it told an LLM `climate_scenarios_indoor` was not loadable while
  `load()` loaded it. Resolved: a tool docstring is an interface, so it is
  rendered from the same tables the guide uses. Placeholders are `$name`, filled
  by `_renders` under the `@mcp.tool` decorator.
- `load()`'s docstring named the **Granularity** and **Time slice** tokens as
  prose, and so did `load_data`'s and `describe_data`'s — the latter two directly
  under the comment in `mcp_server` saying a tool docstring is rendered from the
  tables, never retyped beside them. The rule had been stated for one front end
  and half-applied there. Resolved: the renderer is `docstrings.renders`, a leaf
  under both front ends; `collections.options` renders a label table as prose;
  and `test_docstrings` asserts every offered token reaches every surface that
  offers it, so the rendering is load-bearing rather than a convention.

### Module boundaries

- The module holding the download adapters was called `client` — the word the
  **Fetcher** entry tells you to avoid — on the one module in the tree that makes
  no HTTP call itself. It also held **Run state** and the ZIP guards, so the load
  path imported a download module to reach one of them. Resolved: `downloads`,
  `state` and `archives`, each named for what it owns.
- `api` — the public surface — held one stage outright rather than delegating:
  the **Metadata tables** were fetched, decoded and renamed inline, so it was the
  one entry point taking no **Fetcher** and reachable only through the
  process-wide default. `to_zarr` likewise chose cube-vs-single itself. Resolved:
  `metadata` owns the tables and their implementation, `registry.write_zarr`
  owns the choice, and `api` states the contract and delegates. It imported nine
  modules against `mcp_server`'s two; it imports seven now, and holds 51
  statements where it held 80.
- "Is this a known **Dataset**?" was answered by a bare `KeyError` below and
  re-worded as a sentence at all six of `api`'s entry points, and `load()` carried
  five more checks the **Dataset kind**'s row already answered. Resolved:
  `collections.collection_id` raises the sentence, and `registry.validate_load`
  refuses a query the row cannot answer.
- The layering guards that could not be asked of the import graph were substring
  matches on the source — `".replace(path)"`, `"separator="`, `".chunk("`. Brittle
  both ways: `"dask"` matched a comment, and `".replace(path)"` would have missed
  `tmp.replace(target)`. Resolved: they read the tree — which names a module
  calls, which constants it passes as a keyword, whether it calls
  `<path>.replace(x)` with the one argument that tells `Path.replace` from
  `str.replace`.
- The three **Metadata table** rename maps and the three MCP output models stated
  the published schema separately; inventory's open-ended `data_till` was typed
  as required text. Resolved: each field has one curated schema declaration,
  the MCP Adapter asserts its models against it at import, and `data_till` is
  nullable while unexpected upstream fields stay unpublished.

### MeteoSwiss CSV

- Upstream's CSV conventions and the Bronze → Parquet stage lived in one module,
  so `transfer` — the download engine — depended on the Parquet converter for one
  byte-level helper, and the gridded read path did too, through it. Five modules
  imported that one and four of them wanted only the conventions. Resolved:
  **MeteoSwiss CSV** is its own module and `convert` has a single consumer.
- The **Standard CSV** kind's scan options were stated in the convert stage
  rather than in **MeteoSwiss CSV**, because the dtype-drift retry is wrapped
  around them. The last kind whose conventions sat above the module that owns
  them. Resolved: `meteocsv` owns the scan, and the retry passes the widened types
  back in. What convert still spells out is the **Direct ZIP** kind's tab-separated
  TXT, whose only reader it is.
- That retry stayed in the convert stage at first, because it has to wrap the write.
  Delta needs one too and grew another: it read every file again with a shorter look
  ahead, so one decimal could turn a different column into text. Resolved:
  `tablegroups` takes the write as a function and wraps the retry around it, for
  Parquet and Delta alike.
- The **Archive CSV** kind's member files were read in two places — `readers`
  for the load path, `convert` for the Parquet stage — each spelling out
  upstream's separator and schema window and then calling the two `meteocsv`
  helpers in the right order. Every other kind already had its eager reader and
  its lazy scanner in **MeteoSwiss CSV**, each owning its own read options.
  Resolved: `indoor_station` answers whether a member is data and whose, and
  `meteocsv` reads one. The load path now spells out no CSV convention at all.
- Each kind then had two readers in **MeteoSwiss CSV**, an eager one for the load
  path and a lazy one for the tables, with their own rules for guessing types and
  their own retry. The same file could fail to load and still convert. Resolved:
  `scan_dataset_csv` reads every kind, from **Bronze** or from memory, and
  `with_wider_types` is the one retry. The load path calls it for each file and a
  **Table group** for its whole write. They do not share more, because the load path
  filters each file as it is read, to keep memory use low.
- The **Standard CSV** reader branched internally on `FORECAST_CSV`, reaching a
  latest-run recipe that its own kind did not use. Resolved: **Forecast CSV** has
  its own Reader; shared CSV mechanics remain private helpers rather than a kind
  branch inside another Adapter.
- The Databricks entry point parsed Dataset kinds directly with Polars, outside
  the **MeteoSwiss CSV** implementation used by Readers and Parquet. Resolved:
  Delta imports the shared eager/lazy readers for Standard, Preamble, Forecast,
  Archive and Direct ZIP inputs; a layering test rejects new direct Polars CSV
  calls in the script.

### Grids

- Which **Dataset kinds** are gridded was stated twice — as `collections.GRID_KINDS`
  beside the kind enum, and again as the keys of the grid path's own reader table.
  Resolved: a kind is gridded iff its registry row carries a **Grid reader**;
  `GRID_KINDS` and `is_grid` are gone.
- The gridded read path was one 800-line module: the STAC listing and fetch that
  puts a match's files in **Bronze**, upstream's ODIM and ICON file conventions,
  and the **Grid readers** themselves. So the code that parses a radar composite
  imported the download engine, and the ICON coordinate cache — the one piece of
  process state in the path — was a private global the test suite reached into
  by name. Resolved: `gridfiles` fetches (what **Transfer** is to the download
  paths), `odim` and `icon` carry upstream's conventions (what **MeteoSwiss
  CSV** is to the tabular path), and `grids` is the **Grid readers**. The same
  four-way split the tabular path already had. The registry injects `gridfiles`
  as the acquisition Adapter, so the Grid reader owns sequencing without
  depending on the download engine again.
- `registry.write_zarr` routed to the right writer and then performed the write
  itself: move the non-CF time units aside, check for dask, rechunk, call
  `grids.write_zarr`. So the routing table knew the recipe, three names existed
  in `grids`' interface only so it could sequence them, and `cube_grib2` stated
  half the same recipe a second time inside `grids` on its own way out.
  Resolved: the writer takes `rechunk=` and owns every step; `sanitize`
  and the dask check are private to it, and the registry picks the method.
- The registry selected a **Grid reader** but still sequenced its acquisition,
  cube decision and Zarr recipe. Resolved: the registry only routes and injects
  acquisition; the Grid reader owns the orchestration, stages replacement stores
  once and performs O(delta) appends in place.
- What may join a store was decided twice in `grids`, once for whole Datasets and once
  for radar cubes, and passing `append_dim=` skipped the first without saying so.
  Cube builders also had to know that the path they were given might be a stage.
  Resolved: `zarrstore` owns stores, and `grids` says what it wants written.
- The state behind **Read snapshots**, shared by the whole process, sat among the
  **Grid readers**, and its tests reached it through six private names. Taking one was
  safe only under a lock that nothing asked for. Resolved: `snapshots` has two calls,
  and takes the lock itself.

### Workspace, staging and run state

- The default data directory was written at seven call sites and only the CLI
  read `$FOEHN_DATA_DIR`, so the same environment sent `foehn download` and
  `foehn.download()` to different places; the ETag store was placed at whatever
  `output_dir.parent` a caller passed. Resolved: **Workspace** owns the layout
  and the resolution rule.
- The Zarr store's name — `<dataset>` unfiltered, `<dataset>__<match>` otherwise —
  was derived in `api` and handed to `Workspace.zarr()` as a finished string, so
  that method documented the encoding as its caller's job. The one path foehn
  spelled out above the seam. Resolved: `Workspace.zarr(dataset, match,
  variables)` takes the facts the name is made of, and the **Workspace** owns
  this rule like every other one about the layout.
- **Staging** was stated four times — the **Fetcher**'s stream, **Transfer**'s
  byte writer, the convert stage's Parquet writer and **Run state** — with three
  suffixes and three docstrings reasoning their way to the same rule. **Run
  state** reached into **Transfer**, the download engine, for a filesystem
  primitive that was never the download path's to own. Resolved: `atomicwrite`
  sits on the cross-platform `_locking` leaf and `test_layering` fails a module
  that hand-rolls the move itself. Unpublished files and directories are always
  private; new published materialisations honour the process umask, exactly as
  the `open()`/`mkdir()` they replaced did, and replacements preserve the target
  mode. Forcing 0644/0755 instead published data a caller had asked, through
  their umask, to keep to themselves — the **Run state** and ETag store, which
  carry full asset URLs, go through this same path. The previous generation of a
  directory is parked under foehn's own prefix rather than `<target>.previous`,
  a name a user can hold and publication is free to delete. Stale namespaced
  stages are reaped once per directory per process: the scan is over the whole
  parent, so doing it per write made a bulk download quadratic in the files
  landing beside each other.
- Archive expansion and Zarr cubes wrote their final directories incrementally,
  so a failed refresh could destroy or expose a partial previous materialisation.
  Existence-only grid checks also made restated upstream assets permanent.
  Resolved: replacement directory **Staging** publishes only complete
  materialisations, append mode updates Zarr in place without copying the whole
  store, and STAC `updated` metadata decides freshness with existing local data
  as the offline fallback. Two things the fallback and the append each have to
  know: a refresh that failed *after* replacing some files leaves a set that
  mixes generations, so it is refused rather than warned about — presence is not
  coherence — and an append's listing is cumulative, so timesteps already in the
  store are skipped instead of written twice.
- The order that keeps a refresh safe was performed by hand in four places, and they
  had drifted apart: one failed file cost a whole grid run, a killed repair of the
  metadata files was forgotten, and a conversion skipped a ZIP **Dataset** whose
  publication was killed. Resolved: `refresh` owns the order and `bronze` the lock.
  `coherence`, which held the steps but not their order, is gone.
- **Run state** loaded once and overwrote once, so concurrent foehn processes
  could lose each other's ETags, and the last-run cursor used completion time,
  leaving a listing-to-commit gap. Resolved: locked short transitions merge each
  run's diff, and a pre-listing watermark is committed only after a clean run.
