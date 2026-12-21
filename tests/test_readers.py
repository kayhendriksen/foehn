"""Tests at :mod:`foehn.readers`' interface.

The three read paths themselves are covered through ``foehn.load`` in
``test_api``, which is where callers meet them. These cover the query object the
readers take — the normalisation that used to be written out once per reader.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest
from conftest import CLIMATE_SCENARIOS_CSV, make_zip

import foehn
from foehn.collections import COLLECTIONS
from foehn.fetch import DEFAULT_WORKERS
from foehn.readers import Filters, apply_time_filters, read_archive, read_preamble, read_standard
from tests.fakes import InMemoryFetcher, stac_collection, stac_item

# --- Normalisation ---


def test_station_and_frequency_are_lowercased_sets():
    filters = Filters.build(station=["BER", "Zur"], frequency="D")
    assert filters.stations == frozenset({"ber", "zur"})
    assert filters.granularities == frozenset({"d"})


def test_a_single_string_becomes_a_one_element_set():
    assert Filters.build(station="BER").stations == frozenset({"ber"})


def test_a_padded_station_code_still_names_its_station():
    """MeteoSwiss pads some codes in its station tables, so ``stations()`` returns "NABZUE "."""
    assert Filters.build(station=["NABZUE ", "BER"]).stations == frozenset({"nabzue", "ber"})


def test_a_single_column_name_is_one_column():
    """It was read letter by letter, and refused as eight unknown columns."""
    assert Filters.build(columns="tre200d0").columns == ("tre200d0",)
    assert Filters.build(columns=["a", "b"]).columns == ("a", "b")
    assert Filters.build(columns=[]).columns is None
    assert Filters.build(columns="").columns is None


def test_empty_list_means_no_filter_not_match_nothing():
    """All three readers now agree; the archive and preamble ones used to error."""
    filters = Filters.build(station=[], frequency=[])
    assert filters.stations is None
    assert filters.granularities is None


def test_time_slice_defaults_to_recent():
    assert Filters.build().time_slices == ("recent",)
    assert Filters.build(time_slice="now").time_slices == ("now",)
    assert Filters.build(time_slice=["historical", "recent"]).time_slices == ("historical", "recent")


def test_scalar_year_and_month_become_tuples():
    filters = Filters.build(year=2025, month=[6, 7])
    assert filters.year == (2025,)
    assert filters.month == (6, 7)


def test_workers_defaults_to_the_shared_concurrency():
    assert Filters.build().workers == DEFAULT_WORKERS


def test_has_calendar_filter_reports_any_of_the_four():
    assert not Filters.build().has_calendar_filter
    assert Filters.build(year=2025).has_calendar_filter
    assert Filters.build(month=7).has_calendar_filter
    assert Filters.build(date_from="2025-01-01").has_calendar_filter
    assert Filters.build(date_to="2025-01-01").has_calendar_filter


def test_filters_are_hashable_and_frozen():
    """A query is a value: readers can hold one without copying it defensively."""
    assert hash(Filters.build(station="BER", year=[2025, 2026])) is not None


@pytest.mark.parametrize("month", [0, 13, [1, 12, 99]])
def test_month_must_be_in_calendar_range(month):
    with pytest.raises(ValueError, match="Invalid month"):
        Filters.build(month=month)


@pytest.mark.parametrize("value", ["sideways", "ASC"])
def test_sort_is_validated_at_the_filters_interface(value):
    with pytest.raises(ValueError, match="Invalid sort"):
        Filters.build(sort=value)


def test_zero_limit_is_intentional_but_negative_is_invalid():
    assert Filters.build(limit=0).limit == 0
    with pytest.raises(ValueError, match="zero or greater"):
        Filters.build(limit=-1)


def test_workers_must_be_positive():
    with pytest.raises(ValueError, match="greater than zero"):
        Filters.build(workers=0)


def test_the_byte_budget_is_off_unless_asked_for():
    assert Filters.build().max_bytes is None
    assert Filters.build(max_bytes=1024).max_bytes == 1024


@pytest.mark.parametrize("value", [0, -1])
def test_a_byte_budget_must_be_positive(value):
    with pytest.raises(ValueError, match="max_bytes"):
        Filters.build(max_bytes=value)


@pytest.mark.parametrize("label", ["date_from", "date_to"])
def test_date_bounds_must_be_iso(label):
    with pytest.raises(ValueError, match=label):
        Filters.build(**{label: "not-a-date"})


def test_date_bounds_must_not_be_reversed():
    with pytest.raises(ValueError, match="date_from"):
        Filters.build(date_from="2025-02-01", date_to="2025-01-01")


def test_timezone_bounds_are_normalized_before_polars_compares_them():
    filters = Filters.build(date_from="2025-01-01T00:00:00+01:00")

    assert filters.date_from == datetime(2024, 12, 31, 23)
    assert apply_time_filters(_frame(["2024-12-31 22:00", "2024-12-31 23:00"]), filters).height == 1


# --- The shared time predicates ---


def _frame(timestamps: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"reference_timestamp": timestamps}).with_columns(
        pl.col("reference_timestamp").str.to_datetime()
    )


def test_no_filters_is_identity():
    df = _frame(["2025-06-01 00:00", "2025-07-01 00:00"])
    assert len(apply_time_filters(df, Filters.build())) == 2


def test_year_and_month_combine():
    df = _frame(["2025-06-01 00:00", "2025-07-01 00:00", "2026-07-01 00:00"])
    out = apply_time_filters(df, Filters.build(year=2025, month=7))
    assert len(out) == 1


@pytest.mark.parametrize("day", ["2025-08-31", "20250831", "2025-W35-7", "2025W357"])
def test_every_spelling_of_a_day_covers_the_whole_day(day):
    """Only the dashed form did; the others stopped at that day's midnight."""
    df = _frame(["2025-08-30 23:50", "2025-08-31 00:00", "2025-08-31 23:50", "2025-09-01 00:00"])

    assert len(apply_time_filters(df, Filters.build(date_to=day))) == 3
    assert len(apply_time_filters(df, Filters.build(date_from=day, date_to=day))) == 2


# --- What a reader refuses ---


def _fetcher(items, *, body=b""):
    fake = InMemoryFetcher()
    fake.any_items = items
    fake.default_body = body
    return fake


def test_preamble_reader_narrows_items_to_the_requested_stations():
    """The station filter runs at the item level, so an unmatched station is never fetched."""
    fake = _fetcher(
        [
            stac_item("ABE", "https://data.geo.admin.ch/x/CH2025_ABE_pr_GWL1.5.csv"),
            stac_item("BER", "https://data.geo.admin.ch/x/CH2025_BER_pr_GWL1.5.csv"),
        ],
        body=CLIMATE_SCENARIOS_CSV.encode(),
    )

    df = read_preamble("climate_scenarios", Filters.build(station="abe"), fetcher=fake)

    assert fake.gets == ["https://data.geo.admin.ch/x/CH2025_ABE_pr_GWL1.5.csv"]
    assert df["station_abbr"].unique().to_list() == ["ABE"]


def test_preamble_reader_stops_at_its_byte_budget():
    body = CLIMATE_SCENARIOS_CSV.encode()
    fake = _fetcher(
        [stac_item(s, f"https://data.geo.admin.ch/x/CH2025_{s}_pr_GWL1.5.csv") for s in ("ABE", "BER", "ZUR")],
        body=body,
    )

    with pytest.raises(ValueError, match="max_bytes"):
        read_preamble("climate_scenarios", Filters.build(max_bytes=len(body), workers=1), fetcher=fake)

    assert len(fake.gets) == 2


def test_preamble_reader_names_the_station_when_nothing_matches():
    """ "No CSVs found" without the station is a message that cannot be acted on."""
    fake = _fetcher([stac_item("ABE", "https://data.geo.admin.ch/x/CH2025_ABE_pr_GWL1.5.csv")])

    with pytest.raises(ValueError, match=r"station=\['zzz'\]"):
        read_preamble("climate_scenarios", Filters.build(station="ZZZ"), fetcher=fake)


def test_archive_reader_refuses_a_collection_with_no_zip():
    fake = _fetcher([stac_item("i", "https://data.geo.admin.ch/x/readme.txt")])

    with pytest.raises(ValueError, match=r"No \.zip asset"):
        read_archive("climate_scenarios_indoor", Filters.build(), fetcher=fake)


def test_archive_reader_ignores_non_csv_members():
    """A ZIP carries a licence and a readme alongside the data."""
    zip_bytes = make_zip(
        {
            "README.txt": b"not data",
            "ABE_2020_RCP26_a.csv": b"time.yy,time.mm,time.dd,time.hh,top\n2020,1,1,0,21.5\n",
        }
    )
    fake = _fetcher([stac_item("i", "https://data.geo.admin.ch/x/indoor.zip")], body=zip_bytes)

    df = read_archive("climate_scenarios_indoor", Filters.build(), fetcher=fake)

    assert df["station_abbr"].to_list() == ["ABE"]


def test_archive_reader_names_the_station_when_nothing_matches():
    zip_bytes = make_zip({"ABE_2020_RCP26_a.csv": b"time.yy,top\n2020,21.5\n"})
    fake = _fetcher([stac_item("i", "https://data.geo.admin.ch/x/indoor.zip")], body=zip_bytes)

    with pytest.raises(ValueError, match=r"station=\['zzz'\]"):
        read_archive("climate_scenarios_indoor", Filters.build(station="ZZZ"), fetcher=fake)


def test_standard_reader_refuses_a_station_beside_a_known_one():
    """Dropped silently, the answer held the known station alone and looked complete."""
    fake = _fetcher([stac_item("ber", "https://data.geo.admin.ch/x/ogd-smn_ber_d_recent.csv")])
    fake.any_collection = {"assets": {}}

    with pytest.raises(ValueError, match=r"station=\['zur'\]\. Use foehn\.stations\('smn'\)"):
        read_standard("smn", Filters.build(station=["BER", "ZUR"]), fetcher=fake)

    assert fake.gets == []


def test_a_known_station_without_the_requested_frequency_is_not_unknown():
    fake = _fetcher(
        [
            stac_item("ber", "https://data.geo.admin.ch/x/ogd-smn_ber_d_recent.csv"),
            stac_item("sma", "https://data.geo.admin.ch/x/ogd-smn_sma_h_recent.csv"),
        ],
        body=b"station_abbr;reference_timestamp;tre200d0\nBER;01.01.2026 00:00;1.5\n",
    )
    fake.any_collection = {"assets": {}}

    df = read_standard("smn", Filters.build(station=["BER", "SMA"], frequency="d"), fetcher=fake)

    assert df["station_abbr"].to_list() == ["BER"]


def test_an_empty_listing_is_not_blamed_on_the_station():
    fake = _fetcher([])
    fake.any_collection = {"assets": {}}

    with pytest.raises(ValueError, match="No CSV files found"):
        read_standard("smn", Filters.build(station="BER"), fetcher=fake)


def test_preamble_reader_refuses_a_station_beside_a_known_one():
    fake = _fetcher([stac_item("abe", "https://data.geo.admin.ch/x/CH2025_ABE_pr_GWL1.5.csv")])

    with pytest.raises(ValueError, match=r"station=\['zzz'\]"):
        read_preamble("climate_scenarios", Filters.build(station=["ABE", "ZZZ"]), fetcher=fake)


def test_archive_reader_refuses_a_station_beside_a_known_one():
    """The indoor Collection has no station table, so the message lists its stations."""
    zip_bytes = make_zip({"ABE_2020_RCP26_a.csv": b"time.yy,top\n2020,21.5\n"})
    fake = _fetcher([stac_item("i", "https://data.geo.admin.ch/x/indoor.zip")], body=zip_bytes)

    with pytest.raises(ValueError, match=r"station=\['zzz'\]\. It has: ABE\."):
        read_archive("climate_scenarios_indoor", Filters.build(station=["ABE", "ZZZ"]), fetcher=fake)


def _flip_a_data_byte(zip_bytes: bytes) -> bytes:
    damaged = bytearray(zip_bytes)
    damaged[zip_bytes.index(b"21.5")] ^= 0xFF
    return bytes(damaged)


@pytest.mark.parametrize("damage", [lambda _: b"<html>502</html>", lambda z: z[: len(z) // 2], _flip_a_data_byte])
def test_a_damaged_archive_is_named_in_a_value_error(damage):
    """``BadZipFile`` is neither a ValueError nor an OSError, so the CLI let it out as a traceback."""
    intact = make_zip({"ABE_2020_RCP26_a.csv": b"time.yy,top\n2020,21.5\n"})
    fake = _fetcher([stac_item("i", "https://data.geo.admin.ch/x/indoor.zip")], body=damage(intact))

    with pytest.raises(ValueError, match=r"indoor\.zip is not a readable ZIP archive"):
        read_archive("climate_scenarios_indoor", Filters.build(), fetcher=fake)


# --- Files that differ from their siblings ---


def _serve_smn(fetcher, second):
    """Two daily station files, the second one given in full."""
    urls = [f"https://data.geo.admin.ch/ogd-smn_{station}_d_recent.csv" for station in ("ber", "zur")]
    fetcher.add_items(COLLECTIONS["smn"], [stac_item(url[-19:-16], url) for url in urls])
    meta = "https://data.geo.admin.ch/ogd-smn_meta_parameters.csv"
    fetcher.add_collection(COLLECTIONS["smn"], stac_collection(COLLECTIONS["smn"], meta))
    fetcher.add_body(meta, "parameter_shortname;parameter_datatype\ntre200d0;Float\n")
    fetcher.add_body(urls[0], "station_abbr;reference_timestamp;tre200d0\nBER;01.01.2026 00:00;1.5\n")
    fetcher.add_body(urls[1], second)


@pytest.mark.parametrize("filters", [{}, {"month": 1}, {"date_from": "2026-01-01"}])
def test_a_station_file_without_rows_does_not_untype_the_others(fetcher, filters):
    """The header alone made the timestamps text, and the first calendar filter then failed."""
    _serve_smn(fetcher, "station_abbr;reference_timestamp;tre200d0\n")

    df = foehn.load("smn", frequency="d", **filters)

    assert df["reference_timestamp"].to_list() == [datetime(2026, 1, 1)]


def test_the_last_representable_day_is_a_valid_bound(fetcher):
    _serve_smn(fetcher, "station_abbr;reference_timestamp;tre200d0\nZUR;01.01.2026 00:00;2.5\n")

    assert foehn.load("smn", frequency="d", date_from="2025-01-01", date_to="9999-12-31").height == 2


def test_a_bare_day_ends_with_its_last_instant():
    df = _frame(["2025-08-31 00:00", "2025-08-31 23:50", "2025-09-01 00:00"])

    assert apply_time_filters(df, Filters.build(date_to="2025-08-31")).height == 2
    assert apply_time_filters(df, Filters.build(date_to="2025-08-31T00:00")).height == 1


def test_a_column_two_forecast_files_share_does_not_double_the_rows(fetcher):
    """Joined on whatever the files had in common, a flag that differed kept them apart."""
    collection = COLLECTIONS["forecast_local"]
    fetcher.add_collection(collection, stac_collection(collection))
    urls = []
    for name, flag in (("temp", 0), ("rain", 1)):
        urls.append(f"https://data.geo.admin.ch/vnut12.lssw.202612210000.{name}.csv")
        fetcher.add_body(urls[-1], f"point_id;point_type_id;Date;flag;{name}\n1;1;202612211200;{flag};5\n")
    fetcher.add_items(collection, [stac_item("day", *urls)])

    df = foehn.load("forecast_local")

    assert df.height == 1
    assert (df["temp"][0], df["rain"][0]) == (5, 5)


def test_a_column_every_forecast_file_has_is_kept_once_per_parameter(fetcher):
    """The second clash asked polars for a second ``flag_right``, and the load failed."""
    collection = COLLECTIONS["forecast_local"]
    fetcher.add_collection(collection, stac_collection(collection))
    urls = [f"https://data.geo.admin.ch/vnut12.lssw.202612210000.{name}.csv" for name in ("aaa", "bbb", "ccc")]
    for flag, url in enumerate(urls):
        fetcher.add_body(url, f"point_id;point_type_id;Date;flag;{url[-7:-4]}\n1;1;202612211200;{flag};5\n")
    fetcher.add_items(collection, [stac_item("day", *urls)])

    df = foehn.load("forecast_local")
    assert df.select("flag_aaa", "flag_bbb", "flag_ccc").rows() == [(0, 1, 2)]
    assert not {"flag", "flag_right"} & set(df.columns)

    # The name is the same whichever files are read, and says which are needed.
    fetcher.gets.clear()
    some = foehn.load("forecast_local", columns=["aaa", "flag_bbb"])
    assert some.select("aaa", "flag_bbb").rows() == [(5, 1)]
    assert [url for url in fetcher.gets if "vnut12" in url] == urls[:2]


def test_forecast_columns_follow_the_first_file(fetcher):
    """The timestamp each file derives stays beside it, whatever joins the files."""
    collection = COLLECTIONS["forecast_local"]
    fetcher.add_collection(collection, stac_collection(collection))
    urls = [f"https://data.geo.admin.ch/vnut12.lssw.202612210000.{name}.csv" for name in ("aaa", "bbb", "ccc")]
    for url in urls:
        fetcher.add_body(url, f"point_id;point_type_id;Date;{url[-7:-4]}\n1;1;202612211200;5\n")
    fetcher.add_items(collection, [stac_item("day", *urls)])

    df = foehn.load("forecast_local")

    assert df.columns == ["point_id", "point_type_id", "Date", "aaa", "reference_timestamp", "bbb", "ccc"]
