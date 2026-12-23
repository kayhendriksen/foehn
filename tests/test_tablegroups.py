"""Tests for turning a Table group's Bronze files into its one table."""

from pathlib import Path

import polars as pl
import pytest
from conftest import CLIMATE_SCENARIOS_CSV

from foehn.tablegroups import table_groups

_HEADER = "station_abbr;reference_timestamp;tre200d0;rre150d0\n"
_INTEGER = "parameter_shortname;parameter_datatype\ntre200d0;Integer\nrre150d0;Integer\n"


def _station(bronze: Path, station: str, *values: str) -> None:
    rows = "".join(f"{station};01.01.2026 00:00;{value}\n" for value in values)
    (bronze / f"ogd-smn_{station.lower()}_d_recent.csv").write_text(_HEADER + rows)


class Collected:
    """A destination that keeps the parts of the last complete call."""

    def __init__(self) -> None:
        self.calls = 0
        self.parts: list[pl.DataFrame] = []

    def __call__(self, parts):
        self.calls += 1
        self.parts = []
        for part in parts:
            self.parts.append(part.collect(engine="streaming"))


def _written(bronze: Path, dataset: str = "smn", **options) -> Collected:
    (group,) = table_groups(bronze, dataset)
    sink = Collected()
    group.write(sink, **options)
    return sink


def test_a_directory_without_data_files_has_no_groups(tmp_path):
    (tmp_path / "ogd-smn_meta_parameters.csv").write_text(_INTEGER)

    assert table_groups(tmp_path, "smn") == []


def test_groups_are_named_after_what_their_files_share(tmp_path):
    for name in ("ogd-smn_ber_h_recent.csv", "ogd-smn_ber_d_recent.csv", "ogd-smn_aaa_d_recent.csv"):
        (tmp_path / name).write_text(_HEADER)

    groups = table_groups(tmp_path, "smn")

    assert [group.name for group in groups] == ["smn_d_recent", "smn_h_recent"]
    assert [path.name for path in groups[0].files] == ["ogd-smn_aaa_d_recent.csv", "ogd-smn_ber_d_recent.csv"]


def test_a_dataset_without_slices_is_one_group_named_after_it(tmp_path):
    (tmp_path / "ogd-climate-scenarios-ch2025_abe_pr_gwl1.5.csv").write_text(CLIMATE_SCENARIOS_CSV)

    (group,) = table_groups(tmp_path, "climate_scenarios")

    assert group.name == "climate_scenarios"
    assert group.declared_types is None


@pytest.mark.parametrize("files_per_part", [None, 1, 2, 3, 10])
def test_the_table_does_not_depend_on_how_it_is_split(tmp_path, files_per_part):
    """Typed alone, the first part held whole numbers and the second decimals."""
    _station(tmp_path, "AAA", "1;1")
    _station(tmp_path, "BBB", "1.5;2")
    (tmp_path / "ogd-smn_ccc_d_recent.csv").write_text("station_abbr;reference_timestamp;rre150d0\nCCC;01.01.2026;3\n")

    sink = _written(tmp_path, files_per_part=files_per_part)

    assert len(sink.parts) == {None: 1, 1: 3, 2: 2, 3: 1, 10: 1}[files_per_part]
    assert len({tuple(part.schema.items()) for part in sink.parts}) == 1
    table = pl.concat(sink.parts)
    assert table["tre200d0"].to_list() == [1.0, 1.5, None]
    assert table["rre150d0"].to_list() == [1, 2, 3]


def test_decimals_under_an_integer_declaration_widen_every_part(tmp_path):
    """The write starts again: what the first part left holds the narrower type."""
    (tmp_path / "ogd-smn_meta_parameters.csv").write_text(_INTEGER)
    _station(tmp_path, "AAA", "1;1")
    _station(tmp_path, "BBB", "1.5;2")

    sink = _written(tmp_path, files_per_part=1)

    assert sink.calls == 2
    assert [part.schema["tre200d0"] for part in sink.parts] == [pl.Float64, pl.Float64]
    assert [part.schema["rre150d0"] for part in sink.parts] == [pl.Int64, pl.Int64]
    assert pl.concat(sink.parts)["tre200d0"].to_list() == [1.0, 1.5]


def test_several_columns_are_widened_one_after_another(tmp_path):
    (tmp_path / "ogd-smn_meta_parameters.csv").write_text(_INTEGER)
    _station(tmp_path, "AAA", "1.5;1", "2;2.5")

    sink = _written(tmp_path)

    assert sink.parts[0].select("tre200d0", "rre150d0").rows() == [(1.5, 1.0), (2.0, 2.5)]


def test_drift_does_not_change_the_type_of_another_column(tmp_path):
    """Read again with a shorter look ahead, a column blank at first came out as text."""
    rows = [f"1;{'' if i < 150 else 7}" for i in range(12_000)]
    rows[11_000] = "1.5;7"
    _station(tmp_path, "AAA", *rows)

    sink = _written(tmp_path)

    assert sink.calls == 2
    assert sink.parts[0].schema["tre200d0"] == pl.Float64
    assert sink.parts[0].schema["rre150d0"] == pl.Int64


def test_text_in_a_number_column_fails_instead_of_retrying_forever(tmp_path):
    (tmp_path / "ogd-smn_meta_parameters.csv").write_text(_INTEGER)
    _station(tmp_path, "AAA", "n/a;1")

    with pytest.raises(pl.exceptions.ComputeError, match="tre200d0"):
        _written(tmp_path)


def test_a_failure_of_the_destination_is_not_retried(tmp_path):
    _station(tmp_path, "AAA", "1;1")
    (group,) = table_groups(tmp_path, "smn")
    calls = []

    def sink(parts):
        calls.append(len(list(parts)))
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        group.write(sink)
    assert calls == [1]


def test_every_unreadable_file_is_named_and_nothing_is_written(tmp_path):
    _station(tmp_path, "AAA", "1;1")
    for station in ("bbb", "ccc"):
        (tmp_path / f"ogd-smn_{station}_d_recent.csv").write_bytes(b"")
    (group,) = table_groups(tmp_path, "smn")
    sink = Collected()

    with pytest.raises(ValueError, match="2 of 3") as refused:
        group.write(sink)

    assert "ogd-smn_bbb_d_recent.csv" in str(refused.value)
    assert "ogd-smn_ccc_d_recent.csv" in str(refused.value)
    assert "aaa" not in str(refused.value)
    assert sink.calls == 0


def test_a_forecast_run_is_one_part_however_few_files_are_asked_for(tmp_path):
    """Its files are columns of the table, so a part of them would be other rows with holes."""
    for parameter, value in (("tre200h0", "10.5"), ("rre150h0", "0.2")):
        (tmp_path / f"vnut12.lssw.202605210000.{parameter}.csv").write_text(
            f"point_id;point_type_id;Date;{parameter}\n1;1;202605210000;{value}\n"
        )

    sink = _written(tmp_path, "forecast_local", files_per_part=1)

    (table,) = sink.parts
    assert table.select("tre200h0", "rre150h0").rows() == [(10.5, 0.2)]


def test_a_part_of_no_files_is_refused(tmp_path):
    _station(tmp_path, "AAA", "1;1")

    with pytest.raises(ValueError, match="at least 1"):
        _written(tmp_path, files_per_part=0)
