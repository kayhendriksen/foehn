"""Tests for the Zarr store (foehn.zarrstore), with small made-up Datasets."""

import json
from unittest.mock import patch

import pytest
from conftest import daily_grid

from foehn import zarrstore

requires = pytest.mark.requires


# --- Writing a whole Dataset ---


@requires("xarray", "zarr")
def test_a_written_store_carries_no_noncf_time_units(tmp_path):
    """'years since ...' throws on every later ``open_zarr``, calendar included.

    Asserted through ``write`` rather than the renaming step: moving the
    units aside is something a store *has done to it*, not a call a caller makes.
    """
    import numpy as np
    import xarray as xr

    ds = xr.Dataset(
        {"v": (("time",), np.array([1.0]))},
        coords={"time": ("time", np.array([0.0]), {"units": "years since 1991-01-01", "calendar": "standard"})},
    )
    store = tmp_path / "noncf.zarr"
    zarrstore.write(ds, store)

    written = xr.open_zarr(store)
    assert "units" not in written["time"].attrs
    assert "calendar" not in written["time"].attrs
    assert written["time"].attrs["units_noncf"] == "years since 1991-01-01"
    assert written["time"].attrs["calendar_noncf"] == "standard"


@requires("xarray", "zarr")
def test_a_written_store_keeps_valid_cf_time_units(tmp_path):
    """Well-formed CF units must survive, decoded, rather than being moved aside too."""
    import numpy as np
    import xarray as xr

    ds = xr.Dataset(
        {"v": (("time",), np.array([1.0]))},
        coords={"time": ("time", np.array([0.0]), {"units": "days since 2000-01-01"})},
    )
    store = tmp_path / "cf.zarr"
    zarrstore.write(ds, store)

    written = xr.open_zarr(store)
    assert "units_noncf" not in written["time"].attrs
    assert written["time"].values[0] == np.datetime64("2000-01-01")


def test_an_append_never_copies_the_store(december):
    """It stays as cheap as what is added, however large the store is."""
    store, _ = december

    with patch.object(zarrstore.atomicwrite, "staged_directory", side_effect=AssertionError("staged a copy")):
        zarrstore.write(daily_grid("2026-01-01", 31, value=2.0), store, mode="a")


def test_a_failed_replacement_keeps_the_store(december):
    import xarray as xr

    store, intact = december

    with (
        patch.object(xr.Dataset, "to_zarr", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        zarrstore.write(daily_grid("2026-01-01", 31, value=2.0), store)

    assert intact()


# --- Joining an existing store: only ever adding to it ---


@pytest.fixture
def december(tmp_path):
    """A store holding December 2025, and what it must still hold after a refused append."""
    xr = pytest.importorskip("xarray")
    store = tmp_path / "rain.zarr"
    zarrstore.write(daily_grid("2025-12-01", 31, value=1.0), store)

    def intact():
        with xr.open_zarr(store) as ds:
            return ds.sizes["time"] == 31 and str(ds.time.values[0])[:10] == "2025-12-01" and bool((ds.rain == 1).all())

    assert intact()
    return store, intact


@pytest.mark.parametrize("mode", ["a", "a-"])
@pytest.mark.parametrize("days", [31, 28], ids=["same-length", "other-length"])
def test_appending_later_timesteps_keeps_the_earlier_ones(december, mode, days):
    """January, as long as December, replaced it without a word; February raised."""
    import numpy as np
    import xarray as xr

    store, _ = december

    zarrstore.write(daily_grid("2026-01-01", days, value=2.0), store, mode=mode)

    with xr.open_zarr(store) as ds:
        expected = np.datetime64("2025-12-01") + np.arange(31 + days) * np.timedelta64(1, "D")
        assert (ds.time.values == expected).all()
        assert (ds.rain.values[:31] == 1.0).all()
        assert (ds.rain.values[31:] == 2.0).all()


@pytest.mark.parametrize(
    ("first", "days", "complaint"),
    [
        ("2025-12-01", 31, "31 are already in it"),
        ("2025-12-20", 31, "12 are already in it"),
        ("2025-11-01", 30, "0 are already in it"),
    ],
    ids=["same", "overlapping", "older"],
)
def test_an_append_that_is_not_later_is_refused_and_changes_nothing(december, first, days, complaint):
    store, intact = december

    with pytest.raises(ValueError, match=complaint):
        zarrstore.write(daily_grid(first, days, value=2.0), store, mode="a")

    assert intact()


def test_an_append_that_would_change_the_grid_is_refused(december):
    """The coordinates belong to every timestep, so new ones would move the old data."""
    store, intact = december

    with pytest.raises(ValueError, match=r"would overwrite \['x'\]"):
        zarrstore.write(daily_grid("2026-01-01", 31, value=2.0).assign_coords(x=[5, 6, 7]), store, mode="a")

    assert intact()


def test_an_append_missing_a_variable_is_refused(december):
    """``rain`` would end in January and ``temp`` begin in December, on one time axis."""
    store, intact = december

    with pytest.raises(ValueError, match="different lengths"):
        zarrstore.write(daily_grid("2026-01-01", 31, value=2.0, name="temp"), store, mode="a")

    assert intact()


def test_append_adds_a_variable_on_the_same_axes(december):
    import xarray as xr

    store, intact = december

    zarrstore.write(daily_grid("2025-12-01", 31, value=9.0, name="temp"), store, mode="a")

    assert intact()
    with xr.open_zarr(store) as ds:
        assert (ds.temp == 9).all()


@pytest.mark.parametrize(
    ("dims", "shape"),
    [(("y", "x"), (2, 4)), (("time",), (30,)), (("time", "y", "x"), (31, 3, 3))],
    ids=["static", "time", "field"],
)
@pytest.mark.parametrize("labelled", [True, False], ids=["coordinates", "bare"])
def test_a_variable_of_another_size_is_refused(tmp_path, labelled, dims, shape):
    """Without coordinates there was nothing to compare, and the store never opened again."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    import numpy as np

    store = tmp_path / "rain.zarr"
    held = daily_grid("2025-12-01", 31, value=1.0)
    zarrstore.write(held if labelled else held.drop_vars(["time", "y", "x"]), store)

    with pytest.raises(ValueError, match=r"another grid|different lengths"):
        zarrstore.write(xr.Dataset({"temp": (dims, np.ones(shape))}), store, mode="a")

    with xr.open_zarr(store) as ds:
        assert set(ds.data_vars) == {"rain"}
        assert (ds.rain == 1).all()


def _measured_in(ds, unit, name="rain"):
    ds[name].attrs = {} if unit is None else {"units": unit}
    return ds


@pytest.mark.parametrize("unit", ["cm", None], ids=["other", "unstated"])
@pytest.mark.parametrize(("mode", "first"), [("a", "2026-01-01"), ("r+", "2025-12-01")])
def test_values_in_another_unit_are_refused(tmp_path, mode, first, unit):
    """The store kept its own unit, so 2 cm read back as 2 mm."""
    xr = pytest.importorskip("xarray")
    store = tmp_path / "rain.zarr"
    zarrstore.write(_measured_in(daily_grid("2025-12-01", 31, value=1.0), "mm"), store)

    with pytest.raises(ValueError, match="holds 'rain' in 'mm'"):
        zarrstore.write(_measured_in(daily_grid(first, 31, value=2.0), unit), store, mode=mode)

    with xr.open_zarr(store) as ds:
        assert ds.sizes["time"] == 31
        assert (ds.rain == 1).all()


@pytest.mark.parametrize(
    ("held", "added"),
    [("mm", "mm"), (1.0, "1"), (None, "mm")],
    ids=["same", "dimensionless-respelled", "store-states-none"],
)
def test_units_that_do_not_contradict_the_store_are_appended(tmp_path, held, added):
    """MeteoSwiss's satellite series changed how they write "no dimension" along the way."""
    xr = pytest.importorskip("xarray")
    store = tmp_path / "rain.zarr"
    zarrstore.write(_measured_in(daily_grid("2025-12-01", 31, value=1.0), held), store)

    zarrstore.write(_measured_in(daily_grid("2026-01-01", 31, value=2.0), added), store, mode="a")

    with xr.open_zarr(store) as ds:
        assert ds.sizes["time"] == 62


@pytest.mark.parametrize("mode", ["a", "r+"])
def test_times_the_stores_unit_cannot_hold_are_refused(december, mode):
    """xarray wrote 06:00 as "6" beside "days since", so it read back as six days later."""
    store, intact = december
    first = "2026-01-01T06:00" if mode == "a" else "2025-12-01T06:00"

    with pytest.raises(ValueError, match="cannot hold the times"):
        zarrstore.write(daily_grid(first, 31, value=2.0), store, mode=mode)

    assert intact()


def test_r_plus_still_overwrites_values_in_place(december):
    """That is what the mode is for."""
    import xarray as xr

    store, _ = december

    zarrstore.write(daily_grid("2025-12-01", 31, value=5.0), store, mode="r+")

    with xr.open_zarr(store) as ds:
        assert ds.sizes["time"] == 31
        assert (ds.rain == 5).all()


def _monthly(origin, *, name="rain", value=1.0):
    """One month of a MeteoSwiss monthly grid, whose time is 0 "months since" that month."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    import numpy as np

    return xr.Dataset(
        {name: (("time", "x"), np.full((1, 3), value))},
        coords={"time": ("time", np.array([0.0]), {"units": f"months since {origin}"}), "x": [0, 1, 2]},
    )


@requires("xarray", "zarr")
@pytest.mark.parametrize("mode", ["a", "r+"])
@pytest.mark.parametrize("name", ["rain", "temp"], ids=["same", "other"])
def test_months_counted_from_different_origins_do_not_share_an_axis(tmp_path, name, mode):
    """Both read 0, so October passed for September: over it, or beside it as another variable."""
    import xarray as xr

    store = tmp_path / "monthly.zarr"
    zarrstore.write(_monthly("2026-09-01"), store)

    with pytest.raises(ValueError, match=r"holds 'time' in 'months since 2026-09-01'.*'months since 2026-10-01'"):
        zarrstore.write(_monthly("2026-10-01", name=name, value=2.0), store, mode=mode)

    with xr.open_zarr(store) as ds:
        assert set(ds.data_vars) == {"rain"}
        assert (ds.rain == 1).all()


@requires("xarray", "zarr")
def test_a_month_can_be_corrected_in_place(tmp_path):
    import xarray as xr

    store = tmp_path / "monthly.zarr"
    zarrstore.write(_monthly("2026-09-01"), store)

    zarrstore.write(_monthly("2026-09-01", value=2.0), store, mode="r+")

    with xr.open_zarr(store) as ds:
        assert (ds.rain == 2).all()


@requires("xarray", "zarr")
def test_overwriting_one_field_does_not_move_another(tmp_path):
    """Written in place on another grid, the field took the shared axis along, and the other with it."""
    import xarray as xr

    def on(x, **fields):
        return xr.Dataset({name: ("x", values) for name, values in fields.items()}, {"x": x})

    store = tmp_path / "x.zarr"
    zarrstore.write(on([1.0, 2.0], rain=[1.0, 2.0], snow=[3.0, 4.0]), store)

    with pytest.raises(ValueError, match=r"\['x'\] of the data .* would move \['snow'\]"):
        zarrstore.write(on([100.0, 200.0], rain=[8.0, 9.0]), store, "r+")
    zarrstore.write(on([1.0, 2.0], rain=[8.0, 9.0]), store, "r+")
    with xr.open_zarr(store) as ds:
        assert ds.identical(on([1.0, 2.0], rain=[8.0, 9.0], snow=[3.0, 4.0]))

    zarrstore.write(on([100.0, 200.0], rain=[5.0, 6.0], snow=[7.0, 8.0]), store, "r+")
    with xr.open_zarr(store) as ds:
        assert ds.identical(on([100.0, 200.0], rain=[5.0, 6.0], snow=[7.0, 8.0]))


# --- What passes for the same grid, in both ways of writing ---


def _placed(when, value, dim, axis, fields=("rain",)):
    """One timestep of *fields* along *axis*."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    import numpy as np

    ds = xr.Dataset(
        {name: (("time", dim), np.full((1, len(axis)), value)) for name in fields},
        {"time": [np.datetime64(f"2026-05-{when:02d}", "ns")], dim: axis},
    )
    ds["time"].encoding.update({"units": "days since 1961-01-01", "dtype": "int64"})
    return ds


def _grow_by(ds, store):
    with zarrstore.growing(store, "a") as cube:
        cube.put(ds, "file")


BOTH_WAYS = pytest.mark.parametrize(
    "extend", [lambda ds, store: zarrstore.write(ds, store, "a"), _grow_by], ids=["write", "grow"]
)


@BOTH_WAYS
def test_the_store_keeps_its_axis_when_another_is_the_same_grid(tmp_path, extend):
    """Each append used to be refused, or to leave its own axis behind, so the last file decided the grid."""
    import xarray as xr

    store = tmp_path / "x.zarr"
    zarrstore.write(_placed(1, 1.0, "x", [500.0, 1500.0, 2500.0]), store)

    # Each within 10 m of the store, and the last 18 m from the first.
    for day, offset in ((2, 9.0), (3, -9.0)):
        extend(_placed(day, float(day), "x", [x + offset for x in (500.0, 1500.0, 2500.0)]), store)

    with xr.open_zarr(store) as ds:
        assert ds.x.values.tolist() == [500.0, 1500.0, 2500.0]
        assert ds.rain.values.tolist() == [[1.0] * 3, [2.0] * 3, [3.0] * 3]


@BOTH_WAYS
@pytest.mark.parametrize(
    ("dim", "held", "other"),
    [
        ("x", [500.0, 1500.0, 2500.0], [511.0, 1511.0, 2511.0]),
        ("x", [500.0, 1500.0, 2500.0], [500.0, 1500.0, 2511.0]),
        ("x", [500.0], [500.1]),
        ("height", [0.0, 1000.0, 1001.0], [0.0, 1000.0, 1001.5]),
        ("number", [0, 1, 2], [1, 2, 3]),
        ("model", ["a", "b"], ["a", "c"]),
    ],
    ids=["shifted", "stretched", "one-cell", "uneven", "members", "labels"],
)
def test_another_grid_is_refused(tmp_path, extend, dim, held, other):
    import xarray as xr

    store = tmp_path / "x.zarr"
    zarrstore.write(_placed(1, 1.0, dim, held), store)

    with pytest.raises(ValueError, match=r"is on another grid than|would overwrite"):
        extend(_placed(2, 2.0, dim, other), store)

    with xr.open_zarr(store) as ds:
        assert ds[dim].values.tolist() == held
        assert (ds.rain == 1).all()


@BOTH_WAYS
@pytest.mark.parametrize(("dim", "axis"), [("model", ["a", "b"]), ("number", [0, 1])])
def test_the_same_labels_are_the_same_grid(tmp_path, extend, dim, axis):
    import xarray as xr

    store = tmp_path / "x.zarr"
    zarrstore.write(_placed(1, 1.0, dim, axis), store)

    extend(_placed(2, 2.0, dim, axis), store)

    with xr.open_zarr(store) as ds:
        assert ds.sizes["time"] == 2


def test_lead_times_are_compared_exactly(tmp_path):
    """A minute is less than a hundredth of the six hours between them, and another lead time all the same."""
    import numpy as np

    steps = np.array([0, 360], dtype="timedelta64[m]").astype("timedelta64[ns]")
    store = tmp_path / "x.zarr"
    zarrstore.write(_placed(1, 1.0, "step", steps), store)

    with pytest.raises(ValueError, match="would overwrite"):
        zarrstore.write(_placed(2, 2.0, "step", steps + np.timedelta64(1, "m")), store, "a")


def test_a_coordinate_that_is_not_an_axis_is_compared_exactly(tmp_path):
    store = tmp_path / "x.zarr"
    first = _placed(1, 1.0, "x", [0.0, 1.0]).assign_coords(lat=("x", [46.0, 47.0]))
    zarrstore.write(first, store)

    with pytest.raises(ValueError, match=r"would overwrite \['lat'\]"):
        zarrstore.write(_placed(2, 2.0, "x", [0.0, 1.0]).assign_coords(lat=("x", [46.0, 47.0001])), store, "a")


def test_r_plus_keeps_an_axis_that_is_the_same_grid(tmp_path):
    """So one field can be corrected without the others, or the axis, being touched."""
    import xarray as xr

    store = tmp_path / "x.zarr"
    zarrstore.write(_placed(1, 1.0, "x", [0.0, 1.0], ("rain", "snow")), store)

    zarrstore.write(_placed(1, 5.0, "x", [0.001, 1.001]), store, "r+")

    with xr.open_zarr(store) as ds:
        assert ds.x.values.tolist() == [0.0, 1.0]
        assert (ds.rain == 5).all()
        assert (ds.snow == 1).all()


# --- Growing a cube ---


def _step(when, value=1.0, *, x=(0.0, 1000.0, 2000.0), unit="mm", name="rain"):
    """One radar-like timestep, its time a lone coordinate."""
    xr = pytest.importorskip("xarray")
    import numpy as np

    coords = {"x": list(x), "time": np.datetime64(f"2026-05-10T{when}", "ns")}
    return xr.Dataset({name: ("x", np.full(len(x), value), {"units": unit})}, coords)


def _grow(store, *steps, mode="a", then=None):
    """Put *steps*, noting each one's value in the record the way a caller would. Ends by raising *then*."""
    with zarrstore.growing(store, mode) as cube:
        for number, ds in enumerate(steps, 1):
            cube.put(ds, f"file {number}")
            (stamp,) = zarrstore.timestamps(ds)
            cube.record["foehn_seen"] = {**cube.record.get("foehn_seen", {}), str(stamp): float(ds["rain"][0])}
        if then is not None:
            raise then


def _held(store):
    """The first value of every timestep, having checked that they are in order."""
    import xarray as xr

    with xr.open_zarr(store) as cube:
        assert cube.indexes["time"].is_monotonic_increasing
        return cube["rain"].values[:, 0].tolist()


def _record(store):
    import zarr

    return dict(zarr.open_group(str(store), mode="r").attrs)


@requires("xarray", "zarr")
@pytest.mark.parametrize("block", [2, 16])
def test_timesteps_can_arrive_in_any_order(tmp_path, monkeypatch, block):
    """Left at the end, an older one made selecting a time range raise a KeyError."""
    monkeypatch.setattr(zarrstore, "_REORDER_BLOCK", block)
    store = tmp_path / "cube.zarr"
    _grow(store, _step("03:00", 3.0), _step("04:00", 4.0), _step("05:00", 5.0), mode="w")

    _grow(store, _step("02:00", 2.0), _step("01:00", 1.0))

    assert _held(store) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert len(_record(store)["foehn_seen"]) == 5


@requires("xarray", "zarr")
def test_a_cube_left_out_of_order_is_repaired(tmp_path):
    """An interrupted run, or an earlier version, can leave the older timestep at the end."""
    store = tmp_path / "cube.zarr"
    _grow(store, _step("02:00", 2.0), mode="w")
    with pytest.raises(KeyboardInterrupt):
        _grow(store, _step("01:00", 1.0), then=KeyboardInterrupt())

    _grow(store)

    assert _held(store) == [1.0, 2.0]


@requires("xarray", "zarr")
def test_a_timestep_put_again_is_corrected_not_repeated(tmp_path):
    store = tmp_path / "cube.zarr"
    _grow(store, _step("01:00", 1.0), _step("02:00", 2.0), _step("01:00", 7.0), mode="w")
    assert _held(store) == [7.0, 2.0]

    _grow(store, _step("02:00", 8.0))

    assert _held(store) == [7.0, 8.0]


@requires("xarray", "zarr")
def test_a_cube_says_which_timesteps_it_holds(tmp_path):
    import numpy as np
    import xarray as xr

    store, timeless = tmp_path / "cube.zarr", tmp_path / "timeless.zarr"
    first, second = _step("01:00"), _step("02:00")
    xr.Dataset({"v": ("x", np.arange(3.0))}, coords={"x": [0, 1, 2]}).to_zarr(timeless, consolidated=False)
    _grow(store, first, mode="w")

    with zarrstore.growing(store, "a") as cube:
        assert list(cube.times) == zarrstore.timestamps(first)
        cube.put(second, "file")
        assert list(cube.times) == zarrstore.timestamps(first) + zarrstore.timestamps(second)
    for empty in (timeless, tmp_path / "absent.zarr"):
        with zarrstore.growing(empty, "a") as cube:
            assert list(cube.times) == []
    assert not (tmp_path / "absent.zarr").exists()


@requires("xarray", "zarr")
@pytest.mark.parametrize("hour", ["01:00", "02:00"], ids=["corrected", "added"])
@pytest.mark.parametrize(
    ("other", "complaint"),
    [
        ({"x": (500.0, 1500.0, 2500.0)}, "file 2 is on another grid than cube.zarr"),
        ({"x": (0.0, 1000.0)}, "file 2 is on another grid than cube.zarr"),
        ({"unit": "cm"}, "cube.zarr holds 'rain' in 'mm'"),
        ({"name": "snow"}, "cube.zarr holds .* and file 2 has"),
    ],
    ids=["shifted", "smaller", "unit", "variable"],
)
@pytest.mark.parametrize("mode", ["a", "w"])
def test_a_timestep_that_cannot_share_the_cube_is_refused(tmp_path, hour, other, complaint, mode):
    store = tmp_path / "cube.zarr"
    _grow(store, _step("01:00", 1.0), mode="w")

    with pytest.raises(ValueError, match=complaint):
        _grow(store, _step("01:00", 1.0), _step(hour, 9.0, **other), mode=mode)

    assert _held(store) == [1.0]


@requires("xarray", "zarr")
def test_a_new_cube_that_fails_leaves_the_old_one(tmp_path):
    store = tmp_path / "cube.zarr"
    _grow(store, _step("01:00", 1.0), mode="w")

    with pytest.raises(OSError, match="lost"):
        _grow(store, _step("02:00", 2.0), mode="w", then=OSError("lost"))

    assert _held(store) == [1.0]


@requires("xarray", "zarr")
def test_an_interrupted_append_keeps_its_timesteps_and_their_record(tmp_path):
    store = tmp_path / "cube.zarr"
    _grow(store, _step("01:00", 1.0), mode="w")

    with pytest.raises(KeyboardInterrupt):
        _grow(store, _step("02:00", 2.0), then=KeyboardInterrupt())

    assert _held(store) == [1.0, 2.0]
    assert list(_record(store)["foehn_seen"].values()) == [1.0, 2.0]


@requires("xarray", "zarr")
def test_an_append_that_is_killed_keeps_the_record_of_the_others(tmp_path):
    """xarray replaces the store's attributes on every append, and a killed run saves nothing after it."""
    store = tmp_path / "cube.zarr"
    _grow(store, _step("01:00", 1.0), mode="w")
    before = _record(store)

    with patch.object(zarrstore, "_write_record"), zarrstore.growing(store, "a") as cube:
        cube.put(_step("02:00", 2.0), "file")
        cube.record["foehn_seen"]["second"] = 2.0

    assert _record(store) == before


@requires("xarray", "zarr")
def test_only_the_callers_own_attributes_are_its_record(tmp_path):
    store = tmp_path / "cube.zarr"
    _grow(store, _step("01:00").assign_attrs(source="radar A"), mode="w")

    with zarrstore.growing(store, "a") as cube:
        assert set(cube.record) == {"foehn_seen"}


# --- Writing over something that is not a store ---


def _enter(store, mode):
    with zarrstore.growing(store, mode):
        pass


@pytest.mark.parametrize("mode", ["w", "w-", "a", "a-", "r+"])
@pytest.mark.parametrize(
    "use",
    [zarrstore.check_target, lambda store, mode: zarrstore.write(None, store, mode), _enter],
    ids=["check", "write", "grow"],
)
def test_every_way_in_refuses_a_folder_that_is_not_a_store(tmp_path, use, mode):
    """The early check can be forgotten without anything being lost."""
    (tmp_path / "thesis.txt").write_text("years of work")

    with pytest.raises(ValueError, match="not a Zarr store"):
        use(tmp_path, mode)
    with pytest.raises(ValueError, match="not a Zarr write mode"):
        use(tmp_path / "new.zarr", "bogus")

    assert [path.name for path in tmp_path.iterdir()] == ["thesis.txt"]


@requires("zarr")
def test_a_store_with_a_damaged_summary_of_its_members_can_still_be_replaced(tmp_path):
    content = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": 5}
    (tmp_path / "zarr.json").write_text(json.dumps(content))

    zarrstore.check_target(tmp_path, "w")


@requires("zarr")
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("root", ["group", "array"])
def test_a_real_store_of_either_format_is_recognised(tmp_path, zarr_format, root):
    import zarr

    store = tmp_path / "x.zarr"
    if root == "group":
        zarr.open_group(str(store), mode="w", zarr_format=zarr_format)
    else:
        zarr.create_array(str(store), shape=(2,), dtype="f4", zarr_format=zarr_format)

    zarrstore.check_target(store, "w")
