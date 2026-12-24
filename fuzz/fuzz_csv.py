"""Fuzz the MeteoSwiss CSV decoders and parsers with arbitrary bytes.

Every CSV foehn reads comes from upstream, so these see whatever a compromised
or simply broken MeteoSwiss file contains. The decoders are total — they must
return for any input — and the parsers may only fail with the errors they
document: ValueError, or a Polars parse error.
"""

import contextlib
import sys

try:
    import atheris
except ImportError:  # tests/test_fuzz_targets.py runs these without Atheris
    atheris = None

with atheris.instrument_imports(include=["foehn"]) if atheris else contextlib.nullcontext():
    import polars as pl

    from foehn import meteocsv

EXPECTED = (ValueError, pl.exceptions.PolarsError)


def _read(source: bytes, dataset: str, filename: str) -> pl.DataFrame:
    """Read one file the way ``foehn.load()`` does, panics turned into ComputeErrors included."""
    return meteocsv.with_wider_types(
        lambda widened: meteocsv.scan_dataset_csv(source, dataset, filename, types=widened).collect()
    )


def TestOneInput(data: bytes) -> None:  # noqa: N802 - the name libFuzzer and Atheris call
    text = meteocsv.decode_meteoswiss_csv(data)
    assert isinstance(text, str)
    # bytes, or a zero-copy memoryview when the input starts with a BOM.
    normalised = meteocsv.utf8_meteoswiss_csv(data)
    assert isinstance(normalised, (bytes, memoryview))
    assert isinstance(meteocsv.parse_metadata_types(data), dict)

    for parse in (
        lambda: _read(data, "smn", "ogd-smn_ber_d_recent.csv"),
        # What foehn.load() actually does with a downloaded body.
        lambda: _read(bytes(normalised), "smn", "ogd-smn_ber_d_recent.csv"),
        lambda: _read(data, "climate_scenarios", "ogd-climate-scenarios-ch2025_abe_pr_gwl1.5.csv"),
        lambda: _read(data, "climate_scenarios_indoor", "ABO_2035_RCP85_DRY.csv"),
        lambda: meteocsv.parse_forecast_points(data),
    ):
        with contextlib.suppress(*EXPECTED):
            parse()


def main() -> None:
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
