"""The per-pixel, per-hour climatology of the BSS's secondary reference (ADR 0017)."""

import numpy as np

THRESHOLDS = (26.0, 32.0)


def day(hour_values):
    """A reference day `[24, 2, 2]`: `hour_values` maps an hour to its 2 × 2 field, the
    other hours are 20 °C; the lower-right pixel is a roof (NaN) at every hour."""
    x = np.full((24, 2, 2), 20.0)
    for h, v in hour_values.items():
        x[h] = v
    x[:, 1, 1] = np.nan
    return x


def test_the_frequency_is_per_pixel_and_hour_over_the_days_it_holds():
    from src.era5land.climatology import PixelClimatology

    clim = PixelClimatology((2, 2), THRESHOLDS)
    clim.add_day(day({12: [[30.0, 35.0], [20.0, np.nan]]}))
    clim.add_day(day({12: [[20.0, 33.0], [27.0, np.nan]]}))
    f = clim.frequency(12)  # [K, H, W]
    np.testing.assert_allclose(f[0], [[0.5, 1.0], [0.5, np.nan]])  # above 26 °C
    np.testing.assert_allclose(f[1], [[0.0, 1.0], [0.0, np.nan]])  # above 32 °C
    np.testing.assert_allclose(clim.frequency(3), [[[0, 0], [0, np.nan]]] * 2)
    assert clim.days == 2


def test_the_climatology_written_per_hour_reads_back_through_a_window(tmp_path):
    from rasterio.transform import from_origin

    from src.era5land.climatology import PixelClimatology, load_frequency

    rng = np.random.default_rng(0)
    clim = PixelClimatology((40, 30), THRESHOLDS)
    for _ in range(5):
        x = rng.uniform(15, 40, (24, 40, 30))
        x[:, :3] = np.nan  # roofs
        clim.add_day(x)
    profile = {"crs": "EPSG:32633", "transform": from_origin(300000, 5000000, 3, 3)}
    clim.write(tmp_path, profile, (2022, 2023), "fc")
    window = (2, 4, 16, 16)
    got = load_frequency(tmp_path, hour=14, window=window, thresholds=THRESHOLDS)
    np.testing.assert_allclose(got, clim.frequency(14, window))


def test_the_reader_serves_a_citys_climatology_by_the_hour_of_the_time(tmp_path):
    from rasterio.transform import from_origin

    from src.era5land.climatology import ClimatologyReader, PixelClimatology

    clim = PixelClimatology((20, 20), THRESHOLDS)
    x = np.full((24, 20, 20), 20.0)
    x[15, 5:9, 5:9] = 40.0  # hot at 15 UTC only
    clim.add_day(x)
    profile = {"crs": "EPSG:32633", "transform": from_origin(300000, 5000000, 3, 3)}
    clim.write(tmp_path / "ROMA" / "2022-2023", profile, (2022, 2023), "fc")
    read = ClimatologyReader(tmp_path, (2022, 2023), THRESHOLDS, "fc")
    got = read("Roma", "2022-07-01T15:00:00", (4, 4, 6, 6))  # [h, w, K]
    assert got.shape == (6, 6, 2)
    np.testing.assert_allclose(got[..., 0], clim.frequency(15, (4, 4, 6, 6))[0])
    assert got[1:5, 1:5].min() == 1.0 and read("ROMA", "2022-07-01T14:00", (4, 4, 6, 6)).max() == 0


def written(tmp_path, years=(2022, 2023), variant="fc"):
    from rasterio.transform import from_origin

    from src.era5land.climatology import PixelClimatology

    clim = PixelClimatology((20, 20), THRESHOLDS)
    clim.add_day(np.full((24, 20, 20), 30.0))
    profile = {"crs": "EPSG:32633", "transform": from_origin(300000, 5000000, 3, 3)}
    clim.write(tmp_path / "ROMA" / f"{years[0]}-{years[-1]}", profile, years, variant)
    return clim


def test_the_reader_refuses_a_climatology_of_other_years_or_another_reference(tmp_path):
    """The secondary reference is the climatology of the verified years on the training
    reference: anything else would be a silently different reference."""
    import pytest

    from src.era5land.climatology import ClimatologyReader

    written(tmp_path)
    ClimatologyReader(tmp_path, (2022, 2023), THRESHOLDS, "fc")(
        "ROMA", "2022-07-01T12", (0, 0, 4, 4)
    )
    with pytest.raises(ValueError, match="years"):
        ClimatologyReader(tmp_path, (2021, 2023), THRESHOLDS, "fc")
    with pytest.raises(ValueError, match="years"):
        ClimatologyReader(tmp_path, (2022, 2023), THRESHOLDS, "fc")(
            "ROMA", "2021-07-01T12", (0, 0, 4, 4)
        )
    with pytest.raises(ValueError, match="variant"):
        ClimatologyReader(tmp_path, (2022, 2023), THRESHOLDS, "uhi")(
            "ROMA", "2022-07-01T12", (0, 0, 4, 4)
        )


# --- The reanalysis climatology of the forecast cycles, by month and hour (#58) --------

REFERENCE_YEARS = tuple(range(2013, 2024))


def monthly(tmp_path, month, hot_hour, size=20, years=REFERENCE_YEARS, variant="fc", days=1):
    """A month's climatology of ROMA written where the monthly reader looks: hot (40 °C)
    over rows/cols 5:9 at `hot_hour` on every one of `days` days, 20 °C otherwise."""
    from rasterio.transform import from_origin

    from src.era5land.climatology import PixelClimatology, monthly_directory

    clim = PixelClimatology((size, size), THRESHOLDS)
    x = np.full((24, size, size), 20.0)
    x[hot_hour, 5:9, 5:9] = 40.0
    for _ in range(days):
        clim.add_day(x)
    profile = {"crs": "EPSG:32633", "transform": from_origin(300000, 5000000, 3, 3)}
    clim.write(monthly_directory(tmp_path, "ROMA", years, month), profile, years, variant, month)
    return clim


def test_the_monthly_reader_serves_the_reanalysis_climatology_of_a_cycles_month_and_hour(
    tmp_path,
):
    """ADR 0017: on the forecast cycles (2026) the BSS reference is the same city's
    reanalysis climatology for the same months and hours, so the time's year is not the
    climatology's, but its month and hour pick the files."""
    from src.era5land.climatology import MonthlyClimatologyReader

    august = monthly(tmp_path, 8, hot_hour=15)
    monthly(tmp_path, 9, hot_hour=10)
    read = MonthlyClimatologyReader(tmp_path, REFERENCE_YEARS, THRESHOLDS, "fc")
    window = (4, 4, 6, 6)
    got = read("Roma", "2026-08-07T15:00:00", window)  # [h, w, K]
    assert got.shape == (6, 6, 2)
    np.testing.assert_allclose(got, np.moveaxis(august.frequency(15, window), 0, -1))
    assert got[1:5, 1:5].min() == 1.0
    assert read("ROMA", "2026-09-04T15:00", window).max() == 0.0  # September is hot at 10
    assert read("ROMA", "2026-09-04T10:00", window)[1:5, 1:5].min() == 1.0


def test_the_monthly_reader_refuses_another_reference_period_or_month(tmp_path):
    """The tags, not the directory names, say which reference a file is: a climatology of
    other years, another variant or another month would be a silently different BSS."""
    import shutil

    import pytest

    from src.era5land.climatology import MonthlyClimatologyReader, monthly_directory

    window = (0, 0, 4, 4)
    monthly(tmp_path / "uhi", 8, hot_hour=15, variant="uhi")
    with pytest.raises(ValueError, match="variant"):
        MonthlyClimatologyReader(tmp_path / "uhi", REFERENCE_YEARS, THRESHOLDS, "fc")(
            "ROMA", "2026-08-07T15", window
        )
    monthly(tmp_path / "short", 8, hot_hour=15, years=tuple(range(2013, 2021)))
    shutil.move(  # 2013-2020 files under the 2013-2023 directory
        monthly_directory(tmp_path / "short", "ROMA", range(2013, 2021), 8),
        monthly_directory(tmp_path / "short", "ROMA", REFERENCE_YEARS, 8),
    )
    with pytest.raises(ValueError, match="years"):
        MonthlyClimatologyReader(tmp_path / "short", REFERENCE_YEARS, THRESHOLDS, "fc")(
            "ROMA", "2026-08-07T15", window
        )
    monthly(tmp_path / "moved", 9, hot_hour=15)
    shutil.move(
        monthly_directory(tmp_path / "moved", "ROMA", REFERENCE_YEARS, 9),
        monthly_directory(tmp_path / "moved", "ROMA", REFERENCE_YEARS, 8),
    )
    with pytest.raises(ValueError, match="month"):
        MonthlyClimatologyReader(tmp_path / "moved", REFERENCE_YEARS, THRESHOLDS, "fc")(
            "ROMA", "2026-08-07T15", window
        )


def test_the_city_frequency_pools_the_population_s_pixel_hours_of_the_month_and_hour(tmp_path):
    """The reading that stands in for the sample climatology (ADR 0017): per city, month
    and hour, the fraction of valid pixel-hours above each threshold over the population,
    the domain without its 64-px rim (Q34), so pixels hot only in the rim do not count
    and a roof does not count as a day."""
    from rasterio.transform import from_origin

    from src.era5land.climatology import (
        MonthlyClimatologyReader,
        PixelClimatology,
        monthly_directory,
    )

    size = 300  # population: rows and cols 64..235, 172 x 172 pixels (a 256-px patch fits)
    hot, cool = np.full((24, size, size), 20.0), np.full((24, size, size), 20.0)
    for x in (hot, cool):
        x[:, :10] = 45.0  # rim, every hour of every day: never counted
        x[:, 70, 70] = np.nan  # a roof inside the population
    hot[15, 64:69, 64:66] = 40.0  # 10 population pixels above 26 and 32 on one day
    clim = PixelClimatology((size, size), THRESHOLDS)
    clim.add_day(hot)
    clim.add_day(cool)
    profile = {"crs": "EPSG:32633", "transform": from_origin(300000, 5000000, 3, 3)}
    directory = monthly_directory(tmp_path, "ROMA", REFERENCE_YEARS, 8)
    clim.write(directory, profile, REFERENCE_YEARS, "fc", 8)
    read = MonthlyClimatologyReader(tmp_path, REFERENCE_YEARS, THRESHOLDS, "fc")
    np.testing.assert_allclose(read.city_frequency("Roma", 8, 15), [10 / (2 * (172**2 - 1))] * 2)
    np.testing.assert_allclose(read.city_frequency("ROMA", 8, 3), [0.0, 0.0])
    # the population follows the run's patch: a 128-px patch with its 128-px core has no
    # rim, so the ten hot rows count (3000 pixels on both days, at every hour)
    whole = MonthlyClimatologyReader(tmp_path, REFERENCE_YEARS, THRESHOLDS, "fc", patch=128)
    np.testing.assert_allclose(whole.city_frequency("ROMA", 8, 3), [6000 / (2 * (300**2 - 1))] * 2)


def test_the_monthly_reader_names_the_climatology_files_a_run_would_miss(tmp_path):
    """Checked before a run starts, not at a city's first batch hours into it."""
    from src.era5land.climatology import MonthlyClimatologyReader

    monthly(tmp_path, 8, hot_hour=15)
    read = MonthlyClimatologyReader(tmp_path, REFERENCE_YEARS, THRESHOLDS, "fc")
    assert read.missing(["Roma"], [8]) == []
    missing = read.missing(["Roma", "Napoli"], [8, 9])
    assert {(c, m) for c, m, _ in missing} == {("ROMA", 9), ("NAPOLI", 8), ("NAPOLI", 9)}
