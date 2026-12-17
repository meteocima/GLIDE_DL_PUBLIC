import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.era5land.forcing import (
    DAY_TERMS,
    SERIES,
    conditioning_names,
    load_forcing,
    meteorological_conditioning,
    solar_geometry,
)

N = 48
TIMES = pd.date_range("2018-07-15", periods=N, freq="h")


def write_forcing(path, uhi=True, times=TIMES, **overrides):
    """A single-point forcing file shaped like era5-land_{CITY}_*.nc."""
    cols = {
        "T2M": np.full(N, 300.15),
        "RH2M": np.full(N, 55.0),
        "PSFC": np.full(N, 101000.0),
        "SWDOWN": np.linspace(0, 800, N),
        "LWDOWN": np.full(N, 350.0),
        "U10M": np.full(N, 3.0),
        "V10M": np.full(N, 4.0),
        "U10M_ORIGINAL": np.full(N, 2.0),
        "V10M_ORIGINAL": np.full(N, 2.0),
        "SKT": np.full(N, 305.0),
    }
    if uhi:
        cols["UHI_CYCLE"] = np.full(N, 1.5)
    cols.update(overrides)
    ds = xr.Dataset(
        {k: (("time", "lat", "lon"), v.reshape(N, 1, 1)) for k, v in cols.items()},
        coords={"time": times, "lat": [40.9], "lon": [14.3]},
    )
    ds["HGT"] = (("lat", "lon"), [[31.0]])
    ds.to_netcdf(path)
    return path


def test_forcing_is_what_glide_sol_reads(tmp_path):
    f = load_forcing(write_forcing(tmp_path / "forcing.nc"))

    assert f.t2m_c[0] == pytest.approx(27.0)
    assert f.rh[0] == pytest.approx(55.0)
    assert f.psfc_kpa[0] == pytest.approx(101.0)
    assert f.lwdown[0] == pytest.approx(350.0)
    assert f.rc_wind_speed[0] == pytest.approx(5.0)  # hypot of the roughness-corrected U10M, V10M
    assert f.uhi_cycle[0] == pytest.approx(1.5)
    assert (f.lat, f.lon) == (40.9, 14.3)


@pytest.mark.parametrize(
    "u, v, from_deg",
    [(0.0, -5.0, 0.0), (-5.0, 0.0, 90.0), (0.0, 5.0, 180.0), (5.0, 0.0, 270.0)],
)
def test_wind_direction_is_the_meteorological_from_direction(tmp_path, u, v, from_deg):
    """A wind blowing toward the south (v < 0) comes from the north: 0°."""
    path = write_forcing(tmp_path / "f.nc", U10M=np.full(N, u), V10M=np.full(N, v))
    f = load_forcing(path)
    angle = np.radians(from_deg)
    assert f.wind_dir_sin[0] == pytest.approx(np.sin(angle), abs=1e-9)
    assert f.wind_dir_cos[0] == pytest.approx(np.cos(angle), abs=1e-9)


def test_a_missing_uhi_cycle_is_an_error_unless_declared_optional(tmp_path):
    path = write_forcing(tmp_path / "f.nc", uhi=False)
    with pytest.raises(KeyError, match="UHI_CYCLE"):
        load_forcing(path)
    f = load_forcing(path, require_uhi=False)
    assert (f.uhi_cycle == 0).all()  # what GLIDE-SOL wrote for the first delivery


def test_solar_geometry_reproduces_the_spa_reference_example():
    """Reda & Andreas (2004), NREL/TP-560-34302, the worked example: Golden, CO,
    2003-10-17 12:30:30 local (UTC-7), 1830.14 m, 820 hPa, 11 °C ->
    topocentric zenith 50.11162°, azimuth 194.34024° (from north, clockwise)."""
    t = np.array(["2003-10-17T19:30:30"], dtype="datetime64[ns]")
    elevation, azimuth = solar_geometry(
        t, lat=39.742476, lon=-105.1786, altitude=1830.14, pressure_hpa=820.0, temperature_c=11.0
    )
    assert 90.0 - elevation[0] == pytest.approx(50.11162, abs=1e-3)
    assert azimuth[0] == pytest.approx(194.34024, abs=1e-3)


def test_default_refraction_reproduces_glide_sols_sun_near_the_horizon():
    """GLIDE-SOL's sun_position.py gives 0.885623° at Napoli, 2018-06-21 18:30 UTC
    (Saemundsson refraction, unscaled: 1010 hPa, 10 °C). Low sun is where refraction
    matters; pvlib's own defaults land 0.0012° away, these 0.0004° (asserted at 0.0008)."""
    t = np.array(["2018-06-21T18:30:00"], dtype="datetime64[ns]")
    elevation, _ = solar_geometry(t, lat=40.85, lon=14.25, altitude=3.0)
    assert elevation[0] == pytest.approx(0.885623, abs=8e-4)


def test_the_meteorological_vector_spans_three_hours_back_to_the_predicted_one(tmp_path):
    """ADR 0011 amendment (2026-10-15): GLIDE-SOL's only hour-to-hour memory is the
    ground-emission delay filter, weight 0.25 per hour (solweig.py:465-467)."""
    f = load_forcing(write_forcing(tmp_path / "f.nc", SWDOWN=np.arange(N, dtype=float)))
    t = 20

    vector, names = meteorological_conditioning(f, t)

    assert len(vector) == len(names)
    sw = [vector[names.index(f"swdown_{lag:+d}h")] for lag in range(-3, 1)]
    assert sw == [float(t + lag) for lag in range(-3, 1)]
    assert not any(n.endswith("+1h") or n.endswith("-4h") for n in names)


@pytest.mark.parametrize("t, mean", [(3, 11.5), (10, 11.5), (23, 11.5), (24, 35.5), (47, 35.5)])
def test_the_vector_carries_the_mean_t2m_of_the_utc_day(tmp_path, t, mean):
    """GLIDE-SOL's water temperature is the mean forcing Ta of the whole UTC date,
    future hours included (utci_process.py:1839-1848, landcover = 1)."""
    hours = np.arange(N, dtype=float)  # T2M = hour index in °C: day means 11.5 and 35.5
    f = load_forcing(write_forcing(tmp_path / "f.nc", T2M=273.15 + hours))

    vector, names = meteorological_conditioning(f, t)

    assert vector[names.index("t2m_day_mean_c")] == pytest.approx(mean, abs=1e-4)


def test_the_vector_carries_the_days_maximum_sun_elevation(tmp_path):
    """GLIDE-SOL's ground-temperature amplitude scales with the day's maximum sun
    altitude, searched in 15-min steps from 10:15 UTC (sun_position.py:948-968). Its own
    Solweig_2015a_metdata_noload gives 70.54703° for 2018-07-15 at 40.9 N 14.3 E."""
    f = load_forcing(write_forcing(tmp_path / "f.nc"))

    for t in (3, 10, 21):
        vector, names = meteorological_conditioning(f, t)
        assert vector[names.index("sun_max_elevation_day")] == pytest.approx(70.54703, abs=2e-3)


def test_the_vector_carries_the_hours_since_glide_sols_sunrise(tmp_path):
    """The ground-temperature wave's phase is (UTC hour - SNUP) with SNUP = 12 - DAYL/2
    (solweig.py:78, 2130); GLIDE-SOL's own daylen gives SNUP = 4.665869 h for day 196
    at 40.9 N."""
    f = load_forcing(write_forcing(tmp_path / "f.nc"))

    vector, names = meteorological_conditioning(f, 10)  # 2018-07-15 10:00 UTC

    assert vector[names.index("hours_since_sunrise")] == pytest.approx(10 - 4.665869, abs=1e-4)


def test_the_sun_in_the_vector_is_placed_half_an_hour_before_the_stamp(tmp_path):
    """sun_position.py:970-973: GLIDE-SOL computes the sun at the stamp minus half a step.
    For the 10:00 UTC stamp its own sun_position gives, at 09:30 UTC, elevation
    61.5186° and azimuth 125.4257° at 40.9 N 14.3 E."""
    f = load_forcing(write_forcing(tmp_path / "f.nc"))
    t = 10  # 2018-07-15 10:00 UTC

    vector, names = meteorological_conditioning(f, t)

    assert vector[names.index("sun_elevation_+0h")] == pytest.approx(61.5186, abs=2e-3)
    assert vector[names.index("sun_azimuth_sin_+0h")] == pytest.approx(
        np.sin(np.radians(125.4257)), abs=1e-4
    )


def test_the_names_of_the_vector_are_available_without_a_forcing(tmp_path):
    f = load_forcing(write_forcing(tmp_path / "f.nc"))
    vector, names = meteorological_conditioning(f, 20, window=(-2, 1))
    assert conditioning_names((-2, 1)) == names
    assert len(names) == len(vector) == 4 * (len(SERIES) + 3) + len(DAY_TERMS)


def test_dates_mirrored_about_the_solstice_are_told_apart(tmp_path):
    """GLIDE-SOL reads the day of year every sunlit hour (sun distance in the clearness
    index and the Reindl split, solweig.py:983-989; Perez day angle, :1362-1363). May 15
    and Jul 29 have nearly the same sun, so only a day-of-year term separates them."""
    vectors = []
    for day in ("2018-05-15", "2018-07-29"):
        times = pd.date_range(day, periods=N, freq="h")
        f = load_forcing(write_forcing(tmp_path / f"{day}.nc", times=times))
        vector, names = meteorological_conditioning(f, 12)
        vectors.append(dict(zip(names, vector)))
    may, july = vectors
    assert may["sun_max_elevation_day"] == pytest.approx(july["sun_max_elevation_day"], abs=0.5)
    # 75 days apart on a 365.25-day circle: chord 2·sin(π·75/365.25) = 1.2025
    chord = np.hypot(
        may["day_of_year_sin"] - july["day_of_year_sin"],
        may["day_of_year_cos"] - july["day_of_year_cos"],
    )
    assert chord == pytest.approx(1.2025, abs=1e-3)
    for v in vectors:
        assert v["day_of_year_sin"] ** 2 + v["day_of_year_cos"] ** 2 == pytest.approx(1.0)
