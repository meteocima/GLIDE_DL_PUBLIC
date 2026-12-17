"""The forcing of a WRF-Italy forecast cycle as the emulator reads it (ADR 0011, amendment of
2026-11-11; issue #52).

The METs here are synthetic: T2 is a known function of the hour and of the run, so a value
says which run it came from and which hour it is.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.windows import Window

from src.era5land.cycle_forcing import assemble_cycle, core_forcing

ALIGNED = "mean of t-1h and t, matching hour-ending radiation"
ISSUE = datetime(2026, 9, 4, 12)


def met(issue, run_offset, hours=48, split=False, aligned=True):
    """A MET of the aligned chain issued at `issue`: T2 (K) = 280 + `run_offset` + the
    stamp's hours since 2026-08-01 00 UTC / 10, uniform over a 2 × 2 grid."""
    times = pd.date_range(issue, periods=hours + 1, freq="h")
    clock = ((times - pd.Timestamp("2026-08-01")) / pd.Timedelta("1h")).to_numpy() / 10.0
    t2 = 280.0 + run_offset + clock
    field = np.broadcast_to(t2[:, None, None], (len(times), 2, 2)).copy()
    previous = issue - timedelta(days=1)
    ds = xr.Dataset(
        {"T2": (("time", "lat", "lon"), field), "SWDOWN": (("time", "lat", "lon"), field * 0)},
        coords={"time": times, "lat": [40.0, 40.1], "lon": [14.0, 14.1]},
        attrs={
            "stitched_previous_cycle": (
                f"<forecast archive>/data/rg_wrfita_d03-{previous:%Y%m%d%H%M}_1200UTC.nc"
            ),
            "instantaneous_fields_time": ALIGNED if aligned else "instantaneous at t",
            "run_start_utc": f"{times[0]:%Y-%m-%dT%H:%M:%SZ}",
        },
    )
    if split:
        ds["SWDIFF"] = ds.SWDOWN * 0.2
        ds["SWDIR"] = ds.SWDOWN * 0.8
    return ds


def t2_at(series, stamp):
    return float(series.ds.T2.sel(time=stamp).values[0, 0])


def test_hours_before_the_issue_time_come_from_the_previous_run():
    series = assemble_cycle(met(ISSUE, 0.0), [met(ISSUE - timedelta(days=1), 100.0)])
    # t-3 at lead 0 is 09 UTC, 825 h after 08-01: the previous run's value, offset 100
    assert t2_at(series, "2026-09-04 09:00") == pytest.approx(462.5)
    # from the issue time on, the cycle's own value, even where the previous run overlaps it
    assert t2_at(series, "2026-09-04 12:00") == pytest.approx(362.8)
    assert series.previous_issue == ISSUE - timedelta(days=1)
    assert not series.degraded.any()


def test_the_most_recent_previous_run_covering_the_history_is_used():
    two_back, one_back = ISSUE - timedelta(days=2), ISSUE - timedelta(days=1)
    both = [met(two_back, 200.0), met(one_back, 100.0), met(ISSUE + timedelta(days=1), 900.0)]
    assert assemble_cycle(met(ISSUE, 0.0), both).previous_issue == one_back
    # without the run of the day before, the one two days back still reaches 12 UTC today
    alone = assemble_cycle(met(ISSUE, 0.0), [met(two_back, 200.0)])
    assert alone.previous_issue == two_back
    assert t2_at(alone, "2026-09-04 00:00") == pytest.approx(480.0 + 81.6)


def test_without_a_covering_previous_run_the_first_hour_is_repeated_and_flagged():
    # three days back ends at 12 UTC yesterday: it does not cover this morning
    series = assemble_cycle(met(ISSUE, 0.0), [met(ISSUE - timedelta(days=3), 300.0)])
    assert series.previous_issue is None
    first = 280.0 + 82.8  # the cycle's lead 0
    assert t2_at(series, "2026-09-04 09:00") == pytest.approx(first)
    assert t2_at(series, "2026-09-04 00:00") == pytest.approx(first)
    times = pd.DatetimeIndex(series.ds.time.values)
    # the estimated hours of the first date, leads 0-11, are the ones the fallback touches
    expected = (series.lead >= 0) & (times < pd.Timestamp("2026-09-05"))
    np.testing.assert_array_equal(series.degraded, expected)
    assert series.degraded.sum() == 12


def day_mean_at(series, stamp):
    return float(series.ds.T2_DAY_MEAN.sel(time=stamp).values[0, 0])


def test_each_date_gets_its_day_mean_and_the_last_one_the_last_24_hours():
    series = assemble_cycle(met(ISSUE, 0.0), [met(ISSUE - timedelta(days=1), 100.0)])
    # 09-04: 00-11 UTC from the previous run (mean 462.15), 12-23 from the cycle (363.35)
    assert day_mean_at(series, "2026-09-04 12:00") == pytest.approx(412.75)
    assert day_mean_at(series, "2026-09-04 23:00") == pytest.approx(412.75)
    # 09-05, all inside the cycle: hours 840-863 after 08-01, mean 85.15
    assert day_mean_at(series, "2026-09-05 00:00") == pytest.approx(365.15)
    # 09-06 holds only 00-12 UTC: the mean of leads +25..+48, 09-05 13 UTC to 09-06 12 UTC
    assert day_mean_at(series, "2026-09-06 00:00") == pytest.approx(366.45)
    assert day_mean_at(series, "2026-09-06 12:00") == pytest.approx(366.45)


def test_without_a_previous_run_the_first_date_mean_is_the_cycles_hours_only():
    series = assemble_cycle(met(ISSUE, 0.0), [])
    assert day_mean_at(series, "2026-09-04 12:00") == pytest.approx(363.35)
    assert day_mean_at(series, "2026-09-06 06:00") == pytest.approx(366.45)


@pytest.mark.parametrize("bad", [dict(aligned=False), dict(split=True)])
def test_a_met_outside_the_aligned_chain_is_refused_as_cycle_or_as_history(bad):
    previous = ISSUE - timedelta(days=1)
    with pytest.raises(ValueError, match="aligned chain"):
        assemble_cycle(met(ISSUE, 0.0, **bad), [met(previous, 100.0)])
    with pytest.raises(ValueError, match="aligned chain"):
        assemble_cycle(met(ISSUE, 0.0), [met(previous, 100.0, **bad)])


# A UTM 33N grid of 3 m pixels near Napoli, under a WRF-like MET grid that encloses it.
CRS_UTM = CRS.from_epsg(32633)
TRANSFORM = from_origin(430000.0, 4530000.0, 3.0, 3.0)
CORE = Window(64, 64, 128, 128)  # col, row, width, height: the core of the patch at (0, 0)


def uniform_met(issue, **values):
    """A MET whose fields are uniform and constant: T2 300 K, RH 50, PSURF 101300 Pa,
    SWDOWN 800, LWDOWN 350, U10 3, V10 4, UHI_CYCLE 0.5 unless given."""
    fields = dict(T2=300.0, RH=50.0, PSURF=101300.0, SWDOWN=800.0, LWDOWN=350.0)
    fields |= dict(U10=3.0, V10=4.0, UHI_CYCLE=0.5) | values
    ds = met(issue, 0.0)
    shape = ds.T2.shape
    for name, value in fields.items():
        ds[name] = (("time", "lat", "lon"), np.full(shape, value))
    return ds.assign_coords(lat=[40.8, 41.0], lon=[14.0, 14.4])


def test_uniform_fields_reach_the_vector_as_glide_sol_converts_them():
    series = assemble_cycle(uniform_met(ISSUE, RH=120.0, LWDOWN=-5.0), [])
    forcing = core_forcing(series, TRANSFORM, CRS_UTM, CORE)
    assert forcing.t2m_c == pytest.approx(26.85)
    assert forcing.rh == pytest.approx(100.0)  # clipped to 0-100, as `_MetTileGrid.sample`
    assert forcing.psfc_kpa == pytest.approx(101.3)
    assert forcing.swdown == pytest.approx(800.0)
    assert forcing.lwdown == pytest.approx(0.0)  # radiation clipped at 0
    assert forcing.uhi_cycle == pytest.approx(0.5)
    assert forcing.rc_wind_speed == pytest.approx(5.0)
    # from-direction of a wind blowing toward north-east (u 3, v 4): from the south-west
    assert forcing.wind_dir_sin == pytest.approx(-0.6)
    assert forcing.wind_dir_cos == pytest.approx(-0.8)
    assert forcing.t2m_day_mean_c == pytest.approx(26.85)
    np.testing.assert_array_equal(forcing.times, series.ds.time.values)


def test_the_sun_is_placed_at_the_centre_of_the_core():
    forcing = core_forcing(assemble_cycle(uniform_met(ISSUE), []), TRANSFORM, CRS_UTM, CORE)
    # the core spans pixels 64-191: its centre is x 430384, y 4529616 in UTM 33N (pyproj)
    assert forcing.lat == pytest.approx(40.914691, abs=1e-6)
    assert forcing.lon == pytest.approx(14.173308, abs=1e-6)


def test_a_field_varying_across_the_met_grid_is_read_at_the_core_not_at_a_cell():
    ds = uniform_met(ISSUE)
    # T2 rises 10 K from lon 14.0 to 14.4: 304.3327 K at the core centre's lon 14.173308
    ds["T2"] = ds.T2 * 0 + 300.0 + 10.0 * (ds.lon - 14.0) / 0.4
    forcing = core_forcing(assemble_cycle(ds, []), TRANSFORM, CRS_UTM, CORE)
    assert forcing.t2m_c == pytest.approx(31.1827, abs=1e-3)
    other = core_forcing(assemble_cycle(ds, []), TRANSFORM, CRS_UTM, Window(3064, 64, 128, 128))
    assert other.t2m_c[0] - forcing.t2m_c[0] == pytest.approx(10.0 * 9000 / 0.4 / 84_300, rel=0.02)


def test_a_faulty_met_that_is_not_chosen_does_not_block_the_cycle():
    # an older, non-aligned MET in the archive: superseded by the day before's, never read
    older = met(ISSUE - timedelta(days=2), 200.0, aligned=False)
    series = assemble_cycle(met(ISSUE, 0.0), [older, met(ISSUE - timedelta(days=1), 100.0)])
    assert series.previous_issue == ISSUE - timedelta(days=1)


def unstitched(issue, run_offset):
    """A MET whose own previous run no longer exists: not stitched, its 12 UTC step dropped,
    48 steps from 13 UTC (the 2026-08-03 MET, Zonato 2026-11-26)."""
    ds = met(issue, run_offset).isel(time=slice(1, None))
    ds.attrs["stitched_previous_cycle"] = "none; start step dropped"  # as the real file says
    ds.attrs["run_start_utc"] = f"{issue + timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}"
    return ds


def test_the_unstitched_met_of_2026_08_03_is_the_declared_history_of_2026_08_04():
    """ADR 0017, amendment of 2026-12-01: used as it is, so the cycle is not degraded."""
    issue = datetime(2026, 8, 4, 12)
    series = assemble_cycle(met(issue, 0.0), [unstitched(issue - timedelta(days=1), 100.0)])
    assert series.previous_issue == issue - timedelta(days=1)
    assert not series.degraded.any()
    assert t2_at(series, "2026-08-04 09:00") == pytest.approx(280 + 100 + 8.1)  # previous run


def test_any_other_unstitched_met_is_still_refused_as_history():
    previous = ISSUE - timedelta(days=1)
    with pytest.raises(ValueError, match="aligned chain"):
        assemble_cycle(met(ISSUE, 0.0), [unstitched(previous, 100.0)])
