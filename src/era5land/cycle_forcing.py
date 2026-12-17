"""The forcing of one WRF-Italy forecast cycle as the emulator reads it (ADR 0011, amendment of
2026-11-11; issue #52).

A cycle's MET covers its issue time to +48 h on the WRF grid. The emulator's conditioning
also needs hours before the issue time: t-1..t-3 at leads 0-2, and the earlier hours of the
first UTC date for that date's mean T2M (GLIDE-SOL's water temperature). They come from the
most recent previous cycle available at issue time (only its MET is needed, so a cycle that
was never solved serves); without one, the rule of ADR 0011 "Edges"
applies (the first hour repeated, the partial-date mean) and the hours it touches are flagged
degraded.

Every MET read here, a user's gridded MET included (`prepare_user_city.py --met/--nwp`), must be
of the aligned chain (`met_problems`); the cycles' verifier (`forecast_cycles.check_cycle`)
applies the same checks among its own (issue #64).
"""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.windows import Window

from src.era5land.forcing import (
    WINDOW,
    Forcing,
    build_forcing,
    cell_series,
    meteorological_conditioning,
)
from src.era5land.forecast_height import axis_weights, bilinear, lonlat_transformer, pixel_lonlat
from src.era5land.physics.wrf_met import ALIGNED_ATTR, ALIGNED_VALUE

HOUR = pd.Timedelta("1h")
# METs used as history although not stitched to their own previous run, whose WRF no longer
# exists: the 12 UTC step is dropped (48 steps from 13 UTC) and UHI_CYCLE differs by up to
# 0.80 K at night in the hours read (ADR 0017, amendment of 2026-12-01).
DECLARED_UNSTITCHED = {datetime(2026, 8, 3, 12)}
# A forecast patch is conditioned on the forcing averaged over its central pixels, the
# core the evaluation scores (ADR 0011, amendment of 2026-11-11).
CONDITIONING_CORE = 128
MET_FILE, PREVIOUS_MET_FILE = "met.nc", "met_previous.nc"  # in a stored cycle's directory
# The ERA5-Land side of the forcing axis, beside them (#54): every hour the conditioning reads.
ERA5LAND_FILE = "era5land.nc"
# GLIDE-SOL forced by ERA5-Land on the cycle, the ERA5-Land side's targets (ADR 0017,
# amendment of 2026-12-01): `ERA5LAND_UTCI_{date}.tif` beside the WRF run's `UTCI_{date}.tif`.
ERA5LAND_TARGET = "ERA5LAND_UTCI"


def cycle_dir_name(issue_time: datetime) -> str:
    """A stored cycle's directory, beside the reference's year directories: `YYYYMMDDHH`."""
    return f"{issue_time:%Y%m%d%H}"


@dataclass
class CycleSeries:
    ds: xr.Dataset  # the MET's fields on its grid, hourly, history included
    issue_time: datetime
    previous_issue: datetime | None  # the cycle the history came from; None = fallback
    lead: np.ndarray  # hours from the issue time, one per `ds.time` (negative: history)
    degraded: np.ndarray  # one per `ds.time`: the hour's inputs used the fallback


def met_problems(met, issue_time: datetime, allow_unstitched: bool = False) -> list:
    """The three corrections of FORECAST_UTCI 7e863a0, as the MET records them;
    `allow_unstitched` waives the stitching for a MET in `DECLARED_UNSTITCHED`."""
    problems = []
    stitched = str(met.attrs.get("stitched_previous_cycle", "none"))
    previous = issue_time - timedelta(days=1)
    if stitched.startswith("none"):
        if not (allow_unstitched and issue_time in DECLARED_UNSTITCHED):
            problems.append(
                "MET not stitched to the previous cycle: first-night UHI and start step biased"
            )
    elif f"rg_wrfita_d03-{previous:%Y%m%d%H%M}_" not in Path(stitched).name:
        problems.append(f"MET stitched to {Path(stitched).name}, not the {previous:%Y-%m-%d} cycle")
    if met.attrs.get(ALIGNED_ATTR) != ALIGNED_VALUE:  # as `physics.wrf_met` writes it
        problems.append("MET fields not averaged with t-1h: sun at t-30 min would not match")
    if {"SWDIFF", "SWDIR"} & set(met.data_vars):
        problems.append("MET carries SWDIFF/SWDIR: a fixed split instead of Reindl")
    return problems


def _declared_unstitched(met: xr.Dataset) -> bool:
    """One of the METs used unstitched by declaration (`DECLARED_UNSTITCHED`): their 12 UTC
    step is dropped, so they start an hour after their issue time, 48 steps."""
    start = pd.Timestamp(met.time.values[0])
    return (start - HOUR).to_pydatetime() in DECLARED_UNSTITCHED and met.sizes["time"] == 48


def _issue(met: xr.Dataset) -> pd.Timestamp:
    start = pd.Timestamp(met.time.values[0])
    return start - HOUR if _declared_unstitched(met) else start


def _require_aligned(met: xr.Dataset) -> None:
    problems = met_problems(met, _issue(met).to_pydatetime(), allow_unstitched=True)
    if problems:
        raise ValueError(f"MET issued {_issue(met)} is not of the aligned chain: {problems}")


def history_start(issue: pd.Timestamp) -> pd.Timestamp:
    """The earliest hour the cycle's conditioning reads: t-3 at lead 0, or 00 UTC of the
    first date, for its day mean."""
    return min(issue + WINDOW[0] * HOUR, issue.normalize())


def assemble_cycle(met: xr.Dataset, candidates: list) -> CycleSeries:
    """The cycle's hourly fields with their history, from the most recent of `candidates`
    (earlier cycles' METs) that was issued before it and covers every history hour. The
    cycle's MET and the one chosen must be of the aligned chain; the others are not read."""
    _require_aligned(met)
    issue = _issue(met)
    start = history_start(issue)
    needed = pd.date_range(start, issue - HOUR, freq="h")
    covering = [
        c
        for c in candidates
        if _issue(c) < issue and pd.DatetimeIndex(c.time.values).isin(needed).sum() == len(needed)
    ]
    previous = max(covering, key=_issue, default=None)
    if previous is not None:
        _require_aligned(previous)
        history = previous.sel(time=needed)
    else:  # ADR 0011 "Edges": the cycle's first hour stands in for every missing one
        history = met.isel(time=[0] * len(needed)).assign_coords(time=needed)
    ds = xr.concat([history, met], dim="time", data_vars="minimal", coords="minimal")
    times = pd.DatetimeIndex(ds.time.values)
    lead = ((times - issue) / HOUR).to_numpy().astype(int)
    real = ~times.isin(needed) if previous is None else np.ones(len(times), dtype=bool)
    ds["T2_DAY_MEAN"] = _day_mean(ds.T2, times, real)
    return CycleSeries(
        ds=ds,
        issue_time=issue.to_pydatetime(),
        previous_issue=None if previous is None else _issue(previous).to_pydatetime(),
        lead=lead,
        degraded=_degraded(times, lead, needed) if previous is None else np.zeros(len(times), bool),
    )


def _day_mean(t2: xr.DataArray, times: pd.DatetimeIndex, real: np.ndarray) -> xr.DataArray:
    """Each hour gets the mean T2 of its UTC date over the hours the forcing really holds
    (not those filled in by the fallback). The last date, which the cycle covers only in
    part, gets the mean of the last 24 hours instead (ADR 0011, amendment of 2026-11-11)."""
    dates = times.normalize()
    out = xr.zeros_like(t2)
    last_date = dates[-1]
    for date in dates.unique():
        on_date = np.asarray(dates == date)
        if date == last_date and times[-1].hour != 23:
            pool = np.arange(len(times)) >= len(times) - 24
        else:
            pool = on_date & real
        out[on_date] = t2[pool].mean("time")
    return out


def _degraded(times: pd.DatetimeIndex, lead: np.ndarray, filled: pd.DatetimeIndex) -> np.ndarray:
    """The estimated hours whose inputs read a filled-in hour: through the window, or through
    the mean of their date."""
    filled_dates = set(filled.normalize())
    reaches = np.zeros(len(times), dtype=bool)
    for lag in range(WINDOW[0], 0):
        reaches |= (times + lag * HOUR).isin(filled)
    same_date = np.asarray([d in filled_dates for d in times.normalize()])
    return (lead >= 0) & (reaches | same_date)


def core_forcing(series: CycleSeries, transform, crs, core) -> Forcing:
    """The cycle's forcing over one patch core (a rasterio `Window` of the city grid), as a
    `Forcing` whose hours are `series.ds.time`.

    Each field is interpolated onto every core pixel as GLIDE-SOL's `_MetTileGrid.sample`
    does (`utci_process.py:209-255` at `4822883`: T2 to °C, RH clipped to 0-100, PSURF to
    kPa, radiation clipped at 0, wind speed `hypot(U10, V10)` per pixel), then averaged over
    the core. The wind direction comes from the core-mean (U10, V10); the sun and the
    day-level terms are computed at the core's centre."""
    rows, cols = int(core.height), int(core.width)
    lon, lat = pixel_lonlat(
        transform * transform.translation(core.col_off, core.row_off), crs, (rows, cols)
    )
    ds = series.ds
    weights = (
        *axis_weights(np.asarray(ds.lat.values, dtype=np.float64), lat),
        *axis_weights(np.asarray(ds.lon.values, dtype=np.float64), lon),
    )

    def pixels(name):  # [time, rows, cols]
        field = ds[name].transpose("time", "lat", "lon").values
        return bilinear(np.asarray(field, dtype=np.float64), weights)

    def mean(a):
        return a.reshape(len(a), -1).mean(axis=1)

    u, v = pixels("U10"), pixels("V10")
    x, y = transform * (core.col_off + cols / 2, core.row_off + rows / 2)
    centre_lon, centre_lat = lonlat_transformer(crs).transform(x, y)
    return build_forcing(
        ds.time.values,
        lat=float(centre_lat),
        lon=float(centre_lon),
        t2m_c=mean(pixels("T2")) - 273.15,
        rh=mean(np.clip(pixels("RH"), 0.0, 100.0)),
        psfc_kpa=mean(pixels("PSURF")) / 1000.0,
        swdown=mean(np.clip(pixels("SWDOWN"), 0.0, None)),
        lwdown=mean(np.clip(pixels("LWDOWN"), 0.0, None)),
        rc_wind_speed=mean(np.hypot(u, v)),
        wind_from=np.arctan2(-mean(u), -mean(v)),
        uhi_cycle=mean(pixels("UHI_CYCLE")),
        t2m_day_mean_c=mean(pixels("T2_DAY_MEAN")) - 273.15,
    )


class CycleHours:
    """The drawable hours of one stored cycle (`cycle_dir`, as `ingest_forecast_cycles.py`
    writes it): every lead the forcing covers, 0..48. The conditioning of a patch whose
    top-left pixel is `origin` is read over its central `core` pixels (`core_forcing`)."""

    def __init__(
        self, cycle_dir: Path | None, transform, crs, patch: int, core: int, met=None, previous=None
    ):
        """From a stored cycle's directory, or, when `cycle_dir` is None, from the files `met`
        and `previous` (the run of the day before, if any): a user city's (ADR 0020)."""
        if cycle_dir is not None:
            cycle_dir = Path(cycle_dir)
            met, previous = cycle_dir / MET_FILE, cycle_dir / PREVIOUS_MET_FILE
            previous = previous if previous.exists() else None
        self.series = assemble_cycle(
            xr.load_dataset(met), [xr.load_dataset(previous)] if previous is not None else []
        )
        self.transform, self.crs, self.patch, self.core = transform, crs, patch, core
        self.rows = np.flatnonzero(self.series.lead >= 0)
        self.times = self.series.ds.time.values[self.rows]
        self._cycle = pd.Timestamp(self.series.issue_time).isoformat()

    @classmethod
    def from_files(cls, met: Path, previous: Path | None, transform, crs, patch: int, core: int):
        """The hours of a MET anywhere, with the MET of the run of the day before if any."""
        return cls(None, transform, crs, patch, core, met=Path(met), previous=previous)

    def window_forcing(self, k, origin) -> Forcing:
        """The forcing of hour `k`'s conditioning window (t-3..t) over the core of the patch
        whose top-left pixel is `origin`."""
        t = int(self.rows[k])
        window = replace(self.series, ds=self.series.ds.isel(time=slice(t + WINDOW[0], t + 1)))
        offset = (self.patch - self.core) // 2
        core = Window(origin[1] + offset, origin[0] + offset, self.core, self.core)
        return core_forcing(window, self.transform, self.crs, core)

    def vector(self, k, origin) -> np.ndarray:
        return meteorological_conditioning(self.window_forcing(k, origin), -WINDOW[0])[0]

    def extras(self, k) -> dict:
        t = int(self.rows[k])
        return {
            "lead": int(self.series.lead[t]),
            "degraded": bool(self.series.degraded[t]),
            "cycle": self._cycle,
        }


class Era5LandCycleHours:
    """The ERA5-Land side of the forcing axis on one stored cycle (ADR 0017, third
    amendment of 2026-11-11; #54): the WRF cycle's hours, labels (`lead`, `degraded`,
    `cycle`) and sun, with the meteorology of `era5land` (`ERA5LAND_FILE`, one ERA5-Land
    cell, as `forecast_store.ingest_era5land_side` writes it).

    Only the meteorological source changes. The nine forcing series and the day-mean T2 are
    ERA5-Land's, read as `forcing.load_forcing` reads the reference (uniform over the
    domain, as in training); the day mean follows the cycles' rule (`_day_mean`: the whole
    first date, the last 24 hours on the last). The sun and the other astronomical terms
    stay those of the WRF side, at the patch core's centre, so the primary stratum
    (`daytime`, read from the vector's sun) is the same pixel-hours on both sides, as
    `protocol.paired_spread_ratio` requires (user decision of 2026-11-23)."""

    def __init__(self, wrf: CycleHours, era5land: xr.Dataset):
        self.wrf, self.times = wrf, wrf.times
        times = pd.DatetimeIndex(wrf.series.ds.time.values)
        if len(missing := times.difference(pd.DatetimeIndex(era5land.time.values))):
            raise ValueError(f"ERA5-Land side lacks hours {list(missing.strftime('%Y-%m-%d %H'))}")
        if "UHI_CYCLE" not in era5land:
            raise KeyError("UHI_CYCLE missing from the ERA5-Land side")
        era = era5land.sel(time=times)
        cell = cell_series(era)
        wind_from = cell.pop("wind_from")
        day_mean = _day_mean(era.T2M, times, np.ones(len(times), dtype=bool))
        self.meteorology = cell | {
            "wind_dir_sin": np.sin(wind_from),
            "wind_dir_cos": np.cos(wind_from),
            "t2m_day_mean_c": day_mean.values.reshape(len(times)).astype("float64") - 273.15,
        }

    def vector(self, k, origin) -> np.ndarray:
        t = int(self.wrf.rows[k])
        rows = slice(t + WINDOW[0], t + 1)
        forcing = replace(
            self.wrf.window_forcing(k, origin),
            **{name: values[rows] for name, values in self.meteorology.items()},
        )
        return meteorological_conditioning(forcing, -WINDOW[0])[0]

    def extras(self, k) -> dict:
        return self.wrf.extras(k)
