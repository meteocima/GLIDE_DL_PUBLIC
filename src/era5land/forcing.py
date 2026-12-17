"""The forcing of one city as GLIDE-SOL reads it, and the meteorological vector (ADR 0011).

The reference forcing is one ERA5-Land point per city. GLIDE-SOL reads T2M, RH2M,
PSFC, SWDOWN, LWDOWN, the **roughness-corrected** U10M/V10M and, when present,
UHI_CYCLE; it does not read SKT or the uncorrected wind
(`docs/research/era5land_reference.md` §6.2).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pvlib.solarposition import spa_python


@dataclass
class Forcing:
    times: np.ndarray  # datetime64[ns], UTC
    lat: float
    lon: float
    t2m_c: np.ndarray
    rh: np.ndarray
    psfc_kpa: np.ndarray
    swdown: np.ndarray
    lwdown: np.ndarray
    rc_wind_speed: np.ndarray  # roughness-corrected (CONTEXT.md)
    wind_dir_sin: np.ndarray  # meteorological from-direction, 0 = from north, clockwise
    wind_dir_cos: np.ndarray
    uhi_cycle: np.ndarray
    sun_elevation: np.ndarray  # degrees, at the stamp minus half an hour (GLIDE-SOL)
    sun_azimuth: np.ndarray
    # Day-level terms, one value per hour (ADR 0011 amendment of 2026-10-15):
    t2m_day_mean_c: np.ndarray  # mean T2M of the UTC date: GLIDE-SOL's water temperature
    sun_max_elevation_day: np.ndarray  # GLIDE-SOL's `altmax`
    hours_since_sunrise: np.ndarray  # UTC hour minus GLIDE-SOL's `SNUP`
    day_of_year_sin: np.ndarray  # GLIDE-SOL's `jday`, as an angle 2π·doy/365.25
    day_of_year_cos: np.ndarray


# GLIDE-SOL computes the sun at the stamp minus half a timestep (sun_position.py:970-973).
SUN_OFFSET = np.timedelta64(30, "m")
# Hours around the predicted one (ADR 0011, amended 2026-10-15): GLIDE-SOL carries
# state from hour to hour only through the ground-emission delay filter, which
# weighs hour t-k by 0.75 * 0.25**k (solweig.py:465-467): 1 % at t-3.
WINDOW = (-3, 0)
SERIES = [
    "t2m_c",
    "rh",
    "psfc_kpa",
    "swdown",
    "lwdown",
    "rc_wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
    "uhi_cycle",
]
DAY_TERMS = [
    "t2m_day_mean_c",
    "sun_max_elevation_day",
    "hours_since_sunrise",
    "day_of_year_sin",
    "day_of_year_cos",
]


def load_forcing(path: Path, require_uhi: bool = True) -> Forcing:
    """Read one city's forcing.

    The first reference delivery has no UHI_CYCLE and GLIDE-SOL ran it with zeros;
    `require_uhi=False` reproduces that, and is the only way to get zeros — a forcing
    meant to carry the UHI term must not lose it in silence.
    """
    with xr.open_dataset(path) as ds:
        if "UHI_CYCLE" not in ds and require_uhi:
            raise KeyError(
                f"UHI_CYCLE missing from {path}; pass require_uhi=False for the first delivery"
            )
        cell = cell_series(ds)
        times = ds.time.values
        return build_forcing(
            times,
            lat=float(ds.lat.values[0]),
            lon=float(ds.lon.values[0]),
            t2m_day_mean_c=day_mean(times, cell["t2m_c"]),
            **cell,
        )


def cell_series(ds: xr.Dataset) -> dict:
    """The hourly series GLIDE-SOL reads from one ERA5-Land cell, in the units of `Forcing`,
    plus `wind_from` (meteorological from-direction, radians) for `build_forcing`. Without
    UHI_CYCLE (the first delivery) the term is zero. Shared by the reference
    (`load_forcing`) and the ERA5-Land side of the forcing axis
    (`cycle_forcing.Era5LandCycleHours`), so the two read ERA5-Land identically."""
    n = ds.sizes["time"]

    def flat(name):
        return ds[name].values.reshape(n).astype("float64")

    u, v = flat("U10M"), flat("V10M")
    return {
        "t2m_c": flat("T2M") - 273.15,
        "rh": flat("RH2M"),
        "psfc_kpa": flat("PSFC") / 1000.0,
        "swdown": flat("SWDOWN"),
        "lwdown": flat("LWDOWN"),
        "rc_wind_speed": np.hypot(u, v),
        # Direction the wind comes from: the vector points the other way.
        "wind_from": np.arctan2(-u, -v),
        "uhi_cycle": flat("UHI_CYCLE") if "UHI_CYCLE" in ds else np.zeros(n),
    }


def build_forcing(times, lat, lon, *, wind_from, **series) -> Forcing:
    """A `Forcing` from its hourly series, with the solar geometry and the day-level terms
    computed at (`lat`, `lon`): the same terms whether the forcing is one ERA5-Land cell or
    a forecast cycle averaged over a patch core (`cycle_forcing.core_forcing`).
    `wind_from` is the meteorological from-direction in radians."""
    elevation, azimuth = solar_geometry(times - SUN_OFFSET, lat, lon)
    return Forcing(
        times=times,
        lat=lat,
        lon=lon,
        wind_dir_sin=np.sin(wind_from),
        wind_dir_cos=np.cos(wind_from),
        sun_elevation=elevation,
        sun_azimuth=azimuth,
        sun_max_elevation_day=day_max_sun_elevation(times, lat, lon),
        hours_since_sunrise=hours_since_sunrise(times, lat),
        day_of_year_sin=np.sin(day_angle(times)),
        day_of_year_cos=np.cos(day_angle(times)),
        **series,
    )


def day_mean(times, values):
    """Each hour gets the mean of `values` over its UTC date, as GLIDE-SOL's water
    temperature (`utci_process.py:1839-1848`): every hour of the date the series holds,
    future ones included."""
    dates = pd.DatetimeIndex(times).normalize()
    return pd.Series(values).groupby(dates).transform("mean").to_numpy()


def day_max_sun_elevation(times, lat, lon):
    """GLIDE-SOL's `altmax` for each hour's UTC date (`sun_position.py:948-968`): the sun
    elevation in 15-min steps from 10:15 UTC, kept while it does not decrease."""
    dates = pd.DatetimeIndex(times).normalize()
    days = dates.unique()
    steps = pd.to_timedelta(10, "h") + pd.to_timedelta(15, "min") * np.arange(1, 17)
    grid = (days.to_numpy()[:, None] + np.asarray(steps)[None, :]).ravel()
    elevation = solar_geometry(grid, lat, lon)[0].reshape(len(days), len(steps))
    falls = np.diff(elevation, axis=1) < 0
    if not falls.any(axis=1).all():
        raise ValueError("the sun is still rising at 14:00 UTC; the search window is too short")
    altmax = elevation[np.arange(len(days)), falls.argmax(axis=1)]
    return pd.Series(altmax, index=days).reindex(dates).to_numpy()


def day_angle(times):
    """GLIDE-SOL's `jday` (day of year of the stamp's UTC date, `sun_position.py:988-990`)
    as an angle. GLIDE-SOL reads it every sunlit hour: sun distance in the clearness
    index and the Reindl split (`solweig.py:983-989`), Perez's day angle
    (`solweig.py:1362-1363`). Dates mirrored about the solstice have nearly the same sun,
    so nothing else in the vector tells them apart."""
    return 2.0 * np.pi * pd.DatetimeIndex(times).dayofyear.to_numpy() / 365.25


def hours_since_sunrise(times, lat):
    """UTC hour minus GLIDE-SOL's sunrise `SNUP = 12 - DAYL/2` (`solweig.py:60-80`),
    the phase of its ground-temperature wave (`solweig.py:2130`). GLIDE-SOL mixes the UTC
    hour with this solar-time sunrise; the emulator reproduces it, it does not fix it."""
    t = pd.DatetimeIndex(times)
    dec = -23.45 * np.cos(2.0 * np.pi * (t.dayofyear.to_numpy() + 10.0) / 365.0)
    soc = np.clip(np.tan(np.radians(dec)) * np.tan(np.radians(lat)), -1.0, 1.0)
    snup = 12.0 - (12.0 + 24.0 * np.arcsin(soc) / np.pi) / 2.0
    return t.hour.to_numpy() + t.minute.to_numpy() / 60.0 - snup


def meteorological_conditioning(forcing: Forcing, t: int, window: tuple = WINDOW) -> tuple:
    """The meteorological conditioning for the hour at index `t`, and its entry names.

    Every forcing series and the solar geometry at each hour of the window, then the
    day-level terms of the hour's UTC date (`DAY_TERMS`): exactly the forcing GLIDE-SOL
    uses for that hour (ADR 0011, amended 2026-10-15).
    """
    values = []
    for lag in range(window[0], window[1] + 1):
        i = t + lag
        if not 0 <= i < len(forcing.times):
            raise IndexError(f"window hour {i} outside the forcing series")
        values += [float(getattr(forcing, name)[i]) for name in SERIES]
        azimuth = np.radians(forcing.sun_azimuth[i])
        values += [float(forcing.sun_elevation[i]), float(np.sin(azimuth)), float(np.cos(azimuth))]
    values += [float(getattr(forcing, name)[t]) for name in DAY_TERMS]
    return np.asarray(values, dtype="float32"), conditioning_names(window)


def has_conditioning(forcing: Forcing, rows: np.ndarray) -> np.ndarray:
    """Which forcing rows (-1 = not in the forcing) have their whole window in the series."""
    rows = np.asarray(rows)
    return (rows >= 0) & (rows + WINDOW[0] >= 0) & (rows + WINDOW[1] < len(forcing.times))


def conditioning_names(window: tuple = WINDOW) -> list:
    """The entry names of `meteorological_conditioning`, in vector order."""
    names = []
    for lag in range(window[0], window[1] + 1):
        names += [f"{name}_{lag:+d}h" for name in SERIES]
        names += [f"sun_{v}_{lag:+d}h" for v in ("elevation", "azimuth_sin", "azimuth_cos")]
    return names + DAY_TERMS


def solar_geometry(times, lat, lon, altitude=0.0, pressure_hpa=1010.0, temperature_c=10.0):
    """Apparent solar elevation and azimuth (degrees; azimuth from north, clockwise).

    NREL SPA (Reda & Andreas 2004), the algorithm GLIDE-SOL's `sun_position.py` ports.
    `times` are UTC. The defaults make SPA's refraction factor (P/1010)(283/(273+T))
    equal to 1, which is GLIDE-SOL's unscaled Saemundsson correction: in daylight the
    elevations agree within 0.0006°, against 0.0012° with pvlib's own defaults at low
    sun. Below the horizon the two treat refraction differently; that does not matter,
    as there are no shadows at night.
    """
    index = pd.DatetimeIndex(np.asarray(times, dtype="datetime64[ns]"), tz="UTC")
    pos = spa_python(
        index, lat, lon, altitude=altitude, pressure=pressure_hpa * 100.0, temperature=temperature_c
    )
    return pos["apparent_elevation"].to_numpy(), pos["azimuth"].to_numpy()
