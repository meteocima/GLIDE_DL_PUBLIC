"""The nighttime urban heat island cycle GLIDE-SOL adds to its forcing (`UHI_CYCLE`, K), as
GLIDE-SOL's `uhi.add_uhi_indicator` and FORECAST_UTCI's copy of it compute it at the
training and forecast chains' commits (the two differ only in variable names and in two
equivalent spellings: GLIDE-DL keeps one).

Per day, a maximum intensity (SW_daily / ρc_p · DTR³ / U)^¼ from the mean shortwave, the
diurnal temperature range and the mean wind (at least 0.5 m/s); per night (noon to noon), a
half-sine of that amplitude from 4 h before the first night hour to 2 h after the last;
zero by day."""

import numpy as np
import xarray as xr

RHO_CP = 1.225 * 1005.0  # J m-3 K-1
NIGHT_SW = 5.0  # W m-2: an hour is night at or below this shortwave
MIN_WIND = 0.5  # m s-1
BEFORE, AFTER = 4, 2  # hours the half-sine extends before the night and after it


def _night_profile(sw, amplitude, night):
    """The half-sine of each night of one cell's series; `sw` is −1 at night."""
    out = np.zeros_like(sw, dtype=float)
    valid = np.isfinite(sw) & np.isfinite(amplitude) & np.isfinite(night)
    dark = valid & (sw <= 0)
    if not dark.any():
        return out
    for nid in np.unique(night[valid]):
        members = np.flatnonzero(night == nid)
        nights = members[dark[members]]
        if nights.size == 0:
            continue
        start = int(max(0, nights.min() - BEFORE))
        end = int(min(sw.size, nights.max() + 1 + AFTER))
        amp = amplitude[members]
        amp = amp[np.isfinite(amp)]
        if end <= start or amp.size == 0 or float(np.mean(amp)) <= 0:
            continue
        out[start:end] = float(np.mean(amp)) * np.maximum(
            np.sin(np.linspace(0, np.pi, end - start)), 0.0
        )
    return out


def uhi_cycle(ds: xr.Dataset, temperature: str, wind: xr.DataArray) -> xr.DataArray:
    """`UHI_CYCLE` (time, lat, lon) for hourly `ds` holding `SWDOWN` (W m-2) and the 2 m
    temperature `temperature` (K), with the 10 m `wind` speed (m s-1) the cycle is
    normalized by (GLIDE-SOL: the forcing's wind before the roughness scaling)."""
    sw = ds["SWDOWN"].clip(min=0).astype(float)
    t2 = ds[temperature].astype(float)
    ws = wind.astype(float)
    if "time" in ws.dims:
        ws = ws.reindex(time=ds.time)
    ws = ws.clip(min=MIN_WIND)
    night = sw <= NIGHT_SW

    daily = "1D"
    sdown = (sw / RHO_CP).resample(time=daily).mean()
    dtr = t2.resample(time=daily).max() - t2.resample(time=daily).min()
    ws_night, ws_day = ws.where(night), ws.where(~night)
    counted = ws_night.resample(time=daily).count() + ws_day.resample(time=daily).count()
    mean_wind = (
        ws_night.resample(time=daily).sum(min_count=1)
        + ws_day.resample(time=daily).sum(min_count=1)
    ) / counted.where(counted > 0)
    mean_wind = mean_wind.where(np.isfinite(mean_wind), ws.resample(time=daily).mean())
    mean_wind = mean_wind.where((mean_wind >= MIN_WIND) & np.isfinite(mean_wind), MIN_WIND)

    driver = sdown * dtr**3
    numerator = (driver / mean_wind).where(np.isfinite(driver / mean_wind), 0).clip(min=0)
    amplitude = (numerator**0.25).fillna(0).reindex(time=ds.time, method="ffill").fillna(0)
    night_id = (ds["time"] - np.timedelta64(12, "h")).dt.floor("1D").astype("int64")
    cycle = xr.apply_ufunc(
        _night_profile,
        xr.where(night, -1.0, sw),
        amplitude,
        night_id,
        input_core_dims=[["time"], ["time"], ["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
    ).fillna(0)
    if "lat" in cycle.dims:
        cycle = cycle.transpose("time", "lat", "lon", ...)
    cycle.attrs.update(
        units="K",
        long_name="Nighttime urban heat island intensity (asymmetric SWDOWN-based, wind-normalized)",
        standard_name="urban_heat_island_intensity",
    )
    return cycle.rename("UHI_CYCLE")
