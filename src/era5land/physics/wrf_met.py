"""A city's MET for one WRF run, as FORECAST_UTCI builds it (`city_inputs._prepare_meteo_for_city`
at the forecast chain's commit, source "wrf", grid "multi"): the WRF cells whose area meets
the city's box, the run's start step replaced by the last 24 hours of the run of the day
before (at the start step WRF has not run its radiation yet), every field averaged with the
hour before (humidity as dew point, wind at the mean speed along the mean vector), the 10 m
wind scaled from WRF's mean roughness to the city's, and the urban heat island cycle.

Only what WRF-Italy's regridded output needs is kept: a regular lat/lon grid and WRF's
variable names. Any hourly NWP output on such a grid is read the same way if it has
T2 (K), one of RH2 (%), Q2 (kg/kg, with PSFC) or TD2 (dew point, K), PSFC (Pa), SWDOWN and
GLW (W m-2, instantaneous at the stamp, as WRF writes them: they are averaged with the hour
before here, so that they stand for the hour ending at the stamp, as ERA5-Land's do), U10
and V10 (m s-1), HGT (m) and ZNT (m, the model's roughness; else pass `z0_ref`).
Nothing is assumed silently: a missing roughness raises, and a run without the run of the
day before loses its start step with a warning."""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.era5land.physics.uhi import uhi_cycle

DIMS = {"latitude": "lat", "longitude": "lon"}
RENAMES = {
    "PSFC": "PSURF",
    "GLW": "LWDOWN",
    "RH2": "RH",
    "RH2M": "RH",
    "RELHUM": "RH",
    "RELATIVE_HUMIDITY": "RH",
}
ALIGNED = ("T2", "DEWPOINT", "PSURF", "SWDOWN", "LWDOWN")
ALIGNED_ATTR = "instantaneous_fields_time"
ALIGNED_VALUE = "mean of t-1h and t, matching hour-ending radiation"
OUTPUT = (
    "T2", "RH", "SWDOWN", "SWDIR", "SWDIFF", "HGT", "LWDOWN", "PSURF",
    "U10", "V10", "WIND10M", "WDIR10M", "Z0", "UHI_CYCLE",
)  # fmt: skip


def _axis_cells(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Which cells along one axis have an area (halfway to their neighbours) meeting
    [lower, upper]."""
    if values.size <= 1:
        return (values >= lower) & (values <= upper)
    order = np.argsort(values)
    v = values[order]
    edges = np.empty(v.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (v[:-1] + v[1:])
    edges[0] = v[0] - (edges[1] - v[0])
    edges[-1] = v[-1] + (v[-1] - edges[-2])
    hit = np.zeros(values.size, dtype=bool)
    hit[order] = (edges[1:] >= lower) & (edges[:-1] <= upper)
    return hit


def city_cells(ds: xr.Dataset, box: tuple) -> xr.Dataset:
    """The cells of `ds` whose area meets `box` = (min_lat, max_lat, min_lon, max_lon)."""
    min_lat, max_lat, min_lon, max_lon = box
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lats, lons = ds[lat_name], ds[lon_name]
    if lats.ndim != 1 or lons.ndim != 1:
        raise ValueError("the forcing must be on a regular lat/lon grid (1-D coordinates)")
    rows = _axis_cells(np.asarray(lats.values, dtype=float), min_lat, max_lat)
    cols = _axis_cells(np.asarray(lons.values, dtype=float), min_lon, max_lon)
    return ds.isel({lat_name: np.where(rows)[0], lon_name: np.where(cols)[0]})


def _relative_humidity(q2, t2, psfc):
    """RH (%) from WRF's mixing ratio, temperature and pressure (Bolton's saturation)."""
    q, t, p = q2.astype(float), t2.astype(float), psfc.astype(float)
    e = (q * p) / (0.622 + q)
    tc = t - 273.15
    return (100.0 * e / (611.2 * np.exp((17.67 * tc) / (tc + 243.5)))).clip(0.0, 100.0)


def wrf_names(ds: xr.Dataset) -> xr.Dataset:
    """WRF's names as GLIDE-SOL's MET has them: PSURF, LWDOWN (and LDOWN), RH in %, Z0."""
    if "time" not in ds.dims:
        raise ValueError("the forcing must have a `time` dimension")
    ds = ds.rename({k: v for k, v in DIMS.items() if k in ds.coords or k in ds.dims})
    ds = ds.rename(
        {k: v for k, v in RENAMES.items() if k in ds.data_vars and v not in ds.data_vars}
    )
    if "RH" in ds.data_vars:
        if set(ds["RH"].dims) <= {"time", "lat", "lon"}:
            ds["RH"] = ds["RH"].astype(float).clip(0.0, 100.0)
            ds["RH"].attrs.setdefault("units", "%")
        else:
            ds = ds.drop_vars("RH")
    if "RH" not in ds.data_vars and {"Q2", "T2", "PSURF"} <= set(ds.data_vars):
        ds["RH"] = _relative_humidity(ds["Q2"], ds["T2"], ds["PSURF"])
        ds["RH"].attrs.update({"units": "%", "long_name": "Relative humidity at 2 m"})
    if "RH" not in ds.data_vars and {"TD2", "T2"} <= set(ds.data_vars):
        t, td = ds["T2"].astype(float), ds["TD2"].astype(float)
        ds["RH"] = (_saturation(td) / _saturation(t) * 100.0).clip(0.0, 100.0)
        ds["RH"].attrs.update({"units": "%", "long_name": "Relative humidity at 2 m"})
    if "RH" not in ds.data_vars:
        raise ValueError("the forcing has no humidity: RH2, Q2 (with PSFC) or TD2")
    if "Z0" not in ds.data_vars and "ZNT" in ds.data_vars:
        ds["Z0"] = ds["ZNT"].copy(deep=True)
        ds["Z0"].attrs.update({"units": "m", "long_name": "Roughness length"})
    if "LDOWN" not in ds.data_vars and "LWDOWN" in ds.data_vars:
        ds["LDOWN"] = ds["LWDOWN"].copy(deep=True)
    for var, da in ds.data_vars.items():
        if "time" in da.dims:
            order = [d for d in ("time", "lat", "lon") if d in da.dims]
            order += [d for d in da.dims if d not in order]
            if da.dims != tuple(order):
                ds[var] = da.transpose(*order)
    return ds


def run_window(ds: xr.Dataset) -> tuple:
    """The run's first and last hour, from its `run_start_utc`/`run_end_utc` attributes or
    else from its time axis."""
    start, end = ds.attrs.get("run_start_utc"), ds.attrs.get("run_end_utc")
    if start and end:
        try:
            return (
                pd.to_datetime(start, utc=True).tz_convert(None).to_pydatetime(),
                pd.to_datetime(end, utc=True).tz_convert(None).to_pydatetime(),
            )
        except (ValueError, TypeError):
            pass
    times = pd.to_datetime(ds["time"].values)
    return times.min().to_pydatetime(), times.max().to_pydatetime()


def _hourly(ds: xr.Dataset) -> xr.Dataset:
    ds["time"] = pd.to_datetime(ds["time"].values).tz_localize(None).round("h")
    return ds


def stitch_previous(ds, previous, box, run_start) -> xr.Dataset:
    """The run without its start step, preceded by `previous`'s 24 hours up to it."""
    start = pd.Timestamp(run_start).round("h") if run_start else pd.Timestamp(ds["time"].values[0])
    current = ds.sel(time=ds["time"] > np.datetime64(start))
    if previous is None:
        warnings.warn(
            "no run of the day before: the start step is dropped and the first date's "
            "daily terms rest on its afternoon only",
            stacklevel=3,
        )
        current.attrs["stitched_previous_cycle"] = "none; start step dropped"
        return current
    head = _hourly(wrf_names(city_cells(previous, box)))
    head = head.sel(
        time=(head["time"] > np.datetime64(start - pd.Timedelta(hours=24)))
        & (head["time"] <= np.datetime64(start))
    )
    common = [v for v in current.data_vars if v in head.data_vars]
    stitched = xr.concat(
        [head[common], current[common]],
        dim="time",
        data_vars="all",
        coords="minimal",
        compat="override",
        combine_attrs="override",
    )
    stitched.attrs = dict(current.attrs)
    stitched.attrs["stitched_previous_cycle"] = str(
        previous.encoding.get("source", "previous cycle")
    )
    return stitched


def _saturation(t_k):
    return 611.2 * np.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))


def align_with_previous_hour(ds: xr.Dataset) -> xr.Dataset:
    """Kept apart from `era5_forcing.align_with_previous_hour` on purpose: the two upstreams
    differ (here humidity is averaged as dew point and the radiation is averaged too, since
    WRF's is instantaneous), and each must stay bit-identical to its own.

    Every field the mean of t − 1 h and t (a step with no hour before it keeps its own),
    humidity averaged as dew point, the wind at the mean speed along the mean vector."""
    out, work = ds.copy(), ds.copy()
    times = ds["time"].values
    has_previous = np.zeros(times.size, dtype=bool)
    has_previous[1:] = np.diff(times) == np.timedelta64(1, "h")
    has_previous = xr.DataArray(has_previous, dims="time", coords={"time": ds["time"]})
    if {"T2", "RH"} <= set(ds.data_vars):
        t = ds["T2"].astype(float)
        a = np.log((ds["RH"].astype(float).clip(min=1e-3) / 100.0) * _saturation(t) / 611.2)
        work["DEWPOINT"] = (29.65 * a - 17.67 * 273.15) / (a - 17.67)

    def previous(name):
        value = work[name].astype(float)
        return value.shift(time=1).where(has_previous, value)

    for name in ALIGNED:
        if name in work.data_vars:
            out[name] = 0.5 * (work[name].astype(float) + previous(name))
            if name in ds.data_vars:
                out[name].attrs = dict(ds[name].attrs)
    if "DEWPOINT" in out.data_vars:
        out["RH"] = (_saturation(out["DEWPOINT"]) / _saturation(out["T2"]) * 100.0).clip(0.0, 100.0)
        out["RH"].attrs = dict(ds["RH"].attrs)
        out = out.drop_vars("DEWPOINT")
    if {"U10", "V10"} <= set(ds.data_vars):
        u_now, v_now = ds["U10"].astype(float), ds["V10"].astype(float)
        u_prev, v_prev = previous("U10"), previous("V10")
        u_mean, v_mean = 0.5 * (u_now + u_prev), 0.5 * (v_now + v_prev)
        speed = 0.5 * (np.hypot(u_now, v_now) + np.hypot(u_prev, v_prev))
        vector = np.hypot(u_mean, v_mean)
        scale = xr.where(vector > 1e-6, speed / vector, 1.0)
        for name, value in (("U10", u_mean * scale), ("V10", v_mean * scale)):
            out[name] = value
            out[name].attrs = dict(ds[name].attrs)
    out.attrs[ALIGNED_ATTR] = ALIGNED_VALUE
    return out


def scale_wind(ds: xr.Dataset, z0_city: float, z0_ref: float) -> None:
    """The 10 m wind brought from the roughness `z0_ref` to the city's `z0_city`, in place."""
    for name, z0 in (("z0_city", z0_city), ("z0_ref", z0_ref)):
        if z0 is None or not np.isfinite(z0) or z0 <= 0:
            raise ValueError(f"{name} must be a positive roughness length (m), not {z0!r}")
    scale = math.log(10.0 / z0_city) / math.log(10.0 / float(z0_ref))
    for name in ("U10", "V10"):
        ds[name] = ds[name] * scale
        ds[name].attrs.update(
            {
                "applied_z0_city": float(z0_city),
                "applied_z0_ref": float(z0_ref),
                "applied_z0_scale": float(scale),
            }
        )


def city_met(
    run: xr.Dataset, box: tuple, z0_city: float, previous=None, z0_ref: float | None = None
) -> xr.Dataset:
    """The MET of a city's `box` for the WRF `run` (and the run of the day before), the wind
    scaled from the run's mean roughness (`ZNT`, or `z0_ref`) to the city's `z0_city`."""
    ds = wrf_names(city_cells(run, box))
    start, end = run_window(ds)
    ds["time"] = pd.to_datetime(ds["time"].values).tz_localize(None)
    ds = _hourly(ds)
    ds = stitch_previous(ds, previous, box, start)
    ds = align_with_previous_hour(ds)
    wind_before_scaling = np.hypot(ds["U10"].astype(float), ds["V10"].astype(float))
    if z0_ref is None:
        if "Z0" not in ds.data_vars:
            raise ValueError("the forcing has no roughness (ZNT): pass z0_ref")
        z0_ref = float(ds["Z0"].mean().values)
    scale_wind(ds, z0_city, z0_ref)
    u, v = ds["U10"].astype(float), ds["V10"].astype(float)
    ds["WIND10M"] = (u**2 + v**2) ** 0.5
    ds["WDIR10M"] = (np.degrees(np.arctan2(u, v)) + 180) % 360
    ds["WIND10M"].attrs["units"] = "m s-1"
    ds["WDIR10M"].attrs["units"] = "degrees"
    ds = ds[[v for v in OUTPUT if v in ds.data_vars]]
    ds["SWDOWN"] = ds["SWDOWN"].clip(min=0)
    cycle = uhi_cycle(ds, "T2", wind_before_scaling)
    cycle.attrs["long_name"] = "Nighttime urban heat island intensity (asymmetric SWDOWN-based)"
    ds["UHI_CYCLE"] = cycle
    ds = ds.sel(time=slice(start, end))
    first = pd.Timestamp(ds["time"].values[0]).to_pydatetime()
    last = pd.Timestamp(ds["time"].values[-1]).to_pydatetime()
    ds.attrs["run_start_utc"] = first.strftime("%Y-%m-%dT%H:%M:%SZ")
    ds.attrs["run_end_utc"] = last.strftime("%Y-%m-%dT%H:%M:%SZ")
    ds.attrs["met_source"] = "wrf"
    return ds


def write_met(ds: xr.Dataset, out: Path) -> Path:
    out = Path(out)
    partial = out.with_suffix(".tmp.nc")
    ds.to_netcdf(str(partial), format="NETCDF4", engine="netcdf4")
    partial.replace(out)
    return out
