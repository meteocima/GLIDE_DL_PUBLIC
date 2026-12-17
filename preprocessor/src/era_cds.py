# GLIDE-SOL's src/era_cds.py, copied from GLIDE-SOL at commit
# 48228836e7b914cc97fa39008abab6ddc283a0fc, the commit of the training reference, with its
# author's agreement. Copyright (C) 2025-2026 Andrea Zonato and GLIDE-SOL contributors; derived
# in part from SOLWEIG-GPU (Kamath and Sudharsan); GNU General Public License, version 3 or
# later (preprocessor/LICENSE, preprocessor/NOTICE.md).
# Modified for GLIDE-DL v1.0 on 2026-12-16: this header added; any default path of its
# author's machines, his e-mail address in the start-up banner and his default Earth Engine
# project (set yours in EE_PROJECT_ID) replaced by placeholders (GLIDE-DL's
# scripts/build_release.py, SCRUB); no other change.
"""CDS point forcing for the ERA5 family.

The output follows GLIDE-SOL's ERA forcing contract. Temperature is kept at
the elevation of the meteorological grid cell; the model applies the
terrain correction later against the urban DEM.

CDS radiation is the mean over the hour that ends at each timestamp, and the
model places the sun half a step earlier to match it. The instantaneous fields
are averaged with the previous hour, so every variable refers to that same
instant, half an hour before the timestamp.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import sys
from typing import Iterable
import warnings

import numpy as np
import xarray as xr

try:
    from .uhi import add_uhi_indicator
except ImportError:  # loaded by path, outside the glide_sol package
    _uhi_spec = importlib.util.spec_from_file_location("glide_sol_uhi", Path(__file__).with_name("uhi.py"))
    if _uhi_spec is None or _uhi_spec.loader is None:
        raise
    _uhi_module = importlib.util.module_from_spec(_uhi_spec)
    _uhi_spec.loader.exec_module(_uhi_module)
    add_uhi_indicator = _uhi_module.add_uhi_indicator


G0 = 9.80665

_SOURCES = {
    "era5": {
        "timeseries": "reanalysis-era5-single-levels-timeseries",
        "grid": "reanalysis-era5-single-levels",
        "grid_extra": {"product_type": ["reanalysis"]},
    },
    "era5-land": {
        "timeseries": "reanalysis-era5-land-timeseries",
        "grid": "reanalysis-era5-land",
        "grid_extra": {},
    },
}

_TIMESERIES_VARIABLES = (
    "2m_dewpoint_temperature",
    "2m_temperature",
    "skin_temperature",
    "surface_pressure",
    "surface_solar_radiation_downwards",
    "surface_thermal_radiation_downwards",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
)

_CANONICAL_NAMES = {
    "t2m": "T2M",
    "2m_temperature": "T2M",
    "skt": "SKT",
    "skin_temperature": "SKT",
    "d2m": "D2M",
    "2m_dewpoint_temperature": "D2M",
    "sp": "PSFC",
    "surface_pressure": "PSFC",
    "ssrd": "SWDOWN",
    "surface_solar_radiation_downwards": "SWDOWN",
    "strd": "LWDOWN",
    "surface_thermal_radiation_downwards": "LWDOWN",
    "u10": "U10M",
    "10m_u_component_of_wind": "U10M",
    "v10": "V10M",
    "10m_v_component_of_wind": "V10M",
}

_INSTANTANEOUS_SCALARS = ("T2M", "D2M", "SKT", "PSFC")
_INSTANTANEOUS_WINDS = (("U10M", "V10M"),)
ALIGNED_ATTR = "instantaneous_fields_time"
ALIGNED_VALUE = "mean of t-1h and t, matching hour-ending radiation"


def relative_humidity(t: xr.DataArray, td: xr.DataArray) -> xr.DataArray:
    """Relative humidity (%) from 2 m temperature and dew point (K)."""
    es_t = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    es_td = 611.2 * np.exp(17.67 * (td - 273.15) / (td - 29.65))
    rh = ((es_td / es_t) * 100.0).clip(min=0.0, max=100.0)
    rh.attrs.update(units="%", long_name="Relative humidity at 2 m")
    return rh


def dew_point(t: xr.DataArray, rh: xr.DataArray) -> xr.DataArray:
    """Dew point (K) that `relative_humidity` maps back to `rh`."""
    es_t = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    a = np.log(rh.clip(min=1e-3) / 100.0 * es_t / 611.2)
    return (29.65 * a - 17.67 * 273.15) / (a - 17.67)


def align_instantaneous_fields(
    ds: xr.Dataset,
    scalars: Iterable[str] = _INSTANTANEOUS_SCALARS,
    winds: Iterable[tuple[str, str]] = _INSTANTANEOUS_WINDS,
) -> xr.Dataset:
    """Average instantaneous fields with the previous hour.

    A step with no hour before it (the first one, or one after a gap) keeps
    its own value. Winds keep the mean speed of the two hours along the
    direction of their mean vector, so a turning wind does not slow down.
    """
    if ds.attrs.get(ALIGNED_ATTR) == ALIGNED_VALUE:
        return ds
    out = ds.copy()
    times = ds["time"].values
    has_previous = np.zeros(times.size, dtype=bool)
    has_previous[1:] = np.diff(times) == np.timedelta64(1, "h")
    has_previous = xr.DataArray(has_previous, dims="time", coords={"time": ds["time"]})

    def previous(name: str) -> xr.DataArray:
        value = ds[name].astype(np.float64)
        return value.shift(time=1).where(has_previous, value)

    for name in scalars:
        if name in ds.data_vars:
            out[name] = 0.5 * (ds[name].astype(np.float64) + previous(name))
            out[name].attrs = dict(ds[name].attrs)
    for u_name, v_name in winds:
        if u_name not in ds.data_vars or v_name not in ds.data_vars:
            continue
        u_now, v_now = ds[u_name].astype(np.float64), ds[v_name].astype(np.float64)
        u_prev, v_prev = previous(u_name), previous(v_name)
        u_mean, v_mean = 0.5 * (u_now + u_prev), 0.5 * (v_now + v_prev)
        speed = 0.5 * (np.hypot(u_now, v_now) + np.hypot(u_prev, v_prev))
        vector = np.hypot(u_mean, v_mean)
        scale = xr.where(vector > 1e-6, speed / vector, 1.0)
        out[u_name] = u_mean * scale
        out[v_name] = v_mean * scale
        out[u_name].attrs = dict(ds[u_name].attrs)
        out[v_name].attrs = dict(ds[v_name].attrs)
    out.attrs[ALIGNED_ATTR] = ALIGNED_VALUE
    return out


def add_era_uhi_cycle(ds: xr.Dataset) -> xr.Dataset:
    """Add UHI_CYCLE as the forecast does, normalised by the wind before z0 scaling."""
    reference_wind = np.hypot(ds["U10M_ORIGINAL"].astype(np.float64), ds["V10M_ORIGINAL"].astype(np.float64))
    return add_uhi_indicator(ds, wind_speed_ts=reference_wind)


def normalize_era_source(source: str) -> str:
    """Return the canonical ERA source name."""
    value = str(source).strip().lower()
    if value in {"era5-land", "era5_land", "era5land"}:
        return "era5-land"
    if value in {"era5", "era-5", "ecmwf"}:
        return "era5"
    raise ValueError(f"Unsupported ERA source {source!r}; expected era5 or era5-land")


def _earthkit_data():
    env_bin = str(Path(sys.executable).resolve().parent)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if env_bin not in path_entries:
        os.environ["PATH"] = os.pathsep.join([env_bin, *path_entries])
    try:
        import earthkit.data
    except ImportError as exc:
        raise RuntimeError(
            "ERA downloads require earthkit-data. Install GLIDE-SOL with "
            "`python -m pip install '.[preprocessor]'`."
        ) from exc
    return earthkit.data


def _earthkit_to_xarray(data) -> xr.Dataset:
    """Convert CDS NetCDF data while retaining xarray's current merge policy."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"In a future version of xarray the default value for compat will change.*",
            category=FutureWarning,
        )
        return data.to_xarray()


def _find_name(ds: xr.Dataset, names: Iterable[str]) -> str:
    for name in names:
        if name in ds.variables:
            return name
    raise KeyError(f"None of {tuple(names)} is present; available: {tuple(ds.variables)}")


def _grid_window(
    dataset: str,
    variables: list[str],
    lat: float,
    lon: float,
    extra: dict,
    half_degrees: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    earthkit_data = _earthkit_data()
    request = {
        "variable": variables,
        "year": "2019",
        "month": "07",
        "day": "01",
        "time": ["12:00"],
        "area": [
            lat + half_degrees,
            lon - half_degrees,
            lat - half_degrees,
            lon + half_degrees,
        ],
        "data_format": "netcdf",
        **extra,
    }
    data = earthkit_data.from_source("cds", dataset, request)
    ds = _earthkit_to_xarray(data).squeeze()
    lat_name = _find_name(ds, ("latitude", "lat"))
    lon_name = _find_name(ds, ("longitude", "lon"))
    lats = np.atleast_1d(np.asarray(ds[lat_name].values, dtype=np.float64))
    lons = np.atleast_1d(np.asarray(ds[lon_name].values, dtype=np.float64))
    lons = np.where(lons > 180.0, lons - 360.0, lons)
    fields: dict[str, np.ndarray] = {}
    for name, data in ds.data_vars.items():
        values = np.asarray(data.values, dtype=np.float64).squeeze()
        fields[name] = values.reshape(lats.size, lons.size)
    return lats, lons, fields


def _resolve_forcing_pixel(source: str, lat: float, lon: float) -> dict[str, float]:
    cfg = _SOURCES[source]
    for half_degrees in (0.5, 1.0, 2.0):
        lats, lons, fields = _grid_window(
            cfg["grid"],
            ["2m_temperature"],
            lat,
            lon,
            cfg["grid_extra"],
            half_degrees,
        )
        field_name = "t2m" if "t2m" in fields else next(iter(fields))
        field = fields[field_name]
        i = int(np.abs(lats - lat).argmin())
        j = int(np.abs(lons - lon).argmin())
        if np.isfinite(field[i, j]):
            return {
                "lat": float(lats[i]),
                "lon": float(lons[j]),
                "displacement_km": 0.0,
            }

        valid = np.isfinite(field)
        if not valid.any():
            continue
        dlat = (lats[:, None] - lat) * 111.19
        dlon = (lons[None, :] - lon) * 111.19 * math.cos(math.radians(lat))
        distances = np.where(valid, np.hypot(dlat, dlon), np.inf)
        ii, jj = np.unravel_index(int(distances.argmin()), distances.shape)
        return {
            "lat": float(lats[ii]),
            "lon": float(lons[jj]),
            "displacement_km": float(distances[ii, jj]),
        }
    raise RuntimeError(f"No valid {source} cell within 2 degrees of ({lat}, {lon})")


def _sample_grid_field(
    source: str,
    variable: str,
    lat: float,
    lon: float,
    aliases: tuple[str, ...],
) -> float:
    cfg = _SOURCES[source]
    lats, lons, fields = _grid_window(
        cfg["grid"], [variable], lat, lon, cfg["grid_extra"], 0.5
    )
    name = next((candidate for candidate in aliases if candidate in fields), None)
    if name is None:
        raise KeyError(f"CDS response for {variable} has fields {tuple(fields)}")
    i = int(np.abs(lats - lat).argmin())
    j = int(np.abs(lons - lon).argmin())
    value = float(fields[name][i, j])
    if not np.isfinite(value):
        raise RuntimeError(f"Invalid {variable} at {lat}, {lon}")
    return value


def _surface_fields(source: str, lat: float, lon: float) -> tuple[float, float]:
    geopotential = _sample_grid_field(source, "geopotential", lat, lon, ("z", "geopotential"))
    # ERA5-Land does not produce its own atmospheric wind. Its 10 m wind is
    # inherited from ERA5, so ERA5 forecast surface roughness is the matching
    # reference roughness for both products.
    z0 = _sample_grid_field(
        "era5",
        "forecast_surface_roughness",
        lat,
        lon,
        ("fsr", "forecast_surface_roughness"),
    )
    return geopotential / G0, z0


def _retrieve_timeseries(
    source: str,
    start_date: str,
    end_date: str,
    lat: float,
    lon: float,
) -> xr.Dataset:
    earthkit_data = _earthkit_data()
    request = {
        "variable": list(_TIMESERIES_VARIABLES),
        "location": {"longitude": lon, "latitude": lat},
        "date": [f"{start_date}/{end_date}"],
        "data_format": "netcdf",
    }
    data = earthkit_data.from_source("cds", _SOURCES[source]["timeseries"], request)
    return _earthkit_to_xarray(data)


def prepare_era_dataset(
    raw: xr.Dataset,
    *,
    source: str,
    pixel_lat: float,
    pixel_lon: float,
    grid_height_m: float,
    z0_m: float,
    z0_city: float | None = None,
    displacement_km: float = 0.0,
) -> xr.Dataset:
    """Convert one CDS point response to the GLIDE-SOL forcing schema."""
    source = normalize_era_source(source)
    ds = raw.copy()
    if "valid_time" in ds.dims and "time" not in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    elif "valid_time" in ds.coords and "time" not in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    if "time" not in ds.dims:
        raise ValueError(f"CDS response has no time dimension: {tuple(ds.dims)}")

    rename = {
        old: new
        for old, new in _CANONICAL_NAMES.items()
        if old in ds.data_vars and new not in ds.data_vars
    }
    if rename:
        ds = ds.rename(rename)

    required = {"T2M", "D2M", "SKT", "PSFC", "SWDOWN", "LWDOWN", "U10M", "V10M"}
    missing = sorted(required.difference(ds.data_vars))
    if missing:
        raise ValueError(f"CDS response is missing required fields: {', '.join(missing)}")
    ds = ds.sortby("time")
    _, unique = np.unique(ds.time.values, return_index=True)
    ds = align_instantaneous_fields(ds.isel(time=np.sort(unique)))

    for coord in ("latitude", "longitude", "lat", "lon"):
        if coord in ds.coords and coord not in ds.dims:
            ds = ds.drop_vars(coord)
    if "lat" not in ds.dims:
        ds = ds.expand_dims(lat=[float(pixel_lat)])
    if "lon" not in ds.dims:
        ds = ds.expand_dims(lon=[float(pixel_lon)])

    for name in ("SWDOWN", "LWDOWN"):
        ds[name] = (ds[name].astype(np.float64) / 3600.0).clip(min=0.0)
        ds[name].attrs.update(units="W m-2")

    ds["RH2M"] = relative_humidity(ds["T2M"].astype(np.float64), ds["D2M"].astype(np.float64))

    for name in ("U10M", "V10M"):
        original_name = f"{name}_ORIGINAL"
        ds[original_name] = ds[name].astype(np.float64).copy(deep=True)
        ds[original_name].attrs.update(
            units="m s-1",
            long_name=f"Original {source} 10 m wind component before city roughness scaling",
        )

    valid_z0_city = z0_city is not None and np.isfinite(z0_city) and 0.0 < z0_city < 10.0
    wind_z0_scale = 1.0
    if valid_z0_city:
        scale = math.log(10.0 / float(z0_city)) / math.log(10.0 / float(z0_m))
        wind_z0_scale = float(scale)
        for name in ("U10M", "V10M"):
            ds[name] = ds[name].astype(np.float64) * scale
            ds[name].attrs.update(
                applied_z0_city=float(z0_city),
                applied_z0_ref=float(z0_m),
                applied_z0_scale=float(scale),
            )

    hgt = np.full((ds.sizes["lat"], ds.sizes["lon"]), grid_height_m, dtype=np.float32)
    z0 = np.full_like(hgt, z0_m)
    ds["HGT"] = xr.DataArray(hgt, dims=("lat", "lon"), coords={"lat": ds.lat, "lon": ds.lon})
    ds["Z0"] = xr.DataArray(z0, dims=("lat", "lon"), coords={"lat": ds.lat, "lon": ds.lon})
    ds["HGT"].attrs.update(units="m", long_name=f"{source} grid-cell elevation")
    ds["Z0"].attrs.update(
        units="m",
        long_name="Original forcing-grid aerodynamic roughness length",
    )
    if valid_z0_city:
        ds["Z0_CITY"] = xr.full_like(ds["Z0"], float(z0_city), dtype=np.float32)
        ds["Z0_CITY"].attrs.update(
            units="m",
            long_name="City aerodynamic roughness length used to rescale 10 m wind",
        )

    wanted = [
        "T2M", "SKT", "RH2M", "SWDOWN", "HGT", "LWDOWN", "PSFC", "U10M", "V10M",
        "U10M_ORIGINAL", "V10M_ORIGINAL", "Z0",
    ]
    if valid_z0_city:
        wanted.append("Z0_CITY")
    ds = ds[wanted].transpose("time", "lat", "lon", missing_dims="ignore")
    ds = add_era_uhi_cycle(ds)
    ds.attrs.update(
        met_source=source,
        forcing_grid="single",
        forcing_provider="Copernicus Climate Data Store",
        forcing_temperature_correction="deferred_to_glide_sol_hgt_minus_dem",
        era_grid_height_m=float(grid_height_m),
        era_z0m=float(z0_m),
        z0_original_m=float(z0_m),
        wind_z0_reference_m=float(z0_m),
        wind_z0_scale=wind_z0_scale,
        wind_z0_scaling_applied=int(valid_z0_city),
        wind_original_components="U10M_ORIGINAL,V10M_ORIGINAL",
        wind_city_corrected_components="U10M,V10M",
        era_pixel_lat=float(pixel_lat),
        era_pixel_lon=float(pixel_lon),
        era_cell_displacement_km=float(displacement_km),
    )
    if valid_z0_city:
        ds.attrs["z0_city_m"] = float(z0_city)
    return ds


def download_era_cds(
    out_path: str | Path,
    *,
    source: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    z0_city: float | None = None,
    overwrite: bool = False,
) -> Path:
    """Download one ERA5/ERA5-Land cell from CDS and write GLIDE-SOL forcing."""
    source = normalize_era_source(source)
    destination = Path(out_path)
    if destination.exists() and not overwrite:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    pixel = _resolve_forcing_pixel(source, float(lat), float(lon))
    grid_height_m, z0_m = _surface_fields(source, pixel["lat"], pixel["lon"])
    raw = _retrieve_timeseries(
        source,
        str(start_date),
        str(end_date),
        pixel["lat"],
        pixel["lon"],
    )
    processed = prepare_era_dataset(
        raw,
        source=source,
        pixel_lat=pixel["lat"],
        pixel_lon=pixel["lon"],
        grid_height_m=grid_height_m,
        z0_m=z0_m,
        z0_city=z0_city,
        displacement_km=pixel["displacement_km"],
    )
    temp = destination.with_suffix(destination.suffix + ".tmp")
    processed.to_netcdf(temp, format="NETCDF4", engine="netcdf4")
    processed.close()
    raw.close()
    os.replace(temp, destination)
    return destination
