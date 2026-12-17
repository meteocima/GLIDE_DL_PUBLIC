"""A city's ERA5-Land forcing from the Climate Data Store's time series of one cell, as
GLIDE-SOL builds it (`era_cds.prepare_era_dataset` at the training commit): instantaneous
fields averaged with the hour before (the radiation is the mean over the hour ending at the
stamp), radiation per second, relative humidity from temperature and dew point, the 10 m wind
scaled from ERA5's roughness to the city's, and the urban heat island cycle (`uhi`).

The download (`download`) asks the CDS what GLIDE-SOL asks it; it needs `earthkit-data`
with its CDS client and a CDS account (`~/.cdsapirc`)."""

import math

import numpy as np
import xarray as xr

from src.era5land.physics.uhi import uhi_cycle

G0 = 9.80665  # m s-2
SOURCE = "era5-land"
TIMESERIES = "reanalysis-era5-land-timeseries"
GRID = "reanalysis-era5-land"
ERA5_GRID = "reanalysis-era5-single-levels"  # ERA5-Land's wind comes from ERA5: its roughness
TIMESERIES_VARIABLES = (
    "2m_dewpoint_temperature",
    "2m_temperature",
    "skin_temperature",
    "surface_pressure",
    "surface_solar_radiation_downwards",
    "surface_thermal_radiation_downwards",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
)
NAMES = {
    "t2m": "T2M", "2m_temperature": "T2M",
    "skt": "SKT", "skin_temperature": "SKT",
    "d2m": "D2M", "2m_dewpoint_temperature": "D2M",
    "sp": "PSFC", "surface_pressure": "PSFC",
    "ssrd": "SWDOWN", "surface_solar_radiation_downwards": "SWDOWN",
    "strd": "LWDOWN", "surface_thermal_radiation_downwards": "LWDOWN",
    "u10": "U10M", "10m_u_component_of_wind": "U10M",
    "v10": "V10M", "10m_v_component_of_wind": "V10M",
}  # fmt: skip
INSTANTANEOUS = ("T2M", "D2M", "SKT", "PSFC")
ALIGNED_ATTR = "instantaneous_fields_time"
ALIGNED_VALUE = "mean of t-1h and t, matching hour-ending radiation"
OUTPUT = (
    "T2M", "SKT", "RH2M", "SWDOWN", "HGT", "LWDOWN", "PSFC",
    "U10M", "V10M", "U10M_ORIGINAL", "V10M_ORIGINAL", "Z0",
)  # fmt: skip


def relative_humidity(t: xr.DataArray, td: xr.DataArray) -> xr.DataArray:
    """Relative humidity (%) from 2 m temperature and dew point (K), Magnus' formula."""
    es_t = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    es_td = 611.2 * np.exp(17.67 * (td - 273.15) / (td - 29.65))
    rh = ((es_td / es_t) * 100.0).clip(min=0.0, max=100.0)
    rh.attrs.update(units="%", long_name="Relative humidity at 2 m")
    return rh


def align_with_previous_hour(ds: xr.Dataset) -> xr.Dataset:
    """Every instantaneous field the mean of t − 1 h and t (a step with no hour before it
    keeps its own value); the wind keeps the two hours' mean speed along their mean vector,
    so a turning wind does not slow down."""
    if ds.attrs.get(ALIGNED_ATTR) == ALIGNED_VALUE:
        return ds
    out = ds.copy()
    times = ds["time"].values
    has_previous = np.zeros(times.size, dtype=bool)
    has_previous[1:] = np.diff(times) == np.timedelta64(1, "h")
    has_previous = xr.DataArray(has_previous, dims="time", coords={"time": ds["time"]})

    def previous(name):
        value = ds[name].astype(np.float64)
        return value.shift(time=1).where(has_previous, value)

    for name in INSTANTANEOUS:
        if name in ds.data_vars:
            out[name] = 0.5 * (ds[name].astype(np.float64) + previous(name))
            out[name].attrs = dict(ds[name].attrs)
    u_now, v_now = ds["U10M"].astype(np.float64), ds["V10M"].astype(np.float64)
    u_prev, v_prev = previous("U10M"), previous("V10M")
    u_mean, v_mean = 0.5 * (u_now + u_prev), 0.5 * (v_now + v_prev)
    speed = 0.5 * (np.hypot(u_now, v_now) + np.hypot(u_prev, v_prev))
    vector = np.hypot(u_mean, v_mean)
    scale = xr.where(vector > 1e-6, speed / vector, 1.0)
    for name, value in (("U10M", u_mean * scale), ("V10M", v_mean * scale)):
        out[name] = value
        out[name].attrs = dict(ds[name].attrs)
    out.attrs[ALIGNED_ATTR] = ALIGNED_VALUE
    return out


def roughness_scale(z0_city: float | None, z0_ref: float) -> float | None:
    """ln(10/z0_city) / ln(10/z0_ref): the factor bringing a 10 m wind over roughness
    `z0_ref` to the city's; None when the city's roughness is missing or not in (0, 10) m."""
    if z0_city is None or not np.isfinite(z0_city) or not 0.0 < z0_city < 10.0:
        return None
    return math.log(10.0 / float(z0_city)) / math.log(10.0 / float(z0_ref))


def era5_forcing(
    raw: xr.Dataset,
    *,
    pixel_lat: float,
    pixel_lon: float,
    grid_height_m: float,
    z0_m: float,
    z0_city: float | None = None,
    displacement_km: float = 0.0,
) -> xr.Dataset:
    """GLIDE-SOL's forcing of one ERA5-Land cell from the CDS time-series response `raw`.

    The response is read into memory first: earthkit hands it over as dask arrays, on which
    GLIDE-SOL's UHI cycle returns zeros without a word (`uhi.add_uhi_indicator` at the
    training commit; found on Trento, July 2018, 2026-12-16)."""
    ds = raw.compute()
    if "valid_time" in ds.dims and "time" not in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    elif "valid_time" in ds.coords and "time" not in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    if "time" not in ds.dims:
        raise ValueError(f"CDS response has no time dimension: {tuple(ds.dims)}")
    ds = ds.rename({k: v for k, v in NAMES.items() if k in ds.data_vars and v not in ds.data_vars})
    missing = sorted(
        {"T2M", "D2M", "SKT", "PSFC", "SWDOWN", "LWDOWN", "U10M", "V10M"} - set(ds.data_vars)
    )
    if missing:
        raise ValueError(f"CDS response is missing required fields: {', '.join(missing)}")
    ds = ds.sortby("time")
    _, unique = np.unique(ds.time.values, return_index=True)
    ds = align_with_previous_hour(ds.isel(time=np.sort(unique)))

    for coord in ("latitude", "longitude", "lat", "lon"):
        if coord in ds.coords and coord not in ds.dims:
            ds = ds.drop_vars(coord)
    ds = ds.expand_dims(lat=[float(pixel_lat)]) if "lat" not in ds.dims else ds
    ds = ds.expand_dims(lon=[float(pixel_lon)]) if "lon" not in ds.dims else ds

    for name in ("SWDOWN", "LWDOWN"):
        ds[name] = (ds[name].astype(np.float64) / 3600.0).clip(min=0.0)
        ds[name].attrs.update(units="W m-2")
    ds["RH2M"] = relative_humidity(ds["T2M"].astype(np.float64), ds["D2M"].astype(np.float64))
    for name in ("U10M", "V10M"):
        ds[f"{name}_ORIGINAL"] = ds[name].astype(np.float64).copy(deep=True)
        ds[f"{name}_ORIGINAL"].attrs.update(
            units="m s-1",
            long_name=f"Original {SOURCE} 10 m wind component before city roughness scaling",
        )

    scale = roughness_scale(z0_city, z0_m)
    if scale is not None:
        for name in ("U10M", "V10M"):
            ds[name] = ds[name].astype(np.float64) * scale
            ds[name].attrs.update(
                applied_z0_city=float(z0_city), applied_z0_ref=float(z0_m), applied_z0_scale=scale
            )

    hgt = np.full((ds.sizes["lat"], ds.sizes["lon"]), grid_height_m, dtype=np.float32)
    cell = {"dims": ("lat", "lon"), "coords": {"lat": ds.lat, "lon": ds.lon}}
    ds["HGT"] = xr.DataArray(hgt, **cell)
    ds["Z0"] = xr.DataArray(np.full_like(hgt, z0_m), **cell)
    ds["HGT"].attrs.update(units="m", long_name=f"{SOURCE} grid-cell elevation")
    ds["Z0"].attrs.update(units="m", long_name="Original forcing-grid aerodynamic roughness length")
    wanted = list(OUTPUT)
    if scale is not None:
        ds["Z0_CITY"] = xr.full_like(ds["Z0"], float(z0_city), dtype=np.float32)
        ds["Z0_CITY"].attrs.update(
            units="m", long_name="City aerodynamic roughness length used to rescale 10 m wind"
        )
        wanted.append("Z0_CITY")
    ds = ds[wanted].transpose("time", "lat", "lon", missing_dims="ignore")
    ds["SWDOWN"] = ds["SWDOWN"].clip(min=0)
    ds["UHI_CYCLE"] = uhi_cycle(
        ds,
        "T2M",
        np.hypot(ds["U10M_ORIGINAL"].astype(np.float64), ds["V10M_ORIGINAL"].astype(np.float64)),
    )
    ds.attrs.update(
        met_source=SOURCE,
        forcing_grid="single",
        forcing_provider="Copernicus Climate Data Store",
        forcing_temperature_correction="deferred_to_glide_sol_hgt_minus_dem",
        era_grid_height_m=float(grid_height_m),
        era_z0m=float(z0_m),
        z0_original_m=float(z0_m),
        wind_z0_reference_m=float(z0_m),
        wind_z0_scale=1.0 if scale is None else float(scale),
        wind_z0_scaling_applied=int(scale is not None),
        wind_original_components="U10M_ORIGINAL,V10M_ORIGINAL",
        wind_city_corrected_components="U10M,V10M",
        era_pixel_lat=float(pixel_lat),
        era_pixel_lon=float(pixel_lon),
        era_cell_displacement_km=float(displacement_km),
    )
    if scale is not None:
        ds.attrs["z0_city_m"] = float(z0_city)
    return ds


def _earthkit():
    try:
        import earthkit.data
    except ImportError as exc:
        raise RuntimeError(
            "downloading ERA5-Land needs earthkit-data with its CDS client: "
            "uv sync --extra forcing (and a CDS account in ~/.cdsapirc)"
        ) from exc
    return earthkit.data


def _to_xarray(data) -> xr.Dataset:
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"In a future version of xarray.*")
        return data.to_xarray()


def _grid_window(dataset: str, variable: str, lat: float, lon: float, half: float, extra=None):
    """One field at 2019-07-01 12 UTC around (lat, lon), ± `half` degrees: GLIDE-SOL's probe
    of the grid (the cell and its fields do not change in time)."""
    request = {
        "variable": [variable],
        "year": "2019", "month": "07", "day": "01", "time": ["12:00"],
        "area": [lat + half, lon - half, lat - half, lon + half],
        "data_format": "netcdf",
        **(extra or {}),
    }  # fmt: skip
    ds = _to_xarray(_earthkit().from_source("cds", dataset, request)).squeeze()
    lat_name = next(n for n in ("latitude", "lat") if n in ds.variables)
    lon_name = next(n for n in ("longitude", "lon") if n in ds.variables)
    lats = np.atleast_1d(np.asarray(ds[lat_name].values, dtype=np.float64))
    lons = np.atleast_1d(np.asarray(ds[lon_name].values, dtype=np.float64))
    lons = np.where(lons > 180.0, lons - 360.0, lons)
    fields = {
        name: np.asarray(da.values, dtype=np.float64).squeeze().reshape(lats.size, lons.size)
        for name, da in ds.data_vars.items()
    }
    return lats, lons, fields


def nearest_land_cell(lat: float, lon: float) -> dict:
    """The ERA5-Land cell holding (lat, lon), or the nearest one with data (ERA5-Land has no
    sea): `lat`, `lon` and the displacement (km) from the point."""
    for half in (0.5, 1.0, 2.0):
        lats, lons, fields = _grid_window(GRID, "2m_temperature", lat, lon, half)
        field = fields["t2m"] if "t2m" in fields else next(iter(fields.values()))
        i, j = int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())
        if np.isfinite(field[i, j]):
            return {"lat": float(lats[i]), "lon": float(lons[j]), "displacement_km": 0.0}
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
    raise RuntimeError(f"no ERA5-Land cell within 2 degrees of ({lat}, {lon})")


def _cell_value(dataset, variable, names, lat, lon, extra=None) -> float:
    lats, lons, fields = _grid_window(dataset, variable, lat, lon, 0.5, extra)
    name = next((n for n in names if n in fields), None)
    if name is None:
        raise KeyError(f"CDS response for {variable} has fields {tuple(fields)}")
    value = float(fields[name][int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())])
    if not np.isfinite(value):
        raise RuntimeError(f"invalid {variable} at {lat}, {lon}")
    return value


def cell_height_and_roughness(lat: float, lon: float) -> tuple:
    """The cell's height (m, ERA5-Land geopotential / g) and ERA5's forecast surface
    roughness (m), the reference the 10 m wind is scaled from."""
    geopotential = _cell_value(GRID, "geopotential", ("z", "geopotential"), lat, lon)
    z0 = _cell_value(
        ERA5_GRID, "forecast_surface_roughness", ("fsr", "forecast_surface_roughness"),
        lat, lon, {"product_type": ["reanalysis"]},
    )  # fmt: skip
    return geopotential / G0, z0


def download(lat: float, lon: float, start: str, end: str, z0_city: float | None) -> xr.Dataset:
    """A city's ERA5-Land forcing for `start`..`end` (dates, inclusive) at the cell nearest
    (lat, lon), its wind scaled to the roughness `z0_city`."""
    cell = nearest_land_cell(float(lat), float(lon))
    height, z0 = cell_height_and_roughness(cell["lat"], cell["lon"])
    request = {
        "variable": list(TIMESERIES_VARIABLES),
        "location": {"longitude": cell["lon"], "latitude": cell["lat"]},
        "date": [f"{start}/{end}"],
        "data_format": "netcdf",
    }
    raw = _to_xarray(_earthkit().from_source("cds", TIMESERIES, request))
    return era5_forcing(
        raw,
        pixel_lat=cell["lat"],
        pixel_lon=cell["lon"],
        grid_height_m=height,
        z0_m=z0,
        z0_city=z0_city,
        displacement_km=cell["displacement_km"],
    )
