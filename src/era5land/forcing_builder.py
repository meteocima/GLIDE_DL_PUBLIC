"""The forcing of a user city (ADR 0020), built as GLIDE-SOL built the training forcing, by
GLIDE-DL's own code (`physics`), equal bit for bit to GLIDE-SOL's (`glide_sol_oracle`):

- **ERA5-Land**, as in training: the cell nearest the domain's centre from the Climate Data
  Store (`physics.era5_forcing`), its wind scaled to the city's roughness
  (`physics.terrain.city_roughness`), and `HGT_minus_DEM.tif` (`physics.terrain`). Needs a CDS
  account (`~/.cdsapirc`) and `earthkit-data` (`uv sync --extra forcing`).
- **WRF-Italy or any NWP in WRF's names on a regular lat/lon grid**, as the forecast cycles:
  the MET of the city's box (`physics.wrf_met`), its wind scaled to the city's roughness."""

from pathlib import Path

import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer

from src.era5land.physics import era5_forcing, terrain, wrf_met

# FORECAST_UTCI's table of Italian cities and their boxes (`urban_italy_selected.csv` at
# `7cb812a`, copied; equal to the vendored file, tests/integration/test_vendored_glide_sol.py)
CITY_BOXES = Path(__file__).resolve().parents[2] / "configs" / "cities" / "forecast_city_boxes.csv"


def domain_centre(raster_dir: Path) -> tuple:
    """(lat, lon) of the centre of the city's grid, the point whose ERA5-Land cell forces it
    (GLIDE-SOL's preprocessor uses the centre of the domain's box)."""
    from src.era5land.inference import grid_centre

    return grid_centre(Path(raster_dir) / "DEM.tif")


def domain_box(raster_dir: Path) -> tuple:
    """(min_lat, max_lat, min_lon, max_lon) of the city's grid."""
    with rasterio.open(Path(raster_dir) / "DEM.tif") as dem:
        to_lonlat = Transformer.from_crs(dem.crs, "EPSG:4326", always_xy=True)
        b = dem.bounds
        lons, lats = to_lonlat.transform(
            [b.left, b.right, b.left, b.right], [b.bottom, b.bottom, b.top, b.top]
        )
    return min(lats), max(lats), min(lons), max(lons)


def city_box(city: str, boxes: Path = CITY_BOXES) -> tuple:
    """(min_lat, max_lat, min_lon, max_lon) of a city in FORECAST_UTCI's table, the box its
    forecast METs cover (FORECAST_UTCI's unbuffered box is the table's: `CITY_BOX_SCALE` is
    1 at the forecast chain's commit, checked against the vendored copy)."""
    table = pd.read_csv(boxes)
    row = table[table["nome"].str.casefold() == city.casefold()]
    if len(row) != 1:
        raise KeyError(f"{city} is not in {Path(boxes).name}: pass its box instead")
    r = row.iloc[0]
    return float(r.minLat), float(r.maxLat), float(r.minLon), float(r.maxLon)


def era5land_forcing(
    raster_dir: Path, start: str, end: str, out: Path, hgt_minus_dem: Path | None = None
) -> Path:
    """Download and write a city's ERA5-Land forcing for `start`..`end` (dates, inclusive)
    to `out`, kept if `out` already covers those dates; with `hgt_minus_dem`, also the
    forcing cell's height minus the DEM there."""
    raster_dir, out = Path(raster_dir), Path(out)
    if out.exists() and _covers(out, start, end):
        return out
    lat, lon = domain_centre(raster_dir)
    ds = era5_forcing.download(lat, lon, start, end, terrain.city_roughness(raster_dir))
    partial = out.with_suffix(out.suffix + ".partial")
    ds.to_netcdf(partial, format="NETCDF4", engine="netcdf4")
    partial.replace(out)
    if hgt_minus_dem is not None:
        terrain.hgt_minus_dem(raster_dir / "DEM.tif", out, hgt_minus_dem)
    return out


def _covers(forcing: Path, start: str, end: str) -> bool:
    with xr.open_dataset(forcing) as ds:
        times = pd.DatetimeIndex(ds["time"].values)
    return times.min() <= pd.Timestamp(start) and times.max() >= pd.Timestamp(end) + pd.Timedelta(
        hours=23
    )


def nwp_met(
    run: Path,
    raster_dir: Path,
    out: Path,
    previous: Path | None = None,
    city: str | None = None,
    box: tuple | None = None,
) -> Path:
    """A city's MET for one NWP run (WRF-Italy's regridded output, or any hourly output in
    WRF's names on a regular lat/lon grid): the cells covering the city's box (`city` in
    FORECAST_UTCI's table, `box`, or by default the grid of `raster_dir`), the run of the day
    before `previous` stitched in front, the wind scaled to the city's roughness. A model
    other than WRF-Italy is out of the emulator's domain (the release's model card)."""
    if box is None:
        box = city_box(city) if city else domain_box(raster_dir)
    with xr.open_dataset(run) as ds:
        before = xr.open_dataset(previous) if previous else None
        try:
            met = wrf_met.city_met(ds, box, terrain.city_roughness(raster_dir), before)
            return wrf_met.write_met(met, out)
        finally:
            if before is not None:
                before.close()
