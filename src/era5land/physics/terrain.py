"""Two numbers GLIDE-SOL derives from a city's rasters for its forcing: the domain's
roughness length, which the 10 m wind is scaled to (`estimate_domain_z0`, the same in
GLIDE-SOL's preprocessor and in FORECAST_UTCI), and `HGT_minus_DEM.tif`, the forcing cell's
height above each pixel's terrain (`run_historical_italy.write_hgt_minus_dem`)."""

from pathlib import Path

import numpy as np
import rasterio
import xarray as xr

OTHER_Z0 = 0.03  # m, open land
Z0_BOUNDS = (1e-4, 10.0)  # m
NODATA = -9999.0


def city_roughness(raster_dir: Path) -> float:
    """The domain's roughness length (m): the area-weighted mean of a tenth of the mean
    building height over buildings, a tenth of the mean tree height over trees off the
    buildings, and 0.03 m elsewhere. Raises if `Buildings.tif` or `Trees.tif` is missing,
    where GLIDE-SOL falls back to 0.03 m with a printed warning."""
    raster_dir = Path(raster_dir)
    missing = [n for n in ("Buildings.tif", "Trees.tif") if not (raster_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{raster_dir}: no {', '.join(missing)} for the city's roughness")
    with rasterio.open(raster_dir / "Buildings.tif") as src:
        hb = src.read(1, masked=True).filled(0.0).astype(np.float32)
        pixel_area = max(abs(src.transform.a) ** 2, 1e-6)
    with rasterio.open(raster_dir / "Trees.tif") as src:
        ht = src.read(1, masked=True).filled(0.0).astype(np.float32)
    if ht.shape != hb.shape:
        raise ValueError(f"{raster_dir}: Trees.tif is not on Buildings.tif's grid")

    building = hb > 0.0
    tree = (ht > 0.0) & (~building)
    area = hb.size * pixel_area
    a_build, a_tree = building.sum() * pixel_area, tree.sum() * pixel_area
    a_other = max(area - a_build - a_tree, 0.0)
    z0_build = max(0.0, 0.1 * float(np.nanmean(hb[building]))) if a_build > 0 else 0.0
    z0_tree = max(0.0, 0.1 * float(np.nanmean(ht[tree]))) if a_tree > 0 else 0.0
    weighted = (a_build * z0_build + a_tree * z0_tree + a_other * OTHER_Z0) / area
    return float(np.clip(weighted, *Z0_BOUNDS))


def hgt_minus_dem(dem_tif: Path, forcing: Path, out: Path) -> Path:
    """`HGT_minus_DEM.tif` at `out`: the single forcing cell's height (`HGT`) minus the DEM,
    float32, −9999 where the DEM has no data."""
    with xr.open_dataset(forcing) as ds:
        height = float(ds["HGT"].values.squeeze())
    with rasterio.open(dem_tif) as dem:
        elevation = dem.read(1).astype(np.float64)
        valid = np.isfinite(elevation) if dem.nodata is None else (elevation != dem.nodata)
        profile = dem.profile
    diff = np.where(valid, height - elevation, NODATA).astype(np.float32)
    profile.update(dtype="float32", nodata=NODATA, count=1)
    out = Path(out)
    partial = out.with_name(f".{out.name}.partial")
    with rasterio.open(partial, "w", **profile) as dst:
        dst.write(diff, 1)
    partial.replace(out)
    return out
