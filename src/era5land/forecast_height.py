"""The height channel of a forecast cycle, as GLIDE-SOL computes it (issue #38).

On a WRF cycle GLIDE-SOL's solver, in `multi` mode, does not read `HGT_minus_DEM.tif`:
it takes the MET's `HGT`, interpolated bilinearly onto each tile by `_MetTileGrid`
(GLIDE-SOL `4822883`, `utci_process.py:41-263`, HGT at `:226-230`), and subtracts the DEM, both
to correct Ta and as SOLWEIG's `hsdiff` (`:1988-1989`, `:2037-2043`, `:2064-2068`).
The tif is only the fallback. On the historical side the two coincide (one ERA5-Land
cell), on WRF cycles they differ by 8-294 m median per city (ADR 0014, amendment of
2026-10-29), so a forecast run is to feed the emulator this channel instead of the tif's.
The DEM subtracted is the one `load_statics` gives, clamped at 0 as the solver clamps it
(`:612`).

`_MetTileGrid` interpolates at each pixel's centre, transformed to lon/lat, with
weights clipped to [0, 1] beyond the outermost cells; the value depends only on the
pixel, so computing it over the whole domain gives what every tile sees.
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from pyproj import CRS, Transformer

from src.era5land.statics import build_statics, load_statics


def axis_weights(axis: np.ndarray, target: np.ndarray) -> tuple:
    """`_MetTileGrid._axis_weights` (`:138-154`): lower index, upper index, weight of the upper."""
    order = np.argsort(axis)
    sorted_axis = axis[order]
    idx = np.clip(np.searchsorted(sorted_axis, target, side="right") - 1, 0, sorted_axis.size - 2)
    a0, a1 = sorted_axis[idx], sorted_axis[idx + 1]
    denom = np.where(np.abs(a1 - a0) > 1e-12, a1 - a0, 1.0)
    w = np.clip((target - a0) / denom, 0.0, 1.0).astype(np.float32)
    return order[idx], order[idx + 1], w


def lonlat_transformer(crs) -> Transformer:
    """From the city grid's CRS to lon/lat, as `_MetTileGrid._target_lonlat` builds it."""
    return Transformer.from_crs(CRS.from_wkt(crs.to_wkt()), CRS.from_epsg(4326), always_xy=True)


def bilinear(field: np.ndarray, weights: tuple) -> np.ndarray:
    """`_MetTileGrid._interp` (`:178-195`): `field` `[..., lat, lon]` at the pixels whose
    `(y0, y1, wy, x0, x1, wx)` are `weights`, from `axis_weights` on each axis."""
    y0, y1, wy, x0, x1, wx = weights
    top = field[..., y0, x0] * (1.0 - wx) + field[..., y0, x1] * wx
    bot = field[..., y1, x0] * (1.0 - wx) + field[..., y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def pixel_lonlat(transform, crs, shape: tuple) -> tuple:
    """`_MetTileGrid._target_lonlat` (`:98-108`), its pyproj path, written out as it is
    rather than through rasterio, so the two can be read side by side."""
    rr = (np.arange(shape[0], dtype=np.float64) + 0.5)[:, None]
    cc = (np.arange(shape[1], dtype=np.float64) + 0.5)[None, :]
    x = transform.c + cc * transform.a + rr * transform.b
    y = transform.f + cc * transform.d + rr * transform.e
    lon, lat = lonlat_transformer(crs).transform(x, y)
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)


def met_height(met_nc: Path, transform, crs, shape: tuple) -> np.ndarray:
    """The MET's `HGT` interpolated onto the city grid as `_MetTileGrid` does."""
    with xr.open_dataset(met_nc) as ds:
        lat = np.asarray(ds["lat"].values, dtype=np.float64)
        lon = np.asarray(ds["lon"].values, dtype=np.float64)
        if "time" not in ds["HGT"].dims:
            raise ValueError(f"{met_nc}: HGT has no time axis, not a MET of the forecast chain")
        # By name: GLIDE-SOL transposes a (lon, lat) field (`:187-188`).
        hgt = np.asarray(ds["HGT"].transpose("time", "lat", "lon").values, dtype=np.float32)
    # With one cell GLIDE-SOL drops the MET's HGT for the tif (`has_multicell_forcing`, `:65`).
    if lat.size * lon.size <= 1:
        raise ValueError(f"{met_nc}: a single cell, GLIDE-SOL would use HGT_minus_DEM.tif instead")
    if not np.isfinite(hgt).all():
        raise ValueError(f"{met_nc}: HGT is not finite everywhere, the height is unknown there")
    # GLIDE-SOL slices HGT per hour (`_slice_2d`, `:162-176`); the channel is static, so a varying one is refused.
    if not (hgt == hgt[0]).all():
        raise ValueError(f"{met_nc}: HGT changes over the cycle, the height channel is static")
    hgt = hgt[0]
    target_lon, target_lat = pixel_lonlat(transform, crs, shape)
    weights = (*axis_weights(lat, target_lat), *axis_weights(lon, target_lon))
    return np.asarray(bilinear(hgt, weights), dtype=np.float32)


def forecast_statics(statics_tif: Path, met_nc: Path) -> tuple:
    """The stack of `load_statics`, with `hgt_minus_dem` taken from the cycle's MET."""
    stack, names = load_statics(statics_tif, hgt_from_met=True)
    with rasterio.open(statics_tif) as src:
        transform, crs, shape = src.transform, src.crs, src.shape
    dem = stack[names.index("dem")]
    stack[names.index("hgt_minus_dem")] = met_height(met_nc, transform, crs, shape) - dem
    return stack, names


def met_hgt_digest(met_nc: Path) -> str:
    """SHA-256 of the MET's HGT field (float32, first hour): which height a store's statics
    carry. WRF's terrain does not change between cycles (checked 2026-11-11: identical in
    every MET of Napoli 9/9, Trento 9/9, Bari 6/6)."""
    with xr.open_dataset(met_nc) as ds:
        hgt = ds["HGT"].transpose("time", "lat", "lon").values[0].astype("<f4")
    return hashlib.sha256(np.ascontiguousarray(hgt).tobytes()).hexdigest()


def build_forecast_statics(
    city_dir: Path, met_nc: Path, dst: Path, computed_dir: Path | None = None
) -> None:
    """`build_statics` for the forecast variant: the height band holds the MET's HGT,
    interpolated as GLIDE-SOL does, minus the DEM (`forecast_statics`), so the stored file
    reads like a reference city's (`load_statics`, `statics_memmap`). Tagged with the MET
    and its `met_hgt_digest`."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".nomet")
    build_statics(city_dir, tmp, hgt_from_met=True, computed_dir=computed_dir)
    with rasterio.open(tmp) as src:
        bands, profile, names = src.read(), src.profile, list(src.descriptions)
    dem = bands[names.index("dem")]
    bands[names.index("hgt_minus_dem")] = (
        met_height(met_nc, profile["transform"], profile["crs"], dem.shape) - dem
    )
    partial = dst.with_name(dst.name + ".partial")
    with rasterio.open(partial, "w", **profile) as out:
        out.write(bands)
        for band, name in enumerate(names, start=1):
            out.set_band_description(band, name)
        out.update_tags(HGT_FROM_MET=str(met_nc), MET_HGT_SHA256=met_hgt_digest(met_nc))
    os.replace(partial, dst)
    tmp.unlink()
