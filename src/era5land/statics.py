"""The static inputs of one city (ADR 0013): the rasters GLIDE-SOL reads, in one file.

`build_statics` copies them from `{CITY}_for_solweig/` into a single multi-band
GeoTIFF on the city's grid, as GLIDE-SOL consumes them; `load_statics` returns the
channel stack the emulator sees, with the categorical landuse one-hot encoded.

Rasters are read **unmasked**: `Trees`, `Walls` and `Aspect` declare nodata=0, and
GLIDE-SOL treats that 0 as a value, so a masked read would turn "no tree" into
"missing". The Sky View Factor and the shadow map are derived from these rasters on
the GPU (ADR 0011) and are not part of this file.
"""

import os
from pathlib import Path

import numpy as np
import rasterio

DIRECTIONS = [f"{d:03d}" for d in range(0, 360, 30)]
LANDUSE_CLASSES = (1, 2, 3, 4)
# GLIDE-SOL fills non-finite wind coefficients with 0.2 on buildings and 1 elsewhere
# (utci_process.py:927-977), and applies them as max(coeff, 0.2) (:2024-2030), so a
# coefficient below 0.2 never acts.
WINDCOEFF_FLOOR = 0.2
WINDCOEFF_FILL_BUILDING = 0.2
WINDCOEFF_FILL_OPEN = 1.0
HGT_NODATA = -9999.0

# (stored channel name, source raster), in ADR 0013's order.
SOURCES = [
    ("building_dsm", "Building_DSM.tif"),
    ("dem", "DEM.tif"),
    ("trees", "Trees.tif"),
    ("landuse", "Landuse.tif"),
    ("walls", "Walls.tif"),
    ("wall_aspect", "Aspect.tif"),
    *[(f"windcoeff_{deg}", f"WindCoeff_dir{deg}.tif") for deg in DIRECTIONS],
    ("hgt_minus_dem", "HGT_minus_DEM.tif"),
]


def _as_glide_sol_reads(name: str, band: np.ndarray, building: np.ndarray) -> np.ndarray:
    if name == "dem":
        return np.maximum(band, 0.0)
    if name.startswith("windcoeff_"):
        fill = np.where(building, WINDCOEFF_FILL_BUILDING, WINDCOEFF_FILL_OPEN)
        return np.maximum(np.where(np.isfinite(band), band, fill), WINDCOEFF_FLOOR)
    if name == "landuse":
        unknown = set(np.unique(band).tolist()) - set(LANDUSE_CLASSES)
        if unknown:
            raise ValueError(f"landuse classes {sorted(unknown)} outside {LANDUSE_CLASSES}")
    if name == "hgt_minus_dem" and (band == HGT_NODATA).any():
        raise ValueError("HGT_minus_DEM.tif carries nodata: the forcing height is unknown there")
    return band


def raster_path(city_dir: Path, filename: str, computed_dir: Path | None = None) -> Path:
    """Where a city's raster is read: `computed_dir` when it holds the file (a computed
    input of a city without a GLIDE-SOL run, ADR 0018 amendment of 2026-12-16), else the
    archive's `city_dir`, which stays read only."""
    if computed_dir is not None and (Path(computed_dir) / filename).exists():
        return Path(computed_dir) / filename
    return Path(city_dir) / filename


def build_statics(
    city_dir: Path, dst: Path, hgt_from_met: bool = False, computed_dir: Path | None = None
) -> None:
    """Write the city's static inputs into one float32 GeoTIFF, a band per channel.

    With `hgt_from_met` (a forecast cycle) `HGT_minus_DEM.tif` is not read and its band
    is NaN: on WRF GLIDE-SOL uses the MET's interpolated HGT instead, which
    `forecast_height.forecast_statics` puts there, and the forecast tifs of Bari,
    Palermo and Pescara carry nodata (issue #38).

    A raster present in `computed_dir` is read from there instead (`raster_path`).

    Written under a temporary name and renamed, so an interrupted build never leaves
    a file that a rerun would take for finished.
    """
    city_dir, dst = Path(city_dir), Path(dst)
    with rasterio.open(city_dir / "Buildings.tif") as src:
        building = src.read(1, masked=False) > 0
        grid = (src.crs, src.transform, src.shape)
        profile = src.profile
    bands = []
    for name, filename in SOURCES:
        if hgt_from_met and name == "hgt_minus_dem":
            bands.append(np.full(grid[2], np.nan, dtype="float32"))
            continue
        with rasterio.open(raster_path(city_dir, filename, computed_dir)) as src:
            if (src.crs, src.transform, src.shape) != grid:
                raise ValueError(f"{filename} is not on the city grid of Buildings.tif")
            band = src.read(1, masked=False).astype("float32")
        bands.append(_as_glide_sol_reads(name, band, building).astype("float32"))

    profile.update(dtype="float32", count=len(bands), nodata=None, compress="zstd")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    with rasterio.open(tmp, "w", **profile) as out:
        out.write(np.stack(bands))
        for band, (name, _) in enumerate(SOURCES, start=1):
            out.set_band_description(band, name)
    os.replace(tmp, dst)


def channel_names() -> list:
    """The emulator's static channels, in stack order: landuse becomes one-hot."""
    names = []
    for name, _ in SOURCES:
        names += [f"landuse_{cls}" for cls in LANDUSE_CLASSES] if name == "landuse" else [name]
    return names


def load_statics(path: Path, hgt_from_met: bool = False) -> tuple:
    """The emulator's static channel stack `[C, H, W]` and its channel names.

    A file built with `hgt_from_met` has no height band of its own and is refused unless
    `hgt_from_met` is passed again, as `forecast_height.forecast_statics` does.
    """
    with rasterio.open(path) as src:
        stored = dict(zip(src.descriptions, src.read()))
    if not hgt_from_met and np.isnan(stored["hgt_minus_dem"]).any():
        raise ValueError(
            f"{path}: built for a forecast cycle (hgt_from_met), read it with forecast_statics"
        )
    channels = []
    for name, _ in SOURCES:
        if name == "landuse":
            channels += [(stored[name] == cls).astype("float32") for cls in LANDUSE_CLASSES]
        else:
            channels.append(stored[name])
    return np.stack(channels), channel_names()


def statics_memmap(path: Path) -> np.ndarray:
    """The stack of `load_statics`, memory-mapped read-only from a `.npy` cache.

    The cache sits beside the GeoTIFF, uncompressed, and is built on first use
    (again if the GeoTIFF is newer, or the channel list changed). It is about twice
    the GeoTIFF (Trento 504 MB against 240 MB) because it is uncompressed and landuse
    is one-hot; ingestion builds it, so training ranks only map it. Every process that maps it shares one copy in
    the page cache, whatever the multiprocessing start method; an array unpickled in
    each DataLoader worker would instead cost GBs per worker at 3 m.
    """
    path = Path(path)
    npy = path.with_suffix(".npy")
    if npy.exists() and npy.stat().st_mtime >= path.stat().st_mtime:
        cached = np.load(npy, mmap_mode="r")
        if cached.shape[0] == len(channel_names()):
            return cached
    data, _ = load_statics(path)
    tmp = npy.with_name(f"{npy.name}.{os.getpid()}.partial")
    with open(tmp, "wb") as f:
        np.save(f, data)
    os.replace(tmp, npy)
    return np.load(npy, mmap_mode="r")
