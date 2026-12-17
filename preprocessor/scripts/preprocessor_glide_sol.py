# GLIDE-SOL's scripts/preprocessor_glide_sol.py, copied from GLIDE-SOL at commit
# 48228836e7b914cc97fa39008abab6ddc283a0fc, the commit of the training reference, with its
# author's agreement. Copyright (C) 2025-2026 Andrea Zonato and GLIDE-SOL contributors; derived
# in part from SOLWEIG-GPU (Kamath and Sudharsan); GNU General Public License, version 3 or
# later (preprocessor/LICENSE, preprocessor/NOTICE.md).
# Modified for GLIDE-DL v1.0 on 2026-12-16: this header added; any default path of its
# author's machines, his e-mail address in the start-up banner and his default Earth Engine
# project (set yours in EE_PROJECT_ID) replaced by placeholders (GLIDE-DL's
# scripts/build_release.py, SCRUB); no other change.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""Build input datasets for GLIDE-SOL (GPU SOLWEIG).

Author: Andrea Zonato

What this script does
- Given a target location (lat, lon), it computes geographic bounding boxes
  and a UTM working CRS, then prepares a common analysis grid for SOLWEIG.
- It collects static inputs: landcover (ESA WorldCover), canopy height/trees
  (multiple Earth Engine sources), and a DEM (TINITALY if in Italy, otherwise
  MERIT/DEM via Earth Engine). It also derives urban layers from OSM (vegetation,
  impervious, water) and buildings from a public GBA WFS (LOD1), with an OSM fallback.
- It rasterizes vector layers (vegetation, water, buildings, urban surfaces),
  resamples everything to the common grid, applies stacking logic (water >
  vegetation > urban), and builds a Building DSM = DEM + building heights.
- It downloads ERA5 or ERA5-Land forcing directly from CDS, including the
  matching grid-cell elevation and roughness, or accepts prepared WRF, ICON
  and COSMO NetCDF forcing. Every source is exposed through one explicit
  selector and written alongside the static inputs.

"""

import argparse, math, os, shutil, subprocess, sys, time, io, json, bz2, zipfile, importlib.util, warnings, sqlite3
import threading
from pathlib import Path

# The cluster runs the env's python without `conda activate`, so the PROJ/GDAL
# data paths set by activation scripts are missing and GDAL-based imports
# (fiona, pyogrio) fail to open proj.db. Point them at this interpreter's env.
for _env_var, _data_dir in (("PROJ_DATA", "share/proj"), ("GDAL_DATA", "share/gdal")):
    _data_path = Path(sys.prefix) / _data_dir
    if _data_path.is_dir():
        os.environ.setdefault(_env_var, str(_data_path))

try:
    from glide_sol.era_cds import add_uhi_indicator, download_era_cds, normalize_era_source
except ImportError:
    _era_cds_path = Path(__file__).resolve().parent.parent / "src" / "era_cds.py"
    _era_cds_spec = importlib.util.spec_from_file_location("glide_sol_era_cds", _era_cds_path)
    if _era_cds_spec is None or _era_cds_spec.loader is None:
        raise
    _era_cds_module = importlib.util.module_from_spec(_era_cds_spec)
    _era_cds_spec.loader.exec_module(_era_cds_module)
    add_uhi_indicator = _era_cds_module.add_uhi_indicator
    download_era_cds = _era_cds_module.download_era_cds
    normalize_era_source = _era_cds_module.normalize_era_source

warnings.filterwarnings(
    "ignore",
    message=r"pkg_resources is deprecated as an API.*",
    category=UserWarning,
    module=r"geokube\.utils\.formatting_html",
)

def _ensure(mod, pip_name=None, required=True):
    """Ensure module is installable; avoid importing until actually needed."""
    try:
        __import__(mod)
    except ImportError:
        pkg = pip_name or mod
        print(f"[deps] Installing required package '{pkg}'")
        installers = []

        def _add_uv_installer():
            uv_cmd = os.environ.get("UV") or os.environ.get("UV_BIN")
            if uv_cmd:
                installers.append([uv_cmd, "pip", "install", pkg])
                return True
            uv_bin = shutil.which("uv")
            if uv_bin:
                installers.append([uv_bin, "pip", "install", pkg])
                return True
            return False

        pkg_lower = pkg.lower()
        added_uv = _add_uv_installer()

        if pkg_lower != "ddsapi":
            installers.append([sys.executable, "-m", "pip", "install", pkg])
        elif not added_uv:
            raise RuntimeError("uv CLI not found; required to install 'ddsapi'")

        last_error = None
        for cmd in installers:
            try:
                subprocess.check_call(cmd)
                __import__(mod)
                return
            except (subprocess.CalledProcessError, FileNotFoundError, ImportError) as exc:
                last_error = exc
                continue

        if required:
            raise last_error
        else:
            print(f"[deps] Optional package '{pkg}' not installed: {last_error}")

# Bootstrap: ensure required packages are installed
for _mod, _pip in [
    ("ee", "earthengine-api"), ("geemap", None), ("geopandas", None), ("fiona", None), ("numpy", None),
    ("pandas", None), ("rasterio", None), ("requests", None), ("osmnx", None),
    ("scipy", None), ("geopy", None), ("pyproj", None), ("shapely", None), ("xarray", None),
    ("cftime", None), ("netCDF4", None), ("mercantile", None), ("pycountry", None),
    ("pyogrio", None), ("pyarrow", None), ("duckdb", None), ("overturemaps", None)
]:
    _ensure(_mod, _pip)

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, List
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry import box
import xarray as xr
from scipy.ndimage import rotate, gaussian_filter, label, find_objects

# Force GeoPandas to use Fiona engine for IO to avoid pyogrio/PROJ data issues
try:
    gpd.options.io_engine = "fiona"
except Exception:
    pass

# ------------------------------ Types & Models ------------------------------ #

@dataclass
class BBoxes:
    """Holds bounding boxes in different CRSs for processing."""
    bbox4326: List[float]              # [min_lon, min_lat, max_lon, max_lat]
    bbox_osm: List[float]              # [min_lat, min_lon, max_lat, max_lon]
    bbox_utm: Any                      # shapely Polygon in UTM CRS
    bbox_utm_solweig: Any              # shrunk polygon for SOLWEIG domain
    crs_utm: str                       # EPSG code for UTM zone

@dataclass
class GridSpec:
    """Raster grid specification used to resample/align rasters."""
    transform: Any
    width: int
    height: int

_GDAL_DTYPE_MAP = {
    "float32": "Float32", "float64": "Float64",
    "int16": "Int16", "int32": "Int32",
    "uint8": "Byte", "uint16": "UInt16",
}

@dataclass
class Paths:
    """Convenience container for commonly used paths for a city."""
    data_dir: Path
    out_dir: Path
    esa_tif: Path
    tree_meta_tif: Path
    tree_eth_tif: Path
    tree_tiles: Path
    dem_tif: Path
    veg_fp: Path
    wat_fp: Path
    bld_fp: Path
    imprv_fp: Path
    veg_ras: Path
    wat_ras: Path
    bld_ras: Path
    esa_resampled_raw: Path
    tree_meta_ras: Path
    tree_eth_ras: Path
    landuse_ras: Path
    tree_ras: Path
    dem_ras: Path
    dsm_plus_ras: Path
    lcz_tif: Path
    lcz_ras: Path
    wind_coeff_ras: Path

def build_paths(base: Path, city: str) -> Paths:
    """Construct standard input/output file paths for the selected city.

    Notes on tree tiles:
    - Temporary canopy tiles are stored under `<city>/tree_dsm_tiles` (in the
      per-city data folder) and then mosaicked into a single DSM written to
      `<city>/tree_dsm_1m_merged.tif`. The tile folder may be removed later in
      the pipeline to keep the workspace tidy.
    """
    data_dir = base / city
    out_dir = base / f"{city}_for_solweig"
    return Paths(
        data_dir=data_dir,
        out_dir=out_dir,
        esa_tif=data_dir / "ESA_WorldCover_2020.tif",
        tree_meta_tif=data_dir / "tree-meta.tif",
        tree_eth_tif=data_dir / "tree-eth.tif",
        tree_tiles=data_dir / "tree_dsm_tiles",
        dem_tif=data_dir / "downloaded_dem.tif",
        lcz_tif=data_dir / "LCZ_raw.tif",
        veg_fp=data_dir / "vegetation.gpkg",
        wat_fp=data_dir / "water.gpkg",
        bld_fp=data_dir / "building.gpkg",
        imprv_fp=data_dir / "impervious.gpkg",
        veg_ras=out_dir / "Vegetation.tif",
        wat_ras=out_dir / "Water.tif",
        bld_ras=out_dir / "Buildings.tif",
        esa_resampled_raw=out_dir / "_esa_raw_resampled.tif",
        tree_meta_ras=out_dir / "_tree_meta_resampled.tif",
        tree_eth_ras=out_dir / "_tree_eth_resampled.tif",
        landuse_ras=out_dir / "Landuse.tif",
        tree_ras=out_dir / "Trees.tif",
        dem_ras=out_dir / "DEM.tif",
        dsm_plus_ras=out_dir / "Building_DSM.tif",
        lcz_ras=out_dir / "LCZ.tif",
        wind_coeff_ras=out_dir / "WindCoeff_dir000.tif",
    )

# ------------------------------- Config ------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_BASE_CANDIDATE = Path("<author's workspace>")
# Default workspace root; fall back to the repository root if the preferred base is absent.
if _DEFAULT_BASE_CANDIDATE.exists():
    DEFAULT_BASE = str(_DEFAULT_BASE_CANDIDATE)
else:
    DEFAULT_BASE = str(REPO_ROOT)
G0 = 9.80665  # standard gravity (m s-2)
# Air density × specific heat capacity (rho * Cp) to convert fluxes to kinematic units
RHO_CP = 1.225 * 1005.0

# Variable standardization (common to DDS and ERA5)
VAR_MAP = {
    "t2m": "T2M", "air_temperature": "T2M",
    "T_2M": "T2M",
    "skt": "SKT", "skin_temperature": "SKT",
    "relative_humidity": "RH2M",
    "ssrd": "SWDOWN", "surface_net_downward_shortwave_flux": "SWDOWN",
    "ASOB_S": "SWDOWN",
    "strd": "LWDOWN", "surface_net_downward_longwave_flux": "LWDOWN",
    "ATHB_S": "LWDOWN",
    "sp": "PSFC", "air_pressure_at_sea_level": "PSFC",
    "PMSL": "PSFC",
    "u10": "U10M", "grid_eastward_wind": "U10M",
    "U_10M": "U10M",
    "v10": "V10M", "grid_northward_wind": "V10M",
    "V_10M": "V10M",
    "surface_altitude": "HGT", "HSURF": "HGT",
    # Roughness length from ERA5: forecast_surface_roughness (and common aliases)
    "z0": "Z0", "forecast_surface_roughness": "Z0", "surface_roughness": "Z0", "roughness_length": "Z0",
}
DIMS_MAP = {"latitude": "lat", "longitude": "lon"}
WANTED_VARS = [
    "T2M", "SKT", "RH2M", "SWDOWN", "HGT", "LWDOWN", "PSFC", "U10M", "V10M",
    "U10M_ORIGINAL", "V10M_ORIGINAL", "Z0", "Z0_CITY", "UHI_CYCLE",
]

# ------------------------------- OSM Tags ----------------------------------- #

OSM_TAGS_GREEN = {
    "leisure": ["park", "garden", "golf_course", "common", "nature_reserve"],
    "landuse": ["grass", "forest", "recreation_ground", "village_green", "meadow", "allotments"],
    "natural": ["wood", "scrub", "heath", "grassland", "shrubbery"],
    "boundary": ["national_park"],
    "shop": ["garden_centre", "nursery", "florist", "horticultural_goods", "horticultural_goods_store"],
}

OSM_TAGS_WATER = {
    "natural": ["water", "sea", "bay", "strait", "fjord"],
    "water": True,
    "waterway": ["riverbank", "reservoir", "canal", "basin"],
    "landuse": ["reservoir", "basin", "salt_pond", "fish_pond"],
    "place": ["sea", "ocean", "bay"],
}

OSM_TAGS_IMPERVIOUS_ASPHALT = {
    "surface": ["asphalt", "concrete", "paving_stones", "cobblestone"],
    "waterway": ["dock"],
}
OSM_TAGS_IMPERVIOUS_PARKING = {"amenity": "parking"}
OSM_TAGS_STREETS = {
    "highway": [
        "motorway", "trunk", "primary", "secondary", "tertiary",
        "unclassified", "residential", "service", "living_street", "road",
        "pedestrian",
    ]
}
STREETS_LINE_HALFWIDTH_M = float(os.environ.get("STREETS_LINE_HALFWIDTH_M", "4.0"))

# ==========================
# Default city presets
# ==========================
# --- INNSBRUCK (reference) ---

# --- PESCARA ---
# DEFAULT_LAT = 42.4643
# DEFAULT_LON = 14.1942
# DEFAULT_KM_BUFFER = 6
# DEFAULT_KM_REDUCED_LAT = 2
# DEFAULT_KM_REDUCED_LON = 2
# DEFAULT_YEAR_START = 2003
# DEFAULT_YEAR_END = 2023
# DEFAULT_RES_M = 3 
# --- TORINO ---
# DEFAULT_LAT = 45.0803
# DEFAULT_LON = 7.6669
# DEFAULT_KM_BUFFER = 6
# DEFAULT_KM_REDUCED_LAT = 2
# DEFAULT_KM_REDUCED_LON = 3
# DEFAULT_YEAR_START = 2003
# DEFAULT_YEAR_END = 2023
# DEFAULT_RES_M = 3
# # --- NAPOLI ---
DEFAULT_LAT = 40.8522
DEFAULT_LON = 14.2681
DEFAULT_KM_BUFFER = 6
DEFAULT_KM_REDUCED_LAT = 3
DEFAULT_KM_REDUCED_LON = 2
DEFAULT_YEAR_START = 2003
DEFAULT_YEAR_END = 2023
DEFAULT_RES_M = 3
# --- LECCE ---
# DEFAULT_LAT = 40.3548
# DEFAULT_LON = 18.1724
# DEFAULT_KM_BUFFER = 3
# DEFAULT_KM_REDUCED_LAT = 1
# DEFAULT_KM_REDUCED_LON = 1
# DEFAULT_YEAR_START = 2021
# DEFAULT_YEAR_END = 2023
# DEFAULT_RES_M = 3
# --- PALERMO ---
# DEFAULT_LAT = 38.1157
# DEFAULT_LON = 13.3615
# DEFAULT_KM_BUFFER = 6
# DEFAULT_KM_REDUCED_LAT = 2
# DEFAULT_KM_REDUCED_LON = 2
# DEFAULT_YEAR_START = 2003
# DEFAULT_YEAR_END = 2004
# DEFAULT_RES_M = 3  # reference grid resolution (meters)

# --- AMSTERDAM ---
# DEFAULT_LAT = 52.3676
# DEFAULT_LON = 4.9041
# DEFAULT_KM_BUFFER = 12
# DEFAULT_KM_REDUCED_LAT = 2
# DEFAULT_KM_REDUCED_LON = 2
# DEFAULT_YEAR_START = 2013
# DEFAULT_YEAR_END = 2023
# DEFAULT_RES_M = 3  # reference grid resolution (meters)

# --- GHENT ---
# DEFAULT_LAT = 51.0543
# DEFAULT_LON = 3.7174
# DEFAULT_KM_BUFFER = 6
# DEFAULT_KM_REDUCED_LAT = 1
# DEFAULT_KM_REDUCED_LON = 1
# DEFAULT_YEAR_START = 2013
# DEFAULT_YEAR_END = 2014
# DEFAULT_RES_M = 3  # reference grid resolution (meters)

# --- DORTMUND ---
#DEFAULT_LAT = 51.510
#DEFAULT_LON = 7.4733
#DEFAULT_KM_BUFFER = 8
#DEFAULT_KM_REDUCED_LAT = 3
#DEFAULT_KM_REDUCED_LON = 1
#DEFAULT_YEAR_START = 2024
#DEFAULT_YEAR_END = 2025
#DEFAULT_RES_M = 2  # reference grid resolution (meters)

# --- TEMPE ---
# DEFAULT_LAT = 33.425
# DEFAULT_LON = -111.94
# DEFAULT_KM_BUFFER = 8
# DEFAULT_KM_REDUCED_LAT = 1
# DEFAULT_KM_REDUCED_LON = 1
# DEFAULT_YEAR_START = 2016
# DEFAULT_YEAR_END = 2021
# DEFAULT_RES_M = 3  # reference grid resolution (meters)
# --- JODHPUR ---
# DEFAULT_LAT = 26.2389
# DEFAULT_LON = 73.0243
# DEFAULT_KM_BUFFER = 6
# DEFAULT_KM_REDUCED_LAT = 1
# DEFAULT_KM_REDUCED_LON = 1
# DEFAULT_YEAR_START = 2013
# DEFAULT_YEAR_END = 2014
# DEFAULT_RES_M = 2  # reference grid resolution (meters)

# --- ROME ---
#DEFAULT_LAT = 41.9028
#DEFAULT_LON = 12.4964
#DEFAULT_KM_BUFFER = 7        
#DEFAULT_KM_REDUCED_LAT = 2
#DEFAULT_KM_REDUCED_LON = 2
#DEFAULT_YEAR_START = 2013
#DEFAULT_YEAR_END = 2023
#DEFAULT_RES_M = 3               # reference grid resolution (meters)
# --- PALERMO ---
#DEFAULT_LAT = 38.1157
#DEFAULT_LON = 13.3615
#DEFAULT_KM_BUFFER = 7        
#DEFAULT_KM_REDUCED_LAT = 2
#DEFAULT_KM_REDUCED_LON = 2
#DEFAULT_YEAR_START = 2013
#DEFAULT_YEAR_END = 2023
#DEFAULT_RES_M = 3               # reference grid resolution (meters)
# Common time lists
HOURS = [f"{h:02d}:00" for h in range(24)]
DAYS  = [f"{d:02d}" for d in range(1, 32)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]


# ------------------------------- Utils -------------------------------------- #

def tlog(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def _path_size_mb(path: Path) -> float:
    try:
        return path.stat().st_size / 1e6
    except Exception:
        return 0.0

def timed(label):
    def deco(f):
        def w(*a, **k):
            t0 = time.time(); tlog(f"{label} ...")
            r = f(*a, **k)
            tlog(f"{label} done in {time.time()-t0:.2f}s\n"); return r
        return w
    return deco

def ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)

def safe_rmtree(dir_path: Path, parent_dir: Path, name: str = "directory") -> bool:
    """Remove a directory only if it is safely contained by parent_dir."""
    if not dir_path.exists():
        return False
    try:
        dir_resolved = dir_path.resolve()
        parent_resolved = parent_dir.resolve()
        if dir_resolved == parent_resolved:
            tlog(f"{name}: SAFETY CHECK FAILED: attempted to delete parent directory; skipping.")
            return False
        if not str(dir_resolved).startswith(str(parent_resolved) + os.sep):
            tlog(f"{name}: SAFETY CHECK FAILED: directory is outside parent; skipping.")
            return False
    except Exception as e:
        tlog(f"{name}: SAFETY CHECK ERROR: could not validate path ({e}); skipping.")
        return False

    try:
        shutil.rmtree(dir_path)
        tlog(f"{name}: Removed directory: {dir_path.name}")
        return True
    except Exception as e:
        tlog(f"{name}: Warning: could not remove directory {dir_path.name}: {e}")
        return False

def fail(msg):
    tlog(f"ERROR: {msg}")
    sys.exit(1)

def clear_osmnx_cache():
    """Best-effort: empty OSMnx on-disk HTTP cache without removing the folder.
    OSMnx typically caches in ox.settings.cache_folder (e.g., ~/.cache/osmnx).
    This function silently ignores errors and logs what it removes.
    """
    try:
        import osmnx as ox
    except Exception:
        tlog("OSMnx not available; skipping cache clear")
        return

    try:
        cache_dir = None
        try:
            cache_dir = getattr(ox.settings, "cache_folder", None)
        except Exception:
            cache_dir = None
        if cache_dir is None:
            # fallback to common default
            cache_dir = str(Path.home() / ".cache" / "osmnx")
        cache_path = Path(cache_dir)
        if cache_path.exists() and cache_path.is_dir():
            removed = 0
            for p in cache_path.iterdir():
                try:
                    if p.is_file() or p.is_symlink():
                        p.unlink()
                        removed += 1
                    elif p.is_dir():
                        if safe_rmtree(p, cache_path, "OSMnx cache"):
                            removed += 1
                except Exception:
                    pass
            tlog(f"OSMnx cache cleared: {removed} entries from {cache_path}")
    except Exception as e:
        tlog(f"WARNING: could not clear OSMnx cache: {e}")


# ----------------------------- BBoxes / CRS --------------------------------- #

def utm_epsg_from_latlon(lat, lon):
    zone = int((lon + 180) / 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return f"EPSG:{epsg}"

def parse_bbox_swne(text: str) -> List[float]:
    """Parse bbox string in SW/NE order: min_lon,min_lat,max_lon,max_lat."""
    try:
        parts = [float(p.strip()) for p in str(text).split(",")]
    except Exception as e:
        raise ValueError(f"Invalid --bbox-swne format ({text!r}): {e}") from e

    if len(parts) != 4:
        raise ValueError(
            f"Invalid --bbox-swne ({text!r}): expected 4 comma-separated values "
            "min_lon,min_lat,max_lon,max_lat"
        )

    min_lon, min_lat, max_lon, max_lat = parts
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(
            f"Invalid --bbox-swne ({text!r}): require min_lon < max_lon and min_lat < max_lat"
        )
    if min_lon < -180 or max_lon > 180:
        raise ValueError(f"Invalid --bbox-swne ({text!r}): longitude must be within [-180, 180]")
    if min_lat < -90 or max_lat > 90:
        raise ValueError(f"Invalid --bbox-swne ({text!r}): latitude must be within [-90, 90]")

    return [min_lon, min_lat, max_lon, max_lat]

def _km_per_degree_lon(ref_lat: float) -> float:
    cos_lat = max(math.cos(math.radians(ref_lat)), 1e-6)
    return 111.320 * cos_lat

def _expand_bbox_by_km(bbox4326: List[float], extra_km: float) -> List[float]:
    """Expand bbox by extra_km on all sides in geographic degrees."""
    min_lon, min_lat, max_lon, max_lat = bbox4326
    ref_lat = 0.5 * (min_lat + max_lat)
    km_per_deg_lat = 110.574
    km_per_deg_lon = _km_per_degree_lon(ref_lat)
    dlat = extra_km / km_per_deg_lat
    dlon = extra_km / km_per_deg_lon
    return [
        max(-180.0, min_lon - dlon),
        max(-90.0, min_lat - dlat),
        min(180.0, max_lon + dlon),
        min(90.0, max_lat + dlat),
    ]

def _bbox_osm_with_margin_km(bbox4326: List[float], extra_km: float = 1.0) -> List[float]:
    """Return bbox for OSM/CDS APIs in [min_lat, min_lon, max_lat, max_lon] order."""
    min_lon, min_lat, max_lon, max_lat = bbox4326
    ref_lat = 0.5 * (min_lat + max_lat)
    km_per_deg_lat = 110.574
    km_per_deg_lon = _km_per_degree_lon(ref_lat)
    return [
        min_lat - extra_km / km_per_deg_lat,
        min_lon - extra_km / km_per_deg_lon,
        max_lat + extra_km / km_per_deg_lat,
        max_lon + extra_km / km_per_deg_lon,
    ]

def _to_utm_polygon(bbox4326: List[float], crs_utm: str):
    return gpd.GeoSeries([box(*bbox4326)], crs="EPSG:4326").to_crs(crs_utm).geometry[0]


def _metric_crs_for_nearest(gdf: gpd.GeoDataFrame):
    """Return a local projected CRS for distance-based GeoPandas operations."""
    try:
        if gdf.crs is not None and gdf.crs.is_projected:
            return gdf.crs
    except Exception:
        pass

    try:
        ref = gdf[gdf.geometry.notnull()].copy()
        if ref.empty:
            return "EPSG:3857"
        if ref.crs is None:
            ref = ref.set_crs("EPSG:4326")
        elif not ref.crs.is_geographic:
            ref = ref.to_crs("EPSG:4326")
        minx, miny, maxx, maxy = ref.total_bounds
        lon = float((minx + maxx) / 2.0)
        lat = float((miny + maxy) / 2.0)
        if not (np.isfinite(lat) and np.isfinite(lon)):
            return "EPSG:3857"
        return utm_epsg_from_latlon(lat, lon)
    except Exception:
        return "EPSG:3857"


def _degree_distance_to_meters(distance_deg: float) -> float:
    """Approximate a small angular search radius as meters for local UTM joins."""
    try:
        return max(0.0, float(distance_deg) * 111_320.0)
    except Exception:
        return 0.0


def compute_bounding_boxes(lat, lon, km_buffer, km_reduced_lat, km_reduced_lon):
    """Compute geographic/UTM bounding boxes and a reduced SOLWEIG domain.

    Returns a BBoxes dataclass with:
    - bbox4326: [min_lon, min_lat, max_lon, max_lat] for downloads
    - bbox_osm: [min_lat, min_lon, max_lat, max_lon] for OSM/CDS area
    - bbox_utm: shapely polygon of the full domain in UTM
    - bbox_utm_solweig: shapely polygon shrunk by km_reduced_* used for SOLWEIG grid
    - crs_utm: target UTM CRS as EPSG string
    """
    km_per_deg_lat = 110.574
    km_per_deg_lon = _km_per_degree_lon(lat)
    dlat, dlon = km_buffer / km_per_deg_lat, km_buffer / km_per_deg_lon
    min_lat, max_lat, min_lon, max_lon = lat - dlat, lat + dlat, lon - dlon, lon + dlon
    bbox4326 = [min_lon, min_lat, max_lon, max_lat]
    bbox_osm = _bbox_osm_with_margin_km(bbox4326, extra_km=1.0)
    crs_wgs84, crs_utm = "EPSG:4326", utm_epsg_from_latlon(lat, lon)
    bbox_utm = gpd.GeoSeries([box(*bbox4326)], crs=crs_wgs84).to_crs(crs_utm).geometry[0]
    # Shrink for SOLWEIG domain
    sx, sy = km_reduced_lon * 1000.0, km_reduced_lat * 1000.0
    minx, miny, maxx, maxy = bbox_utm.bounds
    bbox_utm_solweig = box(minx + sx, miny + sy, maxx - sx, maxy - sy)
    return BBoxes(bbox4326, bbox_osm, bbox_utm, bbox_utm_solweig, crs_utm)

def compute_bounding_boxes_from_bbox(bbox4326_original: List[float], bbox_expand_km: float = 2.0):
    """Compute bboxes from an explicit SW/NE bbox.

    Workflow:
    - keep `bbox4326_original` as the final target domain
    - expand by `bbox_expand_km` for downloads/intermediate calculations
    - clip final rasters back to original bbox by using the original bbox as SOLWEIG grid domain
    """
    min_lon, min_lat, max_lon, max_lat = bbox4326_original
    center_lat = 0.5 * (min_lat + max_lat)
    center_lon = 0.5 * (min_lon + max_lon)
    crs_utm = utm_epsg_from_latlon(center_lat, center_lon)

    bbox4326_expanded = _expand_bbox_by_km(bbox4326_original, float(bbox_expand_km))
    bbox_osm = _bbox_osm_with_margin_km(bbox4326_expanded, extra_km=1.0)

    bbox_utm = _to_utm_polygon(bbox4326_expanded, crs_utm)
    bbox_utm_solweig = _to_utm_polygon(bbox4326_original, crs_utm)
    return BBoxes(bbox4326_expanded, bbox_osm, bbox_utm, bbox_utm_solweig, crs_utm)

# -------------------------- Country Helpers (Italy) ------------------------- #

ITALY_REGIONS = {
    "Abruzzo","Basilicata","Calabria","Campania","Emilia-Romagna","Friuli-Venezia Giulia",
    "Lazio","Liguria","Lombardia","Marche","Molise","Piemonte","Puglia","Sardegna",
    "Sicilia","Toscana","Trentino-Alto Adige/Südtirol","Umbria","Valle d'Aosta/Vallée d'Aoste","Veneto"
}

# ---------------------------- Reverse Geocode -------------------------------- #

@timed("Reverse geocoding")
def reverse_geocode(lat, lon):
    """Return (city, state, country_code) using Nominatim; fallback to Unknown."""
    try:
        from geopy.geocoders import Nominatim
    except Exception:
        tlog("geopy not available; reverse geocoding disabled")
        return "Unknown", "Unknown", ""

    geolocator = Nominatim(user_agent="solweig_builder")
    try:
        loc = geolocator.reverse((lat, lon), exactly_one=True, timeout=15)
        a = (loc.raw.get("address", {}) if loc else {})
        city = a.get("city") or a.get("town") or a.get("village") or a.get("municipality") or "Unknown"
        state = a.get("state", "Unknown")
        cc = (a.get("country_code") or "").lower()
        return city, state, cc
    except Exception:
        return "Unknown", "Unknown", ""

# ----------------------------- Earth Engine ---------------------------------- #
@timed("Initializing Earth Engine")
def safe_initialize_ee(project: str = "your-earth-engine-project"):
    """Authenticate and initialize Earth Engine.

    Priority:
    1) Service account from GOOGLE_APPLICATION_CREDENTIALS (+ EE_PROJECT_ID)
    2) Existing local ee auth cache
    3) Interactive ee.Authenticate() fallback
    """
    try:
        import ee
    except Exception:
        raise RuntimeError("earthengine-api (ee) is required for Earth Engine operations; install it and retry")

    project_id = (os.environ.get("EE_PROJECT_ID", "").strip() or project)
    creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    service_account = os.environ.get("EE_SERVICE_ACCOUNT", "").strip()

    # Preferred path on servers: service-account JSON key.
    if creds_path:
        key_fp = Path(creds_path).expanduser()
        if key_fp.exists():
            try:
                if not service_account:
                    with open(key_fp, "r", encoding="utf-8") as f:
                        service_account = (json.load(f).get("client_email") or "").strip()
                if not service_account:
                    raise RuntimeError("client_email missing in service-account JSON.")
                creds = ee.ServiceAccountCredentials(service_account, str(key_fp))
                ee.Initialize(credentials=creds, project=project_id)
                tlog(f"Earth Engine initialized with service account ({service_account}) project={project_id}")
                return
            except Exception as err:
                tlog(f"Service-account EE init failed ({err}); trying local auth fallback...")
        else:
            tlog(f"GOOGLE_APPLICATION_CREDENTIALS not found: {key_fp}; trying local auth fallback...")

    try:
        ee.Initialize(project=project_id)
        return
    except Exception:
        tlog("Earth Engine not initialized; starting interactive authentication...")

    try:
        ee.Authenticate(quiet=False)
        ee.Initialize(project=project_id)
    except Exception as err:
        raise RuntimeError(
            "Earth Engine initialization failed. Ensure ee.Authenticate() completes successfully."
        ) from err

# ------------------------------ OSM / GBA ------------------------------------ #

# Public GBA service providing global LOD1 building footprints/heights via WFS
GBA_URL = "https://tubvsig-so2sat-vm1.srv.mwn.de/geoserver/wfs"
GBA_LAYER = "global3D:lod1_global"
GBA_EE_TILE_ROOT = "projects/sat-io/open-datasets/GLOBAL_BUILDING_ATLAS"
GBA_WFS_RETRIES = int(os.environ.get("GBA_WFS_RETRIES", "3"))
GBA_WFS_TIMEOUT = int(os.environ.get("GBA_WFS_TIMEOUT", "180"))
OSM_OVERPASS_ENDPOINTS = [
    "https://overpass.osm.ch/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
OSM_TILE_DEG = float(os.environ.get("OSM_TILE_DEG", "0.05"))
OSM_OVERPASS_TIMEOUT = int(os.environ.get("OSM_OVERPASS_TIMEOUT", "180"))
OSM_TILE_WORKERS = int(os.environ.get("OSM_TILE_WORKERS", "4"))
OSM_PBF_PATH = Path(
    os.environ.get(
        "OSM_PBF_PATH",
        "<OSM extract dir>/italy-latest.osm.pbf",
    )
).expanduser()
OSM_PBF_POLYGON_LAYER = os.environ.get("OSM_PBF_POLYGON_LAYER", "multipolygons").strip() or "multipolygons"
OSM_PBF_LINE_LAYER = os.environ.get("OSM_PBF_LINE_LAYER", "lines").strip() or "lines"
GBA_WFS_WORKERS = int(os.environ.get("GBA_WFS_WORKERS", "4"))
OBM_TILE_WORKERS = int(os.environ.get("OBM_TILE_WORKERS", "4"))
MSFT_QK_WORKERS = int(os.environ.get("MSFT_QK_WORKERS", "4"))

def _bbox_to_poly(b):
    minx, miny, maxx, maxy = b
    return box(minx, miny, maxx, maxy)


def _overpass_endpoint_candidates() -> list[str]:
    endpoints = []
    env_url = os.environ.get("OSM_OVERPASS_URL", "").strip()
    if env_url:
        endpoints.append(env_url)
    endpoints.extend(OSM_OVERPASS_ENDPOINTS)
    seen = set()
    ordered = []
    for url in endpoints:
        if url and url not in seen:
            seen.add(url)
            ordered.append(url)
    return ordered


def _configure_osmnx(ox, overpass_url: str):
    try:
        ox.settings.requests_timeout = OSM_OVERPASS_TIMEOUT
    except Exception:
        pass
    try:
        ox.settings.overpass_url = overpass_url
    except Exception:
        pass


def _osm_features_from_polygon(ox, poly, tags, label: str) -> gpd.GeoDataFrame:
    last_err = None
    for endpoint in _overpass_endpoint_candidates():
        _configure_osmnx(ox, endpoint)
        try:
            return ox.features_from_polygon(poly, tags=tags)
        except Exception as e:
            if "No matching features" in str(e):
                tlog(f"{label}: no matching OSM features")
                return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
            last_err = e
            tlog(f"{label}: Overpass endpoint failed ({endpoint}): {_tail_text(str(e), max_lines=2, max_chars=300)}")
    if last_err is not None:
        raise last_err
    return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")


def _normalize_osm_gdf(gdf: gpd.GeoDataFrame, geom_types: list[str]) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    gdf = gdf.reset_index(drop=False)
    # osmnx can produce duplicate column names when ways and relations share tag keys;
    # SQLite/GPKG rejects tables with duplicate column names
    if gdf.columns.duplicated().any():
        gdf = gdf.loc[:, ~gdf.columns.duplicated()]
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    gdf = gdf[gdf.geometry.notnull()]
    return gdf[gdf.geom_type.isin(geom_types)].copy()


@lru_cache(maxsize=8)
def _osm_pbf_layer_bounds(pbf_path: str, layer: str) -> tuple[float, ...]:
    import pyogrio

    info = pyogrio.read_info(pbf_path, layer=layer)
    raw_bounds = info.get("total_bounds")
    return tuple(float(value) for value in raw_bounds) if raw_bounds is not None else ()


def _bbox_intersects(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    if len(left) != 4 or len(right) != 4:
        return True
    return not (left[2] < right[0] or left[0] > right[2] or left[3] < right[1] or left[1] > right[3])


_OSM_PBF_READ_LOCK = threading.Lock()


# Multipolygon relations cut at the extract boundary or broken upstream are
# repaired by GDAL (rings closed, parts collected); the per-feature notices
# carry no action for us, so drop them and keep every other GDAL message.
_OSM_PBF_GEOMETRY_NOTICES = (
    "Non closed ring detected",
    "organizePolygons() received an unexpected geometry",
)
warnings.filterwarnings(
    "ignore",
    message=r"(Non closed ring detected|organizePolygons\(\) received an unexpected geometry)",
    category=RuntimeWarning,
)


def _osm_pbf_gdal_error_handler(err_class, err_no, message):
    if any(notice in str(message) for notice in _OSM_PBF_GEOMETRY_NOTICES):
        return
    level = {1: "Debug", 2: "Warning", 3: "Failure", 4: "Fatal"}.get(err_class, str(err_class))
    print(f"{level} {err_no}: {message}", file=sys.stderr)


@lru_cache(maxsize=8)
def _read_osm_pbf_bbox(
    pbf_path: str, layer: str, bbox4326: tuple[float, float, float, float]
) -> gpd.GeoDataFrame:
    import pyogrio

    try:
        from osgeo import gdal
    except ImportError:
        return pyogrio.read_dataframe(pbf_path, layer=layer, bbox=bbox4326)
    # GDAL error handlers are per thread, so this only affects this read.
    gdal.PushErrorHandler(_osm_pbf_gdal_error_handler)
    try:
        return pyogrio.read_dataframe(pbf_path, layer=layer, bbox=bbox4326)
    finally:
        gdal.PopErrorHandler()


def _filter_osm_tags(gdf: gpd.GeoDataFrame, tags: dict[str, Any]) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf

    selected = pd.Series(False, index=gdf.index)
    other_tags = gdf.get("other_tags", pd.Series("", index=gdf.index)).fillna("").astype(str)
    for raw_key, values in (tags or {}).items():
        key = str(raw_key)
        key_selected = pd.Series(False, index=gdf.index)
        values_list = values if isinstance(values, (list, tuple, set)) else [values]
        if key in gdf.columns:
            if values is True:
                key_selected |= gdf[key].notna() & gdf[key].astype(str).ne("")
            else:
                key_selected |= gdf[key].astype(str).isin([str(value) for value in values_list])
        if values is True:
            key_selected |= other_tags.str.contains(f'"{key}"=>', regex=False)
        else:
            for value in values_list:
                key_selected |= other_tags.str.contains(f'"{key}"=>"{value}"', regex=False)
        selected |= key_selected
    return gdf.loc[selected].copy()


def _get_osm_features_from_pbf(
    bbox4326, tags, geom_types: list[str], label: str
) -> gpd.GeoDataFrame | None:
    """Read the national OSM extract; return None only when Overpass fallback is needed."""
    if not OSM_PBF_PATH.is_file():
        tlog(f"{label}: local OSM PBF not found ({OSM_PBF_PATH}); using Overpass")
        return None

    wants_lines = any(geom_type in {"LineString", "MultiLineString"} for geom_type in geom_types)
    layer = OSM_PBF_LINE_LAYER if wants_lines else OSM_PBF_POLYGON_LAYER
    try:
        pbf_bounds = _osm_pbf_layer_bounds(str(OSM_PBF_PATH), layer)
        query_bounds = tuple(float(value) for value in bbox4326)
        if not _bbox_intersects(query_bounds, pbf_bounds):
            tlog(f"{label}: domain is outside local OSM PBF coverage; using Overpass")
            return None
        tlog(f"{label}: reading {layer} from local OSM PBF ({OSM_PBF_PATH})")
        # The OSM GDAL driver scans the national PBF. Serialize and cache one
        # bbox extraction per layer, then apply each URBANSCAPE tag set in memory.
        with _OSM_PBF_READ_LOCK:
            source = _read_osm_pbf_bbox(str(OSM_PBF_PATH), layer, query_bounds)
        gdf = _filter_osm_tags(source, tags)
        gdf = _normalize_osm_gdf(gdf, geom_types)
        tlog(f"{label}: fetched {len(gdf)} feature(s) from local OSM PBF")
        return gdf
    except Exception as exc:
        tlog(f"{label}: local OSM PBF read failed ({exc}); using Overpass")
        return None



def _get_osm_features_from_overpass(bbox4326, tags, geom_types: list[str], label: str) -> gpd.GeoDataFrame:
    """Fetch OSM features for the exact bbox, tiling only if Overpass rejects the full query."""
    try:
        import osmnx as ox
    except Exception as e:
        tlog(f"OSMnx not available: {e}")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    poly = box(*bbox4326)
    try:
        gdf = _osm_features_from_polygon(ox, poly, tags, label)
        gdf = _normalize_osm_gdf(gdf, geom_types)
        tlog(f"{label}: fetched {len(gdf)} feature(s)")
        return gdf
    except Exception as e:
        tlog(f"{label}: full-bbox OSM fetch failed; retrying tiled ({e})")

    frames = []
    tiles = list(_generate_tiles(bbox4326, size_deg=OSM_TILE_DEG))
    n_tiles = len(tiles)
    tlog(f"{label}: tiled OSM fetch with {n_tiles} tile(s), tile_deg={OSM_TILE_DEG:g}, workers={min(n_tiles, OSM_TILE_WORKERS)}")

    def _fetch_tile(args):
        i, tile = args
        try:
            gdf_tile = _osm_features_from_polygon(ox, box(*tile), tags, f"{label} tile {i}/{n_tiles}")
            return _normalize_osm_gdf(gdf_tile, geom_types)
        except Exception as e:
            tlog(f"{label}: tile {i}/{n_tiles} failed: {e}")
            return None

    with ThreadPoolExecutor(max_workers=min(n_tiles, OSM_TILE_WORKERS)) as executor:
        for result in executor.map(_fetch_tile, enumerate(tiles, start=1)):
            if result is not None and not result.empty:
                frames.append(result)

    if not frames:
        tlog(f"{label}: no OSM data returned")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    out = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    out = out[out.geometry.notnull()]
    out = out[out.geom_type.isin(geom_types)].copy()
    out = drop_duplicate_geometries(out)
    tlog(f"{label}: fetched {len(out)} feature(s) from tiled OSM")
    return out


def _get_osm_features(bbox4326, tags, geom_types: list[str], label: str) -> gpd.GeoDataFrame:
    local_features = _get_osm_features_from_pbf(bbox4326, tags, geom_types, label)
    if local_features is not None:
        return local_features
    return _get_osm_features_from_overpass(bbox4326, tags, geom_types, label)


def _get_osm_polygons(bbox4326, tags):
    """Fetch OSM polygon features with endpoint rotation and tiled fallback."""
    return _get_osm_features(bbox4326, tags, ["Polygon", "MultiPolygon"], "OSM polygons")


def _filter_osm_impervious_features(gdf: gpd.GeoDataFrame, label: str = "OSM Impervious") -> gpd.GeoDataFrame:
    """Drop abstract OSM relations that should not become impervious polygons."""
    if gdf is None or gdf.empty:
        return gdf

    drop_mask = pd.Series(False, index=gdf.index)
    if "boundary" in gdf.columns:
        drop_mask |= gdf["boundary"].notna()
    if "admin_level" in gdf.columns:
        drop_mask |= gdf["admin_level"].notna()
    if "route" in gdf.columns:
        drop_mask |= gdf["route"].notna()
    if "type" in gdf.columns:
        drop_mask |= gdf["type"].isin(["boundary", "route", "site"])

    removed = int(drop_mask.sum())
    if removed:
        gdf = gdf.loc[~drop_mask].copy()
        tlog(f"{label}: filtered {removed} administrative/abstract features, kept {len(gdf)}")
    return gdf


def _get_osm_lines(bbox4326, tags):
    """Fetch OSM linear features with endpoint rotation and tiled fallback."""
    return _get_osm_features(bbox4326, tags, ["LineString", "MultiLineString"], "OSM lines")


def _buffer_lines_to_polygons(gdf_lines: gpd.GeoDataFrame, buffer_m: float, crs_utm: str) -> gpd.GeoDataFrame | None:
    """Convert line features to polygon corridors using a metric buffer."""
    if gdf_lines is None or gdf_lines.empty:
        return None
    try:
        g = gdf_lines.copy()
        if g.crs is None:
            g = g.set_crs("EPSG:4326")
        g_utm = g.to_crs(crs_utm)
        g_utm = g_utm[g_utm.geometry.notnull()].copy()
        if g_utm.empty:
            return None
        g_utm["geometry"] = g_utm.geometry.buffer(float(buffer_m))
        g_utm = g_utm[g_utm.geometry.notnull()].copy()
        if g_utm.empty:
            return None
        g_poly = g_utm.to_crs("EPSG:4326")
        g_poly = g_poly[g_poly.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
        return g_poly if not g_poly.empty else None
    except Exception as e:
        tlog(f"Streets buffer failed: {e}")
        return None



def _format_gba_lon(val: float) -> str:
    prefix = "e" if val >= 0 else "w"
    return f"{prefix}{abs(int(round(val))):03d}"


def _format_gba_lat(val: float) -> str:
    prefix = "n" if val >= 0 else "s"
    return f"{prefix}{abs(int(round(val))):02d}"


def _gba_tile_name(bbox4326, step=5.0) -> str:
    """Return the 5°×5° GBA tile identifier covering the bbox centroid."""

    min_lon, min_lat, max_lon, max_lat = bbox4326
    lon = (min_lon + max_lon) / 2.0
    lat = (min_lat + max_lat) / 2.0

    lon_min = math.floor(lon / step) * step
    lon_max = lon_min + step
    lon_min = max(-180.0, lon_min)
    lon_max = min(180.0, lon_max)

    lat_max = math.ceil(lat / step) * step
    lat_max = min(90.0, lat_max)
    lat_min = lat_max - step
    lat_min = max(-90.0, lat_min)

    return (
        f"{_format_gba_lon(lon_min)}_{_format_gba_lat(lat_max)}_"
        f"{_format_gba_lon(lon_max)}_{_format_gba_lat(lat_min)}"
    )


class GbaWfsAccessDenied(RuntimeError):
    """The GBA WFS refused the request; smaller tiles will not help."""


def _fetch_gba_buildings_tiled(bbox4326, tile_deg=0.1):
    """Fetch buildings from the GBA WFS by tiling the bbox to avoid server limits.

    Returns a GeoDataFrame in EPSG:4326 with only polygonal geometries.
    De-duplicates features across tiles via geometry WKB.
    """
    to_3857 = Transformer.from_crs(4326, 3857, always_xy=True).transform
    overlap_deg = 0.001
    bb_minx, bb_miny, bb_maxx, bb_maxy = bbox4326
    all_tiles = list(_generate_tiles(bbox4326, size_deg=tile_deg))
    n_tiles = len(all_tiles)
    n_workers = min(n_tiles, GBA_WFS_WORKERS)
    tlog(f"[buildings] GBA WFS: {n_tiles} tile(s) to fetch (tile_deg={tile_deg}, workers={n_workers})")

    def _fetch_one(tile_i_tile):
        tile_i, (xmin, ymin, xmax, ymax) = tile_i_tile
        tlog(f"[buildings] GBA WFS: tile {tile_i}/{n_tiles} [{xmin:.4f},{ymin:.4f},{xmax:.4f},{ymax:.4f}]")
        exmin = max(bb_minx, xmin - overlap_deg)
        exymin = max(bb_miny, ymin - overlap_deg)
        exmax = min(bb_maxx, xmax + overlap_deg)
        exymax = min(bb_maxy, ymax + overlap_deg)
        minx, miny = to_3857(exmin, exymin)
        maxx, maxy = to_3857(exmax, exymax)
        bbox_3857_str = f"{minx},{miny},{maxx},{maxy},EPSG:3857"
        params = {
            "service": "WFS", "version": "2.0.0", "request": "GetFeature",
            "typeNames": GBA_LAYER, "outputFormat": "application/json", "bbox": bbox_3857_str,
        }
        headers = {
            "Accept": "application/json",
            "User-Agent": "GLIDE-SOL-preprocessor/1.0",
            "Connection": "close",
        }
        for attempt in range(1, max(1, GBA_WFS_RETRIES) + 1):
            try:
                r = requests.get(GBA_URL, params=params, headers=headers, timeout=GBA_WFS_TIMEOUT)
                if r.status_code in (401, 403):
                    raise GbaWfsAccessDenied(f"{r.status_code} {r.reason or 'unknown'}")
                if not r.ok:
                    reason = r.reason or "unknown"
                    detail = ""
                    try:
                        snippet = r.text.strip().replace("\n", " ")
                        if snippet:
                            detail = f" | {snippet[:180]}"
                    except Exception:
                        pass
                    tlog(
                        f"GBA request failed ({r.status_code} {reason}) for tile "
                        f"{xmin:.4f},{ymin:.4f},{xmax:.4f},{ymax:.4f}{detail}"
                    )
                    return None
                tmp = gpd.read_file(io.BytesIO(r.content))
                if tmp is None or tmp.empty:
                    return None
                if tmp.crs is None:
                    tmp = tmp.set_crs("EPSG:3857")
                tmp = tmp.to_crs(4326)
                return tmp[tmp.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
            except GbaWfsAccessDenied:
                raise
            except Exception as e:
                if attempt >= max(1, GBA_WFS_RETRIES):
                    tlog(f"GBA tile fetch failed after {attempt} attempt(s): {e}")
                    return None
                wait_s = min(2 ** (attempt - 1), 8)
                tlog(f"GBA tile fetch failed (attempt {attempt}/{GBA_WFS_RETRIES}): {e}; retrying in {wait_s}s")
                time.sleep(wait_s)
        return None

    frames = []
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for tmp in executor.map(_fetch_one, enumerate(all_tiles, start=1)):
            if tmp is not None and not tmp.empty:
                frames.append(tmp)

    if not frames:
        tlog("GBA building download produced no data for the requested area")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    return drop_duplicate_geometries(gdf)


def _clip_polygons(gdf: gpd.GeoDataFrame, clip_poly_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clip polygons with a polygon clipper; returns input if clipping fails."""
    if gdf is None or gdf.empty:
        return gdf
    try:
        return gpd.overlay(gdf, clip_poly_gdf, how="intersection")
    except Exception:
        try:
            return gdf.clip(clip_poly_gdf.geometry.iloc[0])
        except Exception:
            return gdf


def _grid_cells(bbox4326, cols, rows):
    xmin, ymin, xmax, ymax = bbox4326
    dx = (xmax - xmin) / cols
    dy = (ymax - ymin) / rows
    cells = []
    for r in range(rows):
        for c in range(cols):
            x0 = xmin + c * dx
            x1 = xmin + (c + 1) * dx
            y0 = ymin + r * dy
            y1 = ymin + (r + 1) * dy
            cells.append([x0, y0, x1, y1])
    return cells


def _ee_split_config(bbox4326):
    """Determine EE split heuristics based on AOI dimensions (degrees)."""

    min_lon, min_lat, max_lon, max_lat = bbox4326
    width = max(max_lon - min_lon, 1e-6)
    height = max(max_lat - min_lat, 1e-6)
    area = width * height

    if area <= 0.02:
        return 120000, 1, 1
    if area <= 0.08:
        return 90000, 2, 2
    if area <= 0.2:
        return 70000, 3, 3
    if area <= 0.5:
        return 50000, 3, 3
    if area <= 1.5:
        return 40000, 4, 4
    return 30000, 4, 4


def _fetch_gba_buildings_ee_subset(bbox4326, cache_dir: Path) -> gpd.GeoDataFrame:
    """Download a GBA subset via Earth Engine if available."""
    tile_name = _gba_tile_name(bbox4326)
    asset = f"{GBA_EE_TILE_ROOT}/{tile_name}"
    tlog(f"Attempting GBA EE tile '{asset}'")

    try:
        import ee
        import geemap
    except Exception as e:
        tlog(f"Earth Engine/geemap not available: {e}")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    try:
        fc_tile = ee.FeatureCollection(asset)
    except Exception as e:
        tlog(f"GBA EE tile '{asset}' unavailable: {e}")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    roi = ee.Geometry.Rectangle(bbox4326, proj=None, geodesic=False)
    subset = fc_tile.filterBounds(roi)
    try:
        count = subset.size().getInfo()
    except Exception as e:
        tlog(f"Failed to count features in GBA EE tile '{asset}': {e}")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    if not count:
        tlog(f"GBA EE tile '{asset}' returned no features for the AOI")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    tlog(f"GBA EE tile '{asset}': {count} features in AOI")
    temp_dir = Path(cache_dir) / "gba_ee_temp"
    ensure_dir(temp_dir)
    exported_paths = []

    def _cleanup_temp():
        try:
            safe_rmtree(temp_dir, Path(cache_dir), "GBA temp")
        except Exception:
            pass

    def _export(fc_obj, suffix):
        import contextlib
        import traceback

        out_path = temp_dir / f"gba_subset_{suffix}.geojson"
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                geemap.ee_export_vector(fc_obj, filename=str(out_path))
            if out_path.exists() and out_path.stat().st_size > 0:
                exported_paths.append(out_path)
            else:
                tlog(f"GBA EE export produced empty file: {out_path.name}")
        except Exception as err:
            stdout_cap = buf.getvalue().strip()
            tlog(
                f"GBA EE export failed ({suffix}): {err or '(no message)'}"
                + (f"\n  geemap stdout: {stdout_cap}" if stdout_cap else "")
                + f"\n{traceback.format_exc()}"
            )

    # Adaptive recursive split keeps each export below the EE getDownloadURL limits.
    _EE_CELL_LIMIT = 50_000
    _MAX_DEPTH = 5
    leaf_cells: list[tuple] = []

    def _collect_leaves(fc_obj, cell_bbox, depth):
        try:
            n = fc_obj.size().getInfo()
        except Exception as e:
            tlog(f"GBA EE count failed (depth {depth}): {e}")
            return
        if not n:
            return
        if n > _EE_CELL_LIMIT and depth < _MAX_DEPTH:
            min_lon, min_lat, max_lon, max_lat = cell_bbox
            mid_lon = (min_lon + max_lon) / 2
            mid_lat = (min_lat + max_lat) / 2
            for sub in [
                (min_lon, min_lat, mid_lon, mid_lat),
                (mid_lon, min_lat, max_lon, mid_lat),
                (min_lon, mid_lat, mid_lon, max_lat),
                (mid_lon, mid_lat, max_lon, max_lat),
            ]:
                sub_geom = ee.Geometry.Rectangle(sub, proj=None, geodesic=False)
                _collect_leaves(fc_obj.filterBounds(sub_geom), sub, depth + 1)
        else:
            if n > _EE_CELL_LIMIT:
                tlog(f"GBA EE d{depth}: {n} features still exceed limit at max depth; skipping")
                return
            leaf_cells.append((fc_obj, cell_bbox, n))

    tlog(f"GBA EE: {count} features total - adaptive split (limit {_EE_CELL_LIMIT}/cell, max depth {_MAX_DEPTH})")
    _collect_leaves(subset, bbox4326, depth=0)

    if not leaf_cells:
        tlog("GBA EE split produced no leaf cells")
        _cleanup_temp()
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    tlog(f"GBA EE: {len(leaf_cells)} leaf cells - downloading in parallel")

    def _export_leaf(args):
        idx, (fc_obj, _cell_bbox, n) = args
        suffix = f"cell{idx:04d}"
        tlog(f"GBA EE [{suffix}]: {n} features - downloading")
        _export(fc_obj, suffix)

    n_workers = min(len(leaf_cells), 8)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(_export_leaf, enumerate(leaf_cells, start=1)))

    if not exported_paths:
        tlog("GBA EE export produced no files")
        _cleanup_temp()
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    gdfs = []
    for fp in exported_paths:
        try:
            df = gpd.read_file(fp)
            if df is None or df.empty:
                continue
            if df.crs is None:
                df = df.set_crs("EPSG:4326")
            else:
                df = df.to_crs("EPSG:4326")
            gdfs.append(df[df.geometry.notnull()])
        except Exception as e:
            tlog(f"Failed to read EE export {fp.name}: {e}")

    if not gdfs:
        tlog("GBA EE exports could not be read")
        _cleanup_temp()
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs="EPSG:4326")
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    clip_poly = box(*bbox4326)
    gdf = gdf[gdf.geometry.intersects(clip_poly)]
    if gdf.empty:
        tlog("GBA EE subset contains no polygons intersecting the AOI")
        _cleanup_temp()
        return gdf

    tlog(f"GBA EE Buildings (tile {tile_name}): {len(gdf)} polygons")
    result = gdf.reset_index(drop=True)
    _cleanup_temp()
    return result


# EUBUCCO is opt-in: its v0.1 endpoint was dead for a long time, so enabling it
# by default would silently change footprints of campaigns prepared without it.
DEFAULT_BUILDING_FOOTPRINT_SOURCES = ["MSFT", "OVERTURE", "GBA", "OBM", "OSM"]
SUPPORTED_BUILDING_FOOTPRINT_SOURCES = set(DEFAULT_BUILDING_FOOTPRINT_SOURCES) | {"EUBUCCO"}
DEFAULT_BUILDING_HEIGHT_SOURCES = ["GOOGLE2.5D", "GBA", "GHS_OBAT", "OBM"]
SUPPORTED_BUILDING_HEIGHT_SOURCES = set(DEFAULT_BUILDING_HEIGHT_SOURCES)

# Fixed defaults aligned with urbanscape/config/config.yaml
URBANSCAPE_TREE_SOURCES = ["META"]
URBANSCAPE_MIN_TREE_HGT_META = 2.5
URBANSCAPE_MIN_TREE_HGT_ETH = 5.0
URBANSCAPE_USE_TREE_ETH = False
URBANSCAPE_ESA_WATER_CLASSES = [80, 90]
URBANSCAPE_BLD_HGT_DIST_DEG = 0.002
URBANSCAPE_BLD_HGT_MIN_M = 3.0
MAX_BUILDING_DOWNLOAD_PROCESSES = 8


def _normalize_building_source(source: str) -> str:
    return str(source).strip().upper()


def _parse_building_sources(raw_sources) -> List[str]:
    if raw_sources is None:
        return DEFAULT_BUILDING_FOOTPRINT_SOURCES.copy()
    if isinstance(raw_sources, str):
        items = [s.strip() for s in raw_sources.split(",") if s.strip()]
    else:
        items = [str(s).strip() for s in raw_sources if str(s).strip()]
    ordered = []
    seen = set()
    for src in items:
        up = _normalize_building_source(src)
        if up in SUPPORTED_BUILDING_FOOTPRINT_SOURCES and up not in seen:
            ordered.append(up)
            seen.add(up)
    return ordered or DEFAULT_BUILDING_FOOTPRINT_SOURCES.copy()


def _parse_building_height_sources(raw_sources) -> List[str]:
    if raw_sources is None:
        return DEFAULT_BUILDING_HEIGHT_SOURCES.copy()
    if isinstance(raw_sources, str):
        items = [s.strip() for s in raw_sources.split(",") if s.strip()]
    else:
        items = [str(s).strip() for s in raw_sources if str(s).strip()]
    ordered = []
    seen = set()
    for src in items:
        up = _normalize_building_source(src)
        if up in SUPPORTED_BUILDING_HEIGHT_SOURCES and up not in seen:
            ordered.append(up)
            seen.add(up)
    return ordered or DEFAULT_BUILDING_HEIGHT_SOURCES.copy()


def get_building_source_path(data_dir: Path, source: str) -> Path:
    source = _normalize_building_source(source)
    return data_dir / f"bld_fp-{source.lower()}.gpkg"


def _cache_ok(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _gpkg_primary_layer(path: Path) -> str | None:
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
            row = conn.execute(
                "SELECT table_name FROM gpkg_contents "
                "WHERE data_type='features' ORDER BY table_name LIMIT 1"
            ).fetchone()
        return str(row[0]) if row else None
    except Exception:
        return None


def _gpkg_feature_count(path: Path, layer: str | None = None) -> int | None:
    if not _cache_ok(path) or path.suffix.lower() != ".gpkg":
        return None
    try:
        layer = layer or _gpkg_primary_layer(path)
        if not layer:
            return None
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
            quoted = '"' + layer.replace('"', '""') + '"'
            row = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()
        return int(row[0]) if row else None
    except Exception:
        return None


def _cached_vector_has_features(path: Path, label: str) -> bool:
    """Fast cache check for large GeoPackages without materializing geometry."""
    if not _cache_ok(path):
        return False
    count = _gpkg_feature_count(path)
    size_mb = _path_size_mb(path)
    if count is None:
        tlog(f"{label}: cached file {path.name} exists ({size_mb:.1f} MB); accepting without full read")
        return True
    if count > 0:
        tlog(f"{label}: using cached file {path.name} ({count:,} features, {size_mb:.1f} MB)")
        return True
    tlog(f"{label}: cached file {path.name} is empty; rebuilding")
    return False


def _load_cached_gdf(path: Path, label: str) -> gpd.GeoDataFrame | None:
    if path.exists() and path.stat().st_size > 0:
        try:
            t0 = time.time()
            tlog(f"{label}: reading cached file {path.name} ({_path_size_mb(path):.1f} MB) ...")
            gdf = gpd.read_file(path)
            if gdf is not None and not gdf.empty:
                tlog(f"{label}: using cached file {path.name} ({len(gdf):,} features) in {time.time()-t0:.1f}s")
                return gdf
            tlog(f"{label}: cached file {path.name} is empty after read")
        except Exception as e:
            tlog(f"{label}: cannot read cached file {path.name} ({e})")
    return None


def explode_multipolygons(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gdf
    mask = gdf.geometry.type == "MultiPolygon"
    if not mask.any():
        return gdf
    exploded = gdf[mask].explode(index_parts=False)
    polygons_only = gdf[~mask]
    return gpd.GeoDataFrame(pd.concat([polygons_only, exploded], ignore_index=True), crs=gdf.crs)


def drop_duplicate_geometries(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gdf
    gdf = gdf.copy()
    gdf["_wkb"] = gdf.geometry.to_wkb()
    gdf = gdf.drop_duplicates(subset="_wkb", keep="first")
    return gdf.drop(columns=["_wkb"])


def _clean_building_gdf(gdf: gpd.GeoDataFrame, clip_poly: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if clip_poly is not None and not gdf.empty:
        gdf = _clip_polygons(gdf, clip_poly)
    gdf = explode_multipolygons(gdf)
    gdf = drop_duplicate_geometries(gdf)
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gdf.reset_index(drop=True)


def _tail_text(text: str, max_lines: int = 10, max_chars: int = 1000) -> str:
    if not text:
        return ""
    lines = [ln for ln in str(text).strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    tail = "\n".join(lines[-max_lines:])
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


def _query_overture_buildings(bbox4326) -> gpd.GeoDataFrame:
    """Read Overture buildings directly from S3, bypassing its unreliable STAC index."""
    import duckdb
    import shapely.wkb as shapely_wkb
    from overturemaps.releases import get_latest_release

    min_lon, min_lat, max_lon, max_lat = (float(value) for value in bbox4326)
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        connection = None
        try:
            release = get_latest_release()
            connection = duckdb.connect()
            connection.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
            connection.execute("SET s3_region='us-west-2';")
            query = f"""
                SELECT * EXCLUDE (geometry, bbox), ST_AsWKB(geometry) AS wkb
                FROM read_parquet(
                    's3://overturemaps-us-west-2/release/{release}/theme=buildings/type=building/*',
                    hive_partitioning = true
                )
                WHERE bbox.xmin <= {max_lon} AND bbox.xmax >= {min_lon}
                  AND bbox.ymin <= {max_lat} AND bbox.ymax >= {min_lat}
            """
            rows = connection.execute(query).to_arrow_table().to_pylist()
            if not rows:
                tlog(f"[buildings] OVERTURE: no buildings in AOI (release {release})")
                return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
            wkb_values = [row.pop("wkb") for row in rows]
            geometries = [
                shapely_wkb.loads(bytes(value)) if value is not None else None
                for value in wkb_values
            ]
            tlog(f"[buildings] OVERTURE: downloaded {len(rows)} buildings (release {release})")
            return gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:4326")
        except Exception as exc:
            if attempt == max_attempts:
                raise RuntimeError(
                    f"Overture S3 query failed after {max_attempts} attempts: {exc}"
                ) from exc
            wait_seconds = 5 * (2 ** (attempt - 1))
            tlog(
                f"[buildings] OVERTURE: query failed ({attempt}/{max_attempts}); "
                f"retrying in {wait_seconds}s ({exc})"
            )
            time.sleep(wait_seconds)
        finally:
            if connection is not None:
                connection.close()

    return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")


def _download_buildings_from_osm(data_dir: Path, bbox4326, clip_poly: gpd.GeoDataFrame) -> Path | None:
    out_fp = get_building_source_path(data_dir, "OSM")
    if _cached_vector_has_features(out_fp, "OSM Buildings"):
        return out_fp
    gdf = _get_osm_polygons(bbox4326, {"building": True})
    gdf = _clean_building_gdf(gdf, clip_poly)
    if gdf.empty:
        tlog("[buildings] OSM: no data")
        return None
    keep = ["geometry"] + [c for c in ["height", "building:levels"] if c in gdf.columns]
    gdf = gdf[keep].copy()
    gdf["source"] = "OSM"
    gdf.to_file(out_fp, driver="GPKG")
    tlog(f"[buildings] OSM: saved {len(gdf)} polygons")
    return out_fp


def _download_buildings_from_gba(data_dir: Path, bbox4326, clip_poly: gpd.GeoDataFrame) -> Path | None:
    out_fp = get_building_source_path(data_dir, "GBA")
    if _cached_vector_has_features(out_fp, "GBA Buildings"):
        return out_fp

    tlog("[buildings] GBA: starting WFS tiled fetch...")
    gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    for tile_deg in (0.1, 0.05, 0.025):
        try:
            gdf = _fetch_gba_buildings_tiled(bbox4326, tile_deg=tile_deg)
        except GbaWfsAccessDenied as exc:
            tlog(f"[buildings] GBA: WFS access denied ({exc}); skipping remaining WFS attempts")
            gdf = None
            break
        if gdf is not None and not gdf.empty:
            break
        tlog(f"[buildings] GBA: WFS empty/failed at tile_deg={tile_deg:g}")
    if gdf is None or gdf.empty:
        tlog("[buildings] GBA: WFS failed/empty, trying Earth Engine fallback...")
        gdf = _fetch_gba_buildings_ee_subset(bbox4326, data_dir)
    gdf = _clean_building_gdf(gdf, clip_poly)
    if gdf.empty:
        tlog("[buildings] GBA: no data")
        return None
    gdf["source"] = "GBA"
    gdf.to_file(out_fp, driver="GPKG")
    tlog(f"[buildings] GBA: saved {len(gdf)} polygons")
    return out_fp


def _download_buildings_from_overture(data_dir: Path, bbox4326, clip_poly: gpd.GeoDataFrame) -> Path | None:
    out_fp = get_building_source_path(data_dir, "OVERTURE")
    if _cached_vector_has_features(out_fp, "Overture Buildings"):
        return out_fp

    try:
        gdf = _query_overture_buildings(bbox4326)
    except Exception as exc:
        tlog(f"[buildings] OVERTURE: download failed ({exc})")
        return None
    gdf = _clean_building_gdf(gdf, clip_poly)
    if gdf.empty:
        tlog("[buildings] OVERTURE: no polygon data")
        return None
    gdf["source"] = "OVERTURE"
    gdf.to_file(out_fp, driver="GPKG")
    tlog(f"[buildings] OVERTURE: saved {len(gdf)} polygons")
    return out_fp


def _get_obm_tiles_for_bbox(bbox4326) -> List[str]:
    try:
        import ee
    except Exception:
        return []
    min_lon, min_lat, max_lon, max_lat = bbox4326
    aoi = ee.Geometry.BBox(min_lon, min_lat, max_lon, max_lat)
    grid = ee.FeatureCollection("projects/sat-io/open-datasets/OPEN-BUILDING-MAPS/open_buildings_grid")
    tiles = grid.filterBounds(aoi)
    try:
        quadkeys = tiles.aggregate_array("quadkey").getInfo()
    except Exception:
        return []
    return sorted(set([str(q) for q in quadkeys if q is not None]))


def _get_obm_tile_download_url(quadkey: str) -> str | None:
    try:
        import ee
    except Exception:
        return None
    qk = str(quadkey)
    grid = ee.FeatureCollection("projects/sat-io/open-datasets/OPEN-BUILDING-MAPS/open_buildings_grid")
    feat = ee.Feature(grid.filter(ee.Filter.eq("quadkey", qk)).first())
    try:
        url = feat.get("URL").getInfo()
    except Exception:
        try:
            feat = ee.Feature(grid.filter(ee.Filter.eq("quadkey", int(qk))).first())
            url = feat.get("URL").getInfo()
        except Exception:
            url = None
    if isinstance(url, str) and url.strip():
        return url.strip()
    return None


def _parse_obm_height_to_m(height_val, stories_to_m: float = 2.7) -> float | None:
    import re
    if height_val is None:
        return None
    if not isinstance(height_val, str):
        try:
            return float(height_val)
        except Exception:
            return None
    txt = height_val.strip()
    if not txt:
        return None

    def _extract_range(pattern: str):
        m = re.search(pattern, txt)
        if not m:
            return None
        if m.group(2) is not None:
            try:
                v1 = float(m.group(1))
                v2 = float(m.group(2))
                return (v1 + v2) / 2.0
            except Exception:
                return None
        try:
            return float(m.group(1))
        except Exception:
            return None

    m = re.search(r"HHT:([0-9]+(?:\.[0-9]+)?)", txt)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            pass
    m = re.search(r"H:([0-9]+(?:\.[0-9]+)?)", txt)
    if m:
        try:
            return float(m.group(1)) * stories_to_m
        except Exception:
            pass
    happ = _extract_range(r"HAPP:([0-9]+(?:\.[0-9]+)?)(?:-([0-9]+(?:\.[0-9]+)?))?")
    if happ is not None:
        return happ * stories_to_m
    hbet = _extract_range(r"HBET:([0-9]+(?:\.[0-9]+)?)(?:-([0-9]+(?:\.[0-9]+)?))?")
    if hbet is not None:
        return hbet * stories_to_m
    return None


def _load_obm_tile_from_url(quadkey: str, bbox4326, cache_dir: Path) -> gpd.GeoDataFrame:
    tlog(f"[buildings] OBM {quadkey}: resolving download URL via EE...")
    url = _get_obm_tile_download_url(quadkey)
    if not url:
        tlog(f"[buildings] OBM {quadkey}: no URL found, skipping")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    ensure_dir(cache_dir)
    url_tail = url.split("/")[-1].split("?")[0] or f"building_{quadkey}.gpkg.bz2"
    archive_fp = cache_dir / url_tail
    gpkg_name = url_tail[:-4] if url_tail.lower().endswith(".bz2") else url_tail
    if not gpkg_name.lower().endswith(".gpkg"):
        gpkg_name = f"{gpkg_name}.gpkg"
    gpkg_fp = cache_dir / gpkg_name

    if not archive_fp.exists() or archive_fp.stat().st_size == 0:
        tlog(f"[buildings] OBM {quadkey}: downloading {url[:80]}...")
        try:
            with requests.get(url, stream=True, timeout=900) as r:
                r.raise_for_status()
                with archive_fp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            tlog(f"[buildings] OBM {quadkey}: download done ({archive_fp.stat().st_size/1e6:.1f} MB)")
        except Exception:
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    else:
        tlog(f"[buildings] OBM {quadkey}: using cached archive ({archive_fp.stat().st_size/1e6:.1f} MB)")

    if not gpkg_fp.exists() or gpkg_fp.stat().st_size == 0:
        tlog(f"[buildings] OBM {quadkey}: decompressing {archive_fp.name}...")
        try:
            if archive_fp.suffix.lower() == ".bz2":
                with bz2.open(archive_fp, "rb") as src, gpkg_fp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                gpkg_fp = archive_fp
            tlog(f"[buildings] OBM {quadkey}: decompression done")
        except Exception:
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    min_lon, min_lat, max_lon, max_lat = bbox4326
    tlog(f"[buildings] OBM {quadkey}: reading {gpkg_fp.name} with bbox filter...")
    try:
        gdf = gpd.read_file(gpkg_fp, layer="building", bbox=(min_lon, min_lat, max_lon, max_lat))
    except Exception:
        try:
            gdf = gpd.read_file(gpkg_fp, bbox=(min_lon, min_lat, max_lon, max_lat))
        except Exception:
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    clip_poly = gpd.GeoDataFrame(geometry=[_bbox_to_poly(bbox4326)], crs="EPSG:4326")
    gdf = _clean_building_gdf(gdf, clip_poly)
    if gdf.empty:
        return gdf
    if "height" in gdf.columns:
        gdf["height_m"] = gdf["height"].apply(_parse_obm_height_to_m)
    return gdf


def _download_buildings_from_obm(data_dir: Path, bbox4326) -> Path | None:
    out_fp = get_building_source_path(data_dir, "OBM")
    if _cached_vector_has_features(out_fp, "OBM Buildings"):
        return out_fp
    tlog("[buildings] OBM: querying EE for intersecting tiles...")
    quadkeys = _get_obm_tiles_for_bbox(bbox4326)
    if not quadkeys:
        tlog("[buildings] OBM: no intersecting tiles")
        return None
    n_qk = len(quadkeys)
    n_workers = min(n_qk, OBM_TILE_WORKERS)
    tlog(f"[buildings] OBM: {n_qk} tile(s): {quadkeys} (workers={n_workers})")
    frames = []
    cache_dir = data_dir / "obm_tiles_cache"

    def _fetch_obm(qk_i_qk):
        qk_i, qk = qk_i_qk
        tlog(f"[buildings] OBM: tile {qk_i}/{n_qk}: {qk}")
        gdf_tile = _load_obm_tile_from_url(qk, bbox4326, cache_dir=cache_dir)
        if gdf_tile is not None and not gdf_tile.empty:
            gdf_tile = gdf_tile.copy()
            gdf_tile["obm_quadkey"] = qk
            return gdf_tile
        return None

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for result in executor.map(_fetch_obm, enumerate(quadkeys, start=1)):
            if result is not None:
                frames.append(result)
    if not frames:
        tlog("[buildings] OBM: no data")
        return None
    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    gdf = drop_duplicate_geometries(explode_multipolygons(gdf))
    gdf["source"] = "OBM"
    gdf.to_file(out_fp, driver="GPKG")
    tlog(f"[buildings] OBM: saved {len(gdf)} polygons")
    return out_fp


def _download_buildings_from_msft(data_dir: Path, bbox4326, clip_poly: gpd.GeoDataFrame) -> Path | None:
    out_fp = get_building_source_path(data_dir, "MSFT")
    if _cached_vector_has_features(out_fp, "MSFT Buildings"):
        return out_fp
    try:
        import mercantile
        from shapely.geometry import shape as shp_shape
    except Exception as e:
        tlog(f"[buildings] MSFT: missing mercantile dependency ({e})")
        return None

    links_url = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
    links_cache = Path(data_dir) / "msft_dataset_links.csv"
    ensure_dir(Path(data_dir))
    df_links = None
    if links_cache.exists() and links_cache.stat().st_size > 0:
        tlog(f"[buildings] MSFT: using cached quadkey index {links_cache.name}")
        try:
            df_links = pd.read_csv(links_cache, dtype=str)
            tlog(f"[buildings] MSFT: index CSV loaded from cache ({len(df_links)} rows)")
        except Exception as e:
            tlog(f"[buildings] MSFT: cached index unreadable ({e}), re-downloading")
            df_links = None
    if df_links is None:
        tlog("[buildings] MSFT: downloading quadkey index CSV...")
        try:
            df_links = pd.read_csv(links_url, dtype=str)
            df_links.to_csv(links_cache, index=False)
            tlog(f"[buildings] MSFT: index CSV downloaded ({len(df_links)} rows)")
        except Exception as e:
            tlog(f"[buildings] MSFT: failed reading links CSV ({e})")
            return None

    minx, miny, maxx, maxy = bbox4326
    quad_keys = sorted({
        mercantile.quadkey(tile)
        for tile in mercantile.tiles(minx, miny, maxx, maxy, zooms=9)
    })
    if not quad_keys:
        tlog("[buildings] MSFT: no quadkeys in AOI")
        return None

    n_qk = len(quad_keys)
    n_workers = min(n_qk, MSFT_QK_WORKERS)
    tlog(f"[buildings] MSFT: {n_qk} quadkey(s) to download: {quad_keys} (workers={n_workers})")
    tile_cache_dir = Path(data_dir) / "msft_quadkeys_cache"
    ensure_dir(tile_cache_dir)
    frames: List[gpd.GeoDataFrame] = []

    def _fetch_msft_qk(i_qk):
        i, quad_key = i_qk
        tlog(f"[buildings] MSFT: quadkey {i}/{n_qk}: {quad_key}")
        rows = df_links[df_links["QuadKey"] == str(quad_key)]
        if rows.shape[0] == 0:
            tlog(f"[buildings] MSFT: quadkey {quad_key} not found in index, skipping")
            return None
        url = rows.iloc[0].get("Url")
        if not isinstance(url, str) or not url.strip():
            return None
        tile_cache_fp = tile_cache_dir / f"{quad_key}.jsonl"
        try:
            if tile_cache_fp.exists() and tile_cache_fp.stat().st_size > 0:
                tlog(f"[buildings] MSFT: quadkey {quad_key} loading from cache")
                df_tile = pd.read_json(tile_cache_fp, lines=True)
            else:
                tlog(f"[buildings] MSFT: downloading tile data for {quad_key}...")
                df_tile = pd.read_json(url, lines=True)
                df_tile.to_json(tile_cache_fp, orient="records", lines=True)
                tlog(f"[buildings] MSFT: quadkey {quad_key} done ({len(df_tile)} rows)")
        except Exception as e:
            tlog(f"[buildings] MSFT: quadkey {quad_key} failed ({e})")
            return None
        if df_tile is None or df_tile.empty or "geometry" not in df_tile.columns:
            return None
        try:
            df_tile["geometry"] = df_tile["geometry"].apply(shp_shape)
        except Exception:
            return None
        gdf_tile = gpd.GeoDataFrame(df_tile, crs="EPSG:4326")
        gdf_tile = gdf_tile[gdf_tile.geometry.notnull()].copy()
        gdf_tile = gdf_tile[gdf_tile.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
        if gdf_tile.empty:
            return None
        gdf_tile = _clip_polygons(gdf_tile, clip_poly)
        if gdf_tile is None or gdf_tile.empty:
            return None
        return gdf_tile

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for result in executor.map(_fetch_msft_qk, enumerate(quad_keys, start=1)):
            if result is not None:
                frames.append(result)

    if not frames:
        tlog("[buildings] MSFT: no data")
        return None

    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    gdf = explode_multipolygons(gdf)
    gdf = drop_duplicate_geometries(gdf)
    gdf["source"] = "MSFT"
    gdf.to_file(out_fp, driver="GPKG")
    tlog(f"[buildings] MSFT: saved {len(gdf)} polygons")
    return out_fp


def _country_alpha2_from_bbox(bbox4326) -> str | None:
    min_lon, min_lat, max_lon, max_lat = bbox4326
    lat_c = (min_lat + max_lat) / 2.0
    lon_c = (min_lon + max_lon) / 2.0
    try:
        _, _, cc2 = reverse_geocode(lat_c, lon_c)
    except Exception:
        return None
    if not cc2:
        return None
    return str(cc2).upper()


EUBUCCO_API_URL = "https://api.eubucco.com/v1/datalake/nuts"
EUBUCCO_VERSION = os.environ.get("EUBUCCO_VERSION", "v0.2")
# EUBUCCO partitions follow NUTS codes, which differ from ISO alpha-2 here.
_EUBUCCO_NUTS_COUNTRY = {"GR": "EL", "GB": "UK"}
_EUBUCCO_COLUMNS = (
    "id", "type", "subtype", "height", "floors", "construction_year",
    "geometry_source", "height_source",
)


def _eubucco_parquet_urls(nuts_country: str) -> list[str]:
    """List the GeoParquet partitions (one per NUTS-2 region) of a country."""
    r = requests.get(f"{EUBUCCO_API_URL}/{EUBUCCO_VERSION}", params={"format": "parquet"}, timeout=60)
    r.raise_for_status()
    return sorted(
        obj["download_url"]
        for partition in r.json()
        if str(partition.get("nuts_id", "")).startswith(nuts_country)
        for obj in partition.get("files", [])
        if str(obj.get("key", "")).endswith(".parquet")
    )


def _download_buildings_from_eubucco(data_dir: Path, bbox4326, cc_alpha2: str | None) -> Path | None:
    if not cc_alpha2:
        tlog("[buildings] EUBUCCO: missing country code (alpha-2); skipping")
        return None

    out_fp = get_building_source_path(data_dir, "EUBUCCO")
    if _cached_vector_has_features(out_fp, "EUBUCCO Buildings"):
        return out_fp

    nuts_country = _EUBUCCO_NUTS_COUNTRY.get(cc_alpha2.upper(), cc_alpha2.upper())
    try:
        urls = _eubucco_parquet_urls(nuts_country)
    except Exception as e:
        tlog(f"[buildings] EUBUCCO: partition listing failed: {e}")
        return None
    if not urls:
        tlog(f"[buildings] EUBUCCO: no {EUBUCCO_VERSION} dataset for '{nuts_country}'")
        return None

    import duckdb
    import shapely.wkb as shapely_wkb

    # Partitions are EPSG:3035 GeoParquet with a bbox covering column, so the
    # filter below prunes row groups remotely instead of downloading regions.
    xmin, ymin, xmax, ymax = Transformer.from_crs(4326, 3035, always_xy=True).transform_bounds(*bbox4326)
    url_list = ", ".join(f"'{url}'" for url in urls)
    query = f"""
        SELECT {", ".join(_EUBUCCO_COLUMNS)}, ST_AsWKB(geometry) AS wkb
        FROM read_parquet([{url_list}])
        WHERE bbox.xmin <= {xmax} AND bbox.xmax >= {xmin}
          AND bbox.ymin <= {ymax} AND bbox.ymax >= {ymin}
    """
    tlog(f"[buildings] EUBUCCO: querying {len(urls)} {EUBUCCO_VERSION} partition(s) for {nuts_country}...")
    connection = None
    try:
        connection = duckdb.connect()
        connection.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
        rows = connection.execute(query).to_arrow_table().to_pylist()
    except Exception as e:
        tlog(f"[buildings] EUBUCCO: query failed: {e}")
        return None
    finally:
        if connection is not None:
            connection.close()

    if not rows:
        tlog("[buildings] EUBUCCO: no data in AOI")
        return None
    geometries = [shapely_wkb.loads(bytes(row.pop("wkb"))) for row in rows]
    gdf = gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:3035").to_crs("EPSG:4326")
    for col in ("height", "floors"):
        gdf[col] = pd.to_numeric(gdf[col], errors="coerce").astype(float)
    tlog(f"[buildings] EUBUCCO: downloaded {len(gdf)} buildings")
    gdf = _clean_building_gdf(gdf, gpd.GeoDataFrame(geometry=[_bbox_to_poly(bbox4326)], crs="EPSG:4326"))
    if gdf.empty:
        tlog("[buildings] EUBUCCO: no polygonal data after clipping")
        return None
    gdf["source"] = "EUBUCCO"
    gdf.to_file(out_fp, driver="GPKG")
    tlog(f"[buildings] EUBUCCO: saved {len(gdf)} polygons")
    return out_fp


def combine_building_footprint_sources(
    data_dir: Path,
    sources: List[str],
    output_fp: Path,
    allow_overlaps: bool = False,
) -> gpd.GeoDataFrame | None:
    source_frames = []
    for src in sources:
        src_up = _normalize_building_source(src)
        src_fp = get_building_source_path(data_dir, src_up)
        gdf_src = _load_cached_gdf(src_fp, f"[buildings] {src_up}")
        if gdf_src is None or gdf_src.empty:
            tlog(f"[buildings] {src_up}: missing/empty, skipping")
            continue
        gdf_src = _clean_building_gdf(gdf_src)
        if gdf_src.empty:
            tlog(f"[buildings] {src_up}: no valid polygon features")
            continue
        gdf_src["source"] = src_up
        source_frames.append((src_up, gdf_src))

    if not source_frames:
        return None

    base_name, combined = source_frames[0]
    combined = combined.copy()
    tlog(f"[buildings] base source: {base_name} ({len(combined)} polygons)")
    if allow_overlaps:
        tlog("[buildings] overlap mode enabled: keeping intersecting polygons from fallback sources")

    for src_name, gdf_src in source_frames[1:]:
        if gdf_src.crs != combined.crs:
            gdf_src = gdf_src.to_crs(combined.crs)

        if allow_overlaps:
            gdf_add = gdf_src.copy()
        else:
            try:
                sjoin = gpd.sjoin(
                    gdf_src[["geometry"]],
                    combined[["geometry"]],
                    how="left",
                    predicate="intersects",
                )
                add_idx = sjoin.index[sjoin["index_right"].isna()].unique()
                gdf_add = gdf_src.loc[add_idx].copy()
            except Exception:
                try:
                    union_geom = combined.geometry.unary_union
                    add_mask = ~gdf_src.geometry.intersects(union_geom)
                    gdf_add = gdf_src.loc[add_mask].copy()
                except Exception as e:
                    tlog(f"[buildings] {src_name}: merge failed ({e}), skipping")
                    continue

        if gdf_add.empty:
            tlog(f"[buildings] {src_name}: added 0 polygons")
            continue

        combined = gpd.GeoDataFrame(pd.concat([combined, gdf_add], ignore_index=True), crs=combined.crs)
        combined = drop_duplicate_geometries(combined)
        tlog(f"[buildings] {src_name}: added {len(gdf_add)} polygons")

    combined.to_file(output_fp, driver="GPKG")
    tlog(f"[buildings] Combined output: {output_fp.name} ({len(combined)} polygons)")
    return combined


def _get_building_height_path(data_dir: Path, source: str) -> Path:
    src = _normalize_building_source(source)
    src_name = "ghs_obat" if src == "GHS_OBAT" else src.lower()
    if src in {"GOOGLE2.5D", "WSF3D"}:
        return data_dir / f"bld_hgt-{src_name}.tif"
    return data_dir / f"bld_hgt-{src_name}.gpkg"


def _country_alpha3_from_bbox(bbox4326) -> str | None:
    min_lon, min_lat, max_lon, max_lat = bbox4326
    lat_c = (min_lat + max_lat) / 2.0
    lon_c = (min_lon + max_lon) / 2.0
    try:
        _, _, cc2 = reverse_geocode(lat_c, lon_c)
    except Exception:
        return None
    if not cc2:
        return None
    try:
        import pycountry
        c = pycountry.countries.get(alpha_2=str(cc2).upper())
        if c is not None:
            return str(getattr(c, "alpha_3", "") or "").upper() or None
    except Exception:
        return None
    return None


@timed("GHS-OBAT download")
def _download_ghs_obat_buildings(bbox4326, data_dir: Path, country_alpha3: str | None) -> Path | None:
    if not country_alpha3:
        tlog("[GHS-OBAT] No country code provided; skipping")
        return None
    country_alpha3 = country_alpha3.upper()
    out_path = _get_building_height_path(data_dir, "GHS_OBAT")
    if out_path.exists() and out_path.stat().st_size > 0:
        tlog(f"[GHS-OBAT] Using cached file {out_path.name}")
        return out_path

    try:
        import ee
        import geemap
    except Exception as e:
        tlog(f"[GHS-OBAT] Earth Engine/geemap not available: {e}")
        return None

    collection_name = f"projects/sat-io/open-datasets/JRC/GHS-OBAT/GHS_OBAT_GPKG_{country_alpha3}_E2020_R2024A_V1_0"
    try:
        tlog(f"[GHS-OBAT] Loading collection: {collection_name}")
        fc = ee.FeatureCollection(collection_name)
    except Exception as e:
        tlog(f"[GHS-OBAT] Collection unavailable for {country_alpha3}: {e}")
        return None

    roi = ee.Geometry.Rectangle(bbox4326, proj=None, geodesic=False)
    fc = fc.filterBounds(roi).filter(ee.Filter.neq("height", None))
    try:
        count = int(fc.size().getInfo() or 0)
    except Exception as e:
        tlog(f"[GHS-OBAT] Count failed: {e}")
        return None
    if count <= 0:
        tlog(f"[GHS-OBAT] No buildings for {country_alpha3} in AOI")
        return None

    tlog(f"[GHS-OBAT] Found {count} buildings; downloading...")
    ensure_dir(out_path.parent)

    max_features_per_batch = 5_000
    num_batches = int(np.ceil(count / max_features_per_batch))
    tlog(f"[GHS-OBAT] Batched download: {num_batches} batches of <= {max_features_per_batch} features")

    batches_dir = out_path.parent / "ghs_obat_batches"
    ensure_dir(batches_dir)
    batch_files = []

    def _download_one_batch(batch_idx):
        import contextlib

        offset = batch_idx * max_features_per_batch
        fc_batch = ee.FeatureCollection(fc.toList(max_features_per_batch, offset))
        batch_path = batches_dir / f"batch_{batch_idx:04d}.geojson"
        if batch_path.exists() and batch_path.stat().st_size > 0:
            return batch_path

        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                geemap.ee_export_vector(fc_batch, filename=str(batch_path))
            if batch_path.exists() and batch_path.stat().st_size > 0:
                return batch_path
        except Exception as e:
            stdout_cap = buf.getvalue().strip()
            tlog(
                f"[GHS-OBAT] Batch {batch_idx + 1}/{num_batches} failed: {e or '(no message)'}"
                + (f"\n  stdout: {stdout_cap}" if stdout_cap else "")
            )
            batch_path.unlink(missing_ok=True)
        return None

    batch_workers = min(4, num_batches)
    tlog(f"[GHS-OBAT] Downloading with {batch_workers} parallel threads...")
    with ThreadPoolExecutor(max_workers=batch_workers) as pool:
        futures = {pool.submit(_download_one_batch, i): i for i in range(num_batches)}
        for fut in as_completed(futures):
            result = fut.result()
            if result is not None:
                batch_files.append(result)
    batch_files.sort()

    if not batch_files:
        tlog("[GHS-OBAT] No batches downloaded successfully")
        safe_rmtree(batches_dir, out_path.parent, "GHS-OBAT batches")
        return None

    tlog(f"[GHS-OBAT] Merging {len(batch_files)} batches...")
    frames = []
    for batch_file in batch_files:
        try:
            gdf_batch = gpd.read_file(batch_file)
            if gdf_batch is not None and not gdf_batch.empty:
                if "_batch" in gdf_batch.columns:
                    gdf_batch = gdf_batch.drop(columns=["_batch"])
                frames.append(gdf_batch)
        except Exception as e:
            tlog(f"[GHS-OBAT] Warning: could not read batch {batch_file.name}: {e}")

    if not frames:
        tlog("[GHS-OBAT] No valid features found in batches")
        safe_rmtree(batches_dir, out_path.parent, "GHS-OBAT batches")
        return None

    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True))
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    clip_poly = _bbox_to_poly(bbox4326)
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[gdf.geometry.intersects(clip_poly)].copy()
    if gdf.empty:
        safe_rmtree(batches_dir, out_path.parent, "GHS-OBAT batches")
        return None

    try:
        gdf = gdf.drop_duplicates(subset=["geometry"], keep="first")
    except Exception:
        pass

    gdf.to_file(out_path, driver="GPKG")
    safe_rmtree(batches_dir, out_path.parent, "GHS-OBAT batches")
    tlog(f"[GHS-OBAT] Downloaded {len(gdf)} buildings to {out_path.name}")
    return out_path


def _prepare_clean_buildings(
    data_dir: Path,
    footprint_sources: List[str],
    allow_overlaps: bool = False,
) -> Path | None:
    clean_fp = data_dir / "clean-building.gpkg"
    if clean_fp.exists() and clean_fp.stat().st_size > 0:
        tlog(f"[buildings] clean footprint cache present ({clean_fp.name}, {_path_size_mb(clean_fp):.1f} MB)")
        return clean_fp

    sources = [_normalize_building_source(s) for s in footprint_sources]
    tlog(f"[buildings] preparing clean footprints from: {', '.join(sources)}")
    gdf = combine_building_footprint_sources(
        data_dir=data_dir,
        sources=sources,
        output_fp=clean_fp,
        allow_overlaps=allow_overlaps,
    )
    if gdf is not None and not gdf.empty:
        return clean_fp
    return None


def _assign_height_from_polygon_source(
    gdf_out: gpd.GeoDataFrame,
    gdf_src: gpd.GeoDataFrame,
    src_height_col: str,
    out_col: str,
    max_distance_deg: float,
) -> gpd.GeoDataFrame:
    if gdf_src is None or gdf_src.empty or src_height_col not in gdf_src.columns:
        return gdf_out

    work = gdf_out.copy()
    src = gdf_src.copy()
    if work.crs is None:
        work = work.set_crs("EPSG:4326")
    if src.crs is None:
        src = src.set_crs(work.crs)
    if src.crs != work.crs:
        src = src.to_crs(work.crs)
    src[src_height_col] = pd.to_numeric(src[src_height_col], errors="coerce")
    src = src[src.geometry.notnull()].copy()
    src = src[src[src_height_col].notna()].copy()
    if src.empty:
        return work

    inter = gpd.sjoin(
        work[["geometry"]].reset_index(),
        src[[src_height_col, "geometry"]],
        how="left",
        predicate="intersects",
    )
    grouped = inter.groupby("index")[src_height_col].median()
    work[out_col] = grouped.reindex(range(len(work))).values

    missing_mask = work[out_col].isna()
    if missing_mask.any():
        metric_crs = _metric_crs_for_nearest(work)
        left_nearest = work.loc[missing_mask, ["geometry"]].reset_index().to_crs(metric_crs)
        right_nearest = src[[src_height_col, "geometry"]].to_crs(metric_crs)
        nearest = gpd.sjoin_nearest(
            left_nearest,
            right_nearest,
            how="left",
            max_distance=_degree_distance_to_meters(max_distance_deg),
        )
        if not nearest.empty:
            nearest_vals = nearest.groupby("index")[src_height_col].first()
            work.loc[nearest_vals.index, out_col] = nearest_vals.values
    return work


def _assign_height_from_points_source(
    gdf_out: gpd.GeoDataFrame,
    gdf_points: gpd.GeoDataFrame,
    src_height_col: str,
    out_col: str,
    max_distance_deg: float,
) -> gpd.GeoDataFrame:
    if gdf_points is None or gdf_points.empty or src_height_col not in gdf_points.columns:
        return gdf_out

    work = gdf_out.copy()
    pts = gdf_points.copy()
    if work.crs is None:
        work = work.set_crs("EPSG:4326")
    if pts.crs is None:
        pts = pts.set_crs(work.crs)
    if pts.crs != work.crs:
        pts = pts.to_crs(work.crs)
    pts[src_height_col] = pd.to_numeric(pts[src_height_col], errors="coerce")
    pts = pts[pts.geometry.notnull()].copy()
    pts = pts[pts[src_height_col].notna()].copy()
    if pts.empty:
        return work

    joined_within = gpd.sjoin(
        pts[[src_height_col, "geometry"]],
        work[["geometry"]].reset_index(),
        how="inner",
        predicate="within",
    )
    idx_col = None
    for candidate in ("index", "index_right", "level_0"):
        if candidate in joined_within.columns:
            idx_col = candidate
            break
    if not joined_within.empty:
        if idx_col is None:
            work[out_col] = np.nan
        else:
            grouped = joined_within.groupby(idx_col)[src_height_col].median()
            work[out_col] = grouped.reindex(range(len(work))).values
    else:
        work[out_col] = np.nan

    missing_mask = work[out_col].isna()
    if missing_mask.any():
        metric_crs = _metric_crs_for_nearest(work)
        left_nearest = work.loc[missing_mask, ["geometry"]].reset_index().to_crs(metric_crs)
        right_nearest = pts[[src_height_col, "geometry"]].to_crs(metric_crs)
        nearest = gpd.sjoin_nearest(
            left_nearest,
            right_nearest,
            how="left",
            max_distance=_degree_distance_to_meters(max_distance_deg),
        )
        if not nearest.empty:
            nearest_vals = nearest.groupby("index")[src_height_col].first()
            work.loc[nearest_vals.index, out_col] = nearest_vals.values

    return work


def _assign_height_from_raster_source(
    gdf_out: gpd.GeoDataFrame,
    raster_path: Path,
    out_col: str,
    min_height_m: float,
) -> gpd.GeoDataFrame:
    if not raster_path.exists() or raster_path.stat().st_size == 0:
        return gdf_out
    if gdf_out is None or gdf_out.empty:
        return gdf_out
    try:
        with rasterio.open(raster_path) as src:
            raster_data = src.read(1).astype(np.float32, copy=False)
            if src.count > 1:
                raster_data = src.read(1).astype(np.float32, copy=False)
            src_crs = src.crs
            transform = src.transform
    except Exception:
        return gdf_out

    work = gdf_out.copy()
    if src_crs is not None and work.crs != src_crs:
        try:
            work = work.to_crs(src_crs)
        except Exception:
            return gdf_out

    # Google/WSF in urbanscape are stored x100; convert to meters.
    raster_data = raster_data / 100.0
    raster_data[raster_data <= 2.0] = np.nan

    shapes = ((geom, idx) for idx, geom in enumerate(work.geometry))
    feature_array = rasterize(
        shapes=shapes,
        out_shape=raster_data.shape,
        transform=transform,
        fill=-1,
        dtype=np.int32,
    )
    flat_raster = raster_data.ravel()
    flat_features = feature_array.ravel()
    mask = flat_features >= 0
    flat_raster = flat_raster[mask]
    flat_features = flat_features[mask]
    if flat_features.size == 0:
        work[out_col] = np.nan
        return work

    order = np.argsort(flat_features)
    flat_raster = flat_raster[order]
    flat_features = flat_features[order]
    boundaries = np.flatnonzero(np.diff(flat_features)) + 1
    splits_raster = np.split(flat_raster, boundaries)
    splits_features = np.split(flat_features, boundaries)
    indices = np.array([arr[0] for arr in splits_features], dtype=int)
    with np.errstate(invalid="ignore"):
        medians = np.array([np.nanmedian(arr) for arr in splits_raster])

    values = np.full(len(work), np.nan, dtype=np.float32)
    values[indices] = medians
    work[out_col] = values
    remaining = work[out_col].isna()
    if remaining.any():
        domain_median = work[out_col].median(skipna=True)
        if pd.notna(domain_median):
            work.loc[remaining, out_col] = domain_median
    work.loc[work[out_col] < float(min_height_m), out_col] = float(min_height_m)
    return work


def _assign_heights_to_clean_buildings(
    data_dir: Path,
    height_sources: List[str],
    min_height_m: float,
    max_distance_deg: float,
) -> Path | None:
    clean_fp = data_dir / "clean-building.gpkg"
    out_fp = data_dir / "clean-building.with_heights.gpkg"
    if out_fp.exists() and out_fp.stat().st_size > 0:
        tlog(f"[buildings] clean-with-heights cache present ({out_fp.name}, {_path_size_mb(out_fp):.1f} MB)")
        return out_fp
    if not clean_fp.exists() or clean_fp.stat().st_size == 0:
        return None

    try:
        t0 = time.time()
        tlog(f"[buildings] reading clean footprints {clean_fp.name} ({_path_size_mb(clean_fp):.1f} MB) ...")
        gdf_out = gpd.read_file(clean_fp)
        tlog(f"[buildings] read {len(gdf_out):,} clean footprints in {time.time()-t0:.1f}s")
    except Exception as e:
        tlog(f"[buildings] Failed to read {clean_fp.name}: {e}")
        return None
    if gdf_out is None or gdf_out.empty:
        return None

    # Sampling stage — all sources are independent, run in parallel
    gdf_base = gdf_out.copy()

    def _sample_google():
        if "GOOGLE2.5D" not in height_sources:
            return None, None
        google_tif = _get_building_height_path(data_dir, "GOOGLE2.5D")
        if not google_tif.exists():
            return None, None
        tlog("[buildings] sampling google-height from Google2.5D raster")
        result = _assign_height_from_raster_source(gdf_base.copy(), google_tif, "HEIGHT_ROOF", min_height_m)
        return "google-height", result["HEIGHT_ROOF"].rename("google-height")

    def _sample_gba():
        if "GBA" not in height_sources:
            return None, None
        fp = get_building_source_path(data_dir, "GBA")
        gdf_src = _load_cached_gdf(fp, "[buildings] GBA height source")
        if gdf_src is None or gdf_src.empty:
            return None, None
        hcol = "height" if "height" in gdf_src.columns else ("gba-height" if "gba-height" in gdf_src.columns else None)
        if not hcol:
            return None, None
        result = _assign_height_from_polygon_source(gdf_base.copy(), gdf_src, hcol, "gba-height", max_distance_deg)
        return "gba-height", result["gba-height"]

    def _sample_ghs_obat():
        if "GHS_OBAT" not in height_sources:
            return None, None
        fp = _get_building_height_path(data_dir, "GHS_OBAT")
        gdf_src = _load_cached_gdf(fp, "[buildings] GHS-OBAT height source")
        if gdf_src is None or gdf_src.empty or "height" not in gdf_src.columns:
            return None, None
        result = _assign_height_from_points_source(gdf_base.copy(), gdf_src, "height", "obat-height", max_distance_deg)
        return "obat-height", result["obat-height"]

    def _sample_obm():
        if "OBM" not in height_sources:
            return None, None
        fp = _get_building_height_path(data_dir, "OBM")
        gdf_src = _load_cached_gdf(fp, "[buildings] OBM height source")
        if gdf_src is None or gdf_src.empty:
            return None, None
        hcol = "height_m" if "height_m" in gdf_src.columns else ("height" if "height" in gdf_src.columns else None)
        if not hcol:
            return None, None
        result = _assign_height_from_polygon_source(gdf_base.copy(), gdf_src, hcol, "obm-height", max_distance_deg)
        return "obm-height", result["obm-height"]

    def _sample_eubucco():
        fp = get_building_source_path(data_dir, "EUBUCCO")
        gdf_src = _load_cached_gdf(fp, "[buildings] EUBUCCO height source")
        if gdf_src is None or gdf_src.empty or "height" not in gdf_src.columns:
            return None, None
        gdf_src = gdf_src.copy()
        gdf_src["height"] = pd.to_numeric(gdf_src["height"], errors="coerce")
        gdf_src.loc[gdf_src["height"] <= 0, "height"] = np.nan
        result = _assign_height_from_polygon_source(gdf_base.copy(), gdf_src, "height", "eubucco-height", max_distance_deg)
        return "eubucco-height", result["eubucco-height"]

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(t) for t in (_sample_google, _sample_gba, _sample_ghs_obat, _sample_obm, _sample_eubucco)]
        for fut in as_completed(futures):
            try:
                col_name, col_series = fut.result()
                if col_name is not None and col_series is not None:
                    gdf_out[col_name] = col_series.to_numpy()
            except Exception as e:
                tlog(f"[buildings] height sampling failed: {e}")

    # Resolution stage (priority order)
    gdf_out["HEIGHT_ROOF"] = np.nan
    if "height" in gdf_out.columns:
        gdf_out["height"] = pd.to_numeric(gdf_out["height"], errors="coerce")
        mask_foot = gdf_out["height"].notna()
        gdf_out.loc[mask_foot, "HEIGHT_ROOF"] = gdf_out.loc[mask_foot, "height"]

    src_to_col = {
        "GOOGLE2.5D": "google-height",
        "GBA": "gba-height",
        "GHS_OBAT": "obat-height",
        "OBM": "obm-height",
        "EUBUCCO": "eubucco-height",
    }
    for src in height_sources:
        col = src_to_col.get(_normalize_building_source(src))
        if not col or col not in gdf_out.columns:
            continue
        gdf_out[col] = pd.to_numeric(gdf_out[col], errors="coerce")
        mask_missing = gdf_out["HEIGHT_ROOF"].isna() & gdf_out[col].notna()
        if mask_missing.any():
            tlog(f"[buildings] Filling HEIGHT_ROOF from {src} ({col}) for {int(mask_missing.sum())} polygons")
            gdf_out.loc[mask_missing, "HEIGHT_ROOF"] = gdf_out.loc[mask_missing, col]

    if gdf_out["HEIGHT_ROOF"].isna().any():
        domain_median = gdf_out["HEIGHT_ROOF"].median(skipna=True)
        if pd.notna(domain_median):
            n_fill = int(gdf_out["HEIGHT_ROOF"].isna().sum())
            gdf_out.loc[gdf_out["HEIGHT_ROOF"].isna(), "HEIGHT_ROOF"] = domain_median
            tlog(f"[buildings] Assigned domain median HEIGHT_ROOF ({domain_median:.2f}) to {n_fill} polygons")

    gdf_out["HEIGHT_ROOF"] = pd.to_numeric(gdf_out["HEIGHT_ROOF"], errors="coerce")
    gdf_out.loc[gdf_out["HEIGHT_ROOF"] < float(min_height_m), "HEIGHT_ROOF"] = float(min_height_m)
    gdf_out["height"] = gdf_out["HEIGHT_ROOF"]

    # Assign occupancy from OBM (aligned with urbanscape behavior).
    gdf_out["occupancy"] = None
    obm_fp = _get_building_height_path(data_dir, "OBM")
    if obm_fp.exists() and obm_fp.stat().st_size > 0:
        try:
            gdf_obm = gpd.read_file(obm_fp)
            if gdf_obm.crs != gdf_out.crs:
                gdf_obm = gdf_obm.to_crs(gdf_out.crs)
            if "occupancy" in gdf_obm.columns:
                gdf_obm_valid = gdf_obm[gdf_obm["occupancy"].notna() & (gdf_obm["occupancy"] != "UNK")].copy()
                if not gdf_obm_valid.empty:
                    inter_occ = gpd.sjoin(
                        gdf_out[["geometry"]].reset_index(),
                        gdf_obm_valid[["occupancy", "geometry"]],
                        how="left",
                        predicate="intersects",
                    )
                    if not inter_occ.empty:
                        occ_by_idx = inter_occ.groupby("index")["occupancy"].first()
                        gdf_out.loc[occ_by_idx.index, "occupancy"] = occ_by_idx.values
        except Exception as e:
            tlog(f"[occupancy] Failed to assign occupancy from OBM: {e}")

    try:
        t0 = time.time()
        tlog(f"[buildings] writing clean footprints with heights to {out_fp.name} ...")
        gdf_out.to_file(out_fp, driver="GPKG")
        tlog(f"[buildings] wrote {len(gdf_out):,} height-assigned footprints in {time.time()-t0:.1f}s")
        return out_fp
    except Exception as e:
        tlog(f"[buildings] Failed to save {out_fp.name}: {e}")
        return None


def _building_download_worker_count(task_count: int) -> int:
    cpu_total = os.cpu_count() or 1
    return max(1, min(int(task_count), int(cpu_total), int(MAX_BUILDING_DOWNLOAD_PROCESSES)))


def _download_building_footprint_source_worker(
    source: str,
    data_dir_str: str,
    bbox4326: List[float],
    cc_alpha2: str | None,
) -> tuple[bool, str]:
    src = _normalize_building_source(source)
    data_dir = Path(data_dir_str)
    poly_clip = gpd.GeoDataFrame(geometry=[_bbox_to_poly(bbox4326)], crs="EPSG:4326")
    tlog(f"[buildings] {src}: worker started")
    try:
        if src == "MSFT":
            _download_buildings_from_msft(data_dir, bbox4326, poly_clip)
        elif src == "OVERTURE":
            _download_buildings_from_overture(data_dir, bbox4326, poly_clip)
        elif src == "GBA":
            try:
                safe_initialize_ee()
            except Exception as ee_err:
                tlog(f"[buildings] {src}: Earth Engine init failed, continuing with WFS path ({ee_err})")
            _download_buildings_from_gba(data_dir, bbox4326, poly_clip)
        elif src == "OBM":
            safe_initialize_ee()
            _download_buildings_from_obm(data_dir, bbox4326)
        elif src == "EUBUCCO":
            _download_buildings_from_eubucco(data_dir, bbox4326, cc_alpha2)
        elif src == "OSM":
            _download_buildings_from_osm(data_dir, bbox4326, poly_clip)
        else:
            return False, f"unsupported source '{src}'"
    except Exception as e:
        return False, str(e)
    return True, ""


def _download_building_height_source_worker(
    source: str,
    data_dir_str: str,
    bbox4326: List[float],
    cc_alpha3: str | None,
) -> tuple[bool, str]:
    src = _normalize_building_source(source)
    data_dir = Path(data_dir_str)
    try:
        if src == "GOOGLE2.5D":
            safe_initialize_ee()
            download_google_building_height(data_dir, bbox4326)
        elif src == "GHS_OBAT":
            if not cc_alpha3:
                return True, "[buildings] GHS-OBAT skipped: country alpha-3 not resolved"
            safe_initialize_ee()
            _download_ghs_obat_buildings(bbox4326, data_dir, cc_alpha3)
        elif src == "OBM":
            # OBM is downloaded as footprint source and then reused as height fallback.
            return True, ""
        else:
            return False, f"unsupported height source '{src}'"
    except Exception as e:
        return False, str(e)
    return True, ""


def _run_parallel_building_downloads(
    label: str,
    sources: List[str],
    worker_fn,
    worker_args: tuple,
) -> None:
    if not sources:
        return

    workers = _building_download_worker_count(len(sources))
    tlog(
        f"[buildings] {label}: scheduling {len(sources)} dataset(s) "
        f"with {workers} process(es)"
    )

    if workers == 1 or len(sources) == 1:
        for src in sources:
            ok, msg = worker_fn(src, *worker_args)
            if msg:
                tlog(msg)
            if not ok and not msg:
                tlog(f"[buildings] {src}: source download failed")
        return

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(worker_fn, src, *worker_args): src
            for src in sources
        }
        tlog(f"[buildings] {label}: all workers submitted, waiting for completion...")
        completed = 0
        for future in as_completed(future_map):
            src = future_map[future]
            completed += 1
            tlog(f"[buildings] {label}: {src} completed ({completed}/{len(future_map)})")
            try:
                ok, msg = future.result()
            except Exception as e:
                tlog(f"[buildings] {src}: source download failed ({e})")
                continue
            if msg:
                tlog(msg)
            if not ok and not msg:
                tlog(f"[buildings] {src}: source download failed")
        tlog(f"[buildings] {label}: all {len(future_map)} workers done")


@timed("Build multi-source buildings with height priority")
def build_buildings_from_all_sources(
    paths: Paths,
    bbox4326,
    footprint_sources=None,
    height_sources=None,
    allow_overlaps: bool = False,
) -> bool:
    data_dir = paths.data_dir
    ensure_dir(data_dir)
    poly_clip = gpd.GeoDataFrame(geometry=[_bbox_to_poly(bbox4326)], crs="EPSG:4326")

    # Use caller-selected sources (CLI-configurable), fallback to defaults.
    fp_sources = _parse_building_sources(footprint_sources)
    h_sources = _parse_building_height_sources(height_sources)
    tlog(f"[buildings] footprint sources: {', '.join(fp_sources)}")
    tlog(f"[buildings] height priority: {', '.join(h_sources)}")

    # 1) Download footprint sources (cached by source file).
    cc2 = _country_alpha2_from_bbox(bbox4326)
    _run_parallel_building_downloads(
        label="footprint downloads",
        sources=fp_sources,
        worker_fn=_download_building_footprint_source_worker,
        worker_args=(str(data_dir), list(bbox4326), cc2),
    )

    # 2) Download height sources with urbanscape ordering.
    cc3 = _country_alpha3_from_bbox(bbox4326) if "GHS_OBAT" in h_sources else None
    height_download_sources = [src for src in h_sources if src in {"GOOGLE2.5D", "GHS_OBAT"}]
    _run_parallel_building_downloads(
        label="height downloads",
        sources=height_download_sources,
        worker_fn=_download_building_height_source_worker,
        worker_args=(str(data_dir), list(bbox4326), cc3),
    )

    # Always keep OBM height file available (used for occupancy/height fallback in urbanscape).
    try:
        obm_hgt_fp = _get_building_height_path(data_dir, "OBM")
        obm_fp = get_building_source_path(data_dir, "OBM")
        if (not obm_hgt_fp.exists() or obm_hgt_fp.stat().st_size == 0) and obm_fp.exists() and obm_fp.stat().st_size > 0:
            shutil.copy2(obm_fp, obm_hgt_fp)
    except Exception:
        pass

    # 3) Build clean footprint baseline and then assign heights by priority.
    clean_fp = _prepare_clean_buildings(data_dir, fp_sources, allow_overlaps=allow_overlaps)
    if clean_fp is not None:
        min_h = float(URBANSCAPE_BLD_HGT_MIN_M)
        max_d = float(URBANSCAPE_BLD_HGT_DIST_DEG)
        _assign_heights_to_clean_buildings(data_dir, h_sources, min_h, max_d)

    candidates = [
        data_dir / "clean-building.with_heights.gpkg",
        data_dir / "clean-building.gpkg",
    ] + [get_building_source_path(data_dir, s) for s in fp_sources]
    src_fp = next((p for p in candidates if p.exists() and p.stat().st_size > 0), None)
    if src_fp is None:
        return False

    try:
        t0 = time.time()
        tlog(f"[buildings] reading selected source {src_fp.name} ({_path_size_mb(src_fp):.1f} MB) ...")
        gdf = gpd.read_file(src_fp)
        tlog(f"[buildings] read selected source {src_fp.name} ({len(gdf):,} features) in {time.time()-t0:.1f}s")
    except Exception as e:
        tlog(f"[buildings] Failed to read selected source {src_fp.name}: {e}")
        return False
    gdf = _clean_building_gdf(gdf, clip_poly=poly_clip)
    if gdf.empty:
        return False

    h_candidates = []
    for col in ("HEIGHT_ROOF", "height", "height_m", "google-height", "gba-height", "obat-height", "obm-height", "eubucco-height"):
        if col in gdf.columns:
            h_candidates.append(pd.to_numeric(gdf[col], errors="coerce"))
    if h_candidates:
        h = h_candidates[0]
        for h2 in h_candidates[1:]:
            h = h.combine_first(h2)
    else:
        h = pd.Series(np.nan, index=gdf.index)
    h = h.where(h > 0, np.nan)
    if h.isna().any():
        domain_median = h.median(skipna=True)
        if pd.notna(domain_median):
            h = h.fillna(domain_median)
    h = h.where(h.isna() | (h >= float(URBANSCAPE_BLD_HGT_MIN_M)), float(URBANSCAPE_BLD_HGT_MIN_M))
    gdf["HEIGHT_ROOF"] = h.astype(float)
    gdf["height"] = gdf["HEIGHT_ROOF"]
    keep_cols = ["geometry", "HEIGHT_ROOF", "height"]
    if "occupancy" in gdf.columns:
        keep_cols.append("occupancy")
    gdf = gdf[keep_cols].copy()
    t0 = time.time()
    tlog(f"[buildings] saving selected buildings to {paths.bld_fp.name} ({len(gdf):,} polygons) ...")
    gdf.to_file(paths.bld_fp, driver="GPKG")
    tlog(f"[buildings] Saved buildings to {paths.bld_fp.name} in {time.time()-t0:.1f}s")
    return True


@timed("Build OSM + multi-source building vectors")
def build_vectors_from_osm_gba(
    paths: Paths,
    bbox4326,
    building_sources=None,
    building_height_sources=None,
    allow_building_overlap: bool = False,
):
    """Create vegetation/water/impervious vectors and buildings from multiple sources.

    Default building sources: MSFT, OVERTURE, GBA, OBM, OSM (EUBUCCO opt-in).
    """
    data_dir = paths.data_dir
    ensure_dir(data_dir)
    poly_clip = gpd.GeoDataFrame(geometry=[_bbox_to_poly(bbox4326)], crs="EPSG:4326")

    source_order = _parse_building_sources(building_sources)
    height_order = _parse_building_height_sources(building_height_sources)
    allow_building_overlap = False
    tlog(f"[buildings] Source order: {', '.join(source_order)}")
    tlog(f"[buildings] Height order: {', '.join(height_order)}")

    min_lon, min_lat, max_lon, max_lat = bbox4326
    center_lat = (min_lat + max_lat) / 2.0
    center_lon = (min_lon + max_lon) / 2.0
    crs_utm_local = utm_epsg_from_latlon(center_lat, center_lon)

    veg_needed = not (_cache_ok(paths.veg_fp))
    wat_needed = not (_cache_ok(paths.wat_fp))
    if veg_needed:
        tlog("OSM Vegetation: cache missing; scheduling download")
    else:
        tlog(f"OSM Vegetation: cache present ({_path_size_mb(paths.veg_fp):.1f} MB)")
    if wat_needed:
        tlog("OSM Water: cache missing; scheduling download")
    else:
        tlog(f"OSM Water: cache present ({_path_size_mb(paths.wat_fp):.1f} MB)")

    # Full GeoPandas reads of impervious.gpkg can dominate restarts for large
    # cities. Geometry-only caches are valid for downstream rasterization, so
    # use a lightweight GeoPackage count and only rebuild when absent/empty.
    imprv_needed = not _cached_vector_has_features(paths.imprv_fp, "OSM Impervious")

    # Launch all missing OSM queries in parallel
    futures = {}
    with ThreadPoolExecutor(max_workers=5) as ex:
        if veg_needed:
            futures["veg"] = ex.submit(_get_osm_polygons, bbox4326, OSM_TAGS_GREEN)
        if wat_needed:
            futures["wat"] = ex.submit(_get_osm_polygons, bbox4326, OSM_TAGS_WATER)
        if imprv_needed:
            futures["surf"] = ex.submit(_get_osm_polygons, bbox4326, OSM_TAGS_IMPERVIOUS_ASPHALT)
            futures["park"] = ex.submit(_get_osm_polygons, bbox4326, OSM_TAGS_IMPERVIOUS_PARKING)
            futures["str"]  = ex.submit(_get_osm_lines,    bbox4326, OSM_TAGS_STREETS)

    if veg_needed:
        gdf_green = _clip_polygons(futures["veg"].result(), poly_clip)
        if gdf_green is not None and not gdf_green.empty:
            gdf_green.to_file(paths.veg_fp, driver="GPKG")
            tlog(f"OSM Vegetation: {len(gdf_green)} polys")

    if wat_needed:
        try:
            gdfw = _clean_building_gdf(futures["wat"].result(), poly_clip)
            if gdfw is not None and not gdfw.empty:
                gdfw.to_file(paths.wat_fp, driver="GPKG")
                tlog(f"OSM Water: {len(gdfw)} polys")
        except Exception as e:
            tlog(f"OSM water download failed: {e}")

    if imprv_needed:
        imprv_frames = []
        for lbl, key, tg in [
            ("surface", "surf", OSM_TAGS_IMPERVIOUS_ASPHALT),
            ("parking", "park", OSM_TAGS_IMPERVIOUS_PARKING),
        ]:
            g = _clip_polygons(futures[key].result(), poly_clip)
            g = _filter_osm_impervious_features(g, f"OSM Impervious {lbl}")
            if g is not None and not g.empty:
                g = g.copy()
                g["impervious_source"] = lbl
                imprv_frames.append(g)
        try:
            g_streets = _buffer_lines_to_polygons(futures["str"].result(), STREETS_LINE_HALFWIDTH_M, crs_utm_local)
            g_streets = _clip_polygons(g_streets, poly_clip)
            if g_streets is not None and not g_streets.empty:
                g_streets = g_streets[g_streets.geometry.notnull()]
                g_streets = g_streets[g_streets.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
                if not g_streets.empty:
                    g_streets = g_streets[["geometry"]].copy()
                    g_streets["impervious_source"] = "streets"
                    imprv_frames.append(g_streets)
                    tlog(f"OSM Streets buffered polygons: {len(g_streets)}")
        except Exception as e:
            tlog(f"OSM streets download/buffer failed: {e}")
        if imprv_frames:
            imprv = gpd.GeoDataFrame(pd.concat(imprv_frames, ignore_index=True), crs="EPSG:4326")
            imprv = explode_multipolygons(imprv)
            imprv = imprv[["geometry"]].copy()
            t0 = time.time()
            tlog(f"OSM Impervious: writing {len(imprv):,} polygons to {paths.imprv_fp.name} ...")
            imprv.to_file(paths.imprv_fp, driver="GPKG")
            tlog(f"OSM Impervious: saved {len(imprv):,} polys in {time.time()-t0:.1f}s")

    tlog("[buildings] Checking combined buildings cache...")
    gdf_bld = _load_cached_gdf(paths.bld_fp, "Buildings (combined)")
    if gdf_bld is None or gdf_bld.empty:
        tlog("[buildings] Combined cache missing/empty; building from configured sources")
        built = False
        try:
            built = build_buildings_from_all_sources(
                paths=paths,
                bbox4326=bbox4326,
                footprint_sources=source_order,
                height_sources=height_order,
                allow_overlaps=allow_building_overlap,
            )
        except Exception as e:
            tlog(f"[buildings] advanced pipeline failed ({e}); falling back to legacy combine")

        if built:
            gdf_bld = _load_cached_gdf(paths.bld_fp, "Buildings (combined)")
        else:
            # Legacy fallback: combine footprint sources without height-priority sampling.
            cc2 = _country_alpha2_from_bbox(bbox4326)
            _run_parallel_building_downloads(
                label="legacy footprint downloads",
                sources=source_order,
                worker_fn=_download_building_footprint_source_worker,
                worker_args=(str(data_dir), list(bbox4326), cc2),
            )

            gdf_bld = combine_building_footprint_sources(
                data_dir=data_dir,
                sources=source_order,
                output_fp=paths.bld_fp,
                allow_overlaps=allow_building_overlap,
            )
            if gdf_bld is None or gdf_bld.empty:
                tlog("[buildings] No data after multi-source combine")
                gdf_bld = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    if gdf_bld is not None and not gdf_bld.empty:
        h_candidates = []
        for col in ("HEIGHT_ROOF", "height", "height_m", "google-height", "gba-height", "obat-height", "obm-height", "eubucco-height"):
            if col in gdf_bld.columns:
                h_candidates.append(pd.to_numeric(gdf_bld[col], errors="coerce"))
        if h_candidates:
            h = h_candidates[0]
            for h2 in h_candidates[1:]:
                h = h.combine_first(h2)
        else:
            h = pd.Series(np.nan, index=gdf_bld.index)
        h_clean = h.where(h > 0, np.nan)
        if h_clean.isna().any():
            domain_median = h_clean.median(skipna=True)
            if pd.notna(domain_median):
                h_clean = h_clean.fillna(domain_median)
        h_clean = h_clean.where(h_clean.isna() | (h_clean >= float(URBANSCAPE_BLD_HGT_MIN_M)), float(URBANSCAPE_BLD_HGT_MIN_M))
        gdf_bld = gdf_bld.copy()
        gdf_bld["HEIGHT_ROOF"] = h_clean.astype(float)
        gdf_bld["height"] = gdf_bld["HEIGHT_ROOF"]
        keep_cols = ["geometry", "HEIGHT_ROOF", "height"]
        if "occupancy" in gdf_bld.columns:
            keep_cols.append("occupancy")
        gdf_bld = gdf_bld[keep_cols].copy()
        t0 = time.time()
        tlog(f"[buildings] Writing final buildings vector {paths.bld_fp.name} ({len(gdf_bld):,} polygons) ...")
        gdf_bld.to_file(paths.bld_fp, driver="GPKG")
        tlog(f"Saved Buildings with HEIGHT_ROOF from merged urbanscape priorities in {time.time()-t0:.1f}s")


def ensure_osm_water_classes(water_fp: Path):
    """Ensure OSM water vector has WATER_CLASS field.

    WATER_CLASS:
    - 1 = open water
    - 2 = riverbank (mapped to bare soil downstream)
    - 3 = harbour/port (mapped to impervious downstream)
    """
    if not water_fp.exists() or water_fp.stat().st_size == 0:
        tlog(f"WARNING: OSM water file not found or empty: {water_fp}")
        return

    try:
        gdf = gpd.read_file(water_fp)
        if gdf is None or gdf.empty:
            tlog(f"WARNING: OSM water file is empty: {water_fp.name}")
            return

        water_class = np.ones(len(gdf), dtype=np.uint8)

        if "waterway" in gdf.columns:
            riverbank_mask = gdf["waterway"].astype(str).str.lower() == "riverbank"
            water_class[riverbank_mask.to_numpy()] = 2

        harbour_mask = np.zeros(len(gdf), dtype=bool)
        if "harbour" in gdf.columns:
            harbour_mask |= gdf["harbour"].astype(str).str.lower().isin(["yes", "true"]).to_numpy()
        if "seamark:type" in gdf.columns:
            harbour_mask |= (gdf["seamark:type"].astype(str).str.lower() == "harbour").to_numpy()
        if "industrial" in gdf.columns:
            harbour_mask |= (gdf["industrial"].astype(str).str.lower() == "port").to_numpy()
        water_class[harbour_mask] = 3

        prev = None
        if "WATER_CLASS" in gdf.columns:
            prev = pd.to_numeric(gdf["WATER_CLASS"], errors="coerce").fillna(1).astype("uint8").to_numpy()

        if prev is not None and np.array_equal(prev, water_class):
            return

        gdf["WATER_CLASS"] = water_class
        gdf.to_file(water_fp, driver="GPKG")
        n_riverbank = int((water_class == 2).sum())
        n_harbour = int((water_class == 3).sum())
        tlog(
            f"Updated {water_fp.name}: tagged {n_riverbank} riverbank polygons as WATER_CLASS=2 "
            f"and {n_harbour} harbour/port polygons as WATER_CLASS=3"
        )
    except Exception as e:
        tlog(f"WARNING: Failed to add WATER_CLASS to {water_fp.name}: {e}")

# ------------------------- Downloads (WC, Trees, DEM) ------------------------ #

def _generate_tiles(bbox4326, size_deg=0.05):
    """Yield lon/lat sub-tiles covering the given bbox.

    Parameters
    - bbox4326: [min_lon, min_lat, max_lon, max_lat]
    - size_deg: tile side length in degrees

    Yields
    - Tuples (xmin, ymin, xmax, ymax) in degrees
    """
    minx, miny, maxx, maxy = bbox4326
    x = minx
    while x < maxx:
        nx, y = min(x + size_deg, maxx), miny
        while y < maxy:
            ny = min(y + size_deg, maxy); yield (x, y, nx, ny); y = ny
        x = nx


def _raster_is_valid(fp: Path, min_size_bytes: int = 0) -> bool:
    try:
        if not fp.exists() or fp.stat().st_size <= min_size_bytes:
            return False
        with rasterio.open(fp) as src:
            return src.count >= 1 and src.width >= 8 and src.height >= 8
    except Exception:
        return False


def _mosaic_tiles_to_tif(saved_tiles: List[Path], out_tif: Path, *, dtype: str = "float32", nodata=None) -> None:
    if not saved_tiles:
        raise RuntimeError(f"No tiles to mosaic for {out_tif}")

    gdalbuildvrt = shutil.which("gdalbuildvrt")
    gdal_translate = shutil.which("gdal_translate")
    if gdalbuildvrt and gdal_translate:
        vrt_path = out_tif.with_suffix(".vrt")
        try:
            subprocess.run([gdalbuildvrt, str(vrt_path)] + [str(t) for t in saved_tiles], check=True, capture_output=True)
            tr_cmd = [
                gdal_translate,
                "-of", "GTiff",
                "-co", "COMPRESS=DEFLATE",
                "-co", "PREDICTOR=2",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
            ]
            if dtype:
                tr_cmd += ["-ot", _GDAL_DTYPE_MAP.get(dtype, dtype)]
            if nodata is not None:
                tr_cmd += ["-a_nodata", str(nodata)]
            tr_cmd += [str(vrt_path), str(out_tif)]
            subprocess.run(tr_cmd, check=True, capture_output=True)
            tlog(f"{out_tif.name}: saved tiled mosaic via GDAL CLI")
            return
        except Exception as e:
            tlog(f"{out_tif.name}: GDAL CLI mosaic failed ({e}); falling back to rasterio.merge")
        finally:
            vrt_path.unlink(missing_ok=True)

    srcs = [rasterio.open(fp) for fp in saved_tiles]
    try:
        mosaic, transform = merge(srcs)
        meta = srcs[0].meta.copy()
        meta.update(
            height=mosaic.shape[1],
            width=mosaic.shape[2],
            transform=transform,
            compress="lzw",
            nodata=nodata,
        )
        if dtype is not None:
            meta.update(dtype=dtype)
        with rasterio.open(out_tif, "w", **meta) as dst:
            dst.write(mosaic.astype(dtype) if dtype is not None else mosaic)
    finally:
        for s in srcs:
            try:
                s.close()
            except Exception:
                pass

@timed("WorldCover download")
def download_worldcover(out_tif, bbox4326):
    """Download ESA WorldCover (v200) clipped to bbox.

    Tries a single export first, falling back to a tiled export+mosaic if the
    area is too large for a single Earth Engine request.
    """
    try:
        import ee
        import geemap
    except Exception as e:
        raise RuntimeError(f"Earth Engine (ee) and geemap are required to download WorldCover: {e}")

    if _raster_is_valid(out_tif, min_size_bytes=10_000):
        tlog(f"[WorldCover] Reusing existing file → {out_tif}")
        return
    region = ee.Geometry.BBox(*bbox4326)
    image = ee.ImageCollection("ESA/WorldCover/v200").first()
    # Try single export; if it fails (e.g., >50 MB), fall back to tiling and mosaic
    try:
        tlog("[WorldCover] Attempting single export")
        geemap.ee_export_image(image, filename=str(out_tif), scale=10, region=region, file_per_band=False)
        if out_tif.exists() and out_tif.stat().st_size > 0:
            tlog("[WorldCover] Single export succeeded")
            return
    except Exception as e:
        tlog(f"[WorldCover] Single export failed: {e}; falling back to tiling")

    tiles_dir = out_tif.parent / "worldcover_tiles"
    ensure_dir(tiles_dir)
    saved = []
    for i, (xmin, ymin, xmax, ymax) in enumerate(_generate_tiles(bbox4326, size_deg=0.2)):
        try:
            tile_region = ee.Geometry.BBox(xmin, ymin, xmax, ymax)
            out_tile = tiles_dir / f"tile_{i}.tif"
            tlog(f"[WorldCover] Exporting tile {i}")
            geemap.ee_export_image(image.clip(tile_region), filename=str(out_tile), scale=10, region=tile_region, file_per_band=False)
            if out_tile.exists() and out_tile.stat().st_size > 10_000:
                saved.append(out_tile)
        except Exception as te:
            tlog(f"[WorldCover] Tile {i} failed: {te}")

    if not saved:
        safe_rmtree(tiles_dir, out_tif.parent, "WorldCover")
        fail("No WorldCover tiles downloaded.")

    tlog("[WorldCover] Merging tiles")
    _mosaic_tiles_to_tif(saved, out_tif, dtype=None, nodata=None)
    safe_rmtree(tiles_dir, out_tif.parent, "WorldCover")

@timed("LCZ download")
def download_lcz(out_tif, bbox4326):
    """Download the Global LCZ map (LCZ_Filter band) clipped to bbox.

    Exports a GeoTIFF at ~100 m resolution; later resampled to target grid.
    """
    try:
        import ee
        import geemap
    except Exception as e:
        raise RuntimeError(f"Earth Engine (ee) and geemap are required to download LCZ: {e}")

    if out_tif.exists():
        tlog(f"LCZ exists: {out_tif}")
        return
    region = ee.Geometry.BBox(*bbox4326)
    img = ee.ImageCollection("RUB/RUBCLIM/LCZ/global_lcz_map/latest").mosaic().select("LCZ_Filter")
    geemap.ee_export_image(img, filename=str(out_tif), scale=100, region=region, file_per_band=False)

@timed("Tree canopy DSM download/mosaic")
def download_tree_dsm(data_dir: Path, bbox4326: List[float]):
    """Download configured tree DSM layers."""
    try:
        import ee
        import geemap
    except Exception as e:
        raise RuntimeError(f"Earth Engine (ee) and geemap are required to download tree DSM: {e}")

    ensure_dir(data_dir)
    meta_out = data_dir / "tree-meta.tif"
    eth_out = data_dir / "tree-eth.tif"
    requested = [str(src).upper() for src in URBANSCAPE_TREE_SOURCES]
    requested_outputs = [meta_out if src == "META" else eth_out for src in requested]
    if requested_outputs and all(_raster_is_valid(fp) for fp in requested_outputs):
        tlog(f"Tree DSM exists: {', '.join(fp.name for fp in requested_outputs)}")
        return

    source_defs = {
        "META": (ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight").mosaic(), 2, 0.05, False, None),
        "ETH": (ee.Image("users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1"), 10, 0.2, True, 255),
    }

    for source in requested:
        src = source.upper()
        out_tif = meta_out if src == "META" else eth_out
        if _raster_is_valid(out_tif):
            tlog(f"Tree DSM {src} already exists: {out_tif.name}")
            continue

        img, scale, tile_deg, try_single, nodata_val = source_defs[src]
        region = ee.Geometry.BBox(*bbox4326)
        if try_single:
            try:
                geemap.ee_export_image(img.clip(region), filename=str(out_tif), scale=scale, region=region, file_per_band=False)
                if _raster_is_valid(out_tif):
                    if nodata_val is not None:
                        with rasterio.open(out_tif, "r+") as dst:
                            dst.nodata = nodata_val
                    tlog(f"Tree DSM {src}: single export succeeded")
                    continue
            except Exception as e:
                tlog(f"Tree DSM {src}: single export failed ({e}), falling back to tiling")

        tiles_dir = data_dir / "tree_dsm_tiles" / src.lower()
        ensure_dir(tiles_dir)
        saved_tiles: List[Path] = []
        for i, (xmin, ymin, xmax, ymax) in enumerate(_generate_tiles(bbox4326, size_deg=tile_deg)):
            try:
                tile_region = ee.Geometry.BBox(xmin, ymin, xmax, ymax)
                out_tile = tiles_dir / f"tile_{src.lower()}_{i}.tif"
                geemap.ee_export_image(img.clip(tile_region), filename=str(out_tile), scale=scale, region=tile_region, file_per_band=False)
                if _raster_is_valid(out_tile):
                    saved_tiles.append(out_tile)
            except Exception as te:
                tlog(f"Tree DSM {src} tile {i} failed: {te}")

        if not saved_tiles:
            fail(f"No canopy tiles downloaded for source {src}.")
        _mosaic_tiles_to_tif(saved_tiles, out_tif, dtype="float32", nodata=nodata_val)
        safe_rmtree(tiles_dir, data_dir / "tree_dsm_tiles", f"Tree DSM {src}")


@timed("Google 2.5D Building Height download")
def download_google_building_height(data_dir: Path, bbox4326: List[float]):
    """Download Google 2.5D building height with urbanscape defaults."""
    try:
        import ee
        import geemap
    except Exception as e:
        raise RuntimeError(f"Earth Engine (ee) and geemap are required: {e}")

    out_tif = _get_building_height_path(data_dir, "GOOGLE2.5D")
    tiles_dir = data_dir / "bld_hgt-google2.5d_tiles"
    if _raster_is_valid(out_tif):
        tlog(f"Google Building Height exists: {out_tif.name}")
        return

    region = ee.Geometry.BBox(*bbox4326)
    collection = ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
    def _download_from_collection(filtered: Any, window_label: str) -> bool:
        try:
            collection_size = int(filtered.size().getInfo() or 0)
        except Exception:
            collection_size = 0
        tlog(f"Google Building Height: {window_label} collection size over AOI = {collection_size}")

        if collection_size > 0:
            try:
                first_img = filtered.first()
                proj = first_img.select("building_height").projection()
                mosaic = filtered.select("building_height").mosaic().setDefaultProjection(proj).clip(region)
                mosaic_int = mosaic.multiply(100).toInt()
                geemap.ee_export_image(mosaic_int, filename=str(out_tif), scale=2, region=region, file_per_band=False)
                if _raster_is_valid(out_tif):
                    tlog(f"Google Building Height: single export succeeded ({window_label})")
                    return True
            except Exception as e:
                tlog(f"Google Building Height: single export failed ({window_label}) ({e}); falling back to tiling")

        ensure_dir(tiles_dir)
        saved: List[Path] = []
        skipped_empty = 0
        tiles_list = list(_generate_tiles(bbox4326, size_deg=0.05))
        for i, (xmin, ymin, xmax, ymax) in enumerate(tiles_list):
            try:
                tile_region = ee.Geometry.BBox(xmin, ymin, xmax, ymax)
                out_tile = tiles_dir / f"tile_google_bh_{i}.tif"
                tile_filtered = filtered.filterBounds(tile_region)
                tile_size = int(tile_filtered.size().getInfo() or 0)
                if tile_size == 0:
                    skipped_empty += 1
                    continue
                tile_first = tile_filtered.first()
                tile_proj = tile_first.select("building_height").projection()
                tile_mosaic = tile_filtered.select("building_height").mosaic().setDefaultProjection(tile_proj).clip(tile_region)
                tile_mosaic_int = tile_mosaic.multiply(100).toInt()
                geemap.ee_export_image(tile_mosaic_int, filename=str(out_tile), scale=2, region=tile_region, file_per_band=False)
                if _raster_is_valid(out_tile):
                    saved.append(out_tile)
            except Exception as te:
                tlog(f"Google Building Height tile {i} failed ({window_label}): {te}")

        if not saved:
            safe_rmtree(tiles_dir, data_dir, "Google Building Height")
            if skipped_empty == len(tiles_list):
                tlog(f"Google Building Height: no coverage for AOI in window {window_label}")
                return False
            raise RuntimeError(f"No Google Building Height tiles downloaded ({window_label}).")

        _mosaic_tiles_to_tif(saved, out_tif, dtype="int16", nodata=0)
        safe_rmtree(tiles_dir, data_dir, "Google Building Height")
        tlog(f"Google Building Height: tiled export succeeded ({window_label})")
        return True

    filtered_2023 = collection.filterBounds(region).filterDate(ee.Date("2023-01-01"), ee.Date("2024-01-01"))
    if _download_from_collection(filtered_2023, "2023-01-01..2024-01-01"):
        return

    filtered_all_dates = collection.filterBounds(region)
    if _download_from_collection(filtered_all_dates, "all_dates"):
        return

    tlog("Google Building Height: no coverage for AOI in tested windows, continuing without it")
    return

@timed("DEM download (TINITALY if Italy else MERIT/DEM)")
def download_dem(out_tif, bbox_utm, crs_utm, bbox4326, in_italy):
    if out_tif.exists():
        tlog(f"DEM exists: {out_tif}")
        return

    if in_italy:
        # Use TINITALY via WCS
        tlog("Using TINITALY DEM (WCS)")
        wcs_url = "http://tinitaly.pi.ingv.it/TINItaly_1_1/wcs"
        params = {
            "service": "WCS",
            "version": "1.0.0",
            "request": "GetCoverage",
            "coverage": "TINItaly_1_1:tinitaly_dem",
            "CRS": crs_utm,
            "BBOX": f"{bbox_utm.bounds[0]},{bbox_utm.bounds[1]},{bbox_utm.bounds[2]},{bbox_utm.bounds[3]}",
            "WIDTH": 1000,
            "HEIGHT": 1000,
            "FORMAT": "image/tiff",
        }
        r = requests.get(wcs_url, params=params, timeout=60)
        r.raise_for_status()
        out_tif.write_bytes(r.content)

    else:
        # Use MERIT/DEM via Earth Engine
        tlog("Using MERIT/DEM (Earth Engine)")
        try:
            import ee
            import geemap
        except Exception as e:
            raise RuntimeError(f"Earth Engine (ee) and geemap are required to download DEM: {e}")

        region = ee.Geometry.BBox(*bbox4326)
        image = ee.Image("MERIT/DEM/v1_0_3")
        geemap.ee_export_image(
            image, filename=str(out_tif),
            scale=90, region=region, file_per_band=False
        )

# ------------------------------- Processing ---------------------------------- #

@timed("Reclassify WorldCover → Landuse")
def reclassify_esa_worldcover_inplace(tif_path):
    """Reclassify WorldCover-coded raster into simplified land-use classes.

    Note: this function now targets the Landuse output (not the original
    ESA_WorldCover file). Call it on `paths.landuse_ras` after resampling.

    Mapping used:
    - 1: urban (WorldCover 50)
    - 2: vegetation (default for others)
    - 3: water (WorldCover in WORLD_COVER_WATER)
    - 4: other (WorldCover 60)
    """
    WORLD_COVER_URBAN = [50]
    WORLD_COVER_WATER = [80,70,90]  
    WORLD_COVER_OTHER = [60]

    with rasterio.open(tif_path, "r+") as src:
        wc = src.read(1)
        out = np.full(wc.shape, 2, dtype=np.uint8)  # default vegetation
        out[np.isin(wc, WORLD_COVER_URBAN)] = 1
        out[np.isin(wc, WORLD_COVER_WATER)] = 3
        out[np.isin(wc, WORLD_COVER_OTHER)] = 4
        src.write(out.astype(src.meta["dtype"]), 1)

def compute_reference_grid(bbox_utm, resolution_m):
    """Create a regular grid spec covering bbox_utm with given resolution."""
    minx, miny, maxx, maxy = bbox_utm.bounds
    width = int(np.ceil((maxx - minx) / resolution_m))
    height = int(np.ceil((maxy - miny) / resolution_m))
    transform = from_origin(minx, maxy, resolution_m, resolution_m)
    return GridSpec(transform=transform, width=width, height=height)


def estimate_grid_size(bbox_utm, resolution_m):
    """Estimate target grid size and pixel count without allocating arrays."""
    minx, miny, maxx, maxy = bbox_utm.bounds
    width = int(np.ceil((maxx - minx) / resolution_m))
    height = int(np.ceil((maxy - miny) / resolution_m))
    return width, height, int(width) * int(height), (maxx - minx), (maxy - miny)


def preflight_grid_guard(bbox_utm, resolution_m: float, max_grid_cells: int, allow_large_grid: bool):
    """Prevent accidental runs that would create excessively large rasters."""
    width, height, cells, span_x_m, span_y_m = estimate_grid_size(bbox_utm, resolution_m)
    one_f32_gib = (cells * 4.0) / (1024.0 ** 3)
    tlog(
        f"[preflight] target grid: {width} x {height} = {cells:,} cells at {resolution_m:g} m "
        f"(~{one_f32_gib:.2f} GiB for one float32 raster)"
    )
    if max_grid_cells <= 0 or allow_large_grid:
        return
    if cells <= int(max_grid_cells):
        return
    area_m2 = max(1.0, float(span_x_m) * float(span_y_m))
    suggested_res = math.ceil(math.sqrt(area_m2 / float(max_grid_cells)))
    fail(
        "Domain too large for current settings: "
        f"{cells:,} cells > max {int(max_grid_cells):,}. "
        f"Try --resolution >= {suggested_res} m, use a smaller --bbox-swne, "
        "or raise --max-grid-cells / pass --allow-large-grid."
    )

def _resample_to_grid(src_path, dst_path, dst_crs, transform, width, height, method):
    """Reproject/resample a single-band raster to the target grid."""
    with rasterio.open(src_path) as src:
        meta = src.meta.copy()
        meta.update(crs=dst_crs, transform=transform, width=width, height=height, compress="lzw", nodata=None)
        with rasterio.open(dst_path, "w", **meta) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=dst_crs,
                resampling=method,
            )

def _write_all_zeros_raster(out_fp, crs, transform, width, height, dtype="uint8", nodata=0):
    with rasterio.open(
        out_fp, "w", driver="GTiff", height=height, width=width, count=1,
        dtype=dtype, crs=crs, transform=transform, compress="lzw", nodata=nodata
    ) as dst:
        dst.write(np.zeros((height, width), dtype=dtype), 1)

# =========================================================
# Trees: coefficient at z (z_ref == z_eval)
# =========================================================
def _coeff_at_z_trees(H_raw, H_mean, lp_t=None, *,
                      z_eval=10.0, zref=10.0, z0_ref=0.7,
                      LAI=4.0, a0=0.5, a1=0.2,
                      alpha_min=0.6, alpha_max=3.5,
                      hmin=1.0, lp_min_open=0.0,
                      clamp=(0.01, 1.5)):
    """Window-based vegetation coefficient without pixel overrides."""
    if H_mean is not None:
        Hm = np.asarray(H_mean, dtype=np.float32)
    else:
        Hm = np.asarray(H_raw, dtype=np.float32)
    if lp_t is None:
        lam_eff = np.where(np.asarray(H_raw, dtype=np.float32) > 0.0, 1.0, 0.0).astype(np.float32)
    else:
        lam_eff = np.clip(np.asarray(lp_t, dtype=np.float32), 0.0, 1.0)
    z = float(z_eval)

    clamp_min, clamp_max = clamp
    C = np.ones_like(Hm, dtype=np.float32)

    active = np.isfinite(Hm) & np.isfinite(lam_eff) & (lam_eff > lp_min_open)
    if not np.any(active):
        return C

    den_ref = math.log(max(z, 1.01 * z0_ref) / max(z0_ref, 1e-6))
    if den_ref == 0:
        den_ref = 1e-6

    lai_eff = LAI * lam_eff
    alpha = np.clip(a0 + a1 * lai_eff, alpha_min, alpha_max).astype(np.float32)

    inside = active & (Hm > z)
    outside = active & (~inside)

    if np.any(inside):
        H_i = np.maximum(Hm[inside], 1e-6)
        z0_i = np.maximum(0.1 * H_i, 0.05)
        d_i = 0.7 * H_i
        ratio_top = np.maximum((H_i - d_i) / z0_i, 1.01)
        corr = np.log(ratio_top) / den_ref
        frac = np.maximum(0.0, 1.0 - (z / H_i))
        atten = np.exp(-alpha[inside] * frac)
        C_in = atten * corr
        C[inside] = C_in.astype(np.float32)

    if np.any(outside):
        H_o = np.maximum(Hm[outside], 1e-6)
        z0_o = np.maximum(0.1 * H_o, 0.05)
        d_o = 0.7 * H_o
        ratio = (z - d_o) / z0_o
        ratio = np.where(ratio <= 1.0, 1.01, ratio)
        num = np.log(ratio)
        C_out = num / den_ref
        C[outside] = C_out.astype(np.float32)

    return np.clip(C, clamp_min, clamp_max)

def _rotate_full_extent(arr, angle, *, order=0, mode="constant", cval=0.0, target_shape=None, fill_value=None):
    """Rotate array keeping full extent; optionally center-crop/pad to `target_shape`."""
    arr = np.asarray(arr)
    rotated = rotate(arr, angle, reshape=True, order=order, mode=mode, cval=cval)
    if target_shape is None:
        return rotated
    return _center_crop_or_pad(rotated, target_shape, fill_value=cval if fill_value is None else fill_value)


def _center_crop_or_pad(arr, target_shape, fill_value=0.0):
    """Center-crop or pad 2-D array to the requested shape."""
    arr = np.asarray(arr)
    th, tw = target_shape
    ah, aw = arr.shape
    if (ah, aw) == (th, tw):
        return arr

    out = np.full((th, tw), fill_value, dtype=arr.dtype)

    copy_h = min(ah, th)
    copy_w = min(aw, tw)

    src_y0 = max((ah - copy_h) // 2, 0)
    src_x0 = max((aw - copy_w) // 2, 0)
    dst_y0 = max((th - copy_h) // 2, 0)
    dst_x0 = max((tw - copy_w) // 2, 0)

    out[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = arr[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
    return out

# Note: removed legacy Eq.(7) canyon function (unused)


def _building_wake_lr_from_rot(mask_rot, height_rot, px_size, alpha, out_shape):
    """Compute building wake using pre-rotated mask and heights.

    mask_rot/height_rot are aligned to wind-from-left coordinates (rotated by +alpha).
    Returns wake rotated back to original grid shape (out_shape).
    """
    mask_rot = mask_rot.astype(bool)
    if not np.any(mask_rot):
        return np.ones(out_shape, dtype=np.float32)

    height_rot = np.where(mask_rot, np.maximum(height_rot, 0.0), 0.0).astype(np.float32)

    labels, num = label(mask_rot.astype(np.uint8))
    if num <= 0:
        return np.ones(out_shape, dtype=np.float32)

    wake_rot = np.ones_like(mask_rot, dtype=np.float32)
    px = float(px_size)
    slices = find_objects(labels)

    for lbl, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        rows_slice, cols_slice = slc
        building_mask = (labels[slc] == lbl)
        if not np.any(building_mask):
            continue

        h_vals = height_rot[slc][building_mask]
        h_valid = h_vals[np.isfinite(h_vals) & (h_vals > 0.0)]
        if h_valid.size == 0:
            continue
        H_eff = float(np.nanmean(h_valid))
        if H_eff <= 0.0:
            continue

        col_mask = np.any(building_mask, axis=0)
        row_mask = np.any(building_mask, axis=1)
        width_cells = int(np.count_nonzero(col_mask))
        depth_cells = int(np.count_nonzero(row_mask))
        if width_cells <= 0 or depth_cells <= 0:
            continue

        width_m = width_cells * px
        depth_m = depth_cells * px

        ratio_l = depth_m / H_eff
        if ratio_l <= 0.0:
            continue
        denom = (ratio_l ** 0.3) * (1.0 + 0.24 * ratio_l)
        if denom <= 0.0:
            continue

        lr = 3.0 * 1.8 * width_m / denom
        lf = 1.5 * width_m / (1.0 + 0.8 * (width_m / H_eff))

        lr = float(lr) if np.isfinite(lr) and lr > 0.0 else 0.0
        lf = float(lf) if np.isfinite(lf) and lf > 0.0 else 0.0

        length_pix = int(math.ceil(lr / px)) if lr > 0.0 else 0
        front_pix = int(math.ceil(lf / px)) if lf > 0.0 else 0

        ramp_back_full = None
        if length_pix > 0 and lr > 0.0:
            ramp_back_full = np.clip(
                (np.arange(length_pix + 1, dtype=np.float32) * px) / lr,
                0.0,
                1.0,
            )

        ramp_front_full = None
        if front_pix > 0 and lf > 0.0:
            ramp_front_full = np.clip(
                (np.arange(front_pix + 1, dtype=np.float32) * px) / lf,
                0.0,
                1.0,
            ) ** 1.5

        col_indices = np.where(col_mask)[0]
        for col_idx in col_indices:
            col_vals = building_mask[:, col_idx]
            rows_true = np.flatnonzero(col_vals)
            if rows_true.size == 0:
                continue

            splits = np.where(np.diff(rows_true) > 1)[0] + 1
            segments = np.split(rows_true, splits)

            for seg_idx, seg in enumerate(segments):
                seg_end_local = seg[-1]
                seg_start_local = seg[0]
                seg_end_global = rows_slice.start + seg_end_local
                seg_start_global = rows_slice.start + seg_start_local

                global_col = cols_slice.start + col_idx

                if ramp_back_full is not None:
                    start_row = seg_end_global + 1
                    if start_row < wake_rot.shape[0]:
                        end_row_limit = min(start_row + ramp_back_full.size, wake_rot.shape[0])
                        if seg_idx + 1 < len(segments):
                            next_start_global = rows_slice.start + segments[seg_idx + 1][0]
                            end_row_limit = min(end_row_limit, next_start_global)
                        row_count = end_row_limit - start_row
                        if row_count > 0:
                            coeff_profile = ramp_back_full[:row_count]
                            current = wake_rot[start_row:end_row_limit, global_col]
                            wake_rot[start_row:end_row_limit, global_col] = np.clip(
                                current * coeff_profile,
                                0.0,
                                1.0,
                            )

                if seg_idx == 0 and ramp_front_full is not None:
                    start_row_front = seg_start_global - 1
                    if start_row_front >= 0:
                        min_row = max(start_row_front - (ramp_front_full.size - 1), 0)
                        rows_range = np.arange(min_row, start_row_front + 1, dtype=np.int32)
                        if rows_range.size > 0:
                            idx_front = start_row_front - rows_range
                            coeff_front = ramp_front_full[idx_front]
                            current_front = wake_rot[rows_range, global_col]
                            wake_rot[rows_range, global_col] = np.clip(
                                current_front * coeff_front,
                                0.0,
                                1.0,
                            )

    wake_back = _rotate_full_extent(
        wake_rot,
        -alpha,
        order=1,
        mode="nearest",
        cval=1.0,
        target_shape=out_shape,
        fill_value=1.0,
    )
    wake_back = np.asarray(wake_back, dtype=np.float32)
    wake_back = np.where(np.isfinite(wake_back), wake_back, 1.0).astype(np.float32)
    return np.clip(wake_back, 0.0, 1.0)
def _trees_wake_lr_from_rot(mask_rot, height_rot, base_rot, px_size, alpha, out_shape):
    """Compute tree wake using pre-rotated mask, heights, and base coefficient.

    mask_rot/height_rot/base_rot are aligned to wind-from-left coordinates (rotated by +alpha).
    Returns wake rotated back to original grid shape (out_shape).
    """
    mask_rot = mask_rot.astype(bool)
    if not np.any(mask_rot):
        return np.ones(out_shape, dtype=np.float32)

    height_rot = np.where(mask_rot, np.maximum(height_rot, 0.0), 0.0).astype(np.float32)
    base_rot = np.where(np.isfinite(base_rot), base_rot, 1.0).astype(np.float32)

    labels, num = label(mask_rot.astype(np.uint8))
    if num <= 0:
        wake_back = _rotate_full_extent(
            np.ones_like(mask_rot, dtype=np.float32),
            -alpha,
            order=1,
            mode="nearest",
            cval=1.0,
            target_shape=out_shape,
            fill_value=1.0,
        )
        wake_back = np.asarray(wake_back, dtype=np.float32)
        wake_back = np.where(np.isfinite(wake_back), wake_back, 1.0).astype(np.float32)
        return np.clip(wake_back, 0.0, 1.0)

    px = float(px_size)
    slices = find_objects(labels)
    wake_rot = np.ones_like(mask_rot, dtype=np.float32)

    for lbl, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        rows_slice, cols_slice = slc
        tree_mask = (labels[slc] == lbl)
        if not np.any(tree_mask):
            continue

        h_vals = height_rot[slc][tree_mask]
        h_valid = h_vals[np.isfinite(h_vals) & (h_vals > 0.0)]
        if h_valid.size == 0:
            continue
        H_eff = float(np.nanmean(h_valid))
        if H_eff <= 0.0:
            continue

        col_mask = np.any(tree_mask, axis=0)
        row_mask = np.any(tree_mask, axis=1)
        width_cells = int(np.count_nonzero(col_mask))
        depth_cells = int(np.count_nonzero(row_mask))
        if width_cells <= 0 or depth_cells <= 0:
            continue

        width_m = width_cells * px
        depth_m = depth_cells * px

        ratio_l = depth_m / H_eff
        if ratio_l <= 0.0:
            continue
        denom = (ratio_l ** 0.3) * (1.0 + 0.24 * ratio_l)
        if denom <= 0.0:
            continue

        lr = 3.0 * 1.8 * width_m / denom
        lf = 1.5 * width_m / (1.0 + 0.8 * (width_m / H_eff))

        lr = float(lr) if np.isfinite(lr) and lr > 0.0 else 0.0
        lf = float(lf) if np.isfinite(lf) and lf > 0.0 else 0.0

        ramp_back_full = None
        if lr > 0.0:
            ramp_back_full = np.clip(
                (np.arange(int(math.ceil(lr / px)) + 1, dtype=np.float32) * px) / lr,
                0.0,
                1.0,
            ) 

        ramp_front_full = None
        if lf > 0.0:
            ramp_front_full = np.clip(
                (np.arange(int(math.ceil(lf / px)) + 1, dtype=np.float32) * px) / lf,
                0.0,
                1.0,
            ) ** 1.5

        col_indices = np.where(col_mask)[0]
        for col_idx in col_indices:
            col_vals = tree_mask[:, col_idx]
            rows_true = np.flatnonzero(col_vals)
            if rows_true.size == 0:
                continue

            splits = np.where(np.diff(rows_true) > 1)[0] + 1
            segments = np.split(rows_true, splits)

            for seg_idx, seg in enumerate(segments):
                seg_end_local = seg[-1]
                seg_start_local = seg[0]
                seg_end_global = rows_slice.start + seg_end_local
                seg_start_global = rows_slice.start + seg_start_local

                global_col = cols_slice.start + col_idx
                base_end_val = float(np.clip(base_rot[seg_end_global, global_col], 0.0, 1.0))
                base_start_val = float(np.clip(base_rot[seg_start_global, global_col], 0.0, 1.0))

                if ramp_back_full is not None and base_end_val < 1.0:
                    start_row = seg_end_global + 1
                    if start_row < wake_rot.shape[0]:
                        max_len = ramp_back_full.size
                        end_row_limit = min(start_row + max_len, wake_rot.shape[0])
                        if seg_idx + 1 < len(segments):
                            next_start_global = rows_slice.start + segments[seg_idx + 1][0]
                            end_row_limit = min(end_row_limit, next_start_global)
                        row_count = end_row_limit - start_row
                        if row_count > 0:
                            coeff_profile = base_end_val + (1.0 - base_end_val) * ramp_back_full[:row_count]
                            current = wake_rot[start_row:end_row_limit, global_col]
                            wake_rot[start_row:end_row_limit, global_col] = np.clip(
                                current * coeff_profile.astype(np.float32),
                                0.0,
                                1.0,
                            )

                if seg_idx == 0 and ramp_front_full is not None and base_start_val < 1.0:
                    start_row_front = seg_start_global - 1
                    if start_row_front >= 0:
                        max_len_front = ramp_front_full.size
                        min_row = max(start_row_front - (max_len_front - 1), 0)
                        rows_range = np.arange(min_row, start_row_front + 1, dtype=np.int32)
                        if rows_range.size > 0:
                            idx_front = start_row_front - rows_range
                            coeff_front = base_start_val + (1.0 - base_start_val) * ramp_front_full[idx_front]
                            current_front = wake_rot[rows_range, global_col]
                            wake_rot[rows_range, global_col] = np.clip(
                                current_front * coeff_front.astype(np.float32),
                                0.0,
                                1.0,
                            )

    wake_rot[mask_rot] = np.clip(base_rot[mask_rot], 0.0, 1.0)

    wake_back = _rotate_full_extent(
        wake_rot,
        -alpha,
        order=1,
        mode="nearest",
        cval=1.0,
        target_shape=out_shape,
        fill_value=1.0,
    )
    wake_back = np.asarray(wake_back, dtype=np.float32)
    wake_back = np.where(np.isfinite(wake_back), wake_back, 1.0).astype(np.float32)
    return np.clip(wake_back, 0.0, 1.0)


def _gaussian_smooth(arr, mask_nan, px_size, window_m=4.0, preserve_mask=None):
    """Apply standard Gaussian smoothing with ~window_m extent.
    Averages values ignoring NaNs (set by mask_nan); no directional constraints.
    """
    sigma = max(window_m / (2.0 * max(px_size, 1e-6)), 0.5)
    arr = arr.astype(np.float32)

    # Apply NaN mask if provided
    if mask_nan is not None:
        arr = arr.copy()
        arr[mask_nan] = np.nan

    valid = np.isfinite(arr)
    if not np.any(valid):
        smooth = arr
    else:
        data = np.where(valid, arr, 0.0).astype(np.float32)
        weight = gaussian_filter(valid.astype(np.float32), sigma=sigma, mode="nearest")
        smoothed = gaussian_filter(data, sigma=sigma, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            smooth = np.where(weight > 1e-6, smoothed / weight, arr)
        smooth = np.where(valid, smooth, np.nan)

    if preserve_mask is not None:
        smooth = np.where(preserve_mask, arr, smooth)
    if mask_nan is not None:
        smooth = np.where(mask_nan, np.nan, smooth)
    return smooth.astype(np.float32)


def estimate_domain_z0(buildings_fp, trees_fp, default_other=0.03):
    """Estimate a domain-average roughness length using building/tree heights."""
    try:
        with rasterio.open(buildings_fp) as bsrc:
            hb = bsrc.read(1, masked=True).filled(0.0).astype(np.float32)
            px = abs(bsrc.transform.a)
            pixel_area = max(px * px, 1e-6)
    except Exception as err:
        tlog(f"WARNING: unable to read buildings raster for z0 estimate: {err}")
        return default_other

    try:
        with rasterio.open(trees_fp) as tsrc:
            ht = tsrc.read(1, masked=True).filled(0.0).astype(np.float32)
            if tsrc.shape != hb.shape:
                ht = np.zeros_like(hb, dtype=np.float32)
    except Exception as err:
        tlog(f"WARNING: unable to read trees raster for z0 estimate: {err}")
        ht = np.zeros_like(hb, dtype=np.float32)

    mask_build = hb > 0.0
    mask_tree = (ht > 0.0) & (~mask_build)

    area_total = hb.size * pixel_area
    if area_total <= 0:
        return default_other

    area_build = mask_build.sum() * pixel_area
    area_tree = mask_tree.sum() * pixel_area
    area_other = max(area_total - area_build - area_tree, 0.0)

    cover_build = area_build / area_total if area_total > 0 else 0.0
    cover_tree = area_tree / area_total if area_total > 0 else 0.0
    cover_other = area_other / area_total if area_total > 0 else 0.0

    z0_build = 0.0
    if area_build > 0:
        mean_hb = float(np.nanmean(hb[mask_build])) if np.any(mask_build) else 0.0
        z0_build = max(0.0, 0.1 * mean_hb)

    z0_tree = 0.0
    if area_tree > 0:
        mean_ht = float(np.nanmean(ht[mask_tree])) if np.any(mask_tree) else 0.0
        z0_tree = max(0.0, 0.1 * mean_ht)

    weighted = (
        area_build * z0_build +
        area_tree * z0_tree +
        area_other * default_other
    ) / area_total

    tlog(
        f"[z0 estimator] weights → buildings={cover_build:.3f}, trees={cover_tree:.3f}, other={cover_other:.3f}; "
        f"z0_bld={z0_build:.3f} m, z0_tree={z0_tree:.3f} m, z0_other={default_other:.3f} m"
    )

    return float(np.clip(weighted, 1e-4, 10.0))

def _save_like_meta(meta_ref, out_fp, arr):
    """Save a single-band float32 raster using a reference metadata template."""
    arr = np.asarray(arr, dtype=np.float32)
    meta = {
        **meta_ref,
        "dtype": "float32",
        "count": 1,
        "compress": "zstd",
        "zstd_level": 15,
        "tiled": True,
        "blockxsize": min(meta_ref.get("width", 256), 256),
        "blockysize": min(meta_ref.get("height", 256), 256),
        "nodata": np.nan,
    }
    # ZSTD may not be available in all GDAL builds; fallback to DEFLATE with predictor
    try:
        with rasterio.open(out_fp, "w", **meta) as dst:
            dst.write(arr, 1)
    except Exception:
        fallback_meta = {
            **meta_ref,
            "dtype": "float32",
            "count": 1,
            "compress": "deflate",
            "predictor": 3,
            "zlevel": 9,
            "tiled": True,
            "blockxsize": min(meta_ref.get("width", 256), 256),
            "blockysize": min(meta_ref.get("height", 256), 256),
            "nodata": np.nan,
        }
        with rasterio.open(out_fp, "w", **fallback_meta) as dst:
            dst.write(arr, 1)




# =================== Main computation (z = 10 m) =================== #
def compute_wind_coeff(paths, hmin_b=1.0, hmin_t=1.0,
                       z_eval=10.0, zref=10.0, z0_ref=0.7,
                       LAI_t=2.0, a0_t=0.5, a1_t=0.4,
                       alpha_min_t=0.2, alpha_max_t=2.5,
                       coeff_min=0.1, coeff_max=1.00, lp_min_open=0.02):
    """
    Computes directional wind reduction coefficients using only tree effects.
    Final rasters contain the tree wake contribution without building modifiers.
    """
    print("[compute_wind_coeff] start")
    if not paths.bld_ras.exists() or not paths.tree_ras.exists():
        return

    with rasterio.open(paths.bld_ras) as src_b:
        B = src_b.read(1, masked=True).filled(np.nan).astype(np.float32)
        transform = src_b.transform
        meta_ref = src_b.profile
    print(f"[compute_wind_coeff] buildings raster loaded: shape={B.shape}")
    with rasterio.open(paths.tree_ras) as src_t:
        T = src_t.read(1, masked=True).filled(np.nan).astype(np.float32)
        if src_t.shape != B.shape:
            raise ValueError("Trees raster shape differs from Buildings raster")
    print(f"[compute_wind_coeff] trees raster loaded: shape={T.shape}")

    px = abs(transform.a)
    print(f"[compute_wind_coeff] pixel size = {px:.3f} m")

    Hb = np.where(np.isfinite(B) & (B >= hmin_b), B, 0.0)
    Ht_raw = np.where(np.isfinite(T) & (T > 0), T, 0.0).astype(np.float32)

    Ht = Ht_raw
    Mb = Hb > 0
    Mt_wake = Ht_raw > 0

    coeff_min_internal = 0.01
    print(f"[compute_wind_coeff] masks: Mb={int(Mb.sum())} Mt={int(Mt_wake.sum())}")


    try:
        from scipy.ndimage import grey_erosion
    except Exception:
        grey_erosion = None

    print("[compute_wind_coeff] computing Ct_local")
    Ct_local = _coeff_at_z_trees(
        H_raw=Ht, H_mean=Ht,
        z_eval=z_eval, zref=zref, z0_ref=z0_ref,
        LAI=LAI_t, a0=a0_t, a1=a1_t,
        alpha_min=alpha_min_t, alpha_max=alpha_max_t,
        hmin=hmin_t, lp_min_open=lp_min_open,
        clamp=(coeff_min, coeff_max),
    ).astype(np.float32)
    Ct_base = np.where(Mt_wake, Ct_local, 1.0).astype(np.float32)
    Ct_base = np.clip(Ct_base, coeff_min_internal, coeff_max)

    tree_footprint = None
    Ct_for_wake = Ct_base.copy()
    if np.any(Mt_wake) and grey_erosion is not None:
        r_pix = max(1, int(round(10.0 / max(px, 1e-6))))
        y, x = np.ogrid[-r_pix:r_pix+1, -r_pix:r_pix+1]
        tree_footprint = (x * x + y * y) <= (r_pix * r_pix)
        Ct_for_wake = np.where(
            Mt_wake,
            np.clip(
                Ct_for_wake * grey_erosion(Ct_base, footprint=tree_footprint, mode="nearest"),
                coeff_min_internal,
                coeff_max,
            ),
            Ct_for_wake,
        )
    Ct_for_wake = np.clip(Ct_for_wake, coeff_min_internal, coeff_max)
    print("[compute_wind_coeff] Ct_for_wake prepared")
    directions = [i * 30 for i in range(12)]
    print(f"[compute_wind_coeff] directions = {directions} (0°=N, 90°=E)")

    # Pre-cast arrays to avoid repeated conversions inside jobs
    Mb_u8 = Mb.astype(np.uint8)
    Hb_f32 = Hb.astype(np.float32)
    Mt_u8 = Mt_wake.astype(np.uint8)
    Ht_f32 = Ht.astype(np.float32)
    Ct_wake_f32 = Ct_for_wake.astype(np.float32)

    ensure_dir(paths.out_dir)
    tlog("[WindCoeff] Computing directional coefficients")

    def _smooth_combined(arr):
        sm6 = _gaussian_smooth(arr, mask_nan=Mb, px_size=px, window_m=6.0)
        sm6 = np.where(np.isnan(arr), np.nan, sm6)
        sm6[Mb] = np.nan

        sm40 = _gaussian_smooth(sm6, mask_nan=Mb, px_size=px, window_m=40.0)
        sm40 = np.where(np.isnan(sm6), np.nan, sm40)
        sm40[Mb] = np.nan

        sm40 = np.clip(sm40, coeff_min_internal, coeff_max)
        return sm40.astype(np.float32)

    def _process_direction(ang):
        print(f"[compute_wind_coeff] ▶ direction {ang:03d}: start")
        # Rotate so that wind-from-angle aligns to coming from the north (top→bottom)
        alpha_dir = float(ang)
        print(f"[compute_wind_coeff] ▶ direction {ang:03d}: rotating inputs")
        b_mask_rot = _rotate_full_extent(Mb_u8, alpha_dir, order=0, mode="constant", cval=0.0).astype(bool)
        b_height_rot = _rotate_full_extent(Hb_f32, alpha_dir, order=1, mode="nearest", cval=0.0,
                                          target_shape=b_mask_rot.shape, fill_value=0.0).astype(np.float32)
        t_mask_rot = _rotate_full_extent(Mt_u8, alpha_dir, order=0, mode="constant", cval=0.0).astype(bool)
        t_height_rot = _rotate_full_extent(Ht_f32, alpha_dir, order=1, mode="nearest", cval=0.0,
                                          target_shape=t_mask_rot.shape, fill_value=0.0).astype(np.float32)
        t_base_rot = _rotate_full_extent(Ct_wake_f32, alpha_dir, order=1, mode="nearest", cval=1.0,
                                       target_shape=t_mask_rot.shape, fill_value=1.0).astype(np.float32)

        print(f"[compute_wind_coeff] ▶ direction {ang:03d}: computing wakes")
        Cbuilding = _building_wake_lr_from_rot(b_mask_rot, b_height_rot, px, alpha_dir, Mb.shape)
        Cbuilding = np.clip(Cbuilding.astype(np.float32), coeff_min_internal, coeff_max)
        Cbuilding[Mb] = np.nan

        Ctree = _trees_wake_lr_from_rot(t_mask_rot, t_height_rot, t_base_rot, px, alpha_dir, Mt_wake.shape)
        if tree_footprint is not None and grey_erosion is not None:
            local_factor = grey_erosion(Ctree, footprint=tree_footprint, mode="nearest")
            Ctree = np.where(
                Mt_wake,
                np.clip(Ctree * local_factor, coeff_min_internal, coeff_max),
                Ctree,
            )
        Ctree = np.clip(Ctree, coeff_min_internal, coeff_max)

        print(f"[compute_wind_coeff] ▶ direction {ang:03d}: combining & smoothing")
        Ccombined = np.where(
            np.isnan(Cbuilding),
            np.nan,
            np.clip(Ctree * Cbuilding, coeff_min_internal, coeff_max),
        ).astype(np.float32)
        Ccombined_nan = _smooth_combined(Ccombined)
        print(f"[compute_wind_coeff] ▶ direction {ang:03d}: done")
        return Ccombined_nan

    cpu_total = os.cpu_count() or 1
    max_workers = max(1, min(len(directions), cpu_total))
    print(f"[compute_wind_coeff] using {max_workers} worker(s) out of {cpu_total} CPU(s)")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for ang in directions:
            print(f"[compute_wind_coeff] submitting direction {ang:03d}")
            future = executor.submit(_process_direction, ang)
            future_map[future] = ang
        for future in as_completed(future_map):
            ang = future_map[future]
            try:
                result_arr = future.result()
                final_arr = np.clip(result_arr.astype(np.float32), coeff_min, coeff_max)
                out_total = paths.out_dir / f"WindCoeff_dir{ang:03d}.tif"
                _save_like_meta(meta_ref, out_total, final_arr)
                print(f"[compute_wind_coeff] ✓ direction {ang:03d} completed → {out_total}")
            except Exception as err:
                print(f"[compute_wind_coeff] ✗ direction {ang:03d} failed: {err}")



def _read_vector_or_warn(vector_fp, friendly_name):
    if not vector_fp.exists():
        return None
    try:
        t0 = time.time()
        tlog(f"[vectors] reading {friendly_name} vector {vector_fp.name} ({_path_size_mb(vector_fp):.1f} MB) ...")
        gdf = gpd.read_file(vector_fp)
        tlog(f"[vectors] read {friendly_name} vector ({len(gdf):,} features) in {time.time()-t0:.1f}s")
    except Exception:
        return None
    if gdf.empty:
        return None
    if gdf.crs is None:
        return None
    return gdf

def rasterize_vector_checked(vector_fp, out_fp, value_field, transform, width, height, crs, friendly_name, dtype="uint8"):
    gdf = _read_vector_or_warn(vector_fp, friendly_name)
    if gdf is None:
        _write_all_zeros_raster(out_fp, crs, transform, width, height, dtype=dtype, nodata=0)
        return

    if gdf.crs.to_string() != crs:
        try:
            gdf = gdf.to_crs(crs)
        except Exception:
            _write_all_zeros_raster(out_fp, crs, transform, width, height, dtype=dtype, nodata=0)
            return

    if isinstance(value_field, str):
        value_field_eff = value_field
        fname = str(friendly_name).lower() if friendly_name else ""
        if value_field_eff not in gdf.columns and fname == "buildings":
            if "HEIGHT_ROOF" in gdf.columns:
                value_field_eff = "HEIGHT_ROOF"
            elif "height" in gdf.columns:
                value_field_eff = "height"

        if value_field_eff in gdf.columns:
            series_vals = gdf[value_field_eff]
        elif fname == "water":
            # Backward-compatible fallback for legacy water vectors without WATER_CLASS.
            series_vals = pd.Series(np.ones(len(gdf), dtype=np.uint8), index=gdf.index)
        else:
            _write_all_zeros_raster(out_fp, crs, transform, width, height, dtype=dtype, nodata=0)
            return

        if fname == "buildings":
            # Drop or null-out non-positive heights to avoid negative rasters
            series_vals = pd.to_numeric(series_vals, errors="coerce")
            series_vals = series_vals.where(series_vals > 0, np.nan)
            valid_mask = np.isfinite(series_vals)
            if not valid_mask.any():
                _write_all_zeros_raster(out_fp, crs, transform, width, height, dtype=dtype, nodata=0)
                return
            gdf = gdf.loc[valid_mask]
            series_vals = series_vals.loc[valid_mask]
        shapes = ((geom, val) for geom, val in zip(gdf.geometry, series_vals))
    else:
        shapes = ((geom, value_field) for geom in gdf.geometry)

    arr = rasterize(shapes=shapes, out_shape=(height, width), transform=transform, fill=0, dtype=dtype)
    with rasterio.open(
        out_fp, "w", driver="GTiff", height=height, width=width, count=1,
        dtype=dtype, crs=crs, transform=transform, compress="lzw", nodata=0
    ) as dst:
        dst.write(arr, 1)

def rasterize_polygons_to_array(gdf: gpd.GeoDataFrame, transform, width: int, height: int, crs: str, value: int = 1, dtype="uint8"):
    """Rasterize a polygon GeoDataFrame to an in-memory array."""
    if gdf is None or gdf.empty:
        return np.zeros((height, width), dtype=dtype)
    if gdf.crs is None or gdf.crs.to_string() != crs:
        try:
            gdf = gdf.to_crs(crs)
        except Exception:
            return np.zeros((height, width), dtype=dtype)
    shapes = ((geom, value) for geom in gdf.geometry)
    return rasterize(shapes=shapes, out_shape=(height, width), transform=transform, fill=0, dtype=dtype)

def clamp_negative_buildings(building_fp: Path):
    """Ensure building heights are non-negative; negatives become nodata (set to 0)."""
    if not building_fp.exists():
        return
    try:
        with rasterio.open(building_fp) as src:
            arr = src.read(1, masked=False)
            profile = src.profile

        nodata_val = 0.0
        arr = arr.astype(np.float32)
        fix_mask = ~np.isfinite(arr) | (arr < 0)
        if not np.any(fix_mask) and profile.get("nodata") == nodata_val:
            return

        arr[fix_mask] = nodata_val
        profile.update(dtype="float32", compress="lzw", nodata=nodata_val)

        with rasterio.open(building_fp, "w", **profile) as dst:
            dst.write(arr, 1)

        tlog(f"Clamped {fix_mask.sum()} building pixels (<0 or NaN) to nodata in {building_fp.name}")
    except Exception as e:
        tlog(f"WARNING: could not clamp negative buildings in {building_fp}: {e}")

def clamp_extreme_dem(dem_fp: Path, threshold=0, fill_value=0.0):
    """Replace DEM cells lower than threshold with a safer fill value."""
    if not dem_fp.exists():
        return
    try:
        with rasterio.open(dem_fp, "r+") as src:
            arr = src.read(1).astype(np.float32, copy=False)
            fix_mask = (~np.isfinite(arr)) | (arr < threshold)
            if not np.any(fix_mask):
                return
            arr[fix_mask] = fill_value
            src.write(arr, 1)
        tlog(f"Clamped {fix_mask.sum()} DEM pixels (<{threshold} or non-finite) to {fill_value} in {dem_fp.name}")
    except Exception as e:
        tlog(f"WARNING: could not clamp extreme DEM values in {dem_fp}: {e}")


@timed("Build Trees.tif (urbanscape logic)")
def build_trees_raster_urbanscape(
    buildings_fp: Path,
    tree_meta_fp: Path,
    tree_eth_fp: Path,
    esa_raw_fp: Path,
    out_tree_fp: Path,
):
    """Build Trees.tif using configured urbanscape tree sources."""
    required = [buildings_fp, tree_meta_fp, esa_raw_fp]
    if URBANSCAPE_USE_TREE_ETH:
        required.append(tree_eth_fp)
    if not all(fp.exists() for fp in required):
        raise FileNotFoundError("Missing required rasters to build Trees.tif with urbanscape logic")

    with rasterio.open(buildings_fp) as bsrc, \
         rasterio.open(tree_meta_fp) as msrc, \
         rasterio.open(esa_raw_fp) as lsrc:
        bld = bsrc.read(1).astype(np.float32, copy=False)
        tree_meta = msrc.read(1).astype(np.float32, copy=False)
        esa_raw = lsrc.read(1)
        profile = bsrc.profile.copy()
    if URBANSCAPE_USE_TREE_ETH:
        with rasterio.open(tree_eth_fp) as esrc:
            tree_eth = esrc.read(1).astype(np.float32, copy=False)
    else:
        tree_eth = np.zeros_like(tree_meta, dtype=np.float32)

    water_mask = np.isin(esa_raw, URBANSCAPE_ESA_WATER_CLASSES)
    tree_meta_bin = tree_meta > float(URBANSCAPE_MIN_TREE_HGT_META)
    tree_eth_bin = tree_eth > float(URBANSCAPE_MIN_TREE_HGT_ETH)
    tree_mask = (bld <= 0) & (~water_mask) & tree_meta_bin
    if URBANSCAPE_USE_TREE_ETH:
        tree_mask = tree_mask | (
            (bld <= 0)
            & (~water_mask)
            & (esa_raw == 10)
            & (~tree_meta_bin)
            & tree_eth_bin
        )

    cdsm = np.where(tree_mask, tree_meta, 0.0).astype(np.float32, copy=False)
    if URBANSCAPE_USE_TREE_ETH:
        fill_mask = (cdsm == 0.0) & tree_mask
        cdsm = np.where(fill_mask, tree_eth, cdsm)
    overlap_bt = (bld > 0.0) & (cdsm > 0.0)
    if np.any(overlap_bt):
        cdsm = np.where(overlap_bt, 0.0, cdsm)
    cdsm = np.where(cdsm <= 116.0, cdsm, 0.0)
    cdsm = np.where(np.isfinite(cdsm) & (cdsm > 0), cdsm, 0.0).astype(np.float32, copy=False)

    profile.update(dtype="float32", nodata=0.0, compress="lzw")
    with rasterio.open(out_tree_fp, "w", **profile) as dst:
        dst.write(cdsm, 1)

@timed("Apply raster logic")
def apply_raster_logic(building_fp, tree_fp, landuse_fp, water_fp, vegetation_fp, dem_fp, dem_plus_building_fp, urban_arr=None):
    """Apply layer precedence and compute the Building DSM.

    - Trees are zeroed wherever buildings exist (canopies cannot overlap roofs).
    - Landuse classes are aligned with urbanscape/produce_final_rasters:
      1=urban/impervious, 2=vegetation, 3=open water, 4=bare (incl. riverbank).
      Urban can come from rasterized OSM impervious∪buildings (urban_arr).
      Water class semantics (if present):
      1=open water, 2=riverbank→bare, 3=harbour→urban.
    - Building DSM is computed as DEM + building heights (meter units).
    """
    # Ensure Buildings.tif has no negative values before any downstream use
    clamp_negative_buildings(Path(building_fp))

    with rasterio.open(building_fp) as b, \
         rasterio.open(tree_fp, "r+") as t, \
         rasterio.open(landuse_fp, "r+") as l, \
         rasterio.open(water_fp) as w, \
         rasterio.open(vegetation_fp) as v, \
         rasterio.open(dem_fp) as d:

        b_arr, t_arr, l_arr = b.read(1), t.read(1), l.read(1)
        w_arr_raw, v_arr = w.read(1), v.read(1)
        # Safety: enforce non-negative building heights in-memory
        b_arr = np.where(b_arr < 0, 0, b_arr)
        b_mask = b_arr > 0
        if urban_arr is None:
            # no urban override available
            u_arr = np.zeros_like(l_arr, dtype=np.uint8)
        else:
            u_arr = urban_arr.astype(l_arr.dtype)
        dem_arr = d.read(1).astype(np.float32, copy=False)
        dem_arr[~np.isfinite(dem_arr)] = 0.0
        dem_arr[dem_arr < 0.0] = 0.0

        # Trees: zero over buildings
        t_arr[b_mask] = 0

        # Landuse stacking aligned with urbanscape:
        # base = ESA reclassification, then urban -> vegetation -> water classes,
        # while preserving building priority as urban (class 1).
        l_arr[u_arr > 0] = 1
        veg_mask = (v_arr > 0) & (~b_mask)
        l_arr[veg_mask] = 2

        # WATER_CLASS (if available): 1=open water, 2=riverbank/bare, 3=harbour/impervious.
        # Backward-compatible fallback: any positive non-classified pixel -> open water.
        w_arr = w_arr_raw.astype(np.uint8, copy=False)
        riverbank_mask = (w_arr == 2) & (~b_mask)
        harbour_mask = (w_arr == 3) & (~b_mask)
        open_water_mask = (((w_arr == 1) | ((w_arr > 0) & (~np.isin(w_arr, [2, 3])))) & (~b_mask))
        l_arr[open_water_mask] = 3
        l_arr[riverbank_mask] = 4
        l_arr[harbour_mask] = 1

        # Buildings remain urban in final map.
        l_arr[b_mask] = 1


        t.write(t_arr, 1)
        l.write(l_arr, 1)

        dem_plus = dem_arr.astype("float32") + b_arr.astype("float32")
        prof = d.profile
        prof.update(dtype="float32", compress="lzw", nodata=None)
        with rasterio.open(dem_plus_building_fp, "w", **prof) as dst:
            dst.write(dem_plus, 1)


@timed("Apply landuse logic")
def apply_landuse_logic_only(building_fp, landuse_fp, water_fp, vegetation_fp, urban_arr=None):
    """Apply only landuse stacking logic (ESA + OSM vectors + buildings)."""
    clamp_negative_buildings(Path(building_fp))

    with rasterio.open(building_fp) as b, \
         rasterio.open(landuse_fp, "r+") as l, \
         rasterio.open(water_fp) as w, \
         rasterio.open(vegetation_fp) as v:

        b_arr = b.read(1)
        l_arr = l.read(1)
        w_arr_raw = w.read(1)
        v_arr = v.read(1)

        b_arr = np.where(b_arr < 0, 0, b_arr)
        b_mask = b_arr > 0

        if urban_arr is None:
            u_arr = np.zeros_like(l_arr, dtype=np.uint8)
        else:
            u_arr = urban_arr.astype(l_arr.dtype, copy=False)

        # ESA base, then urban -> vegetation -> water classes; buildings stay urban.
        l_arr[u_arr > 0] = 1
        veg_mask = (v_arr > 0) & (~b_mask)
        l_arr[veg_mask] = 2

        w_arr = w_arr_raw.astype(np.uint8, copy=False)
        riverbank_mask = (w_arr == 2) & (~b_mask)
        harbour_mask = (w_arr == 3) & (~b_mask)
        open_water_mask = (((w_arr == 1) | ((w_arr > 0) & (~np.isin(w_arr, [2, 3])))) & (~b_mask))
        l_arr[open_water_mask] = 3
        l_arr[riverbank_mask] = 4
        l_arr[harbour_mask] = 1
        l_arr[b_mask] = 1

        l.write(l_arr, 1)

def check_raster_alignment(paths):
    """Ensure a group of rasters share CRS, resolution, bounds and shape.

    Raises a ValueError if any mismatch is detected to avoid mixing misaligned
    layers in downstream processing.

    Parameters
    - paths: iterable of Path objects to GeoTIFF rasters to check
    """
    from rasterio.errors import RasterioIOError
    refs = []
    for p in paths:
        try:
            with rasterio.open(p) as src:
                refs.append({
                    "name": p.name,
                    "crs": src.crs.to_string(),
                    "res": src.res,
                    "bounds": tuple(map(lambda v: round(v, 6), (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top))),
                    "shape": (src.height, src.width),
                })
        except RasterioIOError:
            fail(f"Cannot open raster: {p}")
    ref0 = refs[0]
    for r in refs[1:]:
        for k in ("crs", "res", "bounds", "shape"):
            if r[k] != ref0[k]:
                raise ValueError(
                    f"Mismatch in '{k}' between {ref0['name']} and {r['name']}:\n"
                    f"  {ref0['name']} → {ref0[k]}\n  {r['name']} → {r[k]}"
                )

def final_report_table(paths):
    """Print a compact table with basic metadata for final rasters.

    Columns include EPSG code, width/height, pixel size and bounds.
    Non-existent or non-TIFF paths are ignored.
    """
    rows = []
    for p in paths:
        try:
            if not p.exists() or p.suffix.lower() != ".tif":
                continue
            with rasterio.open(p) as src:
                rows.append({
                    "name": p.name,
                    "epsg": src.crs.to_epsg() if src.crs else None,
                    "w": src.width, "h": src.height, "rx": src.res[0], "ry": src.res[1],
                    "minx": round(src.bounds.left, 3), "miny": round(src.bounds.bottom, 3),
                    "maxx": round(src.bounds.right, 3), "maxy": round(src.bounds.top, 3),
                })
        except Exception:
            continue
    print(pd.DataFrame(rows).to_string(index=False))

@timed("ERA5 hourly → NetCDF")
def _rescale_wind_fields(ds, z0_city, z0_ref):
    """Rescale 10 m winds from reference roughness to city roughness."""
    for comp in ("U10M", "V10M"):
        if comp in ds.data_vars:
            original_name = f"{comp}_ORIGINAL"
            ds[original_name] = ds[comp].copy(deep=True)
            ds[original_name].attrs.update({
                "units": "m s-1",
                "long_name": "Original 10 m wind component before city roughness scaling",
            })
    original_z0_valid = z0_ref is not None and np.isfinite(z0_ref) and z0_ref > 0
    if original_z0_valid:
        ds.attrs["z0_original_m"] = float(z0_ref)
    ds.attrs["wind_z0_scaling_applied"] = 0
    ds.attrs["wind_z0_scale"] = 1.0
    ds.attrs["wind_original_components"] = "U10M_ORIGINAL,V10M_ORIGINAL"
    ds.attrs["wind_city_corrected_components"] = "U10M,V10M"
    if z0_city is None or not np.isfinite(z0_city) or z0_city <= 0:
        return
    z0_ref = float(z0_ref) if z0_ref and np.isfinite(z0_ref) and z0_ref > 0 else 0.03
    try:
        scale = math.log(10.0 / z0_city) / math.log(10.0 / z0_ref)
    except (ValueError, ZeroDivisionError):
        return
    ds.attrs.update({
        "z0_city_m": float(z0_city),
        "wind_z0_reference_m": float(z0_ref),
        "wind_z0_scale": float(scale),
        "wind_z0_scaling_applied": 1,
    })
    tlog(f"Applying wind rescale with z0_city={z0_city:.3f} m, z0_ref={z0_ref:.3f} m, scale={scale:.3f}")
    for comp in ("U10M", "V10M"):
        if comp in ds.data_vars:
            ds[comp] = ds[comp] * scale
            ds[comp].attrs.update({"applied_z0_city": float(z0_city), "applied_z0_ref": float(z0_ref), "applied_z0_scale": float(scale)})

def _first_var(ds, names):
    """Return first DataArray in dataset among provided names."""
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    return None

@timed("Meteo download (raw)")
def download_meteo_raw(bbox_osm, year_start, year_end, data_dir, in_italy, *, raw_nc):
    raw_path = Path(raw_nc)
    data_dir = Path(data_dir)
    ensure_dir(data_dir)
    ensure_dir(raw_path.parent)

    if raw_path.exists():
        tlog(f"[Meteo] Raw meteo already present → {raw_path}")
        return raw_path

    min_lat, min_lon, max_lat, max_lon = bbox_osm

    if in_italy:
        import ddsapi
        client = ddsapi.Client()
        hourly_nc = data_dir / "era5_hourly.tmp.nc"
        const_nc = data_dir / "era5_const.tmp.nc"
        raw_tmp = data_dir / (raw_path.name + ".tmp")
        area = {"north": max_lat, "south": min_lat, "east": max_lon, "west": min_lon}

        tlog("[Meteo] Downloading DDS hourly")
        client.retrieve(
            "era5-downscaled-over-italy", "hourly",
            {
                "area": area,
                "vertical": [0.005],
                "time": {
                    "hour": [f"{h:02}" for h in range(24)],
                    "year": [str(y) for y in range(year_start, year_end + 1)],
                    "month": [str(m) for m in range(1, 13)],
                    "day": [str(d) for d in range(1, 32)],
                },
                "variable": [
                    "grid_northward_wind",
                    "air_pressure_at_sea_level",
                    "surface_net_downward_shortwave_flux",
                    "surface_net_downward_longwave_flux",
                    "air_temperature",
                    "grid_eastward_wind",
                    "specific_humidity",
                ],
                "format": "netcdf",
            },
            str(hourly_nc),
        )

        tlog("[Meteo] Downloading DDS const")
        client.retrieve(
            "era5-downscaled-over-italy", "const",
            {"area": area, "variable": ["surface_altitude"], "format": "netcdf"},
            str(const_nc),
        )

        with xr.open_dataset(hourly_nc, use_cftime=True) as ds_h, xr.open_dataset(const_nc, use_cftime=True) as ds_c:
            ds_raw = ds_h.drop_vars("valid_time") if "valid_time" in ds_h.variables else ds_h
            hsurf = ds_c["HSURF"].squeeze()
            if "time" in hsurf.dims:
                hsurf = hsurf.isel(time=0, drop=True)
            ds_raw = ds_raw.assign(HSURF=hsurf)
            tlog("[Meteo] Saving raw DDS NetCDF")
            ds_raw.to_netcdf(str(raw_tmp), format="NETCDF4", engine="netcdf4")
        os.replace(raw_tmp, raw_path)
        return raw_path

    try:
        import ee
    except Exception as e:
        raise RuntimeError(f"earthengine-api (ee) is required for ERA5 extraction: {e}")

    raw_tmp = data_dir / (raw_path.name + ".tmp")
    lat = (min_lat + max_lat) / 2.0
    lon = (min_lon + max_lon) / 2.0
    point = ee.Geometry.Point([lon, lat])

    bands = [
        "temperature_2m",
        "dewpoint_temperature_2m",
        "surface_pressure",
        "u_component_of_wind_10m",
        "v_component_of_wind_10m",
        "surface_solar_radiation_downwards",
        "surface_thermal_radiation_downwards",
        "geopotential",
    ]
    rename_map = {
        "temperature_2m": "t2m",
        "dewpoint_temperature_2m": "d2m",
        "surface_pressure": "sp",
        "u_component_of_wind_10m": "u10",
        "v_component_of_wind_10m": "v10",
        "surface_solar_radiation_downwards": "ssrd",
        "surface_thermal_radiation_downwards": "strd",
        "geopotential": "z",
    }

    try:
        avail = ee.ImageCollection("ECMWF/ERA5/HOURLY").first().bandNames().getInfo()
    except Exception:
        avail = None
    extra_candidates = {
        "forecast_surface_roughness": "z0",
        "surface_roughness": "z0",
        "roughness_length": "z0",
        "z0": "z0",
    }
    if isinstance(avail, list):
        for bname, short in extra_candidates.items():
            if bname in avail and bname not in bands:
                bands.append(bname)
                rename_map[bname] = short

    frames = []
    now_utc = pd.Timestamp.now(tz="UTC")
    curr_year, curr_month = int(now_utc.year), int(now_utc.month)
    stop_future = False

    for year in range(year_start, year_end + 1):
        for month in range(1, 13):
            if (year > curr_year) or (year == curr_year and month >= curr_month):
                tlog(f"Reached current month ({year}-{month:02d}); stopping ERA5 download at previous complete month.")
                stop_future = True
                break

            start_ee = ee.Date.fromYMD(year, month, 1)
            end_ee = start_ee.advance(1, "month")
            label = f"{year}-{month:02d}"

            tlog(f"Downloading ERA5 hourly {label} for point ({lat:.4f}, {lon:.4f}) via Earth Engine")
            col = (
                ee.ImageCollection("ECMWF/ERA5/HOURLY")
                .filterDate(start_ee, end_ee)
                .filterBounds(point)
                .select(bands)
            )

            tries, delay = 3, 10
            last_err = None
            for attempt in range(tries):
                try:
                    tbl = col.getRegion(point, 1000).getInfo()
                    break
                except Exception as e:
                    last_err = e
                    tlog(f"[{label}] getRegion attempt {attempt + 1}/{tries} failed: {e}")
                    time.sleep(delay)
            else:
                raise RuntimeError(f"Download failed for {label}") from last_err

            if not tbl or len(tbl) < 2:
                tlog(f"No ERA5 data for {label} at the requested point")
                continue

            df_month = pd.DataFrame(tbl[1:], columns=tbl[0])
            df_month = df_month.dropna(subset=["time"]).copy()
            keep_cols = ["time", "longitude", "latitude"] + bands
            df_month = df_month[[c for c in keep_cols if c in df_month.columns]]
            frames.append(df_month)

        if stop_future:
            break

    if not frames:
        fail("ERA5 point extraction produced no data")

    df_all = pd.concat(frames, ignore_index=True)
    df_all["time"] = pd.to_datetime(df_all["time"], unit="ms", utc=True)
    df_all = df_all.sort_values("time").reset_index(drop=True)
    df_all["time"] = df_all["time"].dt.tz_convert("UTC").dt.tz_localize(None)

    numeric_cols = ["longitude", "latitude"] + bands
    for col in numeric_cols:
        if col in df_all.columns:
            df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

    df_all = df_all.dropna(subset=[col for col in numeric_cols if col in df_all.columns])
    if df_all.empty:
        fail("ERA5 point dataframe empty after cleaning")

    df_all = df_all.rename(columns=rename_map)
    df_all = df_all.drop_duplicates(subset="time")

    times = pd.DatetimeIndex(df_all["time"])
    lat_val = float(df_all["latitude"].mean())
    lon_val = float(df_all["longitude"].mean())

    data_vars = {}
    for var in rename_map.values():
        if var in df_all.columns:
            data = df_all[var].to_numpy(dtype=float).reshape(-1, 1, 1)
            data_vars[var] = xr.DataArray(
                data,
                coords={"time": times, "lat": [lat_val], "lon": [lon_val]},
                dims=("time", "lat", "lon"),
            )

    ds = xr.Dataset(data_vars)
    tlog("[Meteo] Saving raw ERA5 NetCDF")
    ds.to_netcdf(str(raw_tmp), format="NETCDF4", engine="netcdf4")
    os.replace(raw_tmp, raw_path)
    return raw_path


@timed("Meteo processing")
def process_meteo_dataset(raw_nc, out_nc, *, z0_city=None):
    raw_path = Path(raw_nc)
    out_path = Path(out_nc)
    ensure_dir(out_path.parent)

    if out_path.exists():
        tlog(f"[Meteo] Processed meteo already present → {out_path}")
        return out_path

    if not raw_path.exists():
        fail(f"[Meteo] Raw meteo missing: {raw_path}")

    ds = xr.open_dataset(raw_path)

    if "valid_time" in ds.variables:
        ds = ds.drop_vars("valid_time")

    ren_dims = {k: v for k, v in DIMS_MAP.items() if k in ds.dims or k in ds.coords}
    if ren_dims:
        ds = ds.rename(ren_dims)

    # Compute RH2M robustly for both ERA5 (GEE) and DDS
    # Prefer computation from specific humidity + pressure; fallback to dew point
    if "RH2M" not in ds.data_vars:
        Tvar = _first_var(ds, ["air_temperature", "T_2M", "t2m"])
        Qvar = _first_var(ds, ["specific_humidity", "QV_2M", "q"])
        Pvar = _first_var(ds, ["air_pressure_at_sea_level", "PMSL", "sp", "surface_pressure"])
        rh_computed = False
        # Method 1: from specific humidity and pressure
        if Tvar is not None and Qvar is not None and Pvar is not None:
            T = Tvar  # Kelvin
            q = Qvar
            p = Pvar
            e = q * p / (0.622 + 0.378 * q)
            es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
            ds["RH2M"] = (e / es * 100.0).clip(min=0, max=100)
            rh_computed = True
        # Method 2: from dew point temperature
        if not rh_computed:
            Tdvar = _first_var(ds, [
                "dewpoint_temperature_2m", "d2m", "dewpoint_temperature", "TD_2M", "td2m"
            ])
            if Tvar is not None and Tdvar is not None:
                T = Tvar  # Kelvin
                Td = Tdvar  # Kelvin
                es_T = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
                es_Td = 611.2 * np.exp(17.67 * (Td - 273.15) / (Td - 29.65))
                ds["RH2M"] = ((es_Td / es_T) * 100.0).clip(min=0, max=100)
                rh_computed = True
        # Method 3: if a relative humidity variable exists, map it
        if not rh_computed:
            RhRaw = _first_var(ds, ["relative_humidity", "rh", "RH"])
            if RhRaw is not None:
                ds["RH2M"] = RhRaw.clip(min=0, max=100)
                rh_computed = True

    if "ssrd" in ds.data_vars:
        ds["ssrd"] = ds["ssrd"] / 3600.0
        ds["ssrd"].attrs.update({"units": "W m-2"})
    if "strd" in ds.data_vars:
        ds["strd"] = ds["strd"] / 3600.0
        ds["strd"].attrs.update({"units": "W m-2"})

    if "z" in ds.data_vars:
        hsurf = ds["z"] / G0
        if "time" in hsurf.dims:
            hsurf = hsurf.isel(time=0, drop=True)
        hsurf.attrs.update({"long_name": "surface altitude", "units": "m"})
        ds["surface_altitude"] = hsurf

    for drop_var in ("d2m", "z"):
        if drop_var in ds.data_vars:
            ds = ds.drop_vars(drop_var)

    ren_vars = {k: v for k, v in VAR_MAP.items() if k in ds.data_vars}
    # Avoid renaming conflicts if RH2M has been computed above
    if "RH2M" in ds.data_vars and "relative_humidity" in ren_vars:
        ren_vars.pop("relative_humidity", None)
    if ren_vars:
        ds = ds.rename(ren_vars)

    # Keep a pre-z0 wind-speed reference for UHI normalization
    uhi_wind_ref = None
    if "U10M" in ds.data_vars:
        if "V10M" in ds.data_vars:
            uhi_wind_ref = xr.apply_ufunc(
                np.hypot,
                ds["U10M"].astype(float),
                ds["V10M"].astype(float),
                dask="allowed",
            )
        else:
            uhi_wind_ref = np.abs(ds["U10M"].astype(float))

    z0_ref = None
    if "Z0" in ds.data_vars:
        try:
            z0_ref = float(ds["Z0"].mean().values)
        except Exception:
            z0_ref = None
        if z0_city is not None and np.isfinite(z0_city) and z0_city > 0:
            ds["Z0_CITY"] = xr.full_like(ds["Z0"], float(z0_city), dtype=np.float32)
            ds["Z0_CITY"].attrs.update({
                "units": "m",
                "long_name": "City aerodynamic roughness length used to rescale 10 m wind",
            })
    _rescale_wind_fields(ds, z0_city, z0_ref)

    # Ensure both longwave aliases (LWDOWN and LDOWN) are available for SOLWEIG.
    if "LWDOWN" in ds.data_vars and "LDOWN" not in ds.data_vars:
        ds["LDOWN"] = ds["LWDOWN"].copy(deep=True)
    elif "LDOWN" in ds.data_vars and "LWDOWN" not in ds.data_vars:
        ds["LWDOWN"] = ds["LDOWN"].copy(deep=True)

    wanted = [v for v in WANTED_VARS if v in ds.data_vars]
    ds = ds[wanted]
    ds = add_uhi_indicator(ds, wind_speed_ts=uhi_wind_ref)

    if "time" in ds.coords:
        ds["time"].encoding.update(units="hours since 1900-01-01 00:00:00", calendar="gregorian")

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    ds.to_netcdf(str(tmp), format="NETCDF4", engine="netcdf4")
    ds.close()
    os.replace(tmp, out_path)
    tlog(f"[Meteo] Saved processed meteo → {out_path}")
    return out_path


@timed("ERA5 hourly → NetCDF")
def download_and_embed_era5(out_nc, bbox_osm, year_start, year_end, data_dir, in_italy, z0_city=None, raw_nc=None):
    out_path = Path(out_nc)
    raw_path = Path(raw_nc) if raw_nc else out_path.with_name(out_path.stem + "_raw" + out_path.suffix)
    raw_file = download_meteo_raw(bbox_osm, year_start, year_end, data_dir, in_italy, raw_nc=raw_path)
    return process_meteo_dataset(raw_file, out_path, z0_city=z0_city)



def run_buildings_trees_only(
    paths: Paths,
    b: BBoxes,
    resolution_m: float,
    building_sources=None,
    building_height_sources=None,
    include_landuse: bool = False,
    skip_existing_final: bool = False,
):
    """Build Buildings/Trees and, optionally, Landuse.tif for the target domain."""
    if include_landuse:
        tlog("Mode: buildings_trees_landuse (Buildings.tif, Trees.tif, Landuse.tif)")
    else:
        tlog("Mode: buildings_trees (only Buildings.tif and Trees.tif)")
    source_order = _parse_building_sources(building_sources)
    height_order = _parse_building_height_sources(building_height_sources)
    tlog(f"[buildings] Source order: {', '.join(source_order)}")
    tlog(f"[buildings] Height order: {', '.join(height_order)}")

    bld_exists = paths.bld_ras.exists() and paths.bld_ras.stat().st_size > 0
    tree_exists = paths.tree_ras.exists() and paths.tree_ras.stat().st_size > 0
    landuse_exists = paths.landuse_ras.exists() and paths.landuse_ras.stat().st_size > 0
    need_buildings = not (skip_existing_final and bld_exists)
    need_trees = not (skip_existing_final and tree_exists)
    need_landuse = include_landuse and not (skip_existing_final and landuse_exists)

    if skip_existing_final:
        if not need_buildings:
            tlog("Skipping Buildings.tif regeneration (existing final output).")
        if not need_trees:
            tlog("Skipping Trees.tif regeneration (existing final output).")
        if include_landuse and not need_landuse:
            tlog("Skipping Landuse.tif regeneration (existing final output).")

    if not (need_buildings or need_trees or need_landuse):
        outputs = [paths.bld_ras, paths.tree_ras]
        if include_landuse:
            outputs.append(paths.landuse_ras)
        check_raster_alignment(outputs)
        final_report_table(outputs)
        if include_landuse:
            tlog("Completed successfully (buildings_trees_landuse mode, all outputs reused).")
        else:
            tlog("Completed successfully (buildings_trees mode, all outputs reused).")
        return

    if need_buildings or need_landuse:
        gdf_bld = _load_cached_gdf(paths.bld_fp, "Buildings (combined)")
        if gdf_bld is None or gdf_bld.empty:
            built = False
            try:
                built = build_buildings_from_all_sources(
                    paths=paths,
                    bbox4326=b.bbox4326,
                    footprint_sources=source_order,
                    height_sources=height_order,
                    allow_overlaps=False,
                )
            except Exception as e:
                tlog(f"[buildings] dedicated pipeline failed ({e}); falling back to OSM+multi-source vectors")

            if not built:
                build_vectors_from_osm_gba(
                    paths,
                    b.bbox4326,
                    building_sources=source_order,
                    building_height_sources=height_order,
                    allow_building_overlap=False,
                )

    if need_landuse:
        vector_outputs = [paths.veg_fp, paths.wat_fp, paths.imprv_fp, paths.bld_fp]
        if all(fp.exists() and fp.stat().st_size > 0 for fp in vector_outputs):
            tlog("OSM vectors for landuse already exist; skipping fetch.")
        else:
            tlog("Fetching OSM vectors for landuse mode (missing outputs)...")
            build_vectors_from_osm_gba(
                paths,
                b.bbox4326,
                building_sources=source_order,
                building_height_sources=height_order,
                allow_building_overlap=False,
            )

    need_esa = need_trees or need_landuse
    need_tree_dsm = need_trees
    if need_esa:
        download_worldcover(paths.esa_tif, b.bbox4326)
    if need_tree_dsm:
        download_tree_dsm(paths.data_dir, b.bbox4326)

    grid = compute_reference_grid(b.bbox_utm_solweig, resolution_m)

    if need_esa or need_tree_dsm:
        tlog("Resampling rasters for buildings/trees mode...")
    if need_esa:
        _resample_to_grid(paths.esa_tif, paths.esa_resampled_raw, b.crs_utm, grid.transform, grid.width, grid.height, Resampling.nearest)
    if need_tree_dsm:
        _resample_to_grid(paths.tree_meta_tif, paths.tree_meta_ras, b.crs_utm, grid.transform, grid.width, grid.height, Resampling.bilinear)
        if URBANSCAPE_USE_TREE_ETH:
            _resample_to_grid(paths.tree_eth_tif, paths.tree_eth_ras, b.crs_utm, grid.transform, grid.width, grid.height, Resampling.bilinear)

    if need_buildings:
        rasterize_vector_checked(paths.bld_fp, paths.bld_ras, "HEIGHT_ROOF", grid.transform, grid.width, grid.height, b.crs_utm, "buildings", dtype="float32")
        clamp_negative_buildings(paths.bld_ras)
    if need_trees:
        build_trees_raster_urbanscape(
            paths.bld_ras,
            paths.tree_meta_ras,
            paths.tree_eth_ras,
            paths.esa_resampled_raw,
            paths.tree_ras,
        )

    outputs = [paths.bld_ras, paths.tree_ras]

    if need_landuse:
        shutil.copy2(paths.esa_resampled_raw, paths.landuse_ras)
        reclassify_esa_worldcover_inplace(paths.landuse_ras)
        rasterize_vector_checked(paths.veg_fp, paths.veg_ras, 1, grid.transform, grid.width, grid.height, b.crs_utm, "vegetation")
        ensure_osm_water_classes(paths.wat_fp)
        rasterize_vector_checked(paths.wat_fp, paths.wat_ras, "WATER_CLASS", grid.transform, grid.width, grid.height, b.crs_utm, "water")

        bld_gdf = _read_vector_or_warn(paths.bld_fp, "buildings")
        imprv_gdf = _read_vector_or_warn(paths.imprv_fp, "impervious")
        urban_arr = None
        try:
            frames = []
            if imprv_gdf is not None and not imprv_gdf.empty:
                frames.append(imprv_gdf[["geometry"]])
            if bld_gdf is not None and not bld_gdf.empty:
                frames.append(bld_gdf[["geometry"]])
            if frames:
                urban_gdf = gpd.GeoDataFrame(
                    pd.concat(frames, ignore_index=True),
                    crs=imprv_gdf.crs if imprv_gdf is not None else bld_gdf.crs,
                )
                if urban_gdf.crs.to_string() != b.crs_utm:
                    urban_gdf = urban_gdf.to_crs(b.crs_utm)
                urban_arr = rasterize_polygons_to_array(
                    urban_gdf,
                    grid.transform,
                    grid.width,
                    grid.height,
                    b.crs_utm,
                    value=1,
                    dtype="uint8",
                )
        except Exception as e:
            tlog(f"WARNING: could not build in-memory urban mask for landuse: {e}")

        apply_landuse_logic_only(
            paths.bld_ras,
            paths.landuse_ras,
            paths.wat_ras,
            paths.veg_ras,
            urban_arr=urban_arr,
        )
    if include_landuse:
        outputs.append(paths.landuse_ras)

    check_raster_alignment(outputs)
    final_report_table(outputs)
    if include_landuse:
        tlog("Completed successfully (buildings_trees_landuse mode).")
    else:
        tlog("Completed successfully (buildings_trees mode).")


def main():
    print("Developed by Andrea Zonato")
    print("Summary: prepares SOLWEIG input rasters and meteorological forcing from open datasets.")

    ap = argparse.ArgumentParser(description="Build all static/forcing inputs for the SOLWEIG GPU pipeline.")
    ap.add_argument("--lat", type=float, default=DEFAULT_LAT)
    ap.add_argument("--lon", type=float, default=DEFAULT_LON)
    ap.add_argument(
        "--bbox-swne",
        type=str,
        default=None,
        help=(
            "Alternative domain input as min_lon,min_lat,max_lon,max_lat "
            "(SW then NE corner). When set, --lat/--lon/--km-buffer are ignored for bbox creation."
        ),
    )
    ap.add_argument(
        "--bbox-expand-km",
        type=float,
        default=2.0,
        help="When using --bbox-swne, expand this many km for downloads/calculations, then clip back to original bbox.",
    )
    ap.add_argument("--city", type=str, default=None, help="Optional city name; if provided, skip reverse-geocoded name")
    ap.add_argument("--km-buffer", type=float, default=DEFAULT_KM_BUFFER, help="Half-size of initial bbox in km")
    ap.add_argument("--km-reduced-lat", type=float, default=DEFAULT_KM_REDUCED_LAT, help="Shrink (N/S) from bbox for SOLWEIG in km")
    ap.add_argument("--km-reduced-lon", type=float, default=DEFAULT_KM_REDUCED_LON, help="Shrink (E/W) from bbox for SOLWEIG in km")
    ap.add_argument("--year-start", type=int, default=DEFAULT_YEAR_START, help="Start year for meteorology (inclusive)")
    ap.add_argument("--year-end", type=int, default=DEFAULT_YEAR_END, help="End year for meteorology (inclusive)")
    ap.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Meteorological start date (YYYY-MM-DD); defaults to YEAR_START-01-01.",
    )
    ap.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Meteorological end date (YYYY-MM-DD); defaults to YEAR_END-12-31.",
    )
    ap.add_argument(
        "--met-source",
        choices=["wrf", "icon", "cosmo", "era5", "era5-land"],
        default="era5-land",
        help=(
            "Meteorological forcing source. ERA5 and ERA5-Land are downloaded "
            "as one CDS cell; WRF, ICON and COSMO require --met-path."
        ),
    )
    ap.add_argument(
        "--met-path",
        type=str,
        default=None,
        help="Prepared NetCDF forcing for WRF, ICON or COSMO.",
    )
    ap.add_argument(
        "--overwrite-forcing",
        action="store_true",
        help="Replace an existing forcing file instead of reusing it.",
    )
    ap.add_argument("--base-folder", type=str, default=DEFAULT_BASE, help="Workspace base folder")
    ap.add_argument("--resolution", type=float, default=DEFAULT_RES_M, help="Reference grid resolution (meters)")
    ap.add_argument(
        "--skip-existing-final",
        action="store_true",
        help="Do not regenerate final rasters if already present (Buildings/Trees/Landuse depending on mode).",
    )
    ap.add_argument(
        "--max-grid-cells",
        type=int,
        default=150_000_000,
        help="Safety threshold for target grid size (pixels). Prevents accidental OOM on huge domains.",
    )
    ap.add_argument(
        "--allow-large-grid",
        action="store_true",
        help="Bypass grid-size safety check (use with caution on large domains).",
    )
    ap.add_argument(
        "--building-max-workers",
        type=int,
        default=MAX_BUILDING_DOWNLOAD_PROCESSES,
        help="Max parallel workers for building-source downloads.",
    )
    ap.add_argument(
        "--building-footprint-sources",
        type=str,
        default=None,
        help="Comma-separated footprint sources (default MSFT,OVERTURE,GBA,OBM,OSM; EUBUCCO also supported).",
    )
    ap.add_argument(
        "--building-height-sources",
        type=str,
        default=None,
        help="Comma-separated height sources (GOOGLE2.5D,GBA,GHS_OBAT,OBM).",
    )
    ap.add_argument(
        "--products",
        type=str,
        choices=["all", "buildings_trees", "buildings_trees_landuse"],
        default="all",
        help=(
            "Output selection: "
            "'all' (full pipeline), "
            "'buildings_trees' (only Buildings.tif and Trees.tif), or "
            "'buildings_trees_landuse' (Buildings.tif, Trees.tif, Landuse.tif)."
        ),
    )
    args = ap.parse_args()

    if args.resolution <= 0:
        fail(f"--resolution must be > 0, got {args.resolution}")
    if args.max_grid_cells < 0:
        fail(f"--max-grid-cells must be >= 0, got {args.max_grid_cells}")
    if args.building_max_workers < 1:
        fail(f"--building-max-workers must be >= 1, got {args.building_max_workers}")
    start_date = args.start_date or f"{args.year_start:04d}-01-01"
    end_date = args.end_date or f"{args.year_end:04d}-12-31"
    try:
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
    except Exception as exc:
        fail(f"Invalid forcing date: {exc}")
    if end_ts < start_ts:
        fail(f"--end-date ({end_date}) precedes --start-date ({start_date})")
    if args.met_source in {"wrf", "icon", "cosmo"} and not args.met_path:
        fail(f"--met-path is required with --met-source {args.met_source}")

    globals()["MAX_BUILDING_DOWNLOAD_PROCESSES"] = int(args.building_max_workers)
    footprint_sources = _parse_building_sources(args.building_footprint_sources)
    height_sources = _parse_building_height_sources(args.building_height_sources)

    base = Path(args.base_folder)
    ensure_dir(base)

    bbox_original = None
    if args.bbox_swne:
        try:
            bbox_original = parse_bbox_swne(args.bbox_swne)
        except ValueError as e:
            fail(str(e))
        if args.bbox_expand_km < 0:
            fail(f"--bbox-expand-km must be >= 0, got {args.bbox_expand_km}")
        rep_lon = 0.5 * (bbox_original[0] + bbox_original[2])
        rep_lat = 0.5 * (bbox_original[1] + bbox_original[3])
        tlog(f"Using explicit bbox mode: {bbox_original} (SW/NE)")
    else:
        rep_lat, rep_lon = args.lat, args.lon

    if args.city and args.city.strip():
        city = args.city.strip()
        tlog(f"Using provided city name: {city}")
        _, state, cc = reverse_geocode(rep_lat, rep_lon)
    else:
        tlog("Reverse geocoding location name...")
        city, state, cc = reverse_geocode(rep_lat, rep_lon)
        tlog(f"Location: {city}")

    paths = build_paths(base, city)
    ensure_dir(paths.data_dir); ensure_dir(paths.out_dir)
    # Keep downloaded OSM responses with this city's isolated data tree rather
    # than creating a mutable cache inside the source checkout.
    osmnx_cache = paths.data_dir / "osmnx_cache"
    ensure_dir(osmnx_cache)
    try:
        import osmnx as ox

        ox.settings.cache_folder = str(osmnx_cache)
        tlog(f"[config] OSMnx cache folder: {ox.settings.cache_folder}")
    except Exception as exc:
        tlog(f"WARNING: could not set OSMnx cache folder to {osmnx_cache}: {exc}")

    if args.products == "buildings_trees":
        keep_rasters = {paths.bld_ras.resolve(), paths.tree_ras.resolve()}
    elif args.products == "buildings_trees_landuse":
        keep_rasters = {
            paths.bld_ras.resolve(),
            paths.tree_ras.resolve(),
            paths.landuse_ras.resolve(),
            paths.veg_ras.resolve(),
            paths.wat_ras.resolve(),
        }
    else:
        keep_rasters = {paths.veg_ras.resolve(), paths.wat_ras.resolve(), paths.bld_ras.resolve()}
    for tif in paths.out_dir.glob("*.tif"):
        try:
            if tif.resolve() in keep_rasters and tif.stat().st_size > 0:
                continue
            tif.unlink()
        except Exception:
            pass

    tlog("Computing bounding boxes...")
    if bbox_original is not None:
        b = compute_bounding_boxes_from_bbox(
            bbox4326_original=bbox_original,
            bbox_expand_km=args.bbox_expand_km,
        )
        tlog(f"Original target bbox (final clip): {bbox_original}")
        tlog(f"Expanded working bbox (+{args.bbox_expand_km} km): {b.bbox4326}")
    else:
        b = compute_bounding_boxes(
            args.lat, args.lon, args.km_buffer, args.km_reduced_lat, args.km_reduced_lon
        )

    tlog(f"[config] building footprint sources: {', '.join(footprint_sources)}")
    tlog(f"[config] building height sources: {', '.join(height_sources)}")
    tlog(f"[config] building max workers: {MAX_BUILDING_DOWNLOAD_PROCESSES}")
    preflight_grid_guard(
        b.bbox_utm_solweig,
        args.resolution,
        max_grid_cells=int(args.max_grid_cells),
        allow_large_grid=bool(args.allow_large_grid),
    )

    tlog("Initializing Earth Engine...")
    safe_initialize_ee()

    if args.products in {"buildings_trees", "buildings_trees_landuse"}:
        run_buildings_trees_only(
            paths,
            b,
            args.resolution,
            building_sources=footprint_sources,
            building_height_sources=height_sources,
            include_landuse=(args.products == "buildings_trees_landuse"),
            skip_existing_final=bool(args.skip_existing_final),
        )
        return
    if args.skip_existing_final:
        tlog("Note: --skip-existing-final is currently applied only to 'buildings_trees*' modes.")

    vector_outputs = [paths.veg_fp, paths.wat_fp, paths.imprv_fp, paths.bld_fp]
    if all(fp.exists() and fp.stat().st_size > 0 for fp in vector_outputs):
        tlog("OSM/GBA vectors already exist; skipping fetch.")
    else:
        tlog("Fetching OSM/GBA vectors (missing outputs)...")
        build_vectors_from_osm_gba(
            paths,
            b.bbox4326,
            building_sources=footprint_sources,
            building_height_sources=height_sources,
            allow_building_overlap=False,
        )
    in_italy = (cc == "it") or (state in ITALY_REGIONS)
    tlog("Area is in Italy" if in_italy else "Area is not in Italy")

    download_worldcover(paths.esa_tif, b.bbox4326)
    download_tree_dsm(paths.data_dir, b.bbox4326)
    download_dem(paths.dem_tif, b.bbox_utm, b.crs_utm, b.bbox4326, in_italy)
    download_lcz(paths.lcz_tif, b.bbox4326)

    grid = compute_reference_grid(b.bbox_utm_solweig, args.resolution)

    tlog("Resampling rasters to unified grid...")
    _resample_to_grid(paths.esa_tif,  paths.esa_resampled_raw, b.crs_utm, grid.transform, grid.width, grid.height, Resampling.nearest)
    shutil.copy2(paths.esa_resampled_raw, paths.landuse_ras)
    reclassify_esa_worldcover_inplace(paths.landuse_ras)
    _resample_to_grid(paths.tree_meta_tif, paths.tree_meta_ras, b.crs_utm, grid.transform, grid.width, grid.height, Resampling.bilinear)
    if URBANSCAPE_USE_TREE_ETH:
        _resample_to_grid(paths.tree_eth_tif, paths.tree_eth_ras, b.crs_utm, grid.transform, grid.width, grid.height, Resampling.bilinear)
    _resample_to_grid(paths.dem_tif,  paths.dem_ras,     b.crs_utm, grid.transform, grid.width, grid.height, Resampling.bilinear)
    clamp_extreme_dem(paths.dem_ras)
    _resample_to_grid(paths.lcz_tif,  paths.lcz_ras,     b.crs_utm, grid.transform, grid.width, grid.height, Resampling.nearest)

    bld_gdf = _read_vector_or_warn(paths.bld_fp, "buildings")
    imprv_gdf = _read_vector_or_warn(paths.imprv_fp, "impervious")

    rasterize_vector_checked(paths.bld_fp, paths.bld_ras, "HEIGHT_ROOF", grid.transform, grid.width, grid.height, b.crs_utm, "buildings", dtype="float32")
    rasterize_vector_checked(paths.veg_fp, paths.veg_ras, 1, grid.transform, grid.width, grid.height, b.crs_utm, "vegetation")
    ensure_osm_water_classes(paths.wat_fp)
    rasterize_vector_checked(paths.wat_fp, paths.wat_ras, "WATER_CLASS", grid.transform, grid.width, grid.height, b.crs_utm, "water")
    # One-time clean-up: set negative building heights to nodata before DSM computation
    clamp_negative_buildings(paths.bld_ras)
    build_trees_raster_urbanscape(
        paths.bld_ras,
        paths.tree_meta_ras,
        paths.tree_eth_ras,
        paths.esa_resampled_raw,
        paths.tree_ras,
    )

    urban_arr = None
    try:
        frames = []
        if imprv_gdf is not None and not imprv_gdf.empty:
            frames.append(imprv_gdf[["geometry"]])
        if bld_gdf is not None and not bld_gdf.empty:
            frames.append(bld_gdf[["geometry"]])
        if frames:
            urban_gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=imprv_gdf.crs if imprv_gdf is not None else bld_gdf.crs)
            if urban_gdf.crs.to_string() != b.crs_utm:
                urban_gdf = urban_gdf.to_crs(b.crs_utm)
            urban_arr = rasterize_polygons_to_array(urban_gdf, grid.transform, grid.width, grid.height, b.crs_utm, value=1, dtype="uint8")
    except Exception as e:
        tlog(f"WARNING: could not build in-memory urban mask: {e}")

    apply_raster_logic(paths.bld_ras, paths.tree_ras, paths.landuse_ras, paths.wat_ras, paths.veg_ras, paths.dem_ras, paths.dsm_plus_ras, urban_arr=urban_arr)
    # Final guard: ensure Buildings.tif stays free of negative values after any earlier steps
    clamp_negative_buildings(paths.bld_ras)


    z0_city_est = estimate_domain_z0(paths.bld_ras, paths.tree_ras)

    source = args.met_source
    date_tag = f"{start_ts:%Y%m%d}_{end_ts:%Y%m%d}"
    met_out = paths.out_dir / f"{source}_{city}_{date_tag}.nc"
    if source in {"era5", "era5-land"}:
        tlog(
            f"Downloading {source} single-cell forcing from CDS for "
            f"{start_date}..{end_date}"
        )
        download_era_cds(
            met_out,
            source=normalize_era_source(source),
            lat=rep_lat,
            lon=rep_lon,
            start_date=start_date,
            end_date=end_date,
            z0_city=z0_city_est,
            overwrite=bool(args.overwrite_forcing),
        )
    else:
        source_path = Path(args.met_path).expanduser().resolve()
        if not source_path.is_file():
            fail(f"Meteorological forcing does not exist: {source_path}")
        if met_out.exists() and not args.overwrite_forcing:
            tlog(f"Forcing already present; reusing {met_out}")
        else:
            shutil.copy2(source_path, met_out)
            tlog(f"Copied {source.upper()} forcing -> {met_out}")

    z0_ref_value = 0.03
    try:
        if met_out.exists():
            with xr.open_dataset(met_out) as dsm:
                if "Z0" in dsm.variables:
                    z0_candidate = float(dsm["Z0"].mean().values)
                    if np.isfinite(z0_candidate) and z0_candidate > 0:
                        z0_ref_value = z0_candidate
                    else:
                        tlog("Z0 present but invalid; using default z0_ref = 0.03 m")
                else:
                    tlog("Z0 not found in meteo file; using default z0_ref = 0.03 m")
    except Exception as e:
        tlog(f"WARNING: could not read Z0 from meteo file; using default z0_ref. Error: {e}")

    try:
        compute_wind_coeff(paths, z0_ref=z0_ref_value)
    except Exception as e:
        tlog(f"WARNING: WindCoeff computation failed: {e}")

    # Verifica allineamento rasters
    tlog("Checking alignment...")

    to_check = [
        paths.landuse_ras,
        paths.tree_ras,
        paths.dem_ras,
        paths.dsm_plus_ras,
        paths.lcz_ras,
    ]
    if paths.wind_coeff_ras.exists():
        to_check.append(paths.wind_coeff_ras)

    dir_rasters = sorted(paths.out_dir.glob("WindCoeff_dir*.tif"))
    if not dir_rasters:
        tlog("⚠️ Nessun raster WindCoeff_dir*.tif trovato.")
    else:
        tlog(f"Trovati {len(dir_rasters)} raster direzionali WindCoeff_dir*.tif")
        to_check.extend(dir_rasters)

    check_raster_alignment(to_check)
    tlog("All rasters aligned (CRS, resolution, extents, dimensions).")

    final_outputs = [
        paths.landuse_ras,
        paths.tree_ras,
        paths.dem_ras,
        paths.dsm_plus_ras,
        paths.lcz_ras,
        paths.veg_ras,
        paths.wat_ras,
        paths.bld_ras,
        paths.wind_coeff_ras,
    ]
    final_outputs.extend(dir_rasters)

    final_report_table(final_outputs)

    tlog("Completed successfully.")

if __name__ == "__main__":
    main()
