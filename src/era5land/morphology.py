"""Street-scale morphological classes of the input attribution study (ADR 0019 §11-15).

Ported from the throwaway prototype (branch `prototype/morphology-classes`,
`prototype_morphology_features.py` and the classifier of its page); the thresholds come
from the tagged expectations file (`docs/research/issue23_attribution/expectations.yaml`,
`classes.thresholds`). Every non-roof pixel takes the first class of
`CLASS_ORDER` it matches; roofs are code 0. Computed on a city's whole grid, since the
facing buildings of a street or the walls of a courtyard may lie outside any patch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

PIXEL_M = 3.0  # native UTM grid (ADR 0010)
CLASS_ORDER = (
    "inland_water",
    "sea_open_water",
    "under_canopy",
    "courtyard",
    "canyon",
    "against_building",
    "urban_open_space",
    "open_field",
    "other",
)
NAMES = ("roof", *CLASS_ORDER)
WATER, URBAN = 3, 1  # landuse classes (src/evaluation/landuse_classes.py)
# Four axes, each searched both ways for the nearest building (the street's two sides).
_AXES = (((0, 1), (0, -1)), ((1, 0), (-1, 0)), ((1, 1), (-1, -1)), ((1, -1), (-1, 1)))


@dataclass(frozen=True)
class Classes:
    codes: np.ndarray  # uint8 [H, W], index into `names`
    deep_canyon: np.ndarray  # bool [H, W], the canyon's subclass at H/W >= deep_canyon_min_hw
    names: tuple = NAMES


def _first_hit(roof, height, dr, dc, max_steps):
    """Distance (pixel steps along the axis, diagonal steps √2) to the first building
    along (dr, dc), and its height; inf / 0 where none within `max_steps`."""
    h, w = roof.shape
    dist = np.full((h, w), np.inf, dtype=np.float32)
    hit_h = np.zeros((h, w), dtype=np.float32)
    step = np.hypot(dr, dc)
    for k in range(1, max_steps + 1):
        r0, c0 = k * dr, k * dc
        src = (slice(max(r0, 0), h + min(r0, 0)), slice(max(c0, 0), w + min(c0, 0)))
        dst = (slice(max(-r0, 0), h + min(-r0, 0)), slice(max(-c0, 0), w + min(-c0, 0)))
        shifted, shifted_h = np.zeros_like(roof), np.zeros_like(hit_h)
        shifted[dst], shifted_h[dst] = roof[src], height[src]
        new = shifted & np.isinf(dist)
        dist[new] = k * step
        hit_h[new] = shifted_h[new]
    return dist, hit_h


def street_geometry(roof, height, search_m):
    """The narrowest pair of facing buildings over the four axes: open width W (m) between
    the two walls and the mean height H of the two buildings; W = inf without a pair."""
    max_steps = int(round(search_m / PIXEL_M))
    best_w = np.full(roof.shape, np.inf, dtype=np.float32)
    best_h = np.zeros(roof.shape, dtype=np.float32)
    for a, b in _AXES:
        d1, h1 = _first_hit(roof, height, *a, max_steps)
        d2, h2 = _first_hit(roof, height, *b, max_steps)
        width = (d1 + d2 - 1) * PIXEL_M
        better = width < best_w
        best_w[better] = width[better]
        best_h[better] = 0.5 * (h1 + h2)[better]
    return best_w, best_h


def enclosed_area(roof):
    """Area (m²) of the open space each pixel belongs to when buildings enclose it (it does
    not touch the grid's edge); inf otherwise."""
    labels, n = ndimage.label(~roof)
    area = ndimage.sum_labels(np.ones_like(labels), labels, index=np.arange(n + 1))
    area = area * PIXEL_M * PIXEL_M
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    enclosed = np.ones(n + 1, dtype=bool)
    enclosed[edge] = False
    enclosed[0] = False
    return np.where(enclosed[labels], area[labels], np.inf)


def classify(building_height, trees, landuse, svf, thresholds: dict) -> Classes:
    """The class of every pixel. `building_height` (m, > 0 on roofs), `trees` (m, NaN or 0
    without a tree), `landuse` (classes 1-4), `svf` (GLIDE-SOL's, vegetation included):
    `[H, W]` on the 3 m grid. `thresholds` as in the expectations file."""
    t = thresholds
    height = np.nan_to_num(np.asarray(building_height, dtype=np.float32))
    roof = height > 0
    tree = np.nan_to_num(np.asarray(trees, dtype=np.float32))
    landuse = np.asarray(landuse)
    svf = np.asarray(svf, dtype=np.float32)

    d_building = ndimage.distance_transform_edt(~roof) * PIXEL_M
    width, street_h = street_geometry(roof, height, t["facing_search_m"])
    hw = street_h / np.maximum(width, 1.0)
    water = landuse == WATER
    canyon = (width <= t["canyon_max_width_m"]) & (hw >= t["canyon_min_hw"])
    rules = {
        "inland_water": water & (d_building <= t["inland_water_max_m"]),
        "sea_open_water": water,
        "under_canopy": tree > t["tree_min_m"],
        "courtyard": enclosed_area(roof) <= t["courtyard_max_m2"],
        "canyon": canyon,
        "against_building": d_building <= t["against_building_max_m"],
        "urban_open_space": (landuse == URBAN)
        & ~canyon
        & (svf >= t["urban_open_min_svf"])
        & (svf < t["open_field_min_svf"]),
        "open_field": ~water
        & (tree == 0)
        & (svf >= t["open_field_min_svf"])
        & (d_building >= t["open_field_min_building_m"]),
        "other": np.ones(roof.shape, dtype=bool),
    }
    codes = np.zeros(roof.shape, dtype=np.uint8)
    todo = ~roof
    for code, name in enumerate(CLASS_ORDER, start=1):
        hit = todo & rules[name]
        codes[hit] = code
        todo &= ~hit
    deep = (codes == NAMES.index("canyon")) & (hw >= t["deep_canyon_min_hw"])
    return Classes(codes, deep)


def city_classes(store_city_dir, lcz_path, year: int, thresholds: dict, cache):
    """Street class codes, deep-canyon flags and WUDAPT LCZ codes on a city's whole grid
    for one year (the SVF is the year's), from the store's statics (`statics.npy`) and the
    reference's `LCZ.tif`; cached as `cache` (.npz) and read back from it."""
    from pathlib import Path

    import rasterio

    from src.era5land.statics import LANDUSE_CLASSES, channel_names, statics_memmap

    cache = Path(cache)
    if cache.exists():
        z = np.load(cache)
        return z["codes"], z["deep"], z["lcz"]
    root = Path(store_city_dir)
    stack, names = statics_memmap(root / "statics.tif"), channel_names()
    height = np.maximum(stack[names.index("building_dsm")] - stack[names.index("dem")], 0)
    landuse = np.zeros(height.shape, dtype=np.uint8)
    for cls in LANDUSE_CLASSES:
        landuse[np.asarray(stack[names.index(f"landuse_{cls}")]) > 0.5] = cls
    with rasterio.open(root / str(year) / "SVF.tif") as src:
        svf = src.read(1)
    out = classify(height, stack[names.index("trees")], landuse, svf, thresholds)
    with rasterio.open(lcz_path) as src:
        lcz = src.read(1).astype(np.uint8)
    if lcz.shape != height.shape:
        raise ValueError(f"{lcz_path}: {lcz.shape}, statics {height.shape}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.stem + ".partial.npz")
    np.savez_compressed(tmp, codes=out.codes, deep=out.deep_canyon, lcz=lcz)
    tmp.rename(cache)
    return out.codes, out.deep_canyon, lcz


def cache_name(city: str, year: int, variant: str, thresholds: dict) -> str:
    """The class cache's file name: the thresholds' digest in it, so a cache built under
    other thresholds (or another variant's statics) is never read back."""
    import hashlib
    import json

    digest = hashlib.sha256(json.dumps(thresholds, sort_keys=True).encode()).hexdigest()[:12]
    return f"{city}_{year}_{variant}_{digest}.npz"
