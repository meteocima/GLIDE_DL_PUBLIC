"""Measure how well each candidate training set brackets the held-out cities.

Evidence for ADR 0012. Per city: 9 forcing axes from the single ERA5-Land point
(MJJAS 2013-2023) and 6 morphology axes (rasters decimated 8x). A held-out cell
is "outside" when its value falls outside the training cities' [min, max]; the
overshoot is reported as a fraction of the training span. Marginal, per axis:
support, not a guarantee. Daytime means hours 08-16 UTC (the forcing's time
axis). The forcing file is assumed to hold a single grid point.

The adopted split is read from `src/utils/cee_protocol.py`, so the evidence and
the enforced split cannot drift apart.

    uv run python scripts/measure_split_bracketing.py
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.enums import Resampling

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.era5land.layout import SITE  # noqa: E402
from src.utils.cee_protocol import CEE_HELD_OUT_CITIES, CEE_TRAINING_CITIES  # noqa: E402

ROOT = str(SITE["reference_root"])
CITIES = ["BOLOGNA", "NAPOLI", "PALERMO", "PESCARA", "ROMA", "TORINO", "TRENTO", "VENEZIA"]


# Reference directories name cities by their first token, upper case.
def reference_name(city):
    return city.replace("_", "-").split("-")[0].upper()


TRAINING = [reference_name(c) for c in CEE_TRAINING_CITIES]
HELD_OUT = [reference_name(c) for c in CEE_HELD_OUT_CITIES]
FIXED_CORNERS = ["TRENTO", "VENEZIA"]
DECIMATION = 8


def read_decimated(path):
    with rasterio.open(path) as src:
        shape = (src.height // DECIMATION, src.width // DECIMATION)
        a = src.read(1, out_shape=shape, resampling=Resampling.nearest).astype("f8")
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
    return a


def forcing_axes(city):
    ds = xr.open_dataset(f"{ROOT}/{city}_for_solweig/era5-land_{city}_20130101_20231231.nc")
    t = pd.DatetimeIndex(ds.time.values)
    if ds.sizes.get("lat", 1) * ds.sizes.get("lon", 1) != 1:
        raise ValueError(f"{city}: expected a single forcing grid point")
    mjjas = t.month.isin([5, 6, 7, 8, 9])
    daytime = (t[mjjas].hour >= 8) & (t[mjjas].hour <= 16)

    def series(var):
        return ds[var].values.reshape(len(t))[mjjas]

    wind_orig = np.hypot(series("U10M_ORIGINAL"), series("V10M_ORIGINAL"))
    wind_scaled = np.hypot(series("U10M"), series("V10M"))
    return {
        "T2M_mean": series("T2M").mean() - 273.15,
        "T2M_p95": np.percentile(series("T2M"), 95) - 273.15,
        "RH2M_mean": series("RH2M").mean(),
        "wind_orig": wind_orig.mean(),
        "wind_scaled": wind_scaled.mean(),
        "SWDOWN_day": series("SWDOWN")[daytime].mean(),
        "LWDOWN": series("LWDOWN").mean(),
        "HGT": float(ds.HGT.values.ravel()[0]),
        "z0_scale": float(np.nanmedian(wind_scaled / np.maximum(wind_orig, 1e-3))),
    }


def morphology_axes(city):
    base = f"{ROOT}/{city}_for_solweig"
    buildings = read_decimated(f"{base}/Buildings.tif")
    is_building = np.nan_to_num(buildings) > 0
    return {
        "DEM_mean": np.nanmean(read_decimated(f"{base}/DEM.tif")),
        "bld_frac": is_building.mean(),
        "bld_h_mean": np.nanmean(np.where(is_building, buildings, np.nan)),
        "tree_frac": (np.nan_to_num(read_decimated(f"{base}/Trees.tif")) > 0).mean(),
        "water_frac": (np.nan_to_num(read_decimated(f"{base}/Water.tif")) > 0).mean(),
        "SVF_mean": np.nanmean(read_decimated(f"{ROOT}/runs/{city}/2018/SVF_static.tif")),
    }


def outside_cells(df, training, held_out):
    """(city, axis, overshoot / training span) for every held-out cell outside the range."""
    lo, hi = df.loc[training].min(), df.loc[training].max()
    span = hi - lo
    cells = []
    for city in held_out:
        for axis in df.columns:
            v = df.loc[city, axis]
            if v > hi[axis]:
                cells.append((city, axis, round((v - hi[axis]) / span[axis], 2)))
            elif v < lo[axis]:
                cells.append((city, axis, round((v - lo[axis]) / span[axis], 2)))
    return cells


def main():
    rows = {}
    for city in CITIES:
        rows[city] = {**forcing_axes(city), **morphology_axes(city)}
        print(city, "done", file=sys.stderr)
    df = pd.DataFrame(rows).T
    print(df.round(2).to_string())

    z = (df - df.mean()) / df.std()
    print("\nextreme |z|>1 counts:")
    print((z.abs() > 1).sum(axis=1))

    cells = outside_cells(df, TRAINING, HELD_OUT)
    print("\nadopted split, held-out cells outside the training range (overshoot / span):")
    for cell in cells:
        print(" ", cell)
    print(
        f"inside: {len(HELD_OUT) * len(df.columns) - len(cells)}/{len(HELD_OUT) * len(df.columns)}"
    )

    print(f"\nall splits with {FIXED_CORNERS} in training: n_outside, worst, held-out")
    others = [c for c in CITIES if c not in FIXED_CORNERS]
    results = []
    for three in itertools.combinations(others, 3):
        training = list(three) + FIXED_CORNERS
        held_out = [c for c in CITIES if c not in training]
        cells = outside_cells(df, training, held_out)
        worst = max((abs(c[2]) for c in cells), default=0.0)
        results.append((len(cells), worst, held_out))
    for n, worst, held_out in sorted(results, key=lambda r: (r[0], r[1])):
        detail = outside_cells(df, [c for c in CITIES if c not in held_out], held_out)
        print(n, worst, held_out, detail)


if __name__ == "__main__":
    main()
