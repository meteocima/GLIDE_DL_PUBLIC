"""Measure, on the reference alone (no model), what the evaluation sample of ADR 0017's
amendment of 2026-10-15 costs in accuracy: k = 4 patches per city-hour at fixed
uniform positions, scored on their central 128² pixels, criterion 2 thinned to one pixel
in 4 × 4.

    uv run python scripts/measure_evaluation_sample.py --city TRENTO --year 2018 --variant base

Reports, over every `--every`-th day, daytime hours 06-17 UTC:
- the daily mean UTCI of the sampled cores minus that of every valid pixel of the domain
  (mean and SD over days), against the SD of the daily means across days;
- the same difference explained by coverage alone: the full domain weighted by how often
  uniform patch positions put a pixel in a core (zero within 64 px of an edge, full only
  beyond 191 px);
- the same with each sampled pixel weighted by its coverage weight (ADR 0017 Q34),
  against the mean of the domain without the 64-px rim that no core reaches, which is
  what the weighted sample estimates;
- the spatial correlation of UTCI anomalies (from the core mean) at lags of 1 and 4 px.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import rasterio

from src.era5land.evaluation import (
    EVAL_PATCHES_PER_HOUR,
    SCORED_CORE,
    core_coverage,
    coverage_weights,
    evaluation_origins,
)
from src.era5land.layout import STORE_ROOT, VARIANTS, store_paths
from src.era5land.target_store import NODATA, SCALE, day_of_file

HOURS = range(6, 18)  # UTC, daytime in every MJJAS day over Italy


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--city", default="TRENTO")
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--variant", choices=VARIANTS, default="base")
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--every", type=int, default=5, help="one day in this many")
    ap.add_argument("--patch", type=int, default=256)
    a = ap.parse_args()

    lo = (a.patch - SCORED_CORE) // 2
    files = sorted(
        (store_paths(a.variant, a.store_root).root / a.city / str(a.year)).glob("UTCI_*.tif")
    )
    sample, full, weighted, lag1, lag4 = [], [], [], [], []
    sample_w, rim_free = [], []
    for f in files[:: a.every]:
        with rasterio.open(f) as src:
            x = src.read([h + 1 for h in HOURS]).astype("float32")
        x = np.where(x != NODATA, x * SCALE, np.nan)
        h, w = x.shape[1:]
        day = np.datetime64(day_of_file(f.name), "h")
        times = day + np.array(HOURS, dtype="timedelta64[h]")
        origins = evaluation_origins(a.city, times, (h, w), k=EVAL_PATCHES_PER_HOUR, patch=a.patch)
        values, weighted_sum, total_weight = [], 0.0, 0.0
        weights = coverage_weights((h, w), a.patch, SCORED_CORE)
        for i in range(len(HOURS)):
            for r, c in origins[i]:
                core = x[i, r + lo : r + lo + SCORED_CORE, c + lo : c + lo + SCORED_CORE]
                valid = np.isfinite(core)
                values.append(core[valid])
                core_weights = weights[r + lo : r + lo + SCORED_CORE, c + lo : c + lo + SCORED_CORE]
                weighted_sum += (core_weights[valid] * core[valid]).sum()
                total_weight += core_weights[valid].sum()
                anomaly = core - np.nanmean(core)
                for lag, out in ((1, lag1), (4, lag4)):
                    p, q = anomaly[:, :-lag].ravel(), anomaly[:, lag:].ravel()
                    ok = np.isfinite(p) & np.isfinite(q)
                    out.append(np.corrcoef(p[ok], q[ok])[0, 1])
        sample.append(np.concatenate(values).mean())
        sample_w.append(weighted_sum / total_weight)
        rim_free.append(np.nanmean(x[:, lo : h - lo, lo : w - lo]))
        full.append(np.nanmean(x))
        cov = np.outer(
            core_coverage(h, a.patch, SCORED_CORE), core_coverage(w, a.patch, SCORED_CORE)
        )
        wv = np.where(np.isfinite(x), cov[None].astype(float), 0.0)
        weighted.append((np.nan_to_num(x) * wv).sum() / wv.sum())
    sample, full, weighted, sample_w, rim_free = map(
        np.array, (sample, full, weighted, sample_w, rim_free)
    )
    print(f"{a.city} {a.year} ({a.variant}), grid {h}x{w}, {len(full)} days, hours 06-17 UTC")
    print(
        f"sample - full daily mean: mean {np.mean(sample - full):+.3f} °C, SD {np.std(sample - full, ddof=1):.3f} °C"
    )
    print(f"SD of the daily means across days: {np.std(full, ddof=1):.3f} °C")
    print(f"coverage-weighted - full daily mean: mean {np.mean(weighted - full):+.3f} °C")
    error_w = sample_w - rim_free
    print(
        f"weighted sample - domain without rim: mean {error_w.mean():+.3f} °C, SD {error_w.std(ddof=1):.3f} °C"
    )
    print(f"domain without rim - full daily mean: mean {np.mean(rim_free - full):+.3f} °C")
    print(f"anomaly correlation: lag 1 px {np.nanmean(lag1):.3f}, lag 4 px {np.nanmean(lag4):.3f}")


if __name__ == "__main__":
    main()
