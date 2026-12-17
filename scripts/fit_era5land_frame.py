"""Fit the emulator's frozen input frame on the training cities (ADR 0005, 0013, 0016).

Statics come from the store (built from the reference if absent), the conditioning
from the reference forcing over the training years' seasons. Cities and years are
the protocol's training stage (ADR 0012).

    uv run python scripts/fit_era5land_frame.py --out configs/norm_stats/era5land_frame_v2.yaml
"""

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import rasterio

from src.era5land.forcing import (
    DAY_TERMS,
    WINDOW,
    conditioning_names,
    has_conditioning,
    load_forcing,
    meteorological_conditioning,
)
from src.era5land.frame import fit_frame
from src.era5land.layout import (
    DEFAULT_VARIANT,
    REFERENCE_ROOT,
    STORE_ROOT,
    VARIANTS,
    store_paths,
    variant_paths,
)
from src.era5land.sampling import stage_split
from src.era5land.statics import channel_names, statics_memmap
from src.era5land.target_store import day_file, mjjas_days


def city_inputs(city, years, variant, reference_root, store_root, stride):
    """What `fit_frame` needs from one city. Statics and forcing are read from the store,
    as the sampler reads them; ingest them first (`ingest_era5land.py --years` with no
    years writes just those)."""
    store = store_paths(variant, store_root).root / city
    if not (store / "statics.tif").exists() or not (store / "forcing.nc").exists():
        raise FileNotFoundError(
            f"{store}: statics or forcing missing; run "
            f"`scripts/ingest_era5land.py --variant {variant} --cities {city} --years`"
        )
    stack = np.array(statics_memmap(store / "statics.tif")[:, ::stride, ::stride])
    # The weights are the sampler's: valid pixels (the roof mask is Buildings > 0, which
    # ingestion validates in every band) times hours: the variant's own run days in the
    # training years, those the store holds. (Until 2026-10-26 the first delivery's days
    # stood in for re-runs still producing; that delivery has since been deleted.)
    with rasterio.open(variant_paths(variant, city, reference_root).inputs / "Buildings.tif") as b:
        valid_pixels = int((~(b.read(1, masked=False) > 0)).sum())
    days = [
        d
        for y in years
        for d in mjjas_days(y)
        if (variant_paths(variant, city, reference_root).runs / str(y) / day_file(d)).exists()
    ]
    forcing = load_forcing(store / "forcing.nc", require_uhi=VARIANTS[variant].has_uhi)
    stamps = pd.DatetimeIndex(
        [pd.Timestamp(d) + pd.Timedelta(hours=h) for d in days for h in range(24)]
    )
    rows = pd.DatetimeIndex(forcing.times).get_indexer(stamps)
    rows = rows[has_conditioning(forcing, rows)]
    conditioning = np.stack([meteorological_conditioning(forcing, int(t))[0] for t in rows])
    print(f"{city}: {valid_pixels} valid px, {len(days)} days, {len(rows)} hours", flush=True)
    return {
        "static": stack,
        "conditioning": conditioning,
        "valid_pixels": valid_pixels,
        "hours": len(rows),
        "missing_days": sum(len(mjjas_days(y)) for y in years) - len(days),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    ap.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--spatial-stride", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    split = stage_split("train")
    cities = [
        city_inputs(
            c, split.years, args.variant, args.reference_root, args.store_root, args.spatial_stride
        )
        for c in split.cities
    ]
    frame = fit_frame(cities, channel_names(), conditioning_names(), spatial_stride=1)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    frame.save(
        args.out,
        provenance={
            "generated": dt.date.today().isoformat(),
            "git_sha": sha,
            "variant": args.variant,
            "training_cities": list(split.cities),
            "training_years": [split.years[0], split.years[-1]],
            "season": "MJJAS, all 24 hours",
            "conditioning_window_hours": list(WINDOW),
            "conditioning_day_terms": list(DAY_TERMS),
            "spatial_stride": args.spatial_stride,
            "weights": {
                c: int(d["valid_pixels"] * d["hours"]) for c, d in zip(split.cities, cities)
            },
            "missing_reference_days": {c: d["missing_days"] for c, d in zip(split.cities, cities)},
        },
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
