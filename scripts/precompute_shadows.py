"""Precompute the shadow codes (GLIDE-DL's function, equal to GLIDE-SOL's; ADR 0020) for every hour of the reference (ADR 0011, amended).

Shadows depend on the rasters and the sun, so each reference variant gets its own (the
fc re-run's statics differ from the first delivery's). Tiles come from the run's own
metfile names for fc, from the first delivery's table otherwise. Resumable: a complete
day is skipped. One GPU per process; run cities in parallel on different GPUs.

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/precompute_shadows.py --cities TRENTO --years 2018

Layout written under {--store-root}/{variant}/shadows (the check reads {..}/{variant}):
    {CITY}/{YEAR}/SHADOW_{YYYYMMDD}.tif     24 bands, uint8 shadow code (src/era5land/shadows.py)
    {CITY}/{YEAR}/shadow_check.json         sunlit minus shaded UTCI at 12 UTC, per day:
                                            on land (water left out) and per landuse class

The check is saved after every day, and a rerun fills it for days whose shadows already
exist but whose value is missing (target not ingested yet, or an interrupted run), reading
the shadow file back: run the script again after ingestion to complete it (issue #25).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import rasterio

from src.era5land.layout import (
    CITIES,
    DEFAULT_VARIANT,
    REFERENCE_ROOT,
    STORE_ROOT,
    TRAINING_CHAIN_COMMIT,
    VARIANTS,
    YEARS,
    store_paths,
    variant_paths,
)
from src.era5land.shadows import (
    CHECK_HOUR,
    ShadowCheckRecord,
    commit_option,
    fill_missing_checks,
    load_shadow_function,
    read_landuse,
    read_tile,
    run_tiles,
    shadow_codes,
    sunlit_minus_shaded,
    tile_sun,
    write_shadow_day,
)
from src.era5land.target_store import (
    HOURS,
    day_file,
    is_complete_day,
    mjjas_days,
)


def precompute_city(city, years, args, shadow):
    store = store_paths(args.variant, args.store_root)
    city_dir = variant_paths(args.variant, city, args.reference_root).inputs
    with rasterio.open(city_dir / "Building_DSM.tif") as src:
        shape, profile = src.shape, {"crs": src.crs, "transform": src.transform}
    landuse = read_landuse(store.root / city / "statics.tif", shape)
    for year in years:
        out = store.shadows / city / str(year)
        days = [
            d
            for d in mjjas_days(year)
            if not is_complete_day(out / day_file(d, "SHADOW"), (HOURS, *shape), "uint8")
        ][: args.max_days]
        tiles, tile_source = run_tiles(args.variant, city, year, city_dir, shape)
        tags = {
            **shadow.tags(),
            "variant": args.variant,
            "tiles": json.dumps([t.core for t in tiles]),
            "tile_source": tile_source,
            "sun": "stamp - 30 min, lower-left corner of each tile core, zenith capped at 89 deg",
        }
        record = ShadowCheckRecord(out / "shadow_check.json")
        if days:  # the tags describe the code that writes shadows: on disk before the first day
            record.save(**tags)
        t0 = time.time()
        inputs = [read_tile(city_dir, t, device="cuda") for t in tiles] if days else []
        for day in days:
            stamps = pd.date_range(day, periods=HOURS, freq="h").values
            suns = [tile_sun(t, stamps) for t in inputs]
            altitude = np.stack([s[0] for s in suns])
            azimuth = np.stack([s[1] for s in suns])
            codes = shadow_codes(shadow.fn, inputs, shape, altitude, azimuth)
            write_shadow_day(out / day_file(day, "SHADOW"), codes, profile, tags=tags)
            target = store.root / city / str(year) / day_file(day)
            record.set(day, sunlit_minus_shaded(codes[CHECK_HOUR], target, landuse))
        del inputs
        seconds = round(time.time() - t0)
        filled = fill_missing_checks(
            record, out, store.root / city / str(year), landuse, mjjas_days(year)
        )
        if days:
            record.save(days_written_last_run=len(days), seconds_last_run=seconds)
        print(
            f"{city} {year}: wrote {len(days)} days in {seconds} s, filled {filled} checks",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--years", nargs="+", type=int, default=YEARS)
    ap.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    ap.add_argument(
        "--store-root", type=Path, default=STORE_ROOT, help="writes {root}/{variant}/shadows"
    )
    ap.add_argument(
        "--glide-sol-source",
        type=Path,
        default=None,
        help="GLIDE-SOL's solweig.py, to run its own function; default GLIDE-DL's (ADR 0020)",
    )
    ap.add_argument(
        "--glide-sol-commit",
        default=TRAINING_CHAIN_COMMIT,
        type=commit_option,
        help="with --glide-sol-source: read it at this commit; 'none' for its working copy",
    )
    ap.add_argument("--max-days", type=int, default=None, help="per year, for smoke runs")
    args = ap.parse_args()
    shadow = load_shadow_function(
        args.glide_sol_source,
        commit=args.glide_sol_commit,
    )
    print(f"GLIDE-SOL {shadow.commit[:12]}, {shadow.source.name} sha256 {shadow.sha256[:12]}")
    for city in args.cities:
        precompute_city(city, args.years, args, shadow)


if __name__ == "__main__":
    main()
