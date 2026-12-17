"""Ingest the ERA5-Land GLIDE-SOL reference into the emulator's store (ADR 0013, 0015).

Per city: the static stack, a copy of the forcing, and one target GeoTIFF per day,
then a validation report per city-year. Rerunning resumes: days already in the store
are skipped, so an interrupted run is simply launched again.

    uv run python scripts/ingest_era5land.py --cities NAPOLI --years 2018 --procs 16
    uv run python scripts/ingest_era5land.py --procs 16                   # all cities, all years (fc)
    uv run python scripts/ingest_era5land.py --years                      # statics and forcing only

Layout written under --store-root:
    {CITY}/statics.tif
    {CITY}/forcing.nc
    {CITY}/{YEAR}/UTCI_{YYYYMMDD}.tif
    {CITY}/{YEAR}/SVF.tif               the year's sky view factor (follows the tiling)
    {CITY}/{YEAR}/validation.json
"""

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import xarray as xr

from src.era5land.layout import (
    CITIES,
    DEFAULT_VARIANT,
    REFERENCE_ROOT,
    STORE_ROOT,
    VARIANTS,
    YEARS,
    store_paths,
    variant_paths,
)
from src.era5land.statics import build_statics, statics_memmap
from src.era5land.target_store import (
    SVF_FILE,
    day_file,
    mjjas_days,
    transcode_svf,
    transcode_target_day,
    validate_city_year,
)


def _transcode(args):
    src, dst = args
    return transcode_target_day(src, dst)


def ingest_city(city, years, reference_root, store_root, variant, procs):
    paths = variant_paths(variant, city, reference_root)
    inputs = paths.inputs
    out = store_root / city
    out.mkdir(parents=True, exist_ok=True)

    # Both are written under a temporary name and renamed, so "exists" means "complete".
    if not (out / "statics.tif").exists():
        build_statics(inputs, out / "statics.tif")
    statics_memmap(out / "statics.tif")  # the training-time cache, built once here
    candidates = sorted(inputs.glob(f"era5-land_{city}_*.nc"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"expected one forcing file in {inputs}, found {candidates}")
    if not (out / "forcing.nc").exists():
        shutil.copy2(candidates[0], out / "forcing.nc.partial")
        os.replace(out / "forcing.nc.partial", out / "forcing.nc")
    with xr.open_dataset(out / "forcing.nc") as ds:
        # Base run: instantaneous fields at t, radiation over (t-1h, t]. UHI re-run:
        # everything over (t-1h, t] (docs/research/era5land_reference.md §5.2, F1).
        time_semantics = ds.attrs.get("instantaneous_fields_time", "instantaneous at t")

    for year in years:
        runs = paths.runs / str(year)
        days = mjjas_days(year)
        # Days absent from the reference are left to the validation report, not raised.
        jobs = [
            (runs / day_file(d), out / str(year) / day_file(d))
            for d in days
            if (runs / day_file(d)).exists()
        ]
        t0 = time.time()
        with ProcessPoolExecutor(procs) as pool:
            written = sum(pool.map(_transcode, jobs))
        report = validate_city_year(out / str(year), runs, inputs / "Buildings.tif", days=days)
        svf_src = runs / "SVF_static.tif"
        svf_present = svf_src.exists()
        if svf_present:
            copied = transcode_svf(svf_src, out / str(year) / SVF_FILE, inputs / "Buildings.tif")
            svf = "written" if copied else "skipped"
        else:
            svf = "missing from the reference"
        record = {
            "ok": report.ok and svf_present,
            "svf": svf,
            **{k: [str(d) for d in v] for k, v in asdict(report).items()},
            "written": written,
            "skipped": len(jobs) - written,
            "variant": variant,
            "forcing_instantaneous_fields": time_semantics,
            "reference": str(runs),
            "seconds": round(time.time() - t0),
        }
        (out / str(year) / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
        print(
            f"{city} {year}: wrote {written}, skipped {len(jobs) - written}, "
            f"SVF {svf}, {'OK' if record['ok'] else 'FAILED'} in {record['seconds']} s",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument(
        "--years", nargs="*", type=int, default=YEARS, help="none: statics and forcing only"
    )
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    ap.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    store_root = store_paths(a.variant, a.store_root).root
    for city in a.cities:
        ingest_city(city, a.years, a.reference_root, store_root, a.variant, a.procs)


if __name__ == "__main__":
    main()
