"""The per-pixel, per-hour climatology of the verified period (ADR 0017's secondary BSS
reference), from the store's reference days: for each city, pixel and UTC hour, the days
the pixel was valid and the days it exceeded each protocol threshold. CPU only; the
grid is split into strips of rows, one per process, each reading every day of its strip.

    uv run python scripts/compute_pixel_climatology.py --cities VENEZIA --years 2022 2023

Writes `{store}/{variant}/climatology/{CITY}/{first}-{last}/CLIM_{HH}.tif`
(`climatology.PixelClimatology.write`; contiguous years; the tags record the years and
the reference variant), read by `scripts/evaluate_emulator.py --climatology`, which
refuses a climatology of other years or another variant than its run's. The period must
be the verified one: 2022-2023 for both populations of the place axis. A city whose 24
files exist is skipped. The whole grid's counts are held in memory (Roma: ~6.8 GB).

With `--months`, one climatology per calendar month of the years instead, written to
`{CITY}/{first}-{last}/m{MM}/` (`climatology.monthly_directory`, the month in the tags):
the forecast cycles' BSS reference, the same city's reanalysis climatology for the same
months and hours (ADR 0017; issue #58), read by `evaluate_emulator.py --stage forecast
--climatology` and `verify_confirmatory.py`:

    uv run python scripts/compute_pixel_climatology.py --cities ROMA --years $(seq 2013 2023) \
        --months 8 9
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import rasterio
from rasterio.windows import Window

from src.era5land.climatology import PixelClimatology, hour_file, monthly_directory, period
from src.era5land.layout import DEFAULT_VARIANT, STORE_ROOT, VARIANTS, store_paths
from src.era5land.target_store import HOURS, NODATA, SCALE, day_of_file
from src.utils.cee_protocol import CEE_THRESHOLDS


def strip(files, rows, width, thresholds):
    """The climatology of rows `rows[0]:rows[1]` over every day file."""
    r0, r1 = rows
    clim = PixelClimatology((r1 - r0, width), thresholds)
    for f in files:
        with rasterio.open(f) as src:
            raw = src.read(window=Window(0, r0, width, r1 - r0), masked=False)
        clim.add_day(np.where(raw != NODATA, raw * np.float32(SCALE), np.float32(np.nan)))
    return rows, clim.valid, clim.exceed, clim.days


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cities", nargs="+", required=True)
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--months", nargs="+", type=int, choices=range(1, 13), metavar="MONTH")
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()

    root = store_paths(a.variant, a.store_root).root
    for city in a.cities:
        days = [f for y in a.years for f in sorted((root / city / str(y)).glob("UTCI_*.tif"))]
        if a.months is None:
            jobs = [(root / "climatology" / city / period(a.years), None, days)]
        else:
            jobs = [
                (
                    monthly_directory(root / "climatology", city, a.years, month),
                    month,
                    [f for f in days if day_of_file(f.name).month == month],
                )
                for month in a.months
            ]
        for out, month, files in jobs:
            if all((out / hour_file(h)).exists() for h in range(HOURS)):
                print(f"{city} {out}: already written, skipped", flush=True)  # resumable
                continue
            if not files:
                which = f"month {month} of {a.years}" if month else f"{a.years}"
                raise FileNotFoundError(f"{city}: no store days in {which} under {root}")
            start = time.time()
            height, width = compute(files, out, a.years, a.variant, a.procs, month)
            print(f"{city}: {len(files)} days, {height}x{width}, "
                  f"{time.time() - start:.0f} s -> {out}", flush=True)  # fmt: skip


def compute(files, out, years, variant, procs, month=None):
    """The climatology of the store days `files`, written to `out` (tagged with `years`,
    `variant` and `month`); returns the grid's shape."""
    with rasterio.open(files[0]) as src:
        height, width = src.shape
        profile = {"crs": src.crs, "transform": src.transform}
    bounds = np.linspace(0, height, procs + 1).astype(int)
    strips = [(int(r0), int(r1)) for r0, r1 in zip(bounds[:-1], bounds[1:]) if r1 > r0]
    clim = PixelClimatology((height, width), CEE_THRESHOLDS)
    with ProcessPoolExecutor(procs) as pool:
        jobs = [pool.submit(strip, files, s, width, CEE_THRESHOLDS) for s in strips]
        for job in jobs:
            (r0, r1), valid, exceed, days = job.result()
            clim.valid[:, r0:r1], clim.exceed[:, :, r0:r1] = valid, exceed
            assert days == len(files)  # every strip reads every day
    clim.days = len(files)
    clim.write(out, profile, years, variant, month)
    return height, width


if __name__ == "__main__":
    main()
