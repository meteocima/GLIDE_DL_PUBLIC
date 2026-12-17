"""Store the ERA5-Land side of the forcing axis beside the ingested WRF-Italy cycles (#54).

For each reference city and cycle, `forecast_store.ingest_era5land_side` writes
`era5land.nc` (the history hours from Andrea Zonato's continuous ERA5-Land 2026 series, leads
0..48 from the cycle's own file, whose UHI_CYCLE covers the WRF cycle's window) and adds its
record, with the sources' sha256, to the cycle's `cycle.json` under "era5land". Ingest the
WRF cycle first (`ingest_forecast_cycles.py`).

By default the development cycles the ERA5-Land 2026 forcing covers (2026-08-07 only: it
does not cover 09-03/04/05). The agreed cycles are refused unless `--allow-agreed` (the
confirmatory run, #55; ADR 0017, amendment of 2026-11-11).

    uv run python scripts/ingest_era5land_side.py
    uv run python scripts/ingest_era5land_side.py --cities Trento --cycles 2026-08-07T12
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.forecast_store import DEVELOPMENT_CYCLES, ingest_era5land_side
from src.era5land.layout import (
    CITIES,
    ERA5LAND_2026_ROOT,
    STORE_ROOT,
    era5land_2026_paths,
    forecast_store_paths,
)
from src.era5land.sampling import store_city


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cities", nargs="+", default=CITIES, help="default: the 8 reference cities")
    ap.add_argument("--cycles", nargs="+", type=datetime.fromisoformat, help="issue times")
    ap.add_argument("--allow-agreed", action="store_true", help="the confirmatory run only (#55)")
    ap.add_argument("--source-root", type=Path, default=ERA5LAND_2026_ROOT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    a = ap.parse_args()
    store = forecast_store_paths(a.store_root).root
    failed = False
    for city in a.cities:
        cycles = a.cycles or [
            c
            for c in DEVELOPMENT_CYCLES
            if era5land_2026_paths(a.source_root, store_city(city), c).cycle.exists()
        ]
        if not cycles:
            print(f"{city}: no development cycle in {a.source_root}", flush=True)
        for issue in cycles:
            try:
                record = ingest_era5land_side(
                    city, issue, a.source_root, store, allow_agreed=a.allow_agreed
                )
                print(f"{city} {issue:%Y-%m-%d %H}: OK {json.dumps(record)}", flush=True)
            except Exception as error:  # one bad cycle must not stop the others
                print(f"{city} {issue:%Y-%m-%d %H}: ERROR {error!r}", flush=True)
                failed = True
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
