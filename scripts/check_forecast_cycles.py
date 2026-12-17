"""Check the reference author's forecast cycles and list the cities that qualify (ADR 0018).

Every check is in `src/era5land/forecast_cycles.py`; this prints one row per city and cycle,
writes the full report as JSON and ends with the cities that enter the forcing and
new-city axes (at least five of the agreed cycles clean). Reads only.

    uv run python scripts/check_forecast_cycles.py --out runs/forecast_cycles_check.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.era5land.forecast_cycles import (
    AGREED_CYCLES,
    FORECAST_CHAIN_COMMIT,
    MIN_CYCLES,
    check_cycle,
    qualifying_cities,
)
from src.era5land.layout import FORECAST_ROOT, TRAINING_CHAIN_COMMIT


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", type=Path, default=FORECAST_ROOT)
    ap.add_argument("--cities", nargs="*", help="default: every data/{City}_for_solweig")
    ap.add_argument("--commit", default=TRAINING_CHAIN_COMMIT, help="GLIDE-SOL, training chain")
    ap.add_argument("--forecast-commit", default=FORECAST_CHAIN_COMMIT, help="FORECAST_UTCI")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cities = args.cities or sorted(
        p.name.removesuffix("_for_solweig") for p in (args.root / "data").glob("*_for_solweig")
    )
    checks = [
        check_cycle(args.root, c, cy, args.commit, args.forecast_commit)
        for c in cities
        for cy in AGREED_CYCLES
    ]
    for c in checks:
        status = "ok" if c.ok else "FAIL"
        print(f"{c.city:20s} {c.issue_time:%Y-%m-%d} {status:4s} {'; '.join(c.problems)[:150]}")
    passing = qualifying_cities(checks, AGREED_CYCLES, MIN_CYCLES)
    for axis, names in passing.items():
        print(f"{axis} axis: {', '.join(names) or 'none'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "root": str(args.root),
                "commit": args.commit,
                "forecast_commit": args.forecast_commit,
                "cycles": [f"{c:%Y-%m-%d %H}" for c in AGREED_CYCLES],
                "min_cycles": MIN_CYCLES,
                "qualifying": passing,
                "checks": [c.to_dict() for c in checks],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
