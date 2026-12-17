"""Precompute the shadow codes (GLIDE-DL's function, equal to GLIDE-SOL's; ADR 0020) for the dates of the forecast cycles (issue #53).

The development cycles each city has archived (`forecast_store.DEVELOPMENT_CYCLES`), or those
given with --cycles, on the tiles of each cycle's metfiles, all 24 hours of each UTC date its
leads 0..48 touch. Agreed cycles are refused unless --allow-agreed, which belongs to the
confirmatory run (ADR 0017, "No peeking"); their sunlit-minus-shaded check is skipped even
then (`src/era5land/cycle_shadows.py`). Resumable: complete files are skipped. One GPU per
process; run cities in parallel on different GPUs.

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/precompute_cycle_shadows.py --cities Trento
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/precompute_cycle_shadows.py \\
        --cities Trento --cycles 2026-08-07T12

Writes {--store-root}/{forecast variant}/shadows/{CITY}/{YYYYMMDDHH}/ (layout in the module).
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.cycle_shadows import cycles_to_compute, precompute_city_cycles
from src.era5land.layout import FORECAST_ROOT, STORE_ROOT, TRAINING_CHAIN_COMMIT
from src.era5land.shadows import commit_option, load_shadow_function


def archived_cycles(root: Path, city: str) -> list:
    """The issue times of `city`'s runs in the archive (`runs/{City}/{start}__{end}`)."""
    runs = sorted((root / "runs" / city).glob("*__*"))
    return [datetime.strptime(r.name.split("__")[0], "%Y_%m_%d_%H") for r in runs]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cities", nargs="+", help="archive spelling (Trento, Venezia); default all")
    ap.add_argument(
        "--cycles", nargs="+", type=datetime.fromisoformat,
        help="issue times; default the development cycles",
    )  # fmt: skip
    ap.add_argument(
        "--allow-agreed", action="store_true",
        help="compute agreed cycles too: the confirmatory run only (ADR 0017)",
    )  # fmt: skip
    ap.add_argument("--forecast-root", type=Path, default=FORECAST_ROOT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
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
    a = ap.parse_args()
    shadow = load_shadow_function(a.glide_sol_source, commit=a.glide_sol_commit)
    print(f"GLIDE-SOL {shadow.commit[:12]}, {shadow.source.name} sha256 {shadow.sha256[:12]}")
    cities = a.cities or sorted(
        p.name.removesuffix("_for_solweig")
        for p in (a.forecast_root / "data").glob("*_for_solweig")
    )
    for city in cities:
        archived = archived_cycles(a.forecast_root, city)
        cycles = cycles_to_compute(archived, a.cycles, allow_agreed=a.allow_agreed)
        if not cycles:
            print(f"{city}: no archived cycle among those asked", flush=True)
            continue
        result = precompute_city_cycles(
            city,
            cycles,
            shadow=shadow,
            forecast_root=a.forecast_root,
            store_root=a.store_root,
            allow_agreed=a.allow_agreed,
        )
        written = {f"{i:%m-%dT%H}": n for i, n in result["days_written"].items()}
        print(f"{city}: {result['seconds']} s, days written per cycle {written}", flush=True)


if __name__ == "__main__":
    main()
