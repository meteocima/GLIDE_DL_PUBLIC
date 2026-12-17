"""Ingest WRF-Italy forecast cycles into the store's forecast variant (issue #52, ADR 0015).

By default the development cycles (`forecast_store.DEVELOPMENT_CYCLES`: 2026-08-07 and
09-03/04/05, never agreed) wherever the archive holds a run for them. The agreed
cycles (`forecast_cycles.AGREED_CYCLES`) are refused unless `--allow-agreed` is given: before
the confirmatory run they get completeness and finiteness checks only (ADR 0017, amendment
of 2026-11-11), and that run is #55's. Rerunning resumes: complete files are skipped.

    uv run python scripts/ingest_forecast_cycles.py --procs 6
    uv run python scripts/ingest_forecast_cycles.py --cities Trento --cycles 2026-09-04T12

Layout: see `src/era5land/forecast_store.py`. A summary of every cycle's record is printed
and written to `{store}/ingest_summary.json`.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.forecast_cycles import AGREED_CYCLES
from src.era5land.forecast_store import DEVELOPMENT_CYCLES, ingest_cycle
from src.era5land.layout import FORECAST_ROOT, STORE_ROOT, forecast_store_paths


def archived_cycles(root: Path, city: str) -> list:
    """The issue times of `city`'s runs in the archive (`runs/{City}/{start}__{end}`)."""
    runs = sorted((root / "runs" / city).glob("*__*"))
    return [datetime.strptime(r.name.split("__")[0], "%Y_%m_%d_%H") for r in runs]


def _ingest(job):
    city, issue, root, store, allow = job
    try:
        return ingest_cycle(city, issue, root, store, allow_agreed=allow)
    except Exception as error:  # one bad cycle must not stop the others; reported below
        return {"city": city, "issue_time": f"{issue:%Y-%m-%d %H}", "error": repr(error)}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cities", nargs="+", help="archive spelling (Trento, Venezia); default all")
    ap.add_argument("--cycles", nargs="+", type=datetime.fromisoformat, help="issue times")
    ap.add_argument("--allow-agreed", action="store_true", help="the confirmatory run only (#55)")
    ap.add_argument("--forecast-root", type=Path, default=FORECAST_ROOT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    store = forecast_store_paths(a.store_root).root
    cities = a.cities or sorted(
        p.name.removesuffix("_for_solweig")
        for p in (a.forecast_root / "data").glob("*_for_solweig")
    )
    jobs = []
    for city in cities:
        archived = archived_cycles(a.forecast_root, city)
        for issue in a.cycles or [c for c in DEVELOPMENT_CYCLES if c in archived]:
            if issue in AGREED_CYCLES and not a.allow_agreed:
                continue
            jobs.append((city, issue, a.forecast_root, store, a.allow_agreed))
    # The first cycle of a city builds its statics; the others wait for it in a second wave.
    first = {}
    for job in jobs:
        first.setdefault(job[0], job)
    waves = [list(first.values()), [j for j in jobs if j not in first.values()]]
    records = []
    with ProcessPoolExecutor(a.procs) as pool:
        for wave in waves:
            for record in pool.map(_ingest, wave):
                status = (
                    "ERROR " + record["error"]
                    if "error" in record
                    else ("OK" if record["ok"] else "PROBLEMS")
                )
                print(f"{record['city']} {record['issue_time']}: {status}", flush=True)
                records.append(record)
    store.mkdir(parents=True, exist_ok=True)
    (store / "ingest_summary.json").write_text(json.dumps(records, indent=2) + "\n")
    if any("error" in r or not r["ok"] for r in records):
        sys.exit(1)


if __name__ == "__main__":
    main()
