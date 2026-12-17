"""How well one member's residual scale σ finds its errors (issue #57, step 3), from a
`scripts/evaluate_emulator.py --arm single` run: `protocol.scale_discard_gain` (σ-ordered
discard curve against the unordered one, mean gap over 0-50 % in °C, 95 % interval from
resampling days) per city and on the cities pooled, on the thinned pixel-hours of one
stratum (default daytime, ADR 0017's primary).

    uv run python scripts/scale_ranking.py --run runs/eval/v4m0_val --out runs/eval/v4m0_val_scale.json
"""

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.protocol import scale_discard_gain  # noqa: E402


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True, help="evaluate_emulator.py --out directory")
    ap.add_argument("--stratum", default="daytime")
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--n-bootstrap-pooled", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    days = pickle.loads((args.run / "days.pkl").read_bytes())
    cities = {
        city: d.discard_days() for (stratum, city), d in days.items() if stratum == args.stratum
    }
    if not cities:
        raise SystemExit(f"no city in stratum {args.stratum!r} in {args.run}")
    pooled = [d for city_days in cities.values() for d in city_days]
    tasks = {**dict(sorted(cities.items())), "pooled": pooled}
    # Every replicate sorts all of a task's pixel-hours: one process per task, and fewer
    # replicates on the pooled sample, ~5× the size of a city.
    with ProcessPoolExecutor(len(tasks)) as pool:
        futures = {
            name: pool.submit(
                scale_discard_gain,
                task_days,
                n=args.n_bootstrap_pooled if name == "pooled" else args.n_bootstrap,
            )
            for name, task_days in tasks.items()
        }
        result = {"run": str(args.run), "stratum": args.stratum, "cities": {}}
        for name, future in futures.items():
            gain, lo, hi = future.result()
            entry = {"gain": gain, "lo": lo, "hi": hi, "days": len(tasks[name])}
            if name == "pooled":
                result["pooled"] = {**entry, "n_bootstrap": args.n_bootstrap_pooled}
            else:
                result["cities"][name] = entry
            print(
                f"{name}: {gain:.4f} °C [{lo:.4f}, {hi:.4f}], {len(tasks[name])} days", flush=True
            )
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
