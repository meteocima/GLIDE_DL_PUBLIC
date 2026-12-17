"""The recalibration trigger of ADR 0017 (second amendment, 2026-10-15) on the training
cities in the validation year (2021), from a `scripts/evaluate_emulator.py` run with
`--stage val --keep-probabilities`.

    uv run python scripts/evaluate_emulator.py --arm ensemble --checkpoints m0..m3.ckpt \\
        --stage val --keep-probabilities --out runs/eval/ens_val
    uv run python scripts/check_recalibration.py --run runs/eval/ens_val \\
        --out runs/eval/ens_recalibration.json

For each threshold with at least `MIN_EVENT_DAYS` distinct dates with an event in any
training city, the observed reliability term of the daytime stratum (where the heat
thresholds are exceeded) against its consistency-resampling distribution
(`protocol.recalibration_needed`). Bootstrap blocks are city-days. The pixels are those
thinned for criterion 2 (one in 4 × 4 of each core), with their coverage weights: the
trigger draws an outcome per pixel in each of 1000 replicates, which the full sample
would make too costly (ADR 0017 clarification of 2026-10-15, third round).
Recalibration is applied if the observed term exceeds the 95th percentile at any scored
threshold. Fitting the correction itself is a separate step, not built (ADR 0009:
deferred until this says so).
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.evaluation import pooled_event_days
from src.era5land.protocol import MIN_EVENT_DAYS, N_BOOTSTRAP, recalibration_needed

STRATUM = "daytime"  # the primary stratum: the heat thresholds are exceeded by day


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--n", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    meta = json.loads((a.run / "meta.json").read_text())
    if meta["stage"] != "val" or not meta.get("keep_probabilities"):
        raise ValueError("needs a validation-stage run made with --keep-probabilities")
    days = pickle.loads((a.run / "days.pkl").read_bytes())
    cities = {city: d for (stratum, city), d in days.items() if stratum == STRATUM}
    if not cities:
        raise ValueError(f"the run has no {STRATUM} pixel-hours")
    thresholds = next(iter(cities.values())).thresholds
    blocks = [day for d in cities.values() for day in d.probability_days()]  # city-days
    event_days = pooled_event_days(cities.values())  # distinct dates, not city-days

    results = {}
    for j, t in enumerate(thresholds):
        if event_days[t] < MIN_EVENT_DAYS:
            results[t] = {"evaluated": False, "event_days": event_days[t]}
            continue
        observed, p95, needed = recalibration_needed(
            [(p[:, j], o[:, j], w) for p, o, w in blocks], n=a.n, seed=a.seed
        )
        results[t] = {
            "evaluated": True,
            "event_days": event_days[t],
            "reliability_term": observed,
            "null_95th_percentile": p95,
            "recalibrate": bool(needed),
        }
    report = {
        "run": meta,
        "stratum": STRATUM,
        "thresholds": {str(t): r for t, r in results.items()},
        "recalibrate": any(r.get("recalibrate", False) for r in results.values()),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print("recalibrate" if report["recalibrate"] else "no recalibration")


if __name__ == "__main__":
    main()
