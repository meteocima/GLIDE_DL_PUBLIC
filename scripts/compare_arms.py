"""An arm against its reference arm on the same evaluation sample (ADR 0017 "Verification
references"): the ensemble against the single member (probabilistic reference), any arm
against the ridge baseline ("if GLIDE-DL does not beat it, the network is not earning
its cost"). Both from `scripts/evaluate_emulator.py` runs of the same stage, cities,
years and positions.

    uv run python scripts/compare_arms.py --run runs/eval/ens_held \\
        --reference runs/eval/single_held --out runs/eval/ens_vs_single_held.json

Per stratum and city: the MAE ratio (arm / reference; below 1 is better) and, for each
threshold with at least `MIN_EVENT_DAYS` event days, the Brier skill against the
reference (1 − BS / BS_reference; above 0 is better), each with a 95 % interval from
resampling days jointly, so that only the arms differ.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.evaluation import jsonable
from src.era5land.protocol import (
    N_BOOTSTRAP,
    paired_brier_skill,
    paired_spread_ratio,
    scored_thresholds,
)

SHARED = ("stage", "cities", "years", "k", "seed", "variant")


def load(run: Path):
    meta = json.loads((run / "meta.json").read_text())
    return pickle.loads((run / "days.pkl").read_bytes()), meta


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--n", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    (arm, arm_meta), (ref, ref_meta) = load(a.run), load(a.reference)
    differ = [k for k in SHARED if arm_meta.get(k) != ref_meta.get(k)]
    if differ:
        raise ValueError(f"the two runs differ in {differ}: not the same evaluation sample")
    report = {"arm": arm_meta, "reference": ref_meta, "strata": {}}
    for key, days in arm.items():
        stratum, city = key
        reference = ref[key]
        scored = scored_thresholds(days.event_days())
        index = [days.thresholds.index(t) for t in scored]
        mae = paired_spread_ratio(
            days.totals("error"), reference.totals("error"), n=a.n, seed=a.seed
        )
        skill = paired_brier_skill(
            days.brier_terms()[:, :, index],
            reference.brier_terms()[:, :, index],
            scored,
            n=a.n,
            seed=a.seed,
        )
        report["strata"].setdefault(stratum, {})[city] = {
            "mae_ratio": mae,
            "brier_skill": {str(t): v for t, v in skill.items()},
            "not_evaluated": {str(t): n for t, n in days.event_days().items() if t not in scored},
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
