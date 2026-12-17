"""Where the residual scale sits at its floor (issue #50; ADR 0017, revision of
2026-11-11): per stratum, city and landuse class, the share of pixel-hours whose
residual scale (the members' mean σ) is below σ_min + tolerance, and the MAE on and off
those, on criterion 2's thinned pixels of an `evaluate_emulator.py` run, and over every
class (`"all"`). Reported, not used to retune.

    uv run python scripts/scale_floor_by_landuse.py --run runs/eval/ens_val \\
        --out runs/eval/ens_val_floor.json

σ_min is read from the run's checkpoints (`hyper_parameters.model.sigma_min`); members
with different floors, or without one recorded, are refused. Classes as in CONTEXT.md
("Landuse"). The run must have been scored after #50 (the thinned pixels carry their
landuse); `--dump-members` runs carry none and are refused.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.emulator import read_checkpoint  # noqa: E402
from src.era5land.evaluation import jsonable  # noqa: E402

TOLERANCES = (1e-5, 1e-4, 1e-3)  # °C above σ_min


def sigma_min_of(checkpoints) -> float:
    floors = set()
    for path in checkpoints:
        floor = read_checkpoint(path)["hyper_parameters"]["model"].get("sigma_min")
        if floor is None:
            raise SystemExit(f"{path} records no sigma_min")
        floors.add(float(floor))
    if len(floors) != 1:
        raise SystemExit(f"the run's checkpoints have different sigma_min: {sorted(floors)}")
    return floors.pop()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    meta = json.loads((a.run / "meta.json").read_text())
    if meta["stage"] != "val":
        print(f"warning: a {meta['stage']} run; issue #50 asks for the 2021 validation year")
    if meta["arm"] == "ridge":
        raise SystemExit("the ridge has no residual scale floor (constant Gaussian σ)")
    sigma_min = sigma_min_of(meta["checkpoints"])
    days = pickle.loads((a.run / "days.pkl").read_bytes())
    strata = {}
    for (stratum, city), d in sorted(days.items()):
        strata.setdefault(stratum, {})[city] = d.scale_floor_by_landuse(sigma_min, TOLERANCES)
    report = {
        "run": str(a.run),
        "arm": meta["arm"],
        "stage": meta["stage"],
        "years": meta.get("years"),
        "sigma_min": sigma_min,
        "tolerances": list(TOLERANCES),
        "strata": strata,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
