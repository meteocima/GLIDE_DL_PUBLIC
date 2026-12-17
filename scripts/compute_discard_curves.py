"""Discard curves of criterion 2 on the new cities, the data of the manuscript's Fig. 6.

    uv run python scripts/compute_discard_curves.py \\
        --run <work>/logs/issue55_confirmatory_20261214/W_wrf \\
        --verdict docs/research/issue55_confirmatory/verdict.json \\
        --out docs/cee_manuscript/figures/data/fig6_discard_curves.json

Reads the WRF-Italy side of the confirmatory run (`days.pkl`, the scorer's output that
`verify_confirmatory.py` read) and writes, per new city of the verdict, the daytime curves
of `protocol.discard_curves`: mean error retained when discarding by residual scale, by
ensemble spread, by the error itself and at random. Refuses to write if the gap of the
curves differs from the verdict's point estimate, so that the figure cannot drift from the
verdict it illustrates. CPU only; ~10 s, most of it loading the 695 MB pickle.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402

from src.era5land.digests import file_sha256  # noqa: E402
from src.era5land.protocol import DISCARD_FRACTIONS, discard_curves  # noqa: E402

PRIMARY = "daytime"
# The verdict stores the gap as computed; the curves recompute it with the same code and
# seeds, so any difference beyond rounding means another run or another rule.
TOLERANCE = 1e-12


def new_city_curves(days: dict, verdict: dict, fractions=DISCARD_FRACTIONS) -> dict:
    """Per new city of `verdict`'s criterion 2, its daytime discard curves from `days`
    (`{(stratum, city): CityDays}`); raises if a curve's gap is not the verdict's."""
    out = {}
    for city, v in verdict["criterion_2_new_cities"]["cities"].items():
        curves = discard_curves(days[(PRIMARY, city)].discard_days(), fractions)
        if abs(curves["gap"] - v["gap"]) > TOLERANCE:
            raise ValueError(
                f"{city}: the curves' gap {curves['gap']!r} is not the verdict's {v['gap']!r}"
            )
        out[city] = {k: np.asarray(c).tolist() for k, c in curves.items() if k != "gap"} | {
            "gap": curves["gap"],
            "lo": v["lo"],
            "hi": v["hi"],
            "days": v["days"],
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True, help="the WRF-Italy scoring run")
    ap.add_argument("--verdict", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    verdict = json.loads(args.verdict.read_text())
    days = pickle.loads((args.run / "days.pkl").read_bytes())
    meta = json.loads((args.run / "meta.json").read_text())
    curves = new_city_curves(days, verdict)
    report = {
        "stratum": PRIMARY,
        "fractions": DISCARD_FRACTIONS.tolist(),
        "cities": curves,
        "sources": {
            "days_pkl_sha256": file_sha256(args.run / "days.pkl"),
            "verdict_sha256": file_sha256(args.verdict),
            "checkpoints": meta["checkpoints"],
            "cycles": meta.get("cycles"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.out}: {', '.join(curves)}")


if __name__ == "__main__":
    main()
