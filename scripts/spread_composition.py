"""Criterion 1 of ADR 0017 by composition (issue #42, exploratory): each city's ratio of
mean ensemble spread to the training cities' pooled mean, split into the part its mix
of distances from the training data explains (`composition`) and its spread at equal
distance (`within`), for both distances (statics per pixel, conditioning per hour), every
stratum and each number of distance groups. Reads the two scored runs
`verify_protocol.py` reads (their `days.pkl`); descriptive, no interval. Criterion 1's
primary statistic, the spread at equal static distance with its day-block interval
and verdict, is
`verify_protocol.py`'s (ADR 0017, revision of 2026-11-11; issue #51).

    uv run python scripts/spread_composition.py --train runs/eval/ens_test \\
        --held runs/eval/ens_held --out runs/eval/ens_spread_composition.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from verify_protocol import PRIMARY, SECONDARY, by_city, check_pair, load  # noqa: E402

from src.era5land.evaluation import DISTANCE_KINDS, jsonable, spread_composition


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--train", type=Path, required=True, help="test-stage run (training cities)")
    ap.add_argument("--held", type=Path, required=True, help="held_out-stage run")
    ap.add_argument("--groups", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    (train, train_meta), (held, held_meta) = load(a.train), load(a.held)
    check_pair(train_meta, held_meta)
    report = {"runs": {"train": str(a.train), "held": str(a.held)}}
    for stratum in (PRIMARY, *SECONDARY):
        t, h = by_city(train, stratum), by_city(held, stratum)
        report[stratum] = {
            kind: {str(n): spread_composition(t, h, kind, n) for n in a.groups}
            for kind in DISTANCE_KINDS
            if any(d.distance_histogram(kind)[:, 1].sum() > 0 for d in (t | h).values())
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False))
    for kind, by_groups in report[PRIMARY].items():
        result = by_groups[str(a.groups[0])]
        print(f"{PRIMARY}, {kind}, {a.groups[0]} groups")
        for city, v in result["cities"].items():
            print(
                f"  {city:8s} ratio {v['ratio']:.3f} = composition {v['composition']:.3f}"
                f" x within {v['within']:.3f}   median distance {v['p50']:.2f}"
            )


if __name__ == "__main__":
    main()
