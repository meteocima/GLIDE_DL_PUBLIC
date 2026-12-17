"""The two secondaries ADR 0017 declared under criterion 2 (reviewer A; issue #40), from
`scripts/evaluate_emulator.py` runs of an arm with a spread (the ensemble, or a comparator
of issue #45, whose mixture is its samples of one checkpoint):

- the spread within classes of σ (quintiles): per σ quintile, the MAE of the top spread
  quintile over that of the bottom one (`protocol.spread_within_scale_classes`), for
  every city of every run given;
- the discard curve by the total variance of the mixture against the curve by σ alone, as
  the mean gap over 0-50 % (`protocol.discard_area` with the total variance in place of
  the spread; positive when the total variance finds the errors better), on the held-out
  cities only, as criterion 2 itself; and, as a sensitivity ordering, the issue's
  shorthand σ̄² + spread² (`--n-sensitivity` replicates).

The runs must share members, positions, variant and years, as for `verify_protocol.py`.

    uv run python scripts/criterion2_secondaries.py --train runs/eval/ens_test \\
        --held runs/eval/ens_held --out runs/eval/ens_c2_secondaries.json

The total variance is `protocol.mixture_total_variance` of the thinned pixel-hours'
stored spread and mean σ, with each member's global ν read from the checkpoints the run
names (`mixture_members`). The stored fields hold the mean σ, not each member's, so
(mean σ)² stands for the mean of σ²: the README of `docs/research/ens_fc_v2_evaluation/` records how much that
changes the ranking. One process per (stratum, city): every bootstrap replicate of the
discard sorts all thinned pixel-hours of the city.
"""

import argparse
import json
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from verify_protocol import check_pair  # noqa: E402 (scripts/ is on the path when run)

from src.era5land.emulator import COMPARATOR_SAMPLES, MEMBER_SAMPLES, read_checkpoint
from src.era5land.evaluation import jsonable
from src.era5land.protocol import (
    N_BOOTSTRAP,
    discard_area,
    mixture_total_variance,
    spread_within_scale_classes,
)

_DAYS = {}  # (stratum, city) -> (axis, discard days); inherited by the forked workers


def member_nu(checkpoint) -> float:
    """The member's global ν, as `Emulator.nu` computes it: softplus(raw_nu) + ν_min."""
    ckpt = read_checkpoint(checkpoint)
    nu_min = ckpt["hyper_parameters"]["model"].get("nu_min", 2.0)
    return float(F.softplus(ckpt["state_dict"]["model.raw_nu"]) + nu_min)


def mixture_members(meta) -> list:
    """The ν of each component of the run's predictive mixture: one per checkpoint for the
    ensemble (each a member); for a comparator, its one checkpoint's ν once per sample the
    run drew, as `evaluate_emulator.py` recorded it (`mixture_size`, issue #48). A run
    written before that key existed was drawn with the current constants
    (`COMPARATOR_SAMPLES`) and is read with them, with a warning. An arm with
    no spread (one member, the ridge) is refused, as is an arm this does not know."""
    if meta["arm"] in MEMBER_SAMPLES:  # several stochastic members, each sampled (#62)
        nu = [member_nu(c) for c in meta["checkpoints"]]  # in the order they were sampled
        per = meta["mixture_size"] // len(nu)
        if per * len(nu) != meta["mixture_size"]:
            raise ValueError(f"{meta['mixture_size']} components over {len(nu)} members")
        return [v for v in nu for _ in range(per)]
    nu = [member_nu(c) for c in sorted(meta["checkpoints"])]
    if meta["arm"] == "ensemble" and len(nu) >= 2:
        return nu
    samples = COMPARATOR_SAMPLES.get(meta["arm"])
    if samples and "mixture_size" in meta:
        samples = meta["mixture_size"]
    elif samples:
        warnings.warn(
            f"meta.json has no mixture_size (written before issue #48): reading the "
            f"{meta['arm']} arm with today's {samples} samples",
            stacklevel=2,
        )
    if samples and samples >= 2 and len(nu) == 1:
        return nu * samples
    raise ValueError(f"the {meta['arm']} arm has no spread: the secondaries do not apply to it")


def shorthand_variance(spread, scale):
    """Issue #40's shorthand for the total variance, σ̄² + spread²: a sensitivity ordering
    that weighs the two terms 1:1 instead of ν/(ν − 2) : (M − 1)/M."""
    return scale**2 + spread**2


def secondaries(key, nu, n, n_sensitivity, seed):
    axis, days = _DAYS[key]
    result = {"axis": axis, "days": len(days)}
    result["within_scale_classes"] = spread_within_scale_classes(days, n=n, seed=seed)
    if axis == "held_out":
        by_total = [
            (error, mixture_total_variance(spread, scale, nu, len(nu)), scale, weight)
            for error, spread, scale, weight in days
        ]
        gap, lo, hi = discard_area(by_total, n=n, seed=seed)
        result["total_variance_discard"] = {"gap": gap, "lo": lo, "hi": hi}
        by_shorthand = [
            (error, shorthand_variance(spread, scale), scale, weight)
            for error, spread, scale, weight in days
        ]
        gap, lo, hi = discard_area(by_shorthand, n=n_sensitivity, seed=seed)
        result["shorthand_variance_discard"] = {"gap": gap, "lo": lo, "hi": hi}
    return key, result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--held", type=Path, required=True, help="held_out-stage run")
    p.add_argument("--train", type=Path, help="test-stage run (within-class secondary only)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=N_BOOTSTRAP)
    p.add_argument(
        "--n-sensitivity", type=int, default=200, help="replicates of the shorthand ordering"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--procs", type=int, default=9)
    a = p.parse_args()

    runs = [r for r in (a.train, a.held) if r is not None]
    metas = [json.loads((r / "meta.json").read_text()) for r in runs]
    if a.train is not None:
        check_pair(*metas)  # stages, members, positions, variant and years shared
    elif metas[0]["stage"] != "held_out":
        raise ValueError(f"--held must be a held_out-stage run, not {metas[0]['stage']}")
    nu = mixture_members(metas[-1])

    for run, meta in zip(runs, metas):
        for (stratum, city), days in pickle.loads((run / "days.pkl").read_bytes()).items():
            _DAYS[stratum, city] = (meta["stage"], days.discard_days())
    # the largest populations first, so that the longest jobs do not start last
    keys = sorted(_DAYS, key=lambda k: -sum(len(d[0]) for d in _DAYS[k][1]))
    with ProcessPoolExecutor(a.procs) as pool:
        futures = [pool.submit(secondaries, k, nu, a.n, a.n_sensitivity, a.seed) for k in keys]
        results = dict(f.result() for f in futures)

    report = {
        "runs": {str(r): m for r, m in zip(runs, metas)},
        "nu": nu,
        "variance_factor": sum(v / (v - 2.0) for v in nu) / len(nu),
        "n_bootstrap": a.n,
        "n_bootstrap_sensitivity": a.n_sensitivity,
        "seed": a.seed,
    }
    for (stratum, city), result in sorted(results.items()):
        report.setdefault(stratum, {})[city] = result
    a.out.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
