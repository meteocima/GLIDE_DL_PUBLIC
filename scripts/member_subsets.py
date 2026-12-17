"""ADR 0008's M = 4 check (issue #41): criteria 1 and 2 of ADR 0017 on every subset of
two or more ensemble members, from two member dumps of `scripts/evaluate_emulator.py
--dump-members` (the training cities over the test years, the held-out cities over the
same years).

    uv run python scripts/member_subsets.py --train runs/eval/ens_test_members \\
        --held runs/eval/ens_held_members --out runs/eval/ens_member_subsets.json

A dump keeps each member's μ and σ on the pixel-hours criterion 2 sorts (one every 4 rows
and columns of each core), so criterion 2 of the full set is exactly the published one,
while criterion 1 is computed on that thinned sample rather than on every scored pixel.
Bootstrap on the primary stratum (daytime) only, one process per subset and held-out
city. Also reported:

- per subset, the mean ensemble spread on each held-out city and on the training cities
  pooled (R_c is a ratio, so a level that grows with M cancels out of it);
- per subset and held-out city, the rank correlation of the ensemble spread with the
  residual scale on criterion 2's sample, with its coverage weights
  (`protocol.weighted_rank_correlation`): when it is high the two discard curves must
  nearly coincide, whatever M is;
- by number of members, the mean, minimum and maximum over subsets of R_c, the gap and
  the mean spread;
- with `--published` (the `verify_protocol.py` report of the same members), whether the
  full set's criterion 2 equals the published one exactly, city by city.

Workers read the scored runs from a module global, so the pools fork.
"""

import argparse
import itertools
import json
import multiprocessing
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from verify_protocol import PRIMARY, check_pair  # noqa: E402 (scripts/ is on the path)

from src.era5land.evaluation import jsonable, place_axis, score_members
from src.era5land.protocol import N_BOOTSTRAP, verdict, weighted_rank_correlation

FORK = multiprocessing.get_context("fork")  # the workers inherit _RUNS

_RUNS = {}  # stage -> {subset: {city: CityDays}}, inherited by the forked workers


def subsets_of(m):
    return [c for k in range(2, m + 1) for c in itertools.combinations(range(m), k)]


def score_shard(path, subsets):
    saved = pickle.loads(Path(path).read_bytes())
    out = {}
    for subset in subsets:
        days = score_members(saved, subset)
        out[subset] = {c: d for (s, c), d in days.items() if s == PRIMARY}
    return out


def score_run(run, subsets, pool):
    """`{subset: {city: CityDays}}` of a dump, shards merged in order."""
    merged = {s: {} for s in subsets}
    shards = sorted(run.glob("members_*.pkl"))
    if not shards:
        raise FileNotFoundError(f"no members_*.pkl in {run}")
    for part in pool.map(score_shard, shards, itertools.repeat(subsets)):
        for subset, cities in part.items():
            for city, days in cities.items():
                if city in merged[subset]:
                    merged[subset][city].merge(days)
                else:
                    merged[subset][city] = days
    return merged


def judge(subset, city, n, seed):
    train, held = _RUNS["test"][subset], _RUNS["held_out"][subset][city]
    report = place_axis(train, {city: held}, n=n, seed=seed)
    _, spread, scale, weight = (np.concatenate(x) for x in zip(*held.discard_days()))
    return subset, city, report, weighted_rank_correlation(spread, scale, weight)


def mean_spread(cities) -> float:
    """The weighted mean ensemble spread over the thinned pixel-hours of `cities`."""
    totals = np.concatenate([d.totals("spread") for d in cities])
    return float(totals[:, 0].sum() / totals[:, 1].sum())


def summary(values) -> dict:
    return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}


def by_size(entries) -> dict:
    """Per number of members: R_c, the gap and the mean spread over its subsets."""
    out = {}
    for m in sorted({e["members"] for e in entries.values()}):
        group = [e for e in entries.values() if e["members"] == m]
        cities = sorted(group[0]["criterion_2"]["cities"])
        out[str(m)] = {
            "subsets": len(group),
            "criterion_1_ratio": {
                c: summary([e["criterion_1"]["cities"][c]["ratio"] for e in group]) for c in cities
            },
            "criterion_2_gap": {
                c: summary([e["criterion_2"]["cities"][c]["gap"] for e in group]) for c in cities
            },
            "mean_spread": {
                c: summary([e["mean_spread"][c] for e in group]) for c in [*cities, "training"]
            },
        }
    return out


def published_check(full, published) -> dict:
    """City by city, whether the full set's criterion 2 (gap and interval) equals the
    published one exactly."""
    theirs = published[PRIMARY]["criterion_2"]["cities"]
    ours = full["criterion_2"]["cities"]
    keys = ("gap", "lo", "hi")
    return {c: all(ours[c][k] == theirs[c][k] for k in keys) for c in ours}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--train", type=Path, required=True, help="test-stage member dump")
    p.add_argument("--held", type=Path, required=True, help="held_out-stage member dump")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=N_BOOTSTRAP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--published", type=Path, help="verify_protocol.py report to check against")
    # 11 subsets of four members × 3 held-out cities: one bootstrap job each
    p.add_argument("--procs", type=int, default=33)
    a = p.parse_args()

    metas = [json.loads((r / "meta.json").read_text()) for r in (a.train, a.held)]
    if not all(m.get("dump_members") for m in metas):
        raise ValueError("both runs must be member dumps (evaluate_emulator.py --dump-members)")
    check_pair(*metas)
    subsets = subsets_of(len(metas[0]["checkpoints"]))
    with ProcessPoolExecutor(a.procs, mp_context=FORK) as pool:
        _RUNS["test"] = score_run(a.train, subsets, pool)
        _RUNS["held_out"] = score_run(a.held, subsets, pool)
    held_cities = sorted(_RUNS["held_out"][subsets[-1]])
    with ProcessPoolExecutor(a.procs, mp_context=FORK) as pool:  # after _RUNS is complete
        jobs = [pool.submit(judge, s, c, a.n, a.seed) for s in subsets[::-1] for c in held_cities]
        results = [f.result() for f in jobs]

    report = {
        "runs": {str(r): m for r, m in zip((a.train, a.held), metas)},
        "stratum": PRIMARY,
        "n_bootstrap": a.n,
        "seed": a.seed,
        PRIMARY: {},
    }
    for subset in subsets:
        key = ",".join(map(str, subset))
        held_days = _RUNS["held_out"][subset]
        entry = {
            "members": len(subset),
            "mean_spread": {c: mean_spread([d]) for c, d in held_days.items()}
            | {"training": mean_spread(_RUNS["test"][subset].values())},
            "rank_correlation_spread_scale": {},
        }
        for criterion, bound in (("criterion_1", 1.0), ("criterion_2", 0.0)):
            cities = {c: r[criterion]["cities"][c] for s, c, r, _ in results if s == subset}
            intervals = {c: (v["lo"], v["hi"]) for c, v in cities.items()}
            entry[criterion] = {
                "verdict": verdict(intervals, bound),
                "bound": bound,
                "cities": cities,
            }
        for s, c, _, rho in results:
            if s == subset:
                entry["rank_correlation_spread_scale"][c] = rho
        report[PRIMARY][key] = entry
    report["by_size"] = by_size(report[PRIMARY])
    if a.published is not None:
        published = json.loads(a.published.read_text())
        full = ",".join(map(str, subsets[-1]))  # every member
        report["published_check"] = published_check(report[PRIMARY][full], published)
    a.out.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
