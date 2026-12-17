"""Criteria 1 (place axis) and 2 of the pre-registered protocol (ADR 0017) from two
`scripts/evaluate_emulator.py` runs of the same arm: the training cities over the test
years (`--stage test`) and the held-out cities over the same years (`--stage held_out
--years 2022 2023`).

    uv run python scripts/verify_protocol.py --train runs/eval/ens_test \\
        --held runs/eval/ens_held --out runs/eval/ens_verdict.json

Criterion 1 is read on the spread at equal static distance from the training data
(`equal_distance_axis`, 10 quantiles of the training weight, 95 % day-block interval;
ADR 0017, revision of 2026-11-11), "not evaluated" for runs scored without `--distance`
or before issue #51; the registered R_c is reported beside it as
`criterion_1_registered_ratio`, without a verdict.

Reports the primary stratum (daytime) with verdicts, and the secondary strata (all hours,
hot pixel-hours) with the same statistics, marked secondary. Also the days with events per
threshold and which thresholds each city can score (`MIN_EVENT_DAYS`), the daytime
MAE per city, per stratum, city and scored threshold the Brier skill score against the hourly
sample climatology (and, if the runs were scored with `--climatology`, against the
per-pixel, per-hour climatology: the secondary reference) and the reliability term and
diagram, the example-figure hour
(`select_example`, held-out cities, all hours) and, if the runs carried a distance model,
the spread per decile of distance from the training data. An arm without spread gets
every score but the criteria ("not applicable"). A comparator (`mc_dropout`, `sde`) needs
`--ensemble-run`, the ensemble's test-stage run over the same years: if the comparator's
mean daytime spread on the training cities is below 10 % of the ensemble's it has
collapsed (ADR 0017's floor on the spread's level, `protocol.spread_collapse`), and both
criteria are reported without a verdict. An `ensemble` arm (LOCO) may pass it too; the
delivered ensemble is its own reference. Nothing in a run's `meta.json` tells LOCO from the
delivered ensemble, so for LOCO the flag is the reader's to pass. The forcing axis needs forecast cycles with aligned physics (issue #20);
until a city has five, the report records it as not evaluated.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


from src.era5land.emulator import COMPARATOR_SAMPLES, MEMBER_SAMPLES
from src.era5land.evaluation import (
    DISTANCE_KINDS,
    NoExampleHour,
    NoSpreadError,
    equal_distance_axis,
    jsonable,
    place_axis,
    select_example,
    spread_by_distance,
)
from src.era5land.protocol import (
    MIN_EVENT_DAYS,
    N_BOOTSTRAP,
    brier_skill,
    paired_brier_skill,
    reliability_from_bins,
    scored_thresholds,
    spread_collapse,
)

PRIMARY, SECONDARY = "daytime", ("all", "hot")

# Arms whose spread comes from sampling one model: their spread may collapse, so they are
# read against the ensemble's (`--ensemble-run`, ADR 0017's floor on the spread's level).
SAMPLED_ARMS = (*COMPARATOR_SAMPLES, *MEMBER_SAMPLES)


def load(run: Path):
    return pickle.loads((run / "days.pkl").read_bytes()), json.loads(
        (run / "meta.json").read_text()
    )


# What two runs must share to be compared: the same arm and weights, read at the same
# positions of the same store over the same years.
SHARED = (
    "arm", "checkpoints", "mixture_size", "ridge_sha256", "k", "seed", "variant", "years",
    "climatology", "stride", "probe",
)  # fmt: skip


def check_pair(train_meta, held_meta):
    if train_meta["stage"] != "test" or held_meta["stage"] != "held_out":
        raise ValueError(
            f"--train must be a test-stage run and --held a held_out run; got "
            f"{train_meta['stage']} and {held_meta['stage']}"
        )
    differ = meta_differences(train_meta, held_meta, SHARED)
    if differ:
        raise ValueError(
            f"the two runs differ in {differ}: pass --years 2022 2023 to the held-out run?"
        )
    warn_if_development(train_meta, held_meta)


# What the ensemble's run must share with the arm's training-cities run for the two mean
# spreads to be over the same pixel-hours: the same positions, cores, store and years.
REFERENCE_SHARED = ("years", "variant", "k", "seed", "patch", "cities")


def check_ensemble_reference(train_meta, ensemble_meta):
    """`--ensemble-run` must be the ensemble's test-stage run on the same sample as the
    arm's training-cities run, or the two spreads are not comparable. Which ensemble (the
    new one, ADR 0017) is not checked: its checkpoints are recorded in the report."""
    differ = meta_differences(train_meta, ensemble_meta, REFERENCE_SHARED)
    if ensemble_meta["arm"] != "ensemble" or ensemble_meta["stage"] != "test" or differ:
        raise ValueError(
            f"--ensemble-run is not the ensemble's test-stage run on the arm's sample: arm "
            f"{ensemble_meta['arm']}, stage {ensemble_meta['stage']}, differs in {differ}"
        )
    warn_if_development(ensemble_meta)


def meta_differences(a, b, keys) -> list:
    return [k for k in keys if sorted_if_list(a.get(k)) != sorted_if_list(b.get(k))]


def warn_if_development(*metas):
    if any(m.get("max_batches") is not None for m in metas):
        print("warning: a development run (--max-batches) is not a protocol result")


def daytime_spread(days):
    """`{city: per-day spread totals}` of the primary stratum: `spread_collapse`'s input."""
    return {c: d.totals("spread") for c, d in by_city(days, PRIMARY).items()}


def sorted_if_list(v):
    return sorted(v) if isinstance(v, list) else v


def mean_of(totals):
    return float(totals[:, 0].sum() / totals[:, 1].sum()) if len(totals) else None


def probabilistic_scores(days, n, seed, with_climatology):
    """Brier skill against the hourly sample climatology and the reliability term and
    diagram, for each threshold the population can score (≥ `MIN_EVENT_DAYS` event days);
    the others are listed as not evaluated with their count."""
    scored = scored_thresholds(days.event_days())
    index = [days.thresholds.index(t) for t in scored]
    skill = brier_skill(days.brier_terms()[:, :, index], scored, n=n, seed=seed)
    # the secondary reference, when the runs were scored with --climatology
    pixel_skill = (
        paired_brier_skill(
            days.brier_terms()[:, :, index],
            days.pixel_climatology_terms()[:, :, index],
            scored,
            n=n,
            seed=seed,
        )
        if with_climatology
        else {}
    )
    reliability = reliability_from_bins(days.reliability_bins()[:, index])
    return jsonable(
        {
            "scored": {
                t: {
                    "bss": skill[t],
                    "bss_pixel_climatology": pixel_skill.get(t),
                    "reliability_term": rel,
                    "diagram": {"forecast": f, "reference": r, "weight": w},
                }
                for t, (rel, f, r, w) in zip(scored, reliability)
            },
            "not_evaluated": {t: v for t, v in days.event_days().items() if t not in scored},
        }
    )


def by_city(days, stratum):
    return {city: d for (s, city), d in days.items() if s == stratum}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--held", type=Path, required=True)
    ap.add_argument("--n", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ensemble-run", type=Path, help="the ensemble's test-stage run")
    a = ap.parse_args()

    (train, train_meta), (held, held_meta) = load(a.train), load(a.held)
    check_pair(train_meta, held_meta)
    report = {"arm": train_meta["arm"], "runs": {"train": train_meta, "held": held_meta}}
    collapse = None
    if a.ensemble_run is None and train_meta["arm"] in SAMPLED_ARMS:
        raise SystemExit(
            f"a {train_meta['arm']} run needs --ensemble-run (the ensemble's test-stage run): "
            "its spread is read against the ensemble's (ADR 0017's floor on the spread's level)"
        )
    if a.ensemble_run is not None:
        if train_meta["arm"] not in (*SAMPLED_ARMS, "ensemble"):
            raise SystemExit(
                f"a {train_meta['arm']} run has no spread: there is nothing to read against "
                "--ensemble-run"
            )
        ensemble, ensemble_meta = load(a.ensemble_run)
        check_ensemble_reference(train_meta, ensemble_meta)
        report["runs"]["ensemble"] = ensemble_meta
        collapse = spread_collapse(daytime_spread(train), daytime_spread(ensemble))
        report["collapse"] = collapse | {"stratum": PRIMARY}
    for stratum in (PRIMARY, *SECONDARY):
        t, h = by_city(train, stratum), by_city(held, stratum)
        try:
            result = place_axis(t, h, n=a.n, seed=a.seed)
        except NoSpreadError as e:
            report[stratum] = {"criteria": "not applicable", "reason": str(e)}
            continue
        # Criterion 1 is read at equal static distance (ADR 0017, revision of 2026-11-11);
        # the registered R_c stays beside it, without a verdict.
        result["criterion_1_registered_ratio"] = result.pop("criterion_1")
        result["criterion_1_registered_ratio"].pop("verdict")
        result["criterion_1"] = equal_distance_axis(t, h, n=a.n, seed=a.seed)
        result["role"] = "primary" if stratum == PRIMARY else "secondary, no verdict"
        if stratum != PRIMARY:
            for c in ("criterion_1", "criterion_2"):
                result[c].pop("verdict")
        elif collapse and collapse["collapsed"]:
            for c in ("criterion_1", "criterion_2"):
                result[c]["verdict"] = "not evaluated"
                result[c]["reason"] = (
                    f"spread collapsed: {collapse['ratio']:.1%} of the ensemble's, below "
                    f"{collapse['threshold']:.0%} (ADR 0017)"
                )
        report[stratum] = result
    report["forcing_axis"] = {
        "verdict": "not evaluated",
        "reason": "no forecast cycles with physics aligned to the training reference (issue #20)",
    }
    both = {**by_city(train, PRIMARY), **by_city(held, PRIMARY)}
    report["mae"] = {city: mean_of(d.totals("error")) for city, d in both.items()}
    report["event_days"] = {
        city: {
            "days": {str(t): v for t, v in d.event_days().items()},
            "scored_thresholds": scored_thresholds(d.event_days()),
            "minimum": MIN_EVENT_DAYS,
        }
        for city, d in both.items()
    }
    report["probabilistic"] = {
        stratum: {
            city: probabilistic_scores(d, a.n, a.seed, bool(train_meta.get("climatology")))
            for city, d in {**by_city(train, stratum), **by_city(held, stratum)}.items()
        }
        for stratum in (PRIMARY, *SECONDARY)
    }
    try:
        report["example"] = select_example(by_city(held, "all"))
    except NoExampleHour as e:
        report["example"] = {"selected": None, "reason": str(e)}
    report["distance"] = {
        kind: jsonable(spread_by_distance(both, kind))
        for kind in DISTANCE_KINDS
        if any(d.distance_histogram(kind)[:, 1].sum() > 0 for d in both.values())
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False))
    for c in ("criterion_1", "criterion_2"):
        print(c, report[PRIMARY].get(c, {}).get("verdict", "not applicable"))


if __name__ == "__main__":
    main()
