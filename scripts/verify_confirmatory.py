"""The confirmatory verdicts of the verification protocol on the forecast cycles (ADR 0017,
amendments of 2026-10-27 and 2026-11-11; issue #55), from `scripts/evaluate_emulator.py
--stage forecast` runs of the delivered model and the cycles verifier's report:

    uv run python scripts/check_forecast_cycles.py --out runs/forecast_cycles_check.json
    uv run python scripts/verify_confirmatory.py --wrf runs/eval/ens_wrf \\
        --era5land runs/eval/ens_era5land --checks runs/forecast_cycles_check.json \\
        --out runs/eval/ens_confirmatory.json

- `--wrf`: every city on the agreed cycles under WRF-Italy forcing (`--forcing wrf`), the
  delivered model (arm `ensemble`) only;
- `--era5land`: the reference cities on the same cycles, positions and hours under
  ERA5-Land forcing (the forcing axis's other side, issue #54); without it the forcing axis
  is "not evaluated" and thesis (b) is not claimed;
- `--checks`: which cities qualify is recomputed from the verifier's per-cycle checks with
  the registered `AGREED_CYCLES` and `MIN_CYCLES` (`forecast_cycles.qualifying_cities`), not
  read from the report's own summary;
- `--place`: `scripts/verify_protocol.py`'s report of the same weights, whose place-axis
  verdicts are reported beside as exploratory;
- `--climatology`: the root of the reference cities' monthly reanalysis climatologies
  (`scripts/compute_pixel_climatology.py --months`, `fc`, 2013-2023), the BSS reference on
  the cycles (issue #58); a reference city missing a month its days need stops the report
  before anything is scored.

Thesis (b) is claimed only by a `--confirmatory` run on every agreed cycle; any other run is
reported as a development reading.

Writes criterion 1 on the forcing and new-city axes, criterion 2 on the new cities and the
thesis (b) rule (`confirmatory.confirmatory_verdict`), every secondary stratum (lead bands,
water, degraded hours, all hours, hot) without verdicts, the combined cell, the MAE per
stratum and city on both forcings, and the Brier score and reliability per threshold on
WRF forcing. With `--climatology`, the BSS of each reference city on WRF forcing against
the same city's reanalysis climatology for the same months and hours (ADR 0017,
"Verification references" and amendment of 2026-10-27), secondary and without verdict: read
per city and month-hour (`city_climatology`, the sample climatology's stand-in) and, when
the run was scored with `evaluate_emulator.py --climatology`, per pixel
(`pixel_climatology`); their probabilities fixed, their Brier terms resampled with the
forecast's. `hot` gets none (selected on the reference itself), water strata only the per-pixel
reading (`bss_readings`). Thresholds with fewer than
`MIN_EVENT_DAYS` event days are listed as not evaluated. The new cities have no reanalysis,
so no BSS (amendment of 2026-10-27).
"""

import argparse
import json
import pickle
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.climatology import (
    CYCLES_CLIMATOLOGY_VARIANT,
    CYCLES_CLIMATOLOGY_YEARS,
    MonthlyClimatologyReader,
)
from src.era5land.confirmatory import confirmatory_verdict, fixed_climatology_terms
from src.era5land.evaluation import jsonable
from src.era5land.forecast_cycles import (
    AGREED_CYCLES,
    MIN_CYCLES,
    CycleCheck,
    overlapping_cycles,
    qualifying_cities,
)
from src.era5land.protocol import (
    MIN_EVENT_DAYS,
    N_BOOTSTRAP,
    paired_brier_skill,
    reliability_from_bins,
    scored_thresholds,
)
from src.era5land.sampling import store_city
from src.utils.cee_protocol import CEE_THRESHOLDS, reference_city

# What the two sides must share to be paired: the same arm and weights, read at the same
# positions of the same cycles.
SHARED = ("arm", "checkpoints", "k", "seed", "patch", "cycles", "confirmatory")
# Only the delivered model is judged on the cycles (ADR 0017, third amendment of 2026-11-11).
DELIVERED_ARM = "ensemble"


def load(run: Path, forcing: str):
    meta = json.loads((run / "meta.json").read_text())
    if meta.get("stage") != "forecast" or meta.get("forcing") != forcing:
        sys.exit(
            f"--{forcing.replace('_', '-')} must be a forecast-stage run on {forcing} forcing; "
            f"{run} is stage {meta.get('stage')!r}, forcing {meta.get('forcing')!r}"
        )
    return pickle.loads((run / "days.pkl").read_bytes()), meta


def exploratory(place: Path, wrf_meta) -> dict:
    """The place-axis verdicts of `scripts/verify_protocol.py` for the same weights, reported
    beside the confirmatory ones (ADR 0017, second amendment of 2026-11-11)."""
    report = json.loads(place.read_text())
    if report["runs"]["train"].get("checkpoints") != wrf_meta.get("checkpoints"):
        sys.exit(f"{place} was produced by other weights than the cycles' run")
    return {
        "place_axis": report["daytime"]["criterion_1"]["verdict"],
        "criterion_2_held_out": report["daytime"]["criterion_2"]["verdict"],
    }


def check_pair(wrf_meta, era5land_meta):
    differ = [k for k in SHARED if wrf_meta.get(k) != era5land_meta.get(k)]
    if differ:
        sys.exit(f"the WRF and ERA5-Land runs differ in {differ}")


def load_checks(path: Path) -> list:
    return [
        CycleCheck(
            c["city"], datetime.strptime(c["issue_time"], "%Y-%m-%d %H"), list(c["problems"])
        )
        for c in json.loads(path.read_text())["checks"]
    ]


def probabilistic(days) -> dict:
    """Brier score and reliability per threshold of each city on WRF forcing (no BSS)."""
    out = {}
    for (stratum, city), d in days.items():
        terms = d.brier_terms().sum(axis=(0, 1))  # [K, 3]: weight, events, squared error
        reliability = reliability_from_bins(d.reliability_bins())
        out.setdefault(stratum, {})[city] = {
            t: {
                "brier": float(sq / w) if w > 0 else None,
                "event_rate": float(ev / w) if w > 0 else None,
                "reliability_term": rel,
                "diagram": {"forecast": f, "reference": r, "weight": wt},
            }
            for t, (w, ev, sq), (rel, f, r, wt) in zip(d.thresholds, terms, reliability)
        }
    return out


def bss_readings(stratum) -> tuple[tuple, str | None]:
    """Which climatology readings are a stratum's BSS reference, and why not when none:
    `hot` selects its pixel-hours on the reference itself, so no climatology is its
    reference; water is a subset of pixels, so the city's frequency over the population is
    not its climatology, while each pixel's still is; every other stratum selects by time
    alone (hours of the day, lead, degraded estimates), on the population's pixels."""
    if stratum == "hot":
        return (), "pixel-hours selected on the reference itself: no climatology is their reference"
    if "water" in stratum.split("|"):
        return ("pixel_climatology",), None
    return ("city_climatology", "pixel_climatology"), None


def brier_skill_scores(days, reader, with_pixel, n, seed) -> dict:
    """Per stratum and city on WRF forcing, the BSS against the reanalysis climatology of
    the same months and hours (`reader`, a `MonthlyClimatologyReader`), read per city and,
    when the run was scored with it, per pixel, where the stratum allows (`bss_readings`);
    for the thresholds with at least `MIN_EVENT_DAYS` event days. No verdict."""
    out = {}
    for (stratum, city), d in days.items():
        readings, reason = bss_readings(stratum)
        if reference_city(city) is None:
            reason = (
                "new city: no reanalysis, so no climatology and no BSS "
                "(ADR 0017, amendment of 2026-10-27)"
            )
        if reason:
            out.setdefault(stratum, {})[city] = {"reason": reason}
            continue
        event_days = d.event_days()
        scored = scored_thresholds(event_days)
        index = [d.thresholds.index(t) for t in scored]
        terms = d.brier_terms()[:, :, index]
        references = {}
        if "city_climatology" in readings:
            references["city_climatology"] = fixed_climatology_terms(
                d, lambda m, h, c=city: reader.city_frequency(c, m, h)
            )
        if "pixel_climatology" in readings and with_pixel:
            references["pixel_climatology"] = d.pixel_climatology_terms()
        skill = {
            name: paired_brier_skill(terms, ref[:, :, index], scored, n=n, seed=seed)
            for name, ref in references.items()
        }
        out.setdefault(stratum, {})[city] = {
            "scored": {t: {name: skill[name][t] for name in skill} for t in scored},
            "not_evaluated": {t: v for t, v in event_days.items() if t not in scored},
            "minimum_event_days": MIN_EVENT_DAYS,
        }
    return out


def climatology_reader(root, days, wrf_meta):
    """The monthly reanalysis climatology at `root`, refused before any score is computed if
    a reference city lacks a month its days need, or if the run was scored per pixel
    against another root."""
    reader = MonthlyClimatologyReader(
        root, CYCLES_CLIMATOLOGY_YEARS, CEE_THRESHOLDS, CYCLES_CLIMATOLOGY_VARIANT,
        patch=wrf_meta["patch"],
    )  # fmt: skip
    if wrf_meta.get("climatology") and wrf_meta.get("climatology_root") != str(root):
        sys.exit(
            f"the run was scored per pixel against the climatology at "
            f"{wrf_meta.get('climatology_root')}, not {root}"
        )
    cities = sorted({c for _, c in days if reference_city(c) is not None})
    months = sorted({date.fromisoformat(x).month for d in days.values() for x in d.dates()})
    if missing := reader.missing(cities, months):
        sys.exit(
            "no monthly climatology for "
            + ", ".join(f"{c} month {m} ({path})" for c, m, path in missing)
            + ": scripts/compute_pixel_climatology.py --months"
        )
    return reader


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--wrf", type=Path, required=True)
    ap.add_argument("--era5land", type=Path)
    ap.add_argument("--checks", type=Path, required=True)
    ap.add_argument("--place", type=Path, help="verify_protocol.py report of the same weights")
    ap.add_argument("--climatology", type=Path, help="monthly reanalysis climatologies' root")
    ap.add_argument("--n", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    wrf, wrf_meta = load(a.wrf, "wrf")
    if wrf_meta.get("arm") != DELIVERED_ARM:
        sys.exit(
            f"arm {wrf_meta.get('arm')!r}: only the delivered model ({DELIVERED_ARM}) is judged "
            "on the cycles; another arm needs a tagged amendment (ADR 0017, 2026-11-11)"
        )
    era5land, era5land_meta = load(a.era5land, "era5land") if a.era5land else (None, None)
    if era5land_meta is not None:
        check_pair(wrf_meta, era5land_meta)
    # a clean cycle the run did not score cannot make a city tested
    scored = {datetime.strptime(c, "%Y-%m-%d %H") for c in wrf_meta["cycles"]}
    checks = [c for c in load_checks(a.checks) if c.issue_time in scored]
    overlaps = [
        {"cycles": [f"{x:%Y-%m-%d %H}", f"{y:%Y-%m-%d %H}"], "dates": dates}
        for x, y, dates in overlapping_cycles(scored)
    ]
    if overlaps and wrf_meta.get("confirmatory"):
        sys.exit(
            f"the confirmatory run refuses cycles that share UTC dates ({overlaps}): the "
            "bootstrap's block is the date, so they would add into shared blocks; adding such "
            "cycles needs an amendment that decides the block (ADR 0017, issue #60)"
        )
    qualifying = qualifying_cities(checks, AGREED_CYCLES, MIN_CYCLES)
    qualifying = {axis: sorted(map(store_city, cities)) for axis, cities in qualifying.items()}
    agreed = [f"{c:%Y-%m-%d %H}" for c in AGREED_CYCLES]
    confirmatory = bool(wrf_meta.get("confirmatory")) and sorted(wrf_meta["cycles"]) == agreed
    reader = climatology_reader(a.climatology, wrf, wrf_meta) if a.climatology else None
    report = {
        "runs": {"wrf": wrf_meta, "era5land": era5land_meta},
        "agreed_cycles": agreed,
        "min_cycles": MIN_CYCLES,
        "qualifying": qualifying,
        # the bootstrap's block is the UTC date: these cycles add into shared blocks (#60)
        "overlapping_cycles": overlaps,
        **confirmatory_verdict(wrf, era5land, qualifying, n=a.n, seed=a.seed),
        "probabilistic": probabilistic(wrf),
    }
    if reader is not None:
        with_pixel = bool(wrf_meta.get("climatology"))
        report["bss"] = brier_skill_scores(wrf, reader, with_pixel, a.n, a.seed)
        report["bss_reference"] = {
            "root": str(a.climatology),
            "years": list(CYCLES_CLIMATOLOGY_YEARS),
            "variant": CYCLES_CLIMATOLOGY_VARIANT,
            "patch": reader.patch,
            "pixel_climatology": with_pixel,
            "role": "secondary, no verdict",
        }
    else:
        report["bss"] = {"reason": "not computed: pass --climatology (issue #58)"}
    if a.place:
        report["exploratory"] = exploratory(a.place, wrf_meta)
    if not confirmatory:
        report["thesis_b"] |= {
            "claimed": False,
            "reason": "not the confirmatory run on every agreed cycle: development reading",
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False))
    print("thesis (b):", "claimed" if report["thesis_b"]["claimed"] else "not claimed")
    for axis, v in report["thesis_b"]["verdicts"].items():
        print(f"  {axis}: {v}")


if __name__ == "__main__":
    main()
