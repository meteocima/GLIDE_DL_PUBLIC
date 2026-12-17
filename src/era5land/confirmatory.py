"""The confirmatory verdicts of the verification protocol on the forecast cycles (ADR 0017,
amendments of 2026-10-27 and 2026-11-11, issue #55).

Inputs are the `{(stratum, city): CityDays}` of `scripts/evaluate_emulator.py --stage
forecast` runs of the delivered model: every city on the cycles under WRF-Italy forcing, and
the reference cities on the same cycles, positions and hours under ERA5-Land forcing (the
forcing axis's other side, issue #54). Every stratum but `UNPAIRED` is decided by the
WRF-Italy sample (`evaluation._cycle_strata`), so both sides score the same pixel-hours. Which cities are tested comes from
`forecast_cycles.qualifying_cities` (at least `MIN_CYCLES` clean agreed cycles); a city
below it is described, with its statistics and no verdict.
"""

import datetime as dt

import numpy as np

from src.era5land import protocol
from src.era5land.evaluation import equal_distance_axis
from src.era5land.sampling import store_city
from src.utils.cee_protocol import CEE_HELD_OUT_CITIES, CEE_TRAINING_CITIES

PRIMARY = "daytime"
# What decides thesis (b) (ADR 0017, second amendment of 2026-11-11): all three must pass.
THESIS_B = ("forcing_axis", "new_city_axis", "criterion_2_new_cities")
TRAINING = frozenset(map(store_city, CEE_TRAINING_CITIES))
REFERENCE_CITIES = TRAINING | frozenset(map(store_city, CEE_HELD_OUT_CITIES))
# Strata whose pixels each side selects on its own reference: the forcing axis cannot pair them.
UNPAIRED = ("hot",)


def _failing(cities: dict, bound: float) -> list:
    return sorted(c for c, v in cities.items() if not v["lo"] > bound)


def _verdict(cities: dict, bound: float) -> dict:
    intervals = {c: (v["lo"], v["hi"]) for c, v in cities.items()}
    return {
        "verdict": protocol.verdict(intervals, bound),
        "bound": bound,
        "failing": _failing(cities, bound),
        "cities": cities,
    }


def forcing_axis(wrf: dict, era5land: dict, tested, n, seed) -> dict:
    """Criterion 1 along forcing: per reference city, the spread under WRF-Italy over the spread
    under ERA5-Land on the same days and pixel-hours (`protocol.paired_spread_ratio`). The
    verdict reads the `tested` cities, every city in the rule's terms and the training and
    held-out cities apart; the others are `described`. "not evaluated" without the
    ERA5-Land side or without a tested city."""
    if not era5land:
        return {
            "verdict": "not evaluated",
            "reason": "no ERA5-Land side on the cycles' dates (issue #54)",
        }
    ratios = {}
    both = set(wrf) & set(era5land) & REFERENCE_CITIES
    empty = sorted(c for c in both if not (wrf[c].dates() and era5land[c].dates()))
    for city in sorted(both - set(empty)):
        r, lo, hi = protocol.paired_spread_ratio(
            wrf[city].totals("spread"), era5land[city].totals("spread"), n=n, seed=seed
        )
        ratios[city] = {"ratio": r, "lo": lo, "hi": hi, "days": len(wrf[city].dates())}
    if missing := [c for c in tested if c not in ratios and c not in empty]:
        raise ValueError(f"tested cities {missing} have no days on both sides")
    cities = {c: v for c, v in ratios.items() if c in tested}
    described = {c: v for c, v in ratios.items() if c not in tested}
    if not cities:
        return {
            "verdict": "not evaluated",
            "reason": "no city tested",
            "described": described,
            "empty": empty,
        }
    return _verdict(cities, 1.0) | {
        "empty": empty,
        "training": _verdict({c: v for c, v in cities.items() if c in TRAINING}, 1.0),
        "held_out": _verdict({c: v for c, v in cities.items() if c not in TRAINING}, 1.0),
        "described": described,
    }


def confirmatory_verdict(
    wrf: dict, era5land: dict | None, qualifying: dict, n=protocol.N_BOOTSTRAP, seed=0
) -> dict:
    """The confirmatory report from the two runs' days (see the module docstring) and the
    cities that qualify per axis (`{"forcing": [...], "new_city": [...]}`, any spelling).
    Raises if the ERA5-Land side lacks a paired stratum of a tested city: the runs then do
    not read the same positions and hours."""
    era5land = era5land or {}
    strata = sorted({s for s, _ in wrf})
    w = {s: _stratum(wrf, s) for s in strata}
    e = {s: _stratum(era5land, s) for s in strata}
    forcing = [store_city(c) for c in qualifying["forcing"]]
    new = [store_city(c) for c in qualifying["new_city"]]
    if era5land:
        unpaired = [
            (s, c)
            for s in strata
            if s not in UNPAIRED
            for c in forcing
            if c in w[s] and c not in e[s]
        ]
        if unpaired:
            raise ValueError(f"the ERA5-Land side lacks {unpaired}: the two runs do not pair")
    errors = {
        s: {"wrf": _errors(w[s], n, seed), "era5land": _errors(e[s], n, seed)} for s in strata
    }
    spreads = [d.totals("spread") for d in (*w[PRIMARY].values(), *e[PRIMARY].values())]
    if not all(np.isfinite(t).all() for t in spreads):
        return {
            "criteria": "not applicable",
            "reason": "this arm has no epistemic spread",
            "thesis_b": {"claimed": False, "verdicts": {}},
            "errors": errors,
        }

    def axes(s):
        if s in UNPAIRED:
            paired = {"reason": f"{s} pixel-hours are selected on each side's own reference"}
        else:
            paired = forcing_axis(w[s], e[s], forcing, n, seed)
        return {
            "forcing_axis": paired,
            "new_city_axis": new_city_axis(w[s], forcing, new, n, seed),
            "criterion_2_new_cities": criterion_2_new_cities(w[s], new, n, seed),
        }

    report = axes(PRIMARY)
    verdicts = {axis: report[axis]["verdict"] for axis in THESIS_B}
    report["thesis_b"] = {
        "claimed": all(v == "pass" for v in verdicts.values()),
        "verdicts": verdicts,
    }
    report["combined_cell"] = combined_cell(w[PRIMARY], e[PRIMARY], n, seed)
    report["secondary"] = {s: _without_verdicts(axes(s)) for s in strata if s != PRIMARY}
    report["errors"] = errors
    return report


def _stratum(days: dict, stratum: str) -> dict:
    return {city: d for (s, city), d in days.items() if s == stratum}


def _errors(cities: dict, n, seed) -> dict:
    """Per city, the secondary errors on the cycles (ADR 0017, amendment of 2026-10-27):
    MAE, RMSE, bias (median − reference; None for days scored without the error moments)
    and criterion 2's discard gap, without a verdict."""
    out = {}
    for city, days in cities.items():
        if not days.dates():  # no scored pixel-hour in this stratum
            out[city] = None
            continue
        t = days.totals("error")
        moments = days.error_moments()
        signed, squared, weight = moments.sum(axis=0) if moments is not None else (0, 0, 0)
        g, lo, hi = protocol.discard_area(days.discard_days(), n=n, seed=seed)
        out[city] = {
            "mae": float(t[:, 0].sum() / t[:, 1].sum()) if t[:, 1].sum() > 0 else None,
            "rmse": float(np.sqrt(squared / weight)) if weight > 0 else None,
            "bias": float(signed / weight) if weight > 0 else None,
            "discard_gap": {"gap": g, "lo": lo, "hi": hi},
        }
    return out


def _without_verdicts(x):
    """A secondary stratum's statistics: everything but what reads as a verdict."""
    if isinstance(x, dict):
        return {k: _without_verdicts(v) for k, v in x.items() if k not in ("verdict", "failing")}
    return x


def combined_cell(forecast: dict, era5land: dict, n, seed) -> dict:
    """Both changes at once (ADR 0017, amendment of 2026-10-27): each held-out city under
    WRF-Italy over the training cities under ERA5-Land, a ratio of means on unpaired
    populations (`protocol.spread_ratio`). Secondary, no verdict."""
    train = {c: d.totals("spread") for c, d in era5land.items() if c in TRAINING}
    if not train:
        return {"reason": "no training city under ERA5-Land"}
    cities = {}
    for city, days in forecast.items():
        if city in REFERENCE_CITIES - TRAINING:
            r, lo, hi = protocol.spread_ratio(days.totals("spread"), train, n=n, seed=seed)
            cities[city] = {"ratio": r, "lo": lo, "hi": hi, "days": len(days.dates())}
    return {"cities": cities}


def _training_side(forecast: dict, forcing_tested) -> dict:
    """The new-city axis's reference: the training cities under WRF-Italy that qualify."""
    return {c: d for c, d in forecast.items() if c in TRAINING and c in forcing_tested}


def _new_cities(forecast: dict) -> list:
    return sorted(c for c in forecast if c not in REFERENCE_CITIES)


def new_city_axis(forecast: dict, forcing_tested, tested, n, seed) -> dict:
    """Criterion 1 on the new-city axis: each new city's spread at equal static distance
    from the training data over the training cities' spread, both under WRF-Italy on the same
    cycles (`evaluation.equal_distance_axis`, days resampled within each city, as built in
    issue #51), with the registered ratio of means beside it (`registered_ratio`)."""
    train = _training_side(forecast, forcing_tested)
    new = _new_cities(forecast)
    if missing := [c for c in tested if c not in forecast]:
        raise ValueError(f"tested new cities {missing} have no days")
    described = {c: forecast[c] for c in new if c not in tested}
    out = equal_distance_axis(train, {c: forecast[c] for c in tested}, n=n, seed=seed)
    if not tested:
        out = out | {"verdict": "not evaluated", "reason": "no new city tested"}
    out["failing"] = _failing(out.get("cities", {}), 1.0)
    out["described"] = equal_distance_axis(train, described, n=n, seed=seed).get("cities", {})
    out["registered_ratio"] = registered_ratio(
        {c: forecast[c] for c in new if forecast[c].dates()}, train, n, seed
    )
    return out


def _aligned_spread(cities: dict) -> dict:
    """Per city, the per-day spread totals on the union of the cities' dates, a date a city
    lacks counting `(0, 0)`: the sides `protocol.paired_pooled_spread_ratio` draws jointly."""
    dates = sorted(set().union(*(d.dates() for d in cities.values())))
    out = {}
    for city, days in cities.items():
        by_date = dict(zip(days.dates(), days.totals("spread")))
        out[city] = np.array([by_date.get(d, (0.0, 0.0)) for d in dates]).reshape(-1, 2)
    return out


def registered_ratio(new: dict, train: dict, n, seed) -> dict:
    """The registered R of the new-city axis (ADR 0017, amendment of 2026-10-27; secondary
    since the revision of 2026-11-11, no verdict): each new city's mean spread over the
    training cities' pooled mean, both under WRF-Italy, the cycles' days drawn jointly
    (`protocol.paired_pooled_spread_ratio`, issue #35)."""
    if not new or not train:
        return {"reason": "no new city or no training city with scored days"}
    cities = {}
    for city, days in new.items():
        aligned = _aligned_spread({city: days, **train})
        own = aligned.pop(city)
        r, lo, hi = protocol.paired_pooled_spread_ratio(own, aligned, n=n, seed=seed)
        cities[city] = {"ratio": r, "lo": lo, "hi": hi, "days": len(own)}
    return {"cities": cities}


def criterion_2_new_cities(forecast: dict, tested, n, seed) -> dict:
    """Criterion 2 on the new cities (ADR 0017, second amendment of 2026-11-11): the area
    between the discard curves by residual scale and by spread, against 0, with "spread
    within σ classes" beside it; new cities below the minimum are described."""
    gaps, within = {}, {}
    empty = [c for c in _new_cities(forecast) if not forecast[c].dates()]
    for city in (c for c in _new_cities(forecast) if c not in empty):
        discard = forecast[city].discard_days()
        g, lo, hi = protocol.discard_area(discard, n=n, seed=seed)
        gaps[city] = {"gap": g, "lo": lo, "hi": hi, "days": len(discard)}
        within[city] = protocol.spread_within_scale_classes(discard, n=n, seed=seed)
    cities = {c: v for c, v in gaps.items() if c in tested}
    out = _verdict(cities, 0.0) if cities else {"verdict": "not evaluated", "bound": 0.0}
    return out | {
        "empty": empty,
        "described": {c: v for c, v in gaps.items() if c not in tested},
        "spread_within_scale_classes": within,
    }


def fixed_climatology_terms(days, frequency) -> np.ndarray:
    """`days.brier_terms()` with the Brier sum of a fixed climatology in place of the
    forecast's: the cycles' BSS reference, the same city's reanalysis climatology for the
    same month and hour (ADR 0017 "Verification references"; issue #58). `frequency(month,
    hour)` gives its probability `[K]` per threshold. A probability c constant over a
    day-hour's pixels has Brier sum Σ w (c − e)² = c² W − 2 c E + E, from the total weight W
    and the weighted events E the terms already hold, so no per-pixel field is needed."""
    terms = days.brier_terms().copy()
    for i, date in enumerate(days.dates()):
        month = dt.date.fromisoformat(date).month
        for hour in np.flatnonzero(terms[i, :, :, 0].sum(axis=1) > 0):
            c = np.asarray(frequency(month, int(hour)), dtype="float64")
            weight, events = terms[i, hour, :, 0], terms[i, hour, :, 1]
            terms[i, hour, :, 2] = c**2 * weight - 2 * c * events + events
    return terms
