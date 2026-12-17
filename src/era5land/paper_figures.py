"""Tables behind the manuscript's figures, read from the protocol's result files.

Each function takes the JSON documents written by `scripts/verify_protocol.py` and
`scripts/compare_arms.py` (Figs. 3, 4, 8) or by `scripts/verify_confirmatory.py` (Figs. 5, 7),
loaded as dicts, and returns plain rows; the plotting lives in
`scripts/make_paper_figures.py`. Figures and their sources: docs/cee_manuscript/
manuscript_plan.md §5. Daytime is the primary stratum (ADR 0017).
"""

from __future__ import annotations

from dataclasses import dataclass

PRIMARY = "daytime"


@dataclass(frozen=True)
class Interval:
    estimate: float
    lo: float
    hi: float


@dataclass(frozen=True)
class FidelityRow:
    city: str
    population: str  # "training" or "held_out"
    mae: float
    vs_single: Interval
    vs_ridge: Interval


def _ratios(comparison: dict, stratum: str) -> dict[str, Interval]:
    return {c: Interval(*v["mae_ratio"]) for c, v in comparison["strata"][stratum].items()}


def fidelity_rows(verdict: dict, single: tuple, ridge: tuple) -> list[FidelityRow]:
    """MAE of the delivered median per city, with its paired MAE ratio to a single member
    and to the ridge baseline. `single` and `ridge` are the (test, held-out) pairs of
    `compare_arms.py` reports; a city's population is the stage whose report holds it.
    Primary stratum only: the report's MAE is computed on it alone (`verify_protocol.py`)."""
    rows = []
    for population, s, r in zip(("training", "held_out"), single, ridge):
        vs_single, vs_ridge = _ratios(s, PRIMARY), _ratios(r, PRIMARY)
        for city, ratio in vs_single.items():
            rows.append(FidelityRow(city, population, verdict["mae"][city], ratio, vs_ridge[city]))
    return rows


@dataclass(frozen=True)
class BssRow:
    city: str
    threshold: float
    event_days: int
    bss: Interval | None  # None: fewer than MIN_EVENT_DAYS event days, not evaluated


def bss_rows(verdict: dict) -> list[BssRow]:
    """Brier skill against the hourly sample climatology per city and threshold, every
    threshold of the report kept: an unscored one carries its event days and no score.
    Primary stratum only: the report's event days are counted on it alone
    (`verify_protocol.py`)."""
    rows = []
    for city, scores in verdict["probabilistic"][PRIMARY].items():
        days = verdict["event_days"][city]["days"]
        for key in sorted(set(scores["scored"]) | set(scores["not_evaluated"]), key=float):
            scored = scores["scored"].get(key)
            bss = Interval(*scored["bss"]) if scored else None
            rows.append(BssRow(city, float(key), days[key], bss))
    return rows


# Verdict JSONs written before issue #1 (docs/research/*verdict*.json) name the reliability
# diagram's reference frequency with this key; read, never written.
LEGACY_FREQUENCY_KEY = "observed"  # vocab-legacy


@dataclass(frozen=True)
class Reliability:
    cities: tuple  # the cities that score the threshold and enter the pool
    forecast: list  # mean predicted probability per bin
    reference: list  # reference frequency per bin
    weight: list  # coverage-weighted pixel-hours per bin


def pooled_reliability(verdict: dict, cities, threshold: float, stratum: str = PRIMARY):
    """One reliability diagram for a population, pooled from the per-city diagrams of
    `verify_protocol.py`: each bin's mean forecast and reference frequency weighted by the
    bin's pixel-hours. Cities that do not score the threshold (fewer than MIN_EVENT_DAYS
    event days) are left out; None when none scores it. A bin empty everywhere is NaN."""
    key = f"{float(threshold)}"
    diagrams = []
    for city in cities:
        scored = verdict["probabilistic"][stratum][city]["scored"].get(key)
        if scored:
            diagrams.append((city, scored["diagram"]))
    if not diagrams:
        return None
    n = len(diagrams[0][1]["weight"])
    forecast, reference, weight = [], [], []
    for b in range(n):
        w = sum(d["weight"][b] for _, d in diagrams)
        weight.append(w)
        if w == 0:
            forecast.append(float("nan"))
            reference.append(float("nan"))
            continue
        forecast.append(sum(d["forecast"][b] * d["weight"][b] for _, d in diagrams) / w)
        reference.append(sum(_frequency(d)[b] * d["weight"][b] for _, d in diagrams) / w)
    return Reliability(tuple(c for c, _ in diagrams), forecast, reference, weight)


def _frequency(diagram: dict) -> list:
    """The reference frequency per bin, under either key (verdicts written before issue #1
    carry the legacy one)."""
    return diagram["reference"] if "reference" in diagram else diagram[LEGACY_FREQUENCY_KEY]


@dataclass(frozen=True)
class ArmRow:
    arm: str
    city: str
    criterion: int  # 1: spread at equal static distance; 2: discard gap (°C)
    value: Interval
    verdict: str  # the arm's verdict on that criterion, over all its cities
    collapse_ratio: float | None  # arm's spread over the delivered ensemble's; None for it


def arm_rows(verdicts: dict, stratum: str = PRIMARY) -> list[ArmRow]:
    """Criteria 1 and 2 of each arm on the place axis (exploratory), per held-out city, from
    `verify_protocol.py` reports keyed by the arm's display name, in the given order."""
    rows = []
    criteria = ((1, "criterion_1", "spread_at_equal_distance"), (2, "criterion_2", "gap"))
    for arm, report in verdicts.items():
        collapse = report.get("collapse")
        ratio = collapse["ratio"] if collapse else None
        for city in report[stratum]["criterion_1"]["cities"]:  # the report's city order
            for criterion, key, stat in criteria:
                block = report[stratum][key]
                v = block["cities"][city]
                rows.append(
                    ArmRow(
                        arm,
                        city,
                        criterion,
                        Interval(v[stat], v["lo"], v["hi"]),
                        block["verdict"],
                        ratio,
                    )
                )
    return rows


def densest_window(mask, size: int, stride: int) -> tuple:
    """Top-left corner of the `size`² window, on a `stride` grid inside the domain, holding
    the most True pixels of `mask`; on a tie, the first in row-major order. The crop rule of
    Fig. 2 (user, 2026-12-14): 512² px with the most reference pixels within ±1 °C of 38 °C."""
    import numpy as np

    mask = np.asarray(mask, dtype=np.int64)
    counts = np.pad(np.cumsum(np.cumsum(mask, 0), 1), ((1, 0), (1, 0)))
    h, w = mask.shape
    best, where = -1, (0, 0)
    for r in range(0, h - size + 1, stride):
        for c in range(0, w - size + 1, stride):
            n = (
                counts[r + size, c + size]
                - counts[r, c + size]
                - counts[r + size, c]
                + counts[r, c]
            )
            if n > best:
                best, where = n, (r, c)
    return where


# Figs. 5 and 7 read the confirmatory run's report (`scripts/verify_confirmatory.py`): the
# primary stratum's axes at the top level, every other stratum's under "secondary".


def _interval(v: dict, key: str = "ratio") -> Interval:
    return Interval(v[key], v["lo"], v["hi"])


def _confirmatory_block(verdict: dict, stratum: str, key: str) -> dict:
    return verdict[key] if stratum == PRIMARY else verdict["secondary"][stratum][key]


@dataclass(frozen=True)
class AxisRow:
    city: str
    population: str  # "training", "held_out" or "new"
    value: Interval
    days: int


def forcing_axis_rows(verdict: dict, stratum: str = PRIMARY) -> list[AxisRow]:
    """Criterion 1 on the forcing axis (spread under WRF-Italy over spread under ERA5-Land,
    same city and hours) per reference city, training cities first, in the report's order."""
    block = _confirmatory_block(verdict, stratum, "forcing_axis")
    return [
        AxisRow(city, population, _interval(v), v["days"])
        for population in ("training", "held_out")
        for city, v in block[population]["cities"].items()
    ]


@dataclass(frozen=True)
class NewCityRow(AxisRow):
    registered: Interval  # the registered ratio of mean spreads: no verdict


def new_city_rows(verdict: dict, stratum: str = PRIMARY) -> list[NewCityRow]:
    """Criterion 1 on the new-city axis per new city: the spread at equal static distance
    (the verdict's statistic) beside the registered ratio of mean spreads (no verdict)."""
    block = _confirmatory_block(verdict, stratum, "new_city_axis")
    registered = block["registered_ratio"]["cities"]
    return [
        NewCityRow(
            city,
            "new",
            _interval(v, "spread_at_equal_distance"),
            v["days"],
            _interval(registered[city]),
        )
        for city, v in block["cities"].items()
    ]


@dataclass(frozen=True)
class ErrorRow:
    city: str
    mae: float
    rmse: float
    bias: float


def error_rows(verdict: dict, stratum: str, side: str) -> list[ErrorRow]:
    """Errors of the delivered median against GLIDE-SOL run on the same forcing, per city,
    for one stratum and side ("wrf" or "era5land", which holds the reference cities only).
    Secondary: no interval and no verdict in the report."""
    return [
        ErrorRow(city, v["mae"], v["rmse"], v["bias"])
        for city, v in verdict["errors"][stratum][side].items()
    ]
