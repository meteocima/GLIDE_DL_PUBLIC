"""Statistics and verdicts of the pre-registered verification protocol (ADR 0017).

Functions take plain arrays of pixel-hour values; grouping by city and day is the
caller's, because the bootstrap resamples days within a city.
"""

import numpy as np

N_BOOTSTRAP = 1000
DISCARD_FRACTIONS = np.linspace(0.0, 0.5, 51)  # 0-50 % discarded (ADR 0017)
# Pixel-hours of one day are strongly correlated, so a threshold's evidence is counted
# in days with an event, not in pixels (ADR 0017 amendment of 2026-10-15).
MIN_EVENT_DAYS = 10
RELIABILITY_BINS = 10  # equal-width bins of forecast probability
# Spread within σ classes: above this share of bootstrap replicates without a ratio for a
# class (its top or bottom spread cell empty), the class is not evaluated (issue #59).
MAX_DROPPED_SHARE = 0.05
# An arm whose mean spread on the training cities is below this share of the ensemble's
# has collapsed and gets no verdict (ADR 0017, amendments of 2026-11-07 and 2026-11-11).
COLLAPSE_THRESHOLD = 0.10


def probability_bin(p, bins=RELIABILITY_BINS) -> np.ndarray:
    """The equal-width bin of each forecast probability; p = 1 falls in the last bin."""
    return np.minimum((np.asarray(p) * bins).astype(int), bins - 1)


def discard_curve(error, key, fractions, seed=0, weight=None) -> np.ndarray:
    """Mean of `error` over the pixel-hours retained after discarding, for each fraction,
    that fraction with the largest `key` (a discard test, Haynes et al. 2023). Ties in
    `key` are broken at random: in array order they would discard the first days of the
    season whenever the key is constant (σ at its floor, a collapsed SDE spread).
    `weight` (default 1) is each pixel-hour's coverage weight (ADR 0017, Q34): fractions
    and means are of weight, a pixel-hour weighing 3 standing for three."""
    error, key = np.asarray(error, dtype=float), np.asarray(key, dtype=float)
    weight = np.ones_like(error) if weight is None else np.asarray(weight, dtype=float)
    shuffled = np.random.default_rng(seed).permutation(error.size)
    order = shuffled[np.argsort(-key[shuffled], kind="stable")]
    e, w = error[order], weight[order]
    # retained = everything after the first k: suffix sums give every fraction at once
    tail_we = np.append(np.cumsum((w * e)[::-1])[::-1], 0.0)
    tail_w = np.append(np.cumsum(w[::-1])[::-1], 0.0)
    # A pixel-hour is discarded when at least half of its weight lies inside the
    # fraction: with unit weights, f·n rounded half up, as before weights existed (up
    # to the half-to-even of Python's round). A pixel-hour is never split.
    midpoints = np.cumsum(w) - w / 2
    discarded = np.searchsorted(midpoints, np.asarray(fractions) * w.sum(), side="right")
    return tail_we[discarded] / tail_w[discarded]


def mixture_total_variance(spread, scale, nu, members):
    """The variance of the equal-weight Student-t mixture (law of total variance): the
    members' mean variance σ²·ν/(ν − 2) plus the variance of their medians, from the
    stored `spread` (SD of the medians, ddof 1) and `scale` (mean σ) of `members`
    members and their global `nu`. (mean σ)² stands for the mean of σ², which the
    stored fields cannot give: it is low by the members' variance of σ (ADR 0017's
    secondary of criterion 2, issue #40)."""
    nu = np.asarray(nu, dtype=float)
    factor = np.mean(nu / (nu - 2.0))
    spread, scale = np.asarray(spread, dtype=float), np.asarray(scale, dtype=float)
    return factor * scale**2 + (members - 1) / members * spread**2


def _weighted_classes(x, w, n_classes, rng):
    """Equal-weight classes of `x`: a value goes to the class holding the midpoint of its
    weight in the cumulative weight, the rule `discard_curve` cuts fractions by. Ties are
    broken at random, as there: in array order a σ at its floor would be classed by day."""
    shuffled = rng.permutation(x.size)
    order = shuffled[np.argsort(x[shuffled], kind="stable")]
    midpoints = np.cumsum(w[order]) - w[order] / 2
    classes = np.empty(x.size, dtype=int)
    classes[order] = np.minimum((midpoints / w.sum() * n_classes).astype(int), n_classes - 1)
    return classes


def spread_within_scale_classes(days, n_classes=5, n=N_BOOTSTRAP, seed=0) -> list:
    """ADR 0017's secondary of criterion 2 (reviewer A): does the spread find errors that
    σ does not? `days` as for `discard_area`, `(error, spread, scale, weight)`. The
    pixel-hours are cut into `n_classes` equal-weight classes of σ, and each class into
    `n_classes` equal-weight classes of spread; per σ class, the MAE of its top spread
    class over that of its bottom one (1 when the spread adds nothing to σ), with a 95 %
    interval from resampling days. Class edges are fixed on the whole sample; ties are
    classed at random. Also the weighted mean σ, spread and error of each σ class, and
    `dropped` of `replicates`: the replicates whose days leave the class's top or bottom
    spread cell empty, which have no ratio and are left out of the interval. A class with
    such a cell empty on the full sample, or with more than `MAX_DROPPED_SHARE` of the
    replicates dropped, has `status` "not evaluated" and a `reason` in place of
    `ratio`/`lo`/`hi` (issue #59; ADR 0017 clarification of 2026-11-23)."""
    sizes = [len(d[0]) for d in days]
    error, spread, scale, weight = (
        np.concatenate([np.asarray(d[i], dtype="float64") for d in days]) for i in range(4)
    )
    day = np.repeat(np.arange(len(days)), sizes)
    rng = np.random.default_rng(seed)
    scale_class = _weighted_classes(scale, weight, n_classes, rng)
    spread_class = np.empty_like(scale_class)
    for k in range(n_classes):
        inside = scale_class == k
        spread_class[inside] = _weighted_classes(spread[inside], weight[inside], n_classes, rng)
    # per day, σ class and spread class: weighted error, weight, spread, scale
    cell = (day * n_classes + scale_class) * n_classes + spread_class
    shape = (len(days), n_classes, n_classes)
    sums = {
        name: np.bincount(cell, weight * v, np.prod(shape)).reshape(shape)
        for name, v in (("error", error), ("weight", 1.0), ("spread", spread), ("scale", scale))
    }

    def ratios(day_idx):
        """Per σ class, top over bottom spread cell's MAE, and whether either cell is
        empty on these days (no ratio: NaN, never computed as 0/0)."""
        err, w = sums["error"][day_idx].sum(0), sums["weight"][day_idx].sum(0)
        empty = (w[:, -1] <= 0) | (w[:, 0] <= 0)
        nan = np.full(n_classes, np.nan)
        top = np.divide(err[:, -1], w[:, -1], out=nan.copy(), where=~empty)
        bottom = np.divide(err[:, 0], w[:, 0], out=nan.copy(), where=~empty)
        return top / bottom, empty

    drawn = [ratios(_draw(len(days), rng)) for _ in range(n)]
    samples, empty = np.array([r for r, _ in drawn]), np.array([e for _, e in drawn])
    estimate, empty_on_sample = ratios(np.arange(len(days)))
    total = {name: v.sum(axis=(0, 2)) for name, v in sums.items()}
    out = []
    for k in range(n_classes):
        # a replicate whose days leave this class's top or bottom spread cell empty has
        # no ratio: dropped and counted, the interval from the others (issue #59)
        kept = samples[~empty[:, k], k]
        dropped = n - kept.size
        if empty_on_sample[k]:
            reason = "the top or bottom spread cell is empty on the full sample: no ratio"
        elif dropped > MAX_DROPPED_SHARE * n:
            reason = (
                f"{dropped} of {n} replicates leave the top or bottom spread cell empty, "
                f"above {MAX_DROPPED_SHARE:.0%}"
            )
        else:
            reason = None
        # "status", not "verdict": a secondary has no verdict, and the confirmatory report
        # strips "verdict" from its secondary strata (`confirmatory._without_verdicts`)
        result = (
            {"status": "not evaluated", "reason": reason}
            if reason
            else dict(zip(("ratio", "lo", "hi"), _interval(estimate[k], kept)))
        )
        out.append(
            result
            | {
                "dropped": dropped,
                "replicates": n,
                "scale": float(total["scale"][k] / total["weight"][k]),
                "spread": float(total["spread"][k] / total["weight"][k]),
                "mae": float(total["error"][k] / total["weight"][k]),
            }
        )
    return out


def _weighted_ranks(x, w):
    """Mid-ranks of `x` with each value counted `w` times: tied values share the mean of
    the ranks their repetitions would take."""
    values, group = np.unique(x, return_inverse=True)
    group_weight = np.bincount(group, w, len(values))
    before = np.cumsum(group_weight) - group_weight
    return (before + (group_weight + 1.0) / 2.0)[group]


def weighted_rank_correlation(x, y, w) -> float:
    """Spearman's rank correlation of `x` and `y` with each pair counted `w` times (the
    coverage weights of ADR 0017, Q34, which stand for repetitions in the discard curve):
    the weighted Pearson correlation of the weighted mid-ranks."""
    x, y, w = (np.asarray(v, dtype="float64") for v in (x, y, w))
    rx, ry = _weighted_ranks(x, w), _weighted_ranks(y, w)
    mx, my = np.average(rx, weights=w), np.average(ry, weights=w)
    cov = np.average((rx - mx) * (ry - my), weights=w)
    return float(
        cov / np.sqrt(np.average((rx - mx) ** 2, weights=w) * np.average((ry - my) ** 2, weights=w))
    )


def verdict(intervals: dict, bound: float) -> str:
    """ADR 0017's verdict from per-city 95 % intervals `{city: (lo, hi)}`: "pass" if every
    interval lies strictly above `bound` (1 for a spread ratio, 0 for a discard gap),
    "fail" if none does, "mixed" otherwise (the claim is then not made), "not evaluated"
    without cities."""
    if not intervals:
        return "not evaluated"
    above = [lo > bound for lo, _ in intervals.values()]
    return "pass" if all(above) else "fail" if not any(above) else "mixed"


def spread_collapse(arm_totals: dict, ensemble_totals: dict) -> dict:
    """ADR 0017's floor on the spread's level. Inputs are `{city: [days, 2]}` per-day
    `(weighted sum of the spread, weight)` (`CityDays.totals("spread")`) of the training
    cities, test stage, one stratum (daytime for the reading). Each mean is pooled over
    every pixel-hour of every city, not a mean of city means. `collapsed` when the arm's
    mean is below `COLLAPSE_THRESHOLD` of the ensemble's."""

    def pooled(totals, side):
        parts = [np.asarray(t, float).reshape(-1, 2) for t in totals.values()]
        stacked = np.concatenate(parts) if parts else np.zeros((0, 2))
        weight = stacked[:, 1].sum()
        mean = stacked[:, 0].sum() / weight if weight > 0 else np.nan
        if not np.isfinite(mean):
            raise ValueError(f"the {side}'s mean spread is not finite: no collapse can be read")
        return float(mean)

    arm, ensemble = pooled(arm_totals, "arm"), pooled(ensemble_totals, "ensemble")
    if ensemble <= 0:
        raise ValueError("the ensemble's mean spread is 0: no collapse can be read against it")
    ratio = arm / ensemble
    return {
        "arm_spread": arm,
        "ensemble_spread": ensemble,
        "ratio": ratio,
        "threshold": COLLAPSE_THRESHOLD,
        "collapsed": bool(ratio < COLLAPSE_THRESHOLD),
    }


def _draw(n_days, rng):
    """Indices of days drawn with replacement, as many as there are."""
    return rng.integers(n_days, size=n_days)


def _resample(days, rng):
    return [days[i] for i in _draw(len(days), rng)]


def _interval(estimate, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(estimate), float(lo), float(hi)


def day_totals(day_arrays) -> np.ndarray:
    """`[n_days, 2]`: the sum and the count of each day's pixel-hour values, which is all a
    ratio of means needs. `CityDays.totals` gives the same columns weighted (weighted
    sum, total weight; ADR 0017 Q34), without keeping the pixel-hours."""
    return np.array([(np.sum(d, dtype="float64"), np.size(d)) for d in day_arrays], dtype="float64")


def _mean(totals, idx):
    return totals[idx, 0].sum() / totals[idx, 1].sum()


def spread_ratio(held_days, train_days: dict, n=N_BOOTSTRAP, seed=0):
    """R_c of criterion 1 along place: the mean epistemic spread of a held-out city over
    the mean over the training cities' pooled pixel-hours (each city weighs its
    pixel-hours, as in training), each given as per-day totals (`day_totals`), with a 95 %
    interval from resampling days within each city."""
    held_days = np.asarray(held_days, dtype="float64")
    train = [np.asarray(d, dtype="float64") for d in train_days.values()]

    def ratio(held_idx, train_idx):
        weighted_sum = sum(t[i, 0].sum() for t, i in zip(train, train_idx))
        total_weight = sum(t[i, 1].sum() for t, i in zip(train, train_idx))
        return _mean(held_days, held_idx) / (weighted_sum / total_weight)

    rng = np.random.default_rng(seed)
    everything = (np.arange(len(held_days)), [np.arange(len(t)) for t in train])
    samples = [
        ratio(_draw(len(held_days), rng), [_draw(len(t), rng) for t in train]) for _ in range(n)
    ]
    return _interval(ratio(*everything), samples)


def distance_groups(train_histogram, n_groups):
    """The groups of distance of criterion 1's spread at equal distance (ADR 0017, revision
    of 2026-11-11), from the training cities' pooled `[bins, 2]` histogram (weighted
    spread, weight per fine bin of distance): `n_groups` quantiles of the training weight.
    Each bin holding training weight goes to the group holding the middle of its weight,
    every other bin to the group of its nearest such bin (one below on a tie), so every
    group a city reaches has a training spread. Returns each bin's group and the training
    cities' mean spread per group (NaN only in groups no bin reaches)."""
    spread, weight = np.asarray(train_histogram, dtype="float64").T
    total = weight.sum()
    if not total > 0:
        raise ValueError("the training cities carry no weight on this distance")
    filled = np.flatnonzero(weight)
    middle = (np.cumsum(weight) - weight / 2) / total
    filled_group = np.minimum((middle[filled] * n_groups).astype(int), n_groups - 1)
    bins = np.arange(len(weight))
    right = np.clip(np.searchsorted(filled, bins), 0, len(filled) - 1)
    left = np.clip(right - 1, 0, len(filled) - 1)
    nearest = np.where(bins - filled[left] <= filled[right] - bins, left, right)
    group = filled_group[nearest]
    group_weight = np.bincount(group, weight, n_groups)
    curve = np.full(n_groups, np.nan)
    np.divide(np.bincount(group, spread, n_groups), group_weight, out=curve, where=group_weight > 0)
    return group, curve


def expected_spread(histogram, group, curve) -> float:
    """The mean spread a city with this `[bins, 2]` histogram would have if its spread were
    the training cities' at each of its distances (`distance_groups`)."""
    weight = np.asarray(histogram, dtype="float64")[:, 1]
    reached = np.bincount(group, weight, len(curve))
    return float((reached[reached > 0] * curve[reached > 0]).sum() / weight.sum())


def spread_at_equal_distance(held_days, train_days: dict, n_groups=10, n=N_BOOTSTRAP, seed=0):
    """Criterion 1's primary statistic on the place and new-city axes (ADR 0017, revision
    of 2026-11-11): a city's mean spread over the mean it would have with the training
    cities' spread at each of its distances (`distance_groups`, `expected_spread`), i.e.
    its spread at equal distance from the training data over theirs. Inputs are per-day
    `[days, bins, 2]` histograms (`CityDays.distance_days`); the 95 % interval resamples
    days within each city, as `spread_ratio`, and the groups are formed again in every
    replicate from the training weight it draws. Days with no weight on the distance add
    nothing to either mean and are set aside before resampling, so that no replicate
    draws a city without weight."""

    def weighted(days):
        days = np.asarray(days, dtype="float64").reshape(-1, *np.shape(days)[-2:])
        return days[days[..., 1].sum(axis=-1) > 0]

    held = weighted(held_days)
    train = [t for t in map(weighted, train_days.values()) if len(t)]
    if not train:
        raise ValueError("the training cities carry no weight on this distance")

    def statistic(held_idx, train_idx):
        pooled = sum(t[i].sum(axis=0) for t, i in zip(train, train_idx))
        city = held[held_idx].sum(axis=0)
        group, curve = distance_groups(pooled, n_groups)
        return city[:, 0].sum() / city[:, 1].sum() / expected_spread(city, group, curve)

    if not len(held):
        raise ValueError("the held-out city carries no weight on this distance")
    rng = np.random.default_rng(seed)
    everything = (np.arange(len(held)), [np.arange(len(t)) for t in train])
    samples = [
        statistic(_draw(len(held), rng), [_draw(len(t), rng) for t in train]) for _ in range(n)
    ]
    return _interval(statistic(*everything), samples)


def _mean_gap(gap, fractions) -> float:
    """The mean of a discard-curve gap over `fractions` (trapezoid area over their range)."""
    trapezoid = ((gap[1:] + gap[:-1]) * np.diff(fractions)).sum() / 2
    return float(trapezoid / (fractions[-1] - fractions[0]))


def discard_area(days, fractions=DISCARD_FRACTIONS, n=N_BOOTSTRAP, seed=0):
    """Criterion 2 on one held-out city: the area between the discard curve ordered by
    residual scale and the one ordered by epistemic spread over `fractions`, divided by
    the range of fractions, i.e. their mean gap in °C (positive when the spread finds the
    errors better), with a 95 % interval from resampling days. `days` is a list of
    `(abs_error, spread, residual_scale[, weight])` arrays of the pixel-hours to score
    (weight: the coverage weight of ADR 0017, Q34); the caller
    selects them (daytime, 2022-2023, any subsample fixed in ADR 0017), since every
    replicate sorts them all."""

    def area(sample):
        error, spread, scale, *weight = (np.concatenate(x) for x in zip(*sample))
        w = weight[0] if weight else None
        gap = discard_curve(error, scale, fractions, weight=w) - discard_curve(
            error, spread, fractions, weight=w
        )
        return _mean_gap(gap, fractions)

    rng = np.random.default_rng(seed)
    return _interval(area(days), [area(_resample(days, rng)) for _ in range(n)])


def discard_curves(days, fractions=DISCARD_FRACTIONS) -> dict:
    """The discard curves behind `discard_area`'s point estimate, for a figure: the mean
    error retained at each fraction when discarding by residual scale ("scale"), by spread
    ("spread"), by the error itself ("error", the best possible) and at random ("random",
    the sample's mean error), and their "gap", scale minus spread averaged over
    `fractions`, which equals `discard_area`'s estimate. `days` as in `discard_area`, whose
    replicates do not call this function: two more curves per replicate would cost time for
    nothing; `scripts/compute_discard_curves.py` checks the two agree."""
    error, spread, scale, *weight = (np.concatenate(x) for x in zip(*days))
    w = weight[0] if weight else np.ones_like(error)
    curves = {
        "scale": discard_curve(error, scale, fractions, weight=w),
        "spread": discard_curve(error, spread, fractions, weight=w),
        "error": discard_curve(error, error, fractions, weight=w),
        "random": np.full(len(fractions), np.average(error, weights=w)),
    }
    return curves | {"gap": _mean_gap(curves["scale"] - curves["spread"], fractions)}


def scale_discard_gain(days, fractions=DISCARD_FRACTIONS, n=N_BOOTSTRAP, seed=0):
    """How well the residual scale σ alone finds the errors (issue #57; one member has no
    spread, so criterion 2 does not apply): the area between the unordered discard curve,
    i.e. the sample's mean error at every fraction, and the curve ordered by σ, over
    `fractions`, divided by their range: the mean gap in °C, positive when σ finds the
    errors. 95 % interval from resampling days. `days` as in `discard_area` (the spread
    is not read)."""

    def area(sample):
        error, _, scale, *weight = (np.concatenate(x) for x in zip(*sample))
        w = weight[0] if weight else np.ones_like(error)
        gap = np.average(error, weights=w) - discard_curve(error, scale, fractions, weight=w)
        return _mean_gap(gap, fractions)

    rng = np.random.default_rng(seed)
    return _interval(area(days), [area(_resample(days, rng)) for _ in range(n)])


def paired_spread_ratio(forecast_days, reanalysis_days, n=N_BOOTSTRAP, seed=0):
    """Criterion 1 along forcing for one city: the mean epistemic spread under forecast
    forcing over that under ERA5-Land, both as per-day totals (`day_totals`) of the same
    valid days in the same order; days are resampled jointly, so that only the forcing
    differs. The same paired ratio of means compares two arms on one evaluation sample
    (their errors' totals: the MAE ratio of `scripts/compare_arms.py`)."""
    forecast, reanalysis = (
        np.asarray(d, dtype="float64") for d in (forecast_days, reanalysis_days)
    )
    if forecast.shape != reanalysis.shape or not np.array_equal(forecast[:, 1], reanalysis[:, 1]):
        raise ValueError("the two forcings must cover the same days and pixel-hours")

    def ratio(idx):
        return _mean(forecast, idx) / _mean(reanalysis, idx)

    rng = np.random.default_rng(seed)
    days = len(forecast)
    samples = [ratio(_draw(days, rng)) for _ in range(n)]
    return _interval(ratio(np.arange(days)), samples)


def paired_pooled_spread_ratio(city_days, train_days: dict, n=N_BOOTSTRAP, seed=0):
    """Registered R of the new-city axis (ADR 0017, amendment of 2026-10-27; issue #35):
    the mean ensemble spread on a new city over the mean on the training cities pooled by
    weight (each city weighs its pixel-hours, as in `spread_ratio`), all under forecast
    forcing on the same cycles. Since the revision of 2026-11-11 it is reported beside the
    primary statistic (`spread_at_equal_distance`), with no verdict of its own.

    Every side is per-day `[sum, weight]` rows (`day_totals`, or `CityDays.totals`, whose
    weights are coverage weights) with its own weight per day; the days are resampled
    jointly, one draw for the city and every training city, as the forcing axis does. The
    rows must be the same dates in the same order: only their number is checked, so the
    caller aligns the sides on their dates, a date one side did not score being a `[0, 0]`
    row. As in `spread_ratio`, a replicate whose drawn days all weigh zero on one side
    gives NaN, and so does the interval."""
    city = np.asarray(city_days, dtype="float64")
    sides = [np.asarray(d, dtype="float64") for d in train_days.values()]
    if not sides:
        raise ValueError("no training city")
    if any(s.shape != city.shape for s in sides):
        raise ValueError("the city and the training cities must have the same number of days")
    train = np.sum(sides, axis=0)

    def ratio(idx):
        return _mean(city, idx) / _mean(train, idx)

    rng = np.random.default_rng(seed)
    days = len(city)
    samples = [ratio(_draw(days, rng)) for _ in range(n)]
    return _interval(ratio(np.arange(days)), samples)


def scored_thresholds(event_days: dict, minimum=MIN_EVENT_DAYS) -> list:
    """The thresholds a population can score: those with at least `minimum` days with a
    reference pixel-hour above them (`CityDays.event_days`); the others are reported as
    not evaluated, with their count."""
    return [t for t, days in event_days.items() if days >= minimum]


def bin_sums(p, y, weight=None, bins=RELIABILITY_BINS) -> np.ndarray:
    """`[bins, 3]`: per equal-width probability bin, the total weight, the weighted
    forecast and the weighted events (`weight` default 1, the coverage weight of ADR
    0017 Q34)."""
    p, y = np.asarray(p, dtype="float64"), np.asarray(y, dtype="float64")
    w = np.ones_like(p) if weight is None else np.asarray(weight, dtype="float64")
    k = probability_bin(p, bins)
    return np.stack([np.bincount(k, v, bins) for v in (w, w * p, w * y)], axis=-1)


def reliability_term(p, y, bins=RELIABILITY_BINS, weight=None) -> float:
    """The reliability term of the Brier score (Murphy 1973): over equal-width bins of
    the forecast probability, the squared gap between the mean forecast and the reference
    frequency, weighted by the share of forecasts in the bin."""
    return reliability_from_bins(bin_sums(p, y, weight, bins)[None, None])[0][0]


def recalibration_needed(days, n=N_BOOTSTRAP, seed=0, bins=RELIABILITY_BINS):
    """ADR 0017's recalibration trigger for one threshold, from per-day `(p, y[, weight])`
    of the training cities in the validation year: their reliability term against
    its distribution under a perfectly reliable forecast with the same probabilities
    (consistency resampling, Bröcker and Smith 2007), each replicate drawing days with
    replacement and outcomes y* ~ Bernoulli(p). Returns `(reliability term, null 95th percentile,
    needed)`. The null draws outcomes independently within a day, where real events are
    spatially correlated: its spread is too narrow, which errs towards recalibrating."""
    days = [tuple(np.asarray(x, dtype="float64") for x in d) for d in days]
    p_days = [d[0] for d in days]
    w_days = [d[2] if len(d) > 2 else np.ones_like(d[0]) for d in days]
    rel = reliability_term(
        np.concatenate(p_days), np.concatenate([d[1] for d in days]), bins, np.concatenate(w_days)
    )
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n):
        idx = _draw(len(p_days), rng)
        p = np.concatenate([p_days[i] for i in idx])
        w = np.concatenate([w_days[i] for i in idx])
        null.append(reliability_term(p, rng.uniform(size=p.size) < p, bins, w))
    p95 = float(np.percentile(null, 95))
    return rel, p95, rel > p95


def brier_skill(terms, thresholds=None, n=N_BOOTSTRAP, seed=0) -> dict:
    """Brier skill score per threshold against the sample climatology of the verified
    period per hour of the day (ADR 0017), from `CityDays.brier_terms` `[days, 24, K, 3]`
    (total weight, weighted events, weighted squared probability error), with a 95 %
    interval from resampling days. The climatology is recomputed on each replicate's
    days, as the sample climatology of that period. For binary outcomes the climatology's
    Brier score at hour h is c_h(1 − c_h), c_h the weighted event frequency. A replicate
    whose days hold no event has no skill (NaN) and is left out of the interval. Returns
    `{threshold: (bss, lo, hi)}` (thresholds by index if not given)."""
    terms = np.asarray(terms, dtype="float64")
    keys = list(thresholds) if thresholds is not None else list(range(terms.shape[2]))
    if not keys:
        return {}

    def bss(idx):
        t = terms[idx].sum(axis=0)  # [24, K, 3]
        weight, events, error = t[..., 0], t[..., 1], t[..., 2]
        c = np.divide(events, weight, out=np.zeros_like(events), where=weight > 0)
        clim = (weight * c * (1 - c)).sum(axis=0)
        # no event (or only events) in the period: the climatology is certain and the
        # skill undefined, NaN, left out of the percentiles
        skill = np.full(clim.shape, np.nan)
        np.divide(error.sum(axis=0), clim, out=skill, where=clim > 0)
        return 1.0 - skill

    rng = np.random.default_rng(seed)
    days = len(terms)
    estimate = bss(np.arange(days))
    samples = np.array([bss(_draw(days, rng)) for _ in range(n)])
    lo, hi = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    return {k: (float(estimate[j]), float(lo[j]), float(hi[j])) for j, k in enumerate(keys)}


def reliability_from_bins(bins) -> list:
    """Per threshold, from `CityDays.reliability_bins` `[days, K, bins, 3]` (total weight,
    weighted forecast, weighted events per probability bin): the reliability term of the
    Brier score (Murphy 1973) and the reliability diagram's points, as
    `[(rel, mean forecast [bins], reference frequency [bins], weight [bins])]`; empty bins
    are NaN with weight 0."""
    total = np.asarray(bins, dtype="float64").sum(axis=0)  # [K, bins, 3]
    out = []
    for per_bin in total:
        weight, forecast_sum, event_sum = per_bin[:, 0], per_bin[:, 1], per_bin[:, 2]
        used = weight > 0
        forecast = np.full(weight.shape, np.nan)
        frequency = np.full(weight.shape, np.nan)
        forecast[used] = forecast_sum[used] / weight[used]
        frequency[used] = event_sum[used] / weight[used]
        rel = float((weight[used] * (forecast[used] - frequency[used]) ** 2).sum() / weight.sum())
        out.append((rel, forecast, frequency, weight))
    return out


def paired_brier_skill(terms, reference_terms, thresholds, n=N_BOOTSTRAP, seed=0) -> dict:
    """Brier skill of an arm against a reference arm (the single member for the ensemble,
    ADR 0017 "Verification references"), from both arms' `CityDays.brier_terms` over the
    same evaluation sample: 1 − BS / BS_reference per threshold, with a 95 % interval from
    resampling days jointly, so that only the arms differ."""
    a, b = (np.asarray(t, dtype="float64") for t in (terms, reference_terms))
    if a.shape != b.shape or not np.array_equal(a[..., :2], b[..., :2]):
        raise ValueError("the two arms must be scored on the same days, pixels and events")
    if not len(thresholds):
        return {}

    def skill(idx):
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 - a[idx, ..., 2].sum(axis=(0, 1)) / b[idx, ..., 2].sum(axis=(0, 1))

    rng = np.random.default_rng(seed)
    days = len(a)
    estimate = skill(np.arange(days))
    samples = np.array([skill(_draw(days, rng)) for _ in range(n)]).reshape(n, -1)
    lo, hi = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    return {t: (float(estimate[j]), float(lo[j]), float(hi[j])) for j, t in enumerate(thresholds)}
