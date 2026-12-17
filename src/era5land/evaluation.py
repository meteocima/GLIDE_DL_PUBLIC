"""The evaluation sample of the verification protocol and its per-day accumulation
(ADR 0017, amendment of 2026-10-15).

Metrics and criteria are computed on a fixed sample of patches, not on reconstructed
full domains: per city and hour, `EVAL_PATCHES_PER_HOUR` patches at positions that are
a pure function of `(seed, city, hour)`, scored on their central `SCORED_CORE`² pixels
only, away from the patch edges where the emulator sees zero padding. Every arm
(ensemble, MC dropout, SDE, single-member arm, ridge) and both axes read the same
positions. Full domains are reconstructed only for the maps of the figures
(`blend_members`).
"""

import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.era5land import protocol
from src.era5land.ensemble import ensemble_fields
from src.era5land.forcing import SUN_OFFSET, conditioning_names, solar_geometry
from src.era5land.sampling import PatchDataset, store_city
from src.era5land.shadows import WATER
from src.era5land.statics import LANDUSE_CLASSES, channel_names
from src.era5land.target_store import HOURS
from src.utils.cee_protocol import CEE_THRESHOLDS

EVAL_PATCHES_PER_HOUR = 4
SCORED_CORE = 128  # central pixels of a 256-px patch: 64 px (192 m) from every edge
SCORED_FIELDS = ("error", "spread", "scale")  # kept per day, and thinned for criterion 2
DISCARD_THIN = 4  # criterion 2: one pixel every 4 rows and 4 columns of each scored core
HOT_THRESHOLD = 26.0  # secondary stratum: reference UTCI above strong heat stress
# Fine log-spaced bins of a Mahalanobis distance (2.3 % wide), merged into deciles when
# reported; distances outside the range fall in the end bins.
DISTANCE_EDGES = np.geomspace(1e-2, 1e4, 601)
DISTANCE_CENTRES = np.sqrt(DISTANCE_EDGES[:-1] * DISTANCE_EDGES[1:])
N_DISTANCE_BINS = len(DISTANCE_EDGES) - 1
DISTANCE_KINDS = ("conditioning", "static")
# Example figure (ADR 0017): an hour above 38 °C on at least 1 % of the scored weight.
EXAMPLE_THRESHOLD, EXAMPLE_MIN_FRACTION = 38.0, 0.01
# Lead bands of the forecast cycles (ADR 0017, third amendment of 2026-11-11), each with
# its last lead: lead 0 in the first band.
LEAD_BANDS = (("lead_00-24", 24), ("lead_25-48", 48))
_LANDUSE = [channel_names().index(f"landuse_{c}") for c in LANDUSE_CLASSES]
# The primary stratum is read from the conditioning vector: its sun elevation is computed
# at the stamp minus `SUN_OFFSET` (`forcing.load_forcing`), the quantity `daytime` tests.
_SUN_NOW = conditioning_names().index("sun_elevation_+0h")


class NoSpreadError(ValueError):
    """The arm has no epistemic spread (one member, the ridge): the criteria do not apply."""


class NoExampleHour(ValueError):
    """No held-out hour satisfies the example-figure rule."""


def daytime(times, lat, lon) -> np.ndarray:
    """The primary stratum: hours whose sun, placed as GLIDE-SOL places it (half an hour
    before the stamp), is above the horizon."""
    stamps = np.asarray(times, dtype="datetime64[ns]")
    return solar_geometry(stamps - SUN_OFFSET, lat, lon)[0] > 0


def evaluation_origins(city, times, shape, k=EVAL_PATCHES_PER_HOUR, patch=256, seed=0):
    """Top-left `(row, col)` of the `k` evaluation patches of each hour, `[n_times, k, 2]`,
    uniform over the grid as in training. Each hour's positions are drawn from its own
    generator, keyed by `(seed, city, hour)`, so they do not depend on which other hours
    are evaluated, nor in what order."""
    h, w = shape
    key = zlib.crc32(store_city(city).encode())
    hours = np.asarray(times, dtype="datetime64[h]").astype(np.int64)
    out = np.empty((len(hours), k, 2), dtype=np.int64)
    for i, hour in enumerate(hours):
        rng = np.random.default_rng([seed, key, int(hour)])
        out[i, :, 0] = rng.integers(h - patch + 1, size=k)
        out[i, :, 1] = rng.integers(w - patch + 1, size=k)
    return out


def core_coverage(n, patch=256, core=SCORED_CORE) -> np.ndarray:
    """For each pixel along an axis of length `n`, how many patch origins in
    `[0, n − patch]` put it inside the scored core: constant in the interior, falling
    linearly to zero within `(patch + core) / 2 − 1` pixels of either edge."""
    lo, hi = (patch - core) // 2, (patch + core) // 2
    y = np.arange(n)
    return np.clip(np.minimum(y - lo, n - patch) - np.maximum(y - hi + 1, 0) + 1, 0, None)


def subsample(n: int, stride: int, seed: int = 0) -> list:
    """One evaluation sample in `stride`, for exploratory runs (issue #62): `n // stride`
    indices drawn without replacement from a generator seeded with `seed`, sorted so that the
    days stay in order. Not `range(0, n, stride)`: the sample is laid out as hour·k + slot,
    so a regular stride that shares a factor with 24·k would keep a few hours and one slot."""
    rng = np.random.default_rng([seed, n, stride])
    return sorted(rng.choice(n, size=n // stride, replace=False).tolist())


def coverage_weights(shape, patch=256, core=SCORED_CORE) -> np.ndarray:
    """The weight of each pixel when scored (ADR 0017 amendment, Q34): the inverse of how
    often uniform patch positions put it in a core, scaled to 1 where the coverage is full
    (on grids at least `patch + core − 1` wide; on narrower ones every weight exceeds 1,
    which cancels in the ratio of weighted sums), 0 in the rim no core reaches. Weights
    reach `core²` next to the rim: unbiased, at some cost in variance. Weighted, the evaluation sample estimates the domain without
    its rim, every pixel counting once, as importance sampling does."""
    cov = np.outer(core_coverage(shape[0], patch, core), core_coverage(shape[1], patch, core))
    out = np.zeros(cov.shape)
    np.divide(float(core * core), cov, out=out, where=cov > 0)
    return out


class CityDays:
    """One city's scored pixel-hours, accumulated by day, the unit the bootstrap resamples.

    A day is a UTC date. Forecast cycles whose leads touch the same date add into one day,
    with mixed leads (ADR 0017 clarification of 2026-11-24, issue #60). The confirmatory run
    refuses such cycles (`forecast_cycles.overlapping_cycles`).

    `add` takes the ISO time of one patch-hour, its core fields (`error` = |median −
    reference|, `spread`, `scale`, `target` = reference UTCI, `weight` = coverage weight,
    each `[core, core]`, and `exceedance` `[core, core, K]` at the K `thresholds`) and the
    mask of the pixels to score (valid, and in the stratum). Kept per day:

    - the weighted sum and the total weight of the error, spread and scale over every
      scored pixel (criterion 1 and the MAE need only means), and, when the fields carry
      `signed_error` (median − reference), its weighted sum and that of its square (the
      bias and the RMSE, `error_moments`);
    - the same three fields and the weight at one pixel every `thin` rows and columns
      (criterion 2 sorts its pixel-hours in every bootstrap replicate, which the full
      population would make too costly);
    - per hour of the day, the weighted error and, per threshold, the total weight, the
      weighted event count and the weighted squared probability error (the Brier score
      against the sample climatology per city and hour, ADR 0017), and per threshold the
      same sums in ten probability bins (reliability diagram and term), and with a
      `climatology` field `[core, core, K]` the squared error of the per-pixel climatology
      (the secondary BSS reference);
    - whether any scored pixel exceeded each threshold (the minimum number of event days);
    - with `keep_probabilities`, the thinned pixels' exceedance and events;
    - the weighted spread in fine bins of each distance from the training data the fields
      carry (`distance_conditioning`, `distance_static`): criterion 1's spread at equal
      distance on the place and new-city axes (ADR 0017, revision of 2026-11-11), whose
      bootstrap resamples these days (issue #51), and the secondary analysis of place.
      Days scored before #51 kept one histogram over all days: they still load, with
      `distance_histogram` only.
    """

    def __init__(self, thin=DISCARD_THIN, thresholds=(), keep_probabilities=False):
        self.thin, self.thresholds = thin, tuple(thresholds)
        self.keep_probabilities = keep_probabilities
        self._days = {}

    # How each per-day entry of `_day` joins another process's (`merge`): add any key
    # to `_day` here too, or `merge` raises rather than dropping it.
    _SUMMED = (
        "hourly_error",
        "moments",
        "brier",
        "bins",
        "pixel_climatology",
        *(f"distance_{kind}" for kind in DISTANCE_KINDS),
    )
    _APPENDED = ("thinned", "thinned_landuse", "probabilities")
    _UNITED = ("events",)
    # Days scored before issue #51 kept one distance histogram over all days: loaded, it
    # is kept here and the days carry none (`__setstate__`).
    _legacy_distance_histogram = None

    def __setstate__(self, state):
        if "_distance" in state:
            state["_legacy_distance_histogram"] = state.pop("_distance")
        self.__dict__.update(state)

    def _require_day_wise(self, what):
        if self._legacy_distance_histogram is not None:
            raise ValueError(
                f"{what} needs distance histograms per day; these days were scored before "
                "issue #51, with one histogram over all days: score them again with "
                "scripts/evaluate_emulator.py"
            )

    def _day(self, day):
        k = len(self.thresholds)
        return self._days.setdefault(
            day,
            {
                "totals": {name: np.zeros(2) for name in SCORED_FIELDS},
                "thinned": [],
                "thinned_landuse": [],
                "events": set(),
                "hourly_error": np.zeros((HOURS, 2)),
                "moments": np.zeros(3),
                "brier": np.zeros((HOURS, k, 3)),
                "bins": np.zeros((k, protocol.RELIABILITY_BINS, 3)),
                "pixel_climatology": np.zeros((HOURS, k)),
                "probabilities": [],
                **{f"distance_{kind}": np.zeros((N_DISTANCE_BINS, 2)) for kind in DISTANCE_KINDS},
            },
        )

    def add(self, time, fields, scored):
        scored = np.asarray(scored, bool)
        if not scored.any():
            return
        stamp = pd.Timestamp(time)
        acc, hour = self._day(stamp.strftime("%Y-%m-%d")), stamp.hour
        weight = np.asarray(fields["weight"], "float64")
        w = weight[scored]
        for name in SCORED_FIELDS:
            acc["totals"][name] += ((w * fields[name][scored]).sum(dtype="float64"), w.sum())
        acc["hourly_error"][hour] += ((w * fields["error"][scored]).sum(dtype="float64"), w.sum())
        if "signed_error" in fields:
            signed = np.asarray(fields["signed_error"], "float64")[scored]
            acc["moments"] += ((w * signed).sum(), (w * signed**2).sum(), w.sum())
        keep = np.zeros_like(scored)
        keep[:: self.thin, :: self.thin] = True
        keep &= scored
        acc["thinned"].append(
            tuple(np.asarray(fields[name][keep], dtype="float32") for name in SCORED_FIELDS)
            + (np.asarray(weight[keep], dtype="float32"),)
        )
        if "landuse" in fields:  # aligned with `thinned` (issue #50); none before #50
            acc.setdefault("thinned_landuse", []).append(
                np.asarray(fields["landuse"][keep], dtype="int8")
            )
        for kind in DISTANCE_KINDS:
            if f"distance_{kind}" in fields:
                d = np.broadcast_to(fields[f"distance_{kind}"], scored.shape)[scored]
                spread = fields["spread"][scored]
                ok = np.isfinite(d) & np.isfinite(spread)  # no spread (one member): nothing
                b = np.clip(np.searchsorted(DISTANCE_EDGES, d[ok]) - 1, 0, N_DISTANCE_BINS - 1)
                hist = acc[f"distance_{kind}"]
                hist[:, 0] += np.bincount(b, (w * spread)[ok], N_DISTANCE_BINS)
                hist[:, 1] += np.bincount(b, w[ok], N_DISTANCE_BINS)
        if self.keep_probabilities:
            events = fields["target"][keep][:, None] > np.array(self.thresholds)
            acc["probabilities"].append(
                (
                    np.asarray(fields["exceedance"][keep], dtype="float32"),
                    events,
                    np.asarray(weight[keep], dtype="float32"),
                )
            )
        target = fields["target"][scored]
        exceedance = np.asarray(fields["exceedance"], "float64")[scored]
        for j, t in enumerate(self.thresholds):
            event = target > t
            if event.any():
                acc["events"].add(t)
            p = exceedance[:, j]
            acc["brier"][hour, j] += (w.sum(), (w * event).sum(), (w * (p - event) ** 2).sum())
            acc["bins"][j] += protocol.bin_sums(p, event, w)
            if "climatology" in fields:
                c = np.asarray(fields["climatology"], "float64")[scored][:, j]
                if not np.isfinite(c).all():
                    raise ValueError(
                        "a scored pixel has no climatology: it was never valid in the "
                        "climatology's period, which must be the verified one"
                    )
                acc["pixel_climatology"][hour, j] += (w * (c - event) ** 2).sum()

    def merge(self, other: "CityDays") -> None:
        """Add `other`'s pixel-hours (the same city and stratum, scored in another process)
        to these. A day present in both is joined: sums added, thinned pixel-hours and
        probabilities appended after these ones, events united."""
        for days in (self, other):
            days._require_day_wise("merge")
        settings = ("thin", "thresholds", "keep_probabilities")
        if any(getattr(other, a) != getattr(self, a) for a in settings):
            raise ValueError(f"cannot merge days scored with different {settings}")
        for day, theirs in other._days.items():
            if day not in self._days:
                self._days[day] = theirs
                continue
            ours = self._days[day]
            unknown = set(ours) - {"totals", *self._SUMMED, *self._APPENDED, *self._UNITED}
            if unknown:
                raise KeyError(f"merge does not know how to join {sorted(unknown)}")
            for name in SCORED_FIELDS:
                ours["totals"][name] = ours["totals"][name] + theirs["totals"][name]
            for key in self._SUMMED:
                ours[key] = ours[key] + theirs[key]
            for d in (ours, theirs):  # days scored before #50 have no thinned landuse
                d.setdefault("thinned_landuse", [])
            for key in self._APPENDED:
                ours[key] = ours[key] + theirs[key]
            for key in self._UNITED:
                ours[key] = ours[key] | theirs[key]

    def scale_floor_by_landuse(self, sigma_min, tolerances) -> dict:
        """Issue #50: per landuse class (`"1"`..`"4"`, classes with no scored pixel left
        out) and over all of them (`"all"`), on criterion 2's thinned pixels, the share of
        the city's weight (`weight_share`) and, for each tolerance (keys `f"{tol:.0e}"`),
        the weighted share of pixel-hours whose residual scale is below `sigma_min + tol`
        and the MAE on and off those (None where there are none). Days scored without
        landuse (before #50, or a batch without statics) are refused, as is a scored pixel
        without a landuse class."""
        errors, scales, weights, classes = [], [], [], []
        for day in sorted(self._days):
            acc = self._days[day]
            parts, landuse = acc["thinned"], acc.get("thinned_landuse", [])
            if len(landuse) != len(parts):
                raise ValueError(
                    f"{day} was scored without landuse (before issue #50, or without "
                    "statics): score it again with scripts/evaluate_emulator.py"
                )
            for (error, _, scale, weight), lu in zip(parts, landuse):
                errors.append(error)
                scales.append(scale)
                weights.append(weight)
                classes.append(lu)
        if not errors:
            return {}
        error, scale, weight, lu = (
            np.concatenate(x).astype("float64") for x in (errors, scales, weights, classes)
        )
        if not np.isin(lu, LANDUSE_CLASSES).all():
            raise ValueError(f"scored pixels without a landuse class in {LANDUSE_CLASSES}")

        def mae(mask):
            w = weight[mask].sum()
            return float((weight[mask] * error[mask]).sum() / w) if w > 0 else None

        city_weight = weight.sum()
        groups = {str(c): lu == c for c in LANDUSE_CLASSES} | {"all": np.ones_like(lu, bool)}
        report = {}
        for name, members in groups.items():
            total = weight[members].sum()
            if total <= 0:
                continue
            at = {f"{t:.0e}": members & (scale < sigma_min + t) for t in tolerances}
            report[name] = {
                "weight": float(total),
                "weight_share": float(total / city_weight),
                "share_at_floor": {t: float(weight[m].sum() / total) for t, m in at.items()},
                "mae_at_floor": {t: mae(m) for t, m in at.items()},
                "mae_off_floor": {t: mae(members & ~m) for t, m in at.items()},
            }
        return report

    def _ordered(self, key):
        return [self._days[d][key] for d in sorted(self._days)]

    def totals(self, name) -> np.ndarray:
        """Per-day `(weighted sum, total weight)` of `name` (one of `SCORED_FIELDS`) over
        every scored pixel, days in order: `protocol.spread_ratio`'s input for the
        spread, the MAE for the error."""
        return np.array([t[name] for t in self._ordered("totals")]).reshape(-1, 2)

    def discard_days(self) -> list:
        """Per-day `(error, spread, scale, weight)` of the thinned pixels:
        `protocol.discard_area`'s input."""
        return [tuple(np.concatenate(p) for p in zip(*parts)) for parts in self._ordered("thinned")]

    def error_moments(self) -> np.ndarray | None:
        """`[days, 3]`: per day, the weighted sum of the signed error (median − reference),
        of its square and the total weight (the bias and the RMSE; ADR 0017, amendment of
        2026-10-27). None for days scored before these were kept."""
        if any("moments" not in d for d in self._days.values()):
            return None
        return np.array(self._ordered("moments")).reshape(-1, 3)

    def hourly_error(self) -> np.ndarray:
        """`[days, 24, 2]`: per day and UTC hour, the weighted absolute error and total weight."""
        return np.array(self._ordered("hourly_error")).reshape(-1, HOURS, 2)

    def brier_terms(self) -> np.ndarray:
        """`[days, 24, K, 3]`: per day, UTC hour and threshold, the total weight, the
        weighted number of events and the weighted squared probability error."""
        return np.array(self._ordered("brier")).reshape(-1, HOURS, len(self.thresholds), 3)

    def probability_days(self) -> list:
        """Per day, the thinned pixels' `(exceedance [n, K], event [n, K], weight [n])`,
        kept only with `keep_probabilities` (the validation-year run that feeds
        `protocol.recalibration_needed`, which draws outcomes per pixel)."""
        days = self._ordered("probabilities")
        return [tuple(np.concatenate(x) for x in zip(*parts)) for parts in days if parts]

    def distance_days(self, kind) -> np.ndarray:
        """`[days, bins, 2]` over `DISTANCE_EDGES`, days in the order of `dates()`: per day,
        the weighted spread and total weight of the pixel-hours whose `kind` distance from
        the training data falls in each bin (the input of the spread at equal distance,
        whose bootstrap resamples days)."""
        self._require_day_wise("distance_days")
        return np.array(self._ordered(f"distance_{kind}")).reshape(-1, N_DISTANCE_BINS, 2)

    def distance_histogram(self, kind) -> np.ndarray:
        """`[bins, 2]`: `distance_days` summed over the days (the only histogram of days
        scored before issue #51)."""
        if self._legacy_distance_histogram is not None:
            return self._legacy_distance_histogram[kind]
        return self.distance_days(kind).sum(axis=0)

    def dates(self) -> list:
        """The accumulated days, in the order of every per-day array."""
        return sorted(self._days)

    def pixel_climatology_terms(self) -> np.ndarray:
        """`brier_terms` with the squared error of the per-pixel, per-hour climatology in
        place of the forecast's (the secondary BSS reference, ADR 0017), for
        `protocol.paired_brier_skill`; zero where no climatology was given."""
        terms = self.brier_terms().copy()
        k = len(self.thresholds)
        terms[..., 2] = np.array(self._ordered("pixel_climatology")).reshape(-1, HOURS, k)
        return terms

    def reliability_bins(self) -> np.ndarray:
        """`[days, K, bins, 3]`: per day, threshold and equal-width probability bin, the
        total weight, the weighted forecast and the weighted events
        (`protocol.reliability_from_bins`'s input)."""
        k, b = len(self.thresholds), protocol.RELIABILITY_BINS
        return np.array(self._ordered("bins")).reshape(-1, k, b, 3)

    def event_dates(self) -> dict:
        """Per threshold, the days with a scored pixel-hour above it."""
        return {
            t: {d for d in self.dates() if t in self._days[d]["events"]} for t in self.thresholds
        }

    def event_days(self) -> dict:
        """Per threshold, the number of days with a scored pixel-hour above it."""
        return {t: len(dates) for t, dates in self.event_dates().items()}


class TrainingDistance:
    """Mahalanobis distance from the training data (secondary analysis of place, ADR 0017
    amendment of 2026-10-15), with the Ledoit-Wolf shrunk covariance (Ledoit and Wolf
    2004): the 53-entry conditioning vector has strongly collinear lags, whose sample
    covariance would be near singular. Fitted on frame-encoded rows of the training
    cities, 2013-2020: per city-hour for the conditioning, per pixel for the statics."""

    def fit(self, rows):
        from sklearn.covariance import LedoitWolf

        rows = np.asarray(rows, dtype="float64")
        self.mean = rows.mean(axis=0)
        self.precision = LedoitWolf(assume_centered=False).fit(rows).precision_
        return self

    def __call__(self, rows) -> np.ndarray:
        x = np.asarray(rows, dtype="float64") - self.mean
        return np.sqrt(np.einsum("ij,jk,ik->i", x, self.precision, x))


class DistanceModel:
    """The two distances from the training data of the secondary analysis of place (ADR
    0017 amendment of 2026-10-15), in the frame's encoding: the conditioning vector of an
    hour, and the encoded statics plus the sky view factor of each pixel. Fitted on the
    training cities, 2013-2020 (`scripts/fit_training_distance.py`)."""

    def __init__(self, frame, conditioning: TrainingDistance, static: TrainingDistance):
        self.frame, self.conditioning, self.static = frame, conditioning, static

    @staticmethod
    def static_rows(frame, static, svf) -> np.ndarray:
        """`[pixels, F]`: the encoded static channels and the sky view factor per pixel."""
        x = np.concatenate([frame.encode_static(static), np.asarray(svf, "float32")])
        return x.reshape(len(x), -1).T

    @classmethod
    def fit(cls, frame, conditioning_rows, statics) -> "DistanceModel":
        """`conditioning_rows` `[hours, M]` raw; `statics` a list of `(static, svf)` raw
        stacks (already subsampled: every pixel of them is a row)."""
        rows = np.concatenate([cls.static_rows(frame, st, sv) for st, sv in statics])
        return cls(
            frame,
            TrainingDistance().fit(frame.encode_conditioning(np.asarray(conditioning_rows))),
            TrainingDistance().fit(rows),
        )

    def __call__(self, static, svf, conditioning) -> dict:
        """The fields `CityDays` accumulates: `distance_conditioning` (a scalar) and
        `distance_static` (`[h, w]`) for one sample's raw static, svf and conditioning."""
        h, w = np.shape(static)[1:]
        cond = self.frame.encode_conditioning(np.asarray(conditioning))[None]
        return {
            "distance_conditioning": float(self.conditioning(cond)[0]),
            "distance_static": self.static(self.static_rows(self.frame, static, svf)).reshape(h, w),
        }


def domain_origins(shape, patch=256, stride=128) -> np.ndarray:
    """Top-left corners of patches tiling the whole grid, `stride` apart, the last row and
    column of patches flush with the far edges."""

    def starts(n):
        return np.unique(np.append(np.arange(0, n - patch + 1, stride), n - patch))

    rows, cols = starts(shape[0]), starts(shape[1])
    return np.stack(np.meshgrid(rows, cols, indexing="ij"), axis=-1).reshape(-1, 2)


def _window(patch):
    """sin² of the pixel centres: never zero, so the domain's edge pixels keep a weight,
    and at half-patch stride overlapping windows sum to one."""
    w = np.sin(np.pi * (np.arange(patch) + 0.5) / patch) ** 2
    return np.outer(w, w)


def blend(patches, origins, shape) -> np.ndarray:
    """Overlap-add of per-patch fields `[n, C, p, p]` into the domain `[C, H, W]`, each
    patch weighted by a Hann (sin²) window and the sum normalized by the weights."""
    patches = np.asarray(patches, dtype="float64")
    n, c, p, _ = patches.shape
    w = _window(p)
    total, weight = np.zeros((c, *shape)), np.zeros(shape)
    for (r, col), x in zip(origins, patches):
        total[:, r : r + p, col : col + p] += w * x
        weight[r : r + p, col : col + p] += w
    return (total / weight).astype("float32")


def blend_members(mu, sigma, nu, origins, shape, thresholds) -> dict:
    """The ensemble's deliverables over a whole domain, for the figures (ADR 0017
    amendment of 2026-10-15): each member's μ and σ (`[M, n, 1, p, p]` over the patches
    at `origins`) are blended (`blend`), and the mixture is formed per pixel afterwards,
    so that the delivered median and exceedance agree (P(UTCI > median) = 0.5), which
    blending per-patch survivals would not guarantee. Metrics are not computed on these
    maps but on patch cores (`evaluation_origins`)."""
    mu_d = np.stack([blend(m, origins, shape)[0] for m in mu])
    sigma_d = np.stack([blend(s_, origins, shape)[0] for s_ in sigma])
    return ensemble_fields(mu_d, sigma_d, nu, thresholds)


class EvaluationDataset(PatchDataset):
    """Every drawable hour of a split, each at its `k` evaluation patches
    (`evaluation_origins`), in order: city, hour, patch. Samples are `PatchDataset`'s,
    plus `patch_index` and `weight` `[1, p, p]`, each pixel's coverage weight
    (`coverage_weights` for a `core`-pixel core, ADR 0017 Q34). Use the plain sequential
    sampler (sharded by rank if needed); the order does not matter to the scores, which
    `CityDays` groups by day."""

    def __init__(
        self, store_root, split, k=EVAL_PATCHES_PER_HOUR, patch=256, core=SCORED_CORE, seed=0, **kw
    ):
        super().__init__(store_root, split, n=0, patch=patch, seed=seed, core=core, **kw)
        self.k, self.core = k, core
        self._origins = [
            evaluation_origins(c.name, c.hours.times, c.shape, k=k, patch=patch, seed=seed)
            for c in self.cities
        ]
        self._weights = [
            coverage_weights(c.shape, patch, core).astype("float32") for c in self.cities
        ]
        self._starts = np.cumsum([0] + [o.shape[0] * k for o in self._origins])

    def __len__(self):
        return int(self._starts[-1])

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        self._per_process()
        j = int(np.searchsorted(self._starts, i, side="right") - 1)
        hour, m = divmod(i - int(self._starts[j]), self.k)
        r, c = (int(v) for v in self._origins[j][hour, m])
        p = self.patch
        weight = self._weights[j][r : r + p, c : c + p][None]
        return self._read(self.cities[j], hour, r, c) | {"patch_index": m, "weight": weight}


def score_batch(
    batch,
    mu,
    sigma,
    nu,
    days=None,
    thin=DISCARD_THIN,
    thresholds=CEE_THRESHOLDS,
    core_size=SCORED_CORE,
    keep_probabilities=False,
    distance=None,
    climatology=None,
    threads=1,
) -> dict:
    """Score one batch into `{(stratum, city): CityDays}` (`days`, created if None).

    `mu`, `sigma` are the arm's per-member (or per-sample) parameters `[M, B, 1, p, p]`
    in °C, `nu` `[M]`. Each sample's patch core is reduced to the mixture's median, its
    residual scale and its epistemic spread (`ensemble_fields`), and scored on its valid
    pixels in three strata: `daytime` (primary; the sun of the conditioning vector, which
    is placed as GLIDE-SOL places it), `all` hours and `hot` pixel-hours (reference above
    `HOT_THRESHOLD`), each pixel by the coverage weight the batch must carry
    (`EvaluationDataset`, ADR 0017 Q34). With one member the spread is undefined (NaN).
    `core_size` must be the one the weights were computed for (`EvaluationDataset.core`).
    `thresholds` are the protocol's active subset of the UTCI boundaries
    (`cee_protocol.CEE_THRESHOLDS`): the mixture's exceedance is computed and scored at
    them, and their event days are counted. `keep_probabilities` keeps the thinned
    probabilities of the daytime stratum for the recalibration trigger (validation-year
    runs only). `distance`
    (a `DistanceModel`, or any callable of a core's raw static, svf and conditioning)
    adds the distances from the training data, binned with the spread by `CityDays`.
    `climatology` (a `ClimatologyReader`, or any callable of city, time and the core's
    `(row, col, height, width)` window returning `[h, w, K]`, or None for a city it does
    not cover) adds the per-pixel climatology, the secondary BSS reference. `threads` > 1 computes the samples' mixture
    fields on that many threads (scipy's survival releases the GIL; ~95 % of the cost);
    the accumulation stays serial in batch order, so the result is bit-identical."""
    days = {} if days is None else days
    mu, sigma = np.asarray(mu), np.asarray(sigma)
    p = mu.shape[-1]
    core = slice((p - core_size) // 2, (p + core_size) // 2)
    conditioning = np.asarray(batch["conditioning"])

    def mixture_of(b):
        return ensemble_fields(mu[:, b, 0, core, core], sigma[:, b, 0, core, core], nu, thresholds)

    samples = range(len(batch["city"]))
    if threads > 1:
        with ThreadPoolExecutor(threads) as pool:
            mixtures = list(pool.map(mixture_of, samples))
    else:
        mixtures = [mixture_of(b) for b in samples]
    for b, (city, time) in enumerate(zip(batch["city"], batch["time"])):
        target = np.asarray(batch["target"][b, 0, core, core], dtype="float64")
        valid = np.asarray(batch["valid"][b, 0, core, core], bool)
        fields = _fields(mixtures[b], target, batch["weight"][b, 0, core, core])
        if climatology is not None:
            # the core's window in the domain: the patch origin plus the core offset
            row, col = (int(np.asarray(o).ravel()[b]) + core.start for o in batch["origin"])
            window = (row, col, core_size, core_size)
            clim = climatology(city, time, window)
            if clim is not None:  # None: a city it does not cover (a new city on the cycles)
                fields["climatology"] = clim
        if distance is not None:
            fields |= distance(
                np.asarray(batch["static"][b, :, core, core]),
                np.asarray(batch["svf"][b, :, core, core]),
                conditioning[b],
            )
        if "static" in batch:  # the raw one-hot landuse of the core (issue #50)
            onehot = np.asarray(batch["static"][b, _LANDUSE, core, core]) > 0.5
            fields["landuse"] = np.tensordot(LANDUSE_CLASSES, onehot, axes=1).astype("int8")
        strata = _strata(valid, target, conditioning[b, _SUN_NOW])
        if "lead" in batch and "daytime" in strata:
            water = fields["landuse"] == WATER
            strata |= _cycle_strata(valid, water, int(batch["lead"][b]), bool(batch["degraded"][b]))
        for stratum, scored in strata.items():
            acc = days.setdefault((stratum, city), CityDays(thin, thresholds, keep_probabilities))
            acc.add(str(time), fields, scored)
    return days


def _fields(mixture, target, weight) -> dict:
    """What `CityDays.add` scores, from the mixture's fields (`ensemble_fields`) and the
    reference of one patch core."""
    return {
        "error": np.abs(mixture["median"] - target),
        "signed_error": mixture["median"] - target,
        "spread": mixture["epistemic_spread"],
        "scale": mixture["residual_scale"],
        "target": target,
        "weight": np.asarray(weight, dtype="float64"),
        "exceedance": mixture["exceedance"],
    }


def _strata(valid, target, sun_now) -> dict:
    """The pixels each stratum scores: `all` hours, `hot` pixel-hours and, when the sun
    of the conditioning vector is up, `daytime` (primary)."""
    hot = valid & (np.nan_to_num(target, nan=-np.inf) > HOT_THRESHOLD)
    strata = {"all": valid, "hot": hot}
    if sun_now > 0:
        strata["daytime"] = valid
    return strata


def _cycle_strata(valid, water, lead, degraded) -> dict:
    """The secondary strata of a forecast-cycle hour, within the primary one (ADR 0017,
    third amendment of 2026-11-11): its lead band, the water pixels apart in that band, and
    the degraded estimates (previous forecast cycle missing) apart. Decided by the WRF
    sample alone, so the ERA5-Land side of the forcing axis, read at the same positions and
    hours, scores the same pixel-hours."""
    band = next((name for name, last in LEAD_BANDS if 0 <= lead <= last), None)
    if band is None:
        raise ValueError(f"lead {lead} h outside the registered horizon 0..48 h")
    strata = {
        f"daytime|{band}": valid,
        f"daytime|water|{band}": valid & water,
    }
    if degraded:
        strata["daytime|degraded"] = valid
    return strata


def thinned_members(batch, mu, sigma, nu, thin=DISCARD_THIN, core_size=SCORED_CORE) -> dict:
    """Each member's parameters on the pixels criterion 2 keeps (one every `thin` rows and
    columns of each patch core, as `CityDays`), with what scoring them needs: from these
    `score_members` rescores any subset of the members without running them again
    (ADR 0008's M = 4 check, issue #41). `mu`, `sigma` `[M, B, 1, p, p]`, `nu` `[M]`."""
    p = np.shape(mu)[-1]
    kept = slice((p - core_size) // 2, (p + core_size) // 2, thin)
    return {
        "mu": np.asarray(mu)[:, :, 0, kept, kept],
        "sigma": np.asarray(sigma)[:, :, 0, kept, kept],
        "nu": np.asarray(nu),
        "target": np.asarray(batch["target"])[:, 0, kept, kept],
        "valid": np.asarray(batch["valid"], bool)[:, 0, kept, kept],
        "weight": np.asarray(batch["weight"])[:, 0, kept, kept],
        "sun_now": np.asarray(batch["conditioning"])[:, _SUN_NOW],
        "city": list(batch["city"]),
        "time": [str(t) for t in batch["time"]],
    }


def stack_thinned(parts) -> dict:
    """Several `thinned_members` of the same members joined along the sample axis, in
    order: one shard of a member dump."""
    nu = parts[0]["nu"]
    if any(not np.array_equal(p["nu"], nu) for p in parts):
        raise ValueError("the parts come from different members")
    out = {"nu": nu}
    for key in ("mu", "sigma"):
        out[key] = np.concatenate([p[key] for p in parts], axis=1)
    for key in ("target", "valid", "weight", "sun_now"):
        out[key] = np.concatenate([p[key] for p in parts], axis=0)
    for key in ("city", "time"):
        out[key] = [v for p in parts for v in p[key]]
    return out


def score_members(saved, members, days=None, thresholds=()) -> dict:
    """`score_batch` for the subset `members` of the members in `saved`
    (`thinned_members`), into `{(stratum, city): CityDays}`: each `CityDays` holds the
    criterion-2 pixel-hours `score_batch` keeps with those members alone, and its per-day
    totals are of those pixel-hours only (criterion 1 on the thinned sample). No
    exceedance is scored unless `thresholds` are given."""
    days = {} if days is None else days
    members = list(members)
    mu, sigma, nu = saved["mu"][members], saved["sigma"][members], saved["nu"][members]
    for b, (city, time) in enumerate(zip(saved["city"], saved["time"])):
        mixture = ensemble_fields(mu[:, b], sigma[:, b], nu, thresholds)
        target = np.asarray(saved["target"][b], dtype="float64")
        fields = _fields(mixture, target, saved["weight"][b])
        for stratum, scored in _strata(saved["valid"][b], target, saved["sun_now"][b]).items():
            # already thinned by `thinned_members`: keep every pixel
            acc = days.setdefault((stratum, city), CityDays(thin=1, thresholds=thresholds))
            acc.add(time, fields, scored)
    return days


def place_axis(train: dict, held: dict, n=protocol.N_BOOTSTRAP, seed=0) -> dict:
    """Criteria 1 (place axis) and 2 of ADR 0017 from `{city: CityDays}` of one stratum:
    `train`, the training cities over the test years; `held`, the held-out cities over
    the same years. Each city gets its estimate, 95 % interval and day count; each
    criterion its verdict. An arm without spread (one member, the ridge) is refused: a
    verdict on NaN would read as a failing spread rather than an absent one."""
    train_totals = {c: d.totals("spread") for c, d in train.items()}
    held_totals = {c: d.totals("spread") for c, d in held.items()}
    if not all(np.isfinite(t).all() for t in (*train_totals.values(), *held_totals.values())):
        raise NoSpreadError("this arm has no epistemic spread: the criteria do not apply to it")
    ratios, gaps = {}, {}
    for city, days in held.items():
        totals, discard = held_totals[city], days.discard_days()
        r, lo, hi = protocol.spread_ratio(totals, train_totals, n=n, seed=seed)
        ratios[city] = {"ratio": r, "lo": lo, "hi": hi, "days": len(totals)}
        g, lo, hi = protocol.discard_area(discard, n=n, seed=seed)
        gaps[city] = {"gap": g, "lo": lo, "hi": hi, "days": len(discard)}

    def criterion(cities, bound):
        intervals = {c: (v["lo"], v["hi"]) for c, v in cities.items()}
        return {"verdict": protocol.verdict(intervals, bound), "bound": bound, "cities": cities}

    return {"criterion_1": criterion(ratios, 1.0), "criterion_2": criterion(gaps, 0.0)}


def equal_distance_axis(
    train: dict, held: dict, kind="static", n_groups=10, n=protocol.N_BOOTSTRAP, seed=0
) -> dict:
    """Criterion 1's primary statistic on the place and new-city axes (ADR 0017, revision
    of 2026-11-11) from `{city: CityDays}` of one stratum: each held-out city's spread at
    equal `kind` distance from the training data (`protocol.spread_at_equal_distance`,
    `n_groups` quantiles of the training weight), with its 95 % day-block interval and day
    count, and the verdict against 1. "not evaluated", with the reason, when a city carries
    no weight on that distance (a run scored without `--distance`) or its days were
    scored before the histograms were kept per day (issue #51)."""
    out = {
        "statistic": "spread at equal distance",
        "distance": kind,
        "groups": n_groups,
        "bound": 1.0,
    }
    try:
        train_days = {c: d.distance_days(kind) for c, d in train.items()}
        held_days = {c: d.distance_days(kind) for c, d in held.items()}
    except ValueError as e:
        return out | {"verdict": "not evaluated", "reason": str(e)}
    # as `spread_composition`: the training cities pooled, each held-out city on its own
    empty = [c for c, h in held_days.items() if not h[..., 1].sum() > 0]
    if not sum(h[..., 1].sum() for h in train_days.values()) > 0:
        empty.append("the training cities")
    if empty or not held_days:
        reason = f"no weight on the {kind} distance in {empty} (scored without --distance?)"
        return out | {"verdict": "not evaluated", "reason": reason}
    cities = {}
    for city, days in held_days.items():
        r, lo, hi = protocol.spread_at_equal_distance(days, train_days, n_groups, n=n, seed=seed)
        cities[city] = {"spread_at_equal_distance": r, "lo": lo, "hi": hi, "days": len(days)}
    intervals = {c: (v["lo"], v["hi"]) for c, v in cities.items()}
    return out | {"verdict": protocol.verdict(intervals, 1.0), "cities": cities}


def pooled_event_days(cities) -> dict:
    """Per threshold, the distinct days with an event in any of `cities` (`CityDays`), the
    count `protocol.scored_thresholds` needs for a population pooling them."""
    cities = list(cities)
    return {
        t: len(set().union(*(c.event_dates()[t] for c in cities))) for t in cities[0].thresholds
    }


def select_example(held: dict) -> dict:
    """The hour of the example figure (ADR 0017, rule fixed 2026-10-15): among the
    held-out city-hours (`{city: CityDays}`, stratum `all`, 2022-2023) whose reference
    exceeds 38 °C on at least 1 % of the scored weight, the one with the median city-wide
    MAE (the lower median for an even count), computed on the evaluation sample."""
    candidates = []
    for city, days in held.items():
        if EXAMPLE_THRESHOLD not in days.thresholds:
            raise KeyError(f"{city}: {EXAMPLE_THRESHOLD} °C was not scored; it is in the rule")
        j = days.thresholds.index(EXAMPLE_THRESHOLD)
        terms, errors = days.brier_terms()[:, :, j], days.hourly_error()
        for d, day in enumerate(days.dates()):
            for h in range(HOURS):
                weight, events, _ = terms[d, h]
                if weight > 0 and events / weight >= EXAMPLE_MIN_FRACTION:
                    candidates.append((errors[d, h, 0] / errors[d, h, 1], city, day, h))
    if not candidates:
        raise NoExampleHour("no held-out hour exceeds 38 °C on 1 % of its scored weight")
    candidates.sort()
    mae, city, day, hour = candidates[(len(candidates) - 1) // 2]
    return {
        "city": city,
        "day": day,
        "hour": hour,
        "mae": float(mae),
        "candidates": len(candidates),
    }


def spread_by_distance(cities: dict, kind: str, n_groups=10) -> dict:
    """The secondary analysis of place (ADR 0017 amendment of 2026-10-15): the mean
    epistemic spread per decile of the `kind` distance from the training data, one curve
    per city, the deciles taken over all the given cities' pixel-hours pooled (so the
    curves share their x axis). Decile edges are located within the fine bins by linear
    interpolation; each fine bin goes whole to the decile holding its centre."""
    hist = {c: d.distance_histogram(kind) for c, d in cities.items()}
    pooled = sum(h[:, 1] for h in hist.values())
    running = np.concatenate([[0.0], np.cumsum(pooled)])
    cum = running / running[-1]
    cum[-1] = 1.0  # a sequential sum can end a hair below the total
    filled = np.flatnonzero(pooled)
    edges = np.interp(np.linspace(0, 1, n_groups + 1), cum, DISTANCE_EDGES)
    edges[0], edges[-1] = DISTANCE_EDGES[filled[0]], DISTANCE_EDGES[filled[-1] + 1]
    group = np.clip(np.searchsorted(edges, DISTANCE_CENTRES) - 1, 0, n_groups - 1)
    curves = {}
    for city, h in hist.items():
        spread = np.bincount(group, h[:, 0], n_groups)
        weight = np.bincount(group, h[:, 1], n_groups)
        curves[city] = np.divide(spread, weight, out=np.full(n_groups, np.nan), where=weight > 0)
    return {"kind": kind, "edges": edges, "cities": curves}


def spread_composition(train: dict, held: dict, kind: str, n_groups=10) -> dict:
    """Criterion 1's ratio split by the composition of distances from the training data
    (issue #42, exploratory). For each city, `ratio` is its mean ensemble spread over the
    training cities' pooled mean (R_c for a held-out city); `composition` is the mean the
    city would have if its spread followed the training cities' pooled spread at each
    distance, over the same pooled mean; `within` = ratio / composition, the city's spread
    at equal distance (the point estimate of `protocol.spread_at_equal_distance`, criterion
    1's primary statistic since ADR 0017's revision of 2026-11-11, which adds the day-block
    interval: `equal_distance_axis`). Distances are grouped into `n_groups` quantiles of
    the pooled training weight (`protocol.distance_groups`; distances beyond the training
    range count as its end groups). Also per city the 10th, 50th and 90th percentiles of
    its distances (bin centres, to the 2.3 % bin width) and the share of its weight
    beyond the training cities' 90th percentile. A city with no weight on this distance
    is left out; training cities with none at all raise."""
    hist = {c: d.distance_histogram(kind) for c, d in (train | held).items()}
    pooled = sum(hist[c] for c in train)
    spread, weight = pooled[:, 0], pooled[:, 1]
    total = weight.sum()
    if not total > 0:
        raise ValueError(f"the training cities carry no {kind} distance to compare with")
    group, curve = protocol.distance_groups(pooled, n_groups)
    train_mean = spread.sum() / total

    def quantiles(w):  # the first bin centre reaching each share of the weight
        cum = np.cumsum(w) / w.sum()
        return {
            f"p{p}": float(DISTANCE_CENTRES[np.searchsorted(cum, p / 100)]) for p in (10, 50, 90)
        }

    train_quantiles = quantiles(weight)
    cities = {}
    for city, h in hist.items():
        city_spread, city_weight = h[:, 0], h[:, 1]
        city_total = city_weight.sum()
        if not city_total > 0:
            continue
        mean = city_spread.sum() / city_total
        expected = protocol.expected_spread(h, group, curve)
        beyond = city_weight[DISTANCE_CENTRES > train_quantiles["p90"]].sum() / city_total
        cities[city] = {
            "ratio": mean / train_mean,
            "composition": expected / train_mean,
            "within": mean / expected,
            **quantiles(city_weight),
            "beyond_train_p90": beyond,
        }
    return {
        "kind": kind,
        "n_groups": n_groups,
        "train_mean": train_mean,
        "train_quantiles": train_quantiles,
        "cities": cities,
    }


def jsonable(x):
    """Plain JSON: numpy scalars and arrays to Python, NaN and infinities to null (JSON
    has neither; null reads as "not defined")."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x
