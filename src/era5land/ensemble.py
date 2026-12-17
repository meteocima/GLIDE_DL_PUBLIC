"""The ensemble's deliverables (ADR 0009, amended; ADR 0017 "Quantities").

Each of M members predicts per pixel a Student-t location μ_m and scale σ_m with its own
global shape ν_m; the predictive distribution is their equal-weight mixture. Delivered:

- `median`: the median of the mixture, where its survival is 0.5, so that it agrees with
  the delivered exceedance (the mean of the members' medians does not, for a skewed
  mixture);
- `exceedance`: the mixture survival P(Y > τ) at each threshold;
- `residual_scale`: the mean of the members' σ (not "aleatoric": the reference is
  deterministic, CONTEXT.md);
- `epistemic_spread`: the standard deviation of the members' μ, with Bessel's
  correction.
"""

import numpy as np
from scipy.stats import t as student_t

# The UTCI category boundaries the exceedance is delivered at (ADR 0009), from no thermal stress
# (9 °C) to extreme heat stress (46 °C); `cee_protocol.CEE_THRESHOLDS` scores these.
THRESHOLDS = (9.0, 26.0, 32.0, 38.0, 46.0)
BISECTION_STEPS = 40  # the bracket (~100 σ) shrinks to ~1e-10 σ


def mixture_survival(tau, mu, sigma, nu) -> np.ndarray:
    """P(Y > tau) under the equal-weight mixture (`residual_distribution.survival` takes
    one ν; here each member has its own); `mu`, `sigma` are `[M, ...]`, `nu` `[M]`,
    `tau` broadcasts against `[...]`."""
    nu = np.asarray(nu, dtype=float).reshape((-1,) + (1,) * (np.ndim(mu) - 1))
    return student_t.sf((np.asarray(tau) - mu) / sigma, df=nu).mean(axis=0)


def mixture_median(mu, sigma, nu) -> np.ndarray:
    """The τ where the mixture survival is 0.5, by bisection (the survival is monotone).
    Each step evaluates M survivals per pixel in float64: call it on chunks of a full
    domain, not on the whole grid at once."""
    reach = 50.0 * sigma.max(axis=0)
    lo, hi = mu.min(axis=0) - reach, mu.max(axis=0) + reach
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        above = mixture_survival(mid, mu, sigma, nu) > 0.5
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return 0.5 * (lo + hi)


def ensemble_fields(mu, sigma, nu, thresholds) -> dict:
    """The deliverables from the members' `mu`, `sigma` (`[M, ...]`) and `nu` (`[M]`);
    `exceedance` is `[..., K]` for the K thresholds (K may be 0)."""
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    survivals = [mixture_survival(t, mu, sigma, nu) for t in thresholds]
    exceedance = np.stack(survivals, axis=-1) if survivals else np.empty(mu.shape[1:] + (0,))
    return {
        "median": mixture_median(mu, sigma, nu),
        "exceedance": exceedance,
        "residual_scale": sigma.mean(axis=0),
        # one member (the single-member arm, the ridge) has no spread
        "epistemic_spread": mu.std(axis=0, ddof=1)
        if len(mu) > 1
        else np.full(mu.shape[1:], np.nan),
    }


def interval_coverage(mu, sigma, nu, target, weight, level=0.8) -> dict:
    """The weighted share of reference values inside the central `level` interval of each
    member's Student-t and of their equal-weight mixture (manuscript R4b). For the mixture
    no quantile is inverted: a value lies inside the central interval exactly when its
    survival is between (1 − level)/2 and (1 + level)/2. `mu`, `sigma` `[M, n]`, `nu` `[M]`,
    `target`, `weight` `[n]`."""
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    target, weight = np.asarray(target, dtype=float), np.asarray(weight, dtype=float)
    nu = np.asarray(nu, dtype=float)
    half = student_t.ppf(0.5 + level / 2, df=nu)[:, None]  # [M, 1]
    inside = np.abs(target - mu) / sigma <= half  # [M, n]
    s = mixture_survival(target, mu, sigma, nu)
    lo, hi = (1 - level) / 2, (1 + level) / 2
    total = weight.sum()
    return {
        "members": [float((weight * m).sum() / total) for m in inside],
        "ensemble": float((weight * ((s >= lo) & (s <= hi))).sum() / total),
    }
