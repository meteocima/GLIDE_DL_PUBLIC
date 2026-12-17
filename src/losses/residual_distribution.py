# src/losses/residual_distribution.py
"""Parametric residual-distribution helper for the distribution exceedance head.

Stage 0 (see ``DistributionTemporalContextUNetLightningModule``): learn a
per-pixel predictive distribution of UTCI and read off every threshold
exceedance probability analytically from its survival function, instead of
learning K per-threshold probabilities. The distribution is a symmetric
**Student-t** (default) or **Gaussian** with:

- location ``μ(x)`` = the model's median head output (detached in the NLL),
- per-pixel scale ``σ(x)`` (a small conv head),
- a single **global** dof scalar ``ν``.

The training signal is the **NLL of the continuous target** (``nll`` below).
Exceedance probabilities are a closed-form read-off from the survival function
(``survival`` / ``exceedance_probs``) computed at **eval/inference only** with
scipy — NEVER in the loss, NEVER backpropped. Because a survival function is
non-increasing in its argument, monotonicity in τ is exact and architectural:
no PAV, no isotonic, no sorting.

Math (``z = (y − μ) / σ``):

    StudentT NLL (per element):
      -lgamma((ν+1)/2) + lgamma(ν/2) + 0.5*log(ν*π) + log(σ) + ((ν+1)/2)*log1p(z²/ν)
    Gaussian NLL (per element):
      0.5*log(2π) + log(σ) + 0.5*z²

    P(Y > τ | x) = 1 − F((τ − μ) / σ)   [survival; ν scalar, vectorized over pixels]
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch

_LOG_2PI = math.log(2.0 * math.pi)
_LOG_PI = math.log(math.pi)

# Families supported by both the NLL (training) and survival (eval) paths.
STUDENTT = "studentt"
GAUSSIAN = "gaussian"
_FAMILIES = (STUDENTT, GAUSSIAN)


def softplus_inv(x: float) -> float:
    """Inverse of ``softplus``: ``log(expm1(x))``. Requires ``x > 0``.

    Used to initialise the raw (pre-softplus) σ bias and ν parameter so that
    ``softplus(raw) + floor`` lands on a chosen target value.
    """
    if x <= 0.0:
        raise ValueError(f"softplus_inv requires x > 0, got {x}")
    return math.log(math.expm1(x))


# ---------------------------------------------------------------------------
# Training NLL (torch, differentiable). Reduce by mean over valid elements.
# ---------------------------------------------------------------------------


def student_t_nll(z: torch.Tensor, sigma: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """Per-element Student-t negative log-likelihood. ``nu`` may be a scalar tensor."""
    return (
        -torch.lgamma((nu + 1.0) / 2.0)
        + torch.lgamma(nu / 2.0)
        + 0.5 * (torch.log(nu) + _LOG_PI)
        + torch.log(sigma)
        + ((nu + 1.0) / 2.0) * torch.log1p((z * z) / nu)
    )


def gaussian_nll(z: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-element Gaussian negative log-likelihood."""
    return 0.5 * _LOG_2PI + torch.log(sigma) + 0.5 * (z * z)


def nll(
    target: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    nu: torch.Tensor,
    family: str = STUDENTT,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mean NLL of ``target`` under the residual distribution.

    Args:
        target: reference values (any shape), same frame as ``mu``/``sigma``.
        mu: location — pass detached to keep the median head out of this loss.
        sigma: per-element scale; clamped to ``>= eps`` for numerical safety.
        nu: scalar dof tensor (only used for ``family='studentt'``).
        family: ``'studentt'`` (default) or ``'gaussian'``.
        mask: optional bool mask selecting valid elements before reduction.

    Returns:
        Scalar mean NLL over valid elements (0 if none).
    """
    sigma = sigma.clamp_min(eps)
    z = (target - mu) / sigma
    if family == STUDENTT:
        per = student_t_nll(z, sigma, nu)
    elif family == GAUSSIAN:
        per = gaussian_nll(z, sigma)
    else:
        raise ValueError(f"Unknown family {family!r}; expected one of {_FAMILIES}")
    if mask is not None:
        per = per[mask]
    if per.numel() == 0:
        return torch.zeros((), device=target.device, dtype=target.dtype)
    return per.mean()


# ---------------------------------------------------------------------------
# Eval / inference read-offs (numpy + scipy). NOT differentiable, NOT in the loss.
# ---------------------------------------------------------------------------


def survival(
    thresholds: Sequence[float],
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    family: str = STUDENTT,
    eps: float = 1e-6,
) -> np.ndarray:
    """Analytic exceedance probabilities ``P(Y > τ_k) = 1 − F((τ_k − μ)/σ)``.

    All of ``thresholds``, ``mu`` and ``sigma`` must live in the **same frame**
    (the model's normalised target frame — physical °C when the target is not
    normalised). Monotone non-increasing across the (assumed ascending)
    thresholds by construction.

    Args:
        thresholds: K threshold values, ascending, in the model frame.
        mu: location array ``[...]``.
        sigma: scale array ``[...]`` (> 0).
        nu: scalar dof (Student-t only).
        family: ``'studentt'`` or ``'gaussian'``.

    Returns:
        ``[..., K]`` exceedance probabilities in (0, 1).
    """
    from scipy.stats import norm
    from scipy.stats import t as student_t

    mu_a = np.asarray(mu, dtype=np.float64)[..., None]  # [..., 1]
    sg_a = np.maximum(np.asarray(sigma, dtype=np.float64)[..., None], eps)  # [..., 1]
    tau = np.asarray(thresholds, dtype=np.float64).reshape((1,) * (mu_a.ndim - 1) + (-1,))
    z = (tau - mu_a) / sg_a  # [..., K]
    if family == STUDENTT:
        return student_t.sf(z, df=float(nu))
    if family == GAUSSIAN:
        return norm.sf(z)
    raise ValueError(f"Unknown family {family!r}; expected one of {_FAMILIES}")


def exceedance_probs(
    thresholds: Sequence[float],
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    family: str = STUDENTT,
) -> np.ndarray:
    """Alias of :func:`survival` for the active threshold list (read-off only)."""
    return survival(thresholds, mu, sigma, nu, family=family)


def quantiles(
    levels: Sequence[float],
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    family: str = STUDENTT,
) -> np.ndarray:
    """Predictive quantiles ``μ + σ · F⁻¹(level)`` in the model frame.

    Optional convenience for populating ``utci_q*`` streaming variables; not
    used in the loss. Returns ``[..., Q]``.
    """
    from scipy.stats import norm
    from scipy.stats import t as student_t

    mu_a = np.asarray(mu, dtype=np.float64)[..., None]
    sg_a = np.asarray(sigma, dtype=np.float64)[..., None]
    lv = np.asarray(levels, dtype=np.float64).reshape((1,) * (mu_a.ndim - 1) + (-1,))
    if family == STUDENTT:
        ppf = student_t.ppf(lv, df=float(nu))
    elif family == GAUSSIAN:
        ppf = norm.ppf(lv)
    else:
        raise ValueError(f"Unknown family {family!r}; expected one of {_FAMILIES}")
    return mu_a + sg_a * ppf


def cdf(
    values: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    family: str = STUDENTT,
    eps: float = 1e-6,
) -> np.ndarray:
    """Evaluate the predictive CDF in physical units for PIT diagnostics."""
    from scipy.stats import norm
    from scipy.stats import t as student_t

    z = (np.asarray(values, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / np.maximum(
        np.asarray(sigma, dtype=np.float64), eps
    )
    if family == STUDENTT:
        return student_t.cdf(z, df=float(nu))
    if family == GAUSSIAN:
        return norm.cdf(z)
    raise ValueError(f"Unknown family {family!r}; expected one of {_FAMILIES}")


def nll_numpy(
    target: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    family: str = STUDENTT,
    eps: float = 1e-6,
) -> float:
    """Mean predictive NLL for post-hoc evaluation of a prediction store."""
    from scipy.stats import norm
    from scipy.stats import t as student_t

    target_a, mu_a = np.asarray(target, dtype=float), np.asarray(mu, dtype=float)
    sigma_a = np.maximum(np.asarray(sigma, dtype=float), eps)
    finite = np.isfinite(target_a) & np.isfinite(mu_a) & np.isfinite(sigma_a)
    if not np.any(finite):
        return float("nan")
    z = (target_a[finite] - mu_a[finite]) / sigma_a[finite]
    if family == STUDENTT:
        return float(-student_t.logpdf(z, df=float(nu)).mean() + np.log(sigma_a[finite]).mean())
    if family == GAUSSIAN:
        return float(-norm.logpdf(z).mean() + np.log(sigma_a[finite]).mean())
    raise ValueError(f"Unknown family {family!r}; expected one of {_FAMILIES}")


def interval_coverage(
    target: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    levels: Sequence[float],
    family: str = STUDENTT,
    eps: float = 1e-6,
) -> dict[float, tuple[float, float]]:
    """Return empirical coverage and mean width for central predictive intervals."""
    target_a, mu_a = np.asarray(target, dtype=float), np.asarray(mu, dtype=float)
    sigma_a = np.maximum(np.asarray(sigma, dtype=float), eps)
    finite = np.isfinite(target_a) & np.isfinite(mu_a) & np.isfinite(sigma_a)
    result: dict[float, tuple[float, float]] = {}
    for level in levels:
        q = quantiles([(1.0 - level) / 2.0, (1.0 + level) / 2.0], mu_a, sigma_a, nu, family)
        lo, hi = q[..., 0], q[..., 1]
        valid = finite & np.isfinite(lo) & np.isfinite(hi)
        if not np.any(valid):
            result[float(level)] = (float("nan"), float("nan"))
        else:
            result[float(level)] = (
                float(((target_a >= lo) & (target_a <= hi))[valid].mean()),
                float((hi - lo)[valid].mean()),
            )
    return result


def crps_student_t(
    target: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    family: str = STUDENTT,
    eps: float = 1e-6,
) -> float:
    """CRPS via the defining CDF integral (accurate, post-hoc, and auditable).

    The implementation is intentionally scalar-integrated because this metric is
    used on saved evaluation samples, not inside training or the pixel loop.
    """
    from scipy.integrate import quad
    from scipy.stats import norm
    from scipy.stats import t as student_t

    y, m = np.asarray(target, float).ravel(), np.asarray(mu, float).ravel()
    s = np.maximum(np.asarray(sigma, float).ravel(), eps)
    valid = np.isfinite(y) & np.isfinite(m) & np.isfinite(s)
    if not np.any(valid):
        return float("nan")
    if family == STUDENTT:

        def cdf_fn(x):
            return float(student_t.cdf(x, df=float(nu)))
    elif family == GAUSSIAN:

        def cdf_fn(x):
            return float(norm.cdf(x))
    else:
        raise ValueError(f"Unknown family {family!r}; expected one of {_FAMILIES}")

    values = []
    for yi, mi, si in zip(y[valid], m[valid], s[valid]):
        z = (yi - mi) / si
        value = si * (
            quad(lambda x: cdf_fn(x) ** 2, -np.inf, z)[0]
            + quad(lambda x: (1.0 - cdf_fn(x)) ** 2, z, np.inf)[0]
        )
        values.append(value)
    return float(np.mean(values))
