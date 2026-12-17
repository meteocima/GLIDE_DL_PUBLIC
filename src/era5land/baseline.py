"""The linear baseline of ADR 0017 (user's decision: if GLIDE-DL does not beat it, the
network is not earning its cost).

A ridge regression shared by all cities, so that it transfers to held-out cities, on the
emulator's per-pixel inputs (statics, sky view factor, shadow bits) and the meteorological
vector broadcast to every pixel, plus the products of the shadow bits of the predicted
hour with shortwave radiation and with solar elevation: the minimal interaction, since
the sun warms a pixel only where it is lit. Features are standardized; the fit
accumulates moments sample by sample, so it streams over any number of patches. For
probabilistic scores the residual is Gaussian with the constant σ of the training
residuals.
"""

import numpy as np

from src.era5land import shadows
from src.era5land.forcing import conditioning_names
from src.era5land.frame import static_features
from src.era5land.statics import channel_names

_COND = conditioning_names()
_SW, _ELEV = _COND.index("swdown_+0h"), _COND.index("sun_elevation_+0h")
_STATIC_NAMES = channel_names()
_LIT_NOW = [shadows.LAGGED_CHANNELS.index(f"{c}_+0h") for c in shadows.CHANNELS]


def _features(sample) -> tuple:
    """Rows of valid pixels `[n, F]` and their mask."""
    valid = sample["valid"][0]
    # The emulator's encodings (building height, wall aspect as sin/cos), not the raw stack:
    # a baseline on worse inputs would flatter the network.
    static, _ = static_features(sample["static"], _STATIC_NAMES)
    pixels = np.concatenate([static, sample["svf"], sample["shadow"]])[:, valid].T
    cond = np.broadcast_to(sample["conditioning"], (pixels.shape[0], len(_COND)))
    lit = sample["shadow"][_LIT_NOW][:, valid].T
    c = sample["conditioning"]
    products = np.concatenate([lit * c[_SW], lit * c[_ELEV]], axis=1)
    return np.concatenate([pixels, cond, products], axis=1).astype("float64"), valid


class LinearBaseline:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, samples):
        n, sx, sxx, sy, sxy, syy = 0, 0.0, 0.0, 0.0, 0.0, 0.0
        for s in samples:
            x, valid = _features(s)
            y = s["target"][0][valid].astype("float64")
            n, sx, sxx = n + len(y), sx + x.sum(0), sxx + x.T @ x
            sy, sxy, syy = sy + y.sum(), sxy + x.T @ y, syy + y @ y
        if n == 0:
            raise ValueError("no valid pixel in the training samples")
        mean, ymean = sx / n, sy / n
        self._cov = sxx / n - np.outer(mean, mean)
        self._cxy = sxy / n - mean * ymean
        self._yvar = syy / n - ymean**2
        self._mean, self._ymean = mean, ymean
        return self.solve(self.alpha)

    def solve(self, alpha: float):
        """Coefficients for `alpha` from the stored moments (no pass over the data). `alpha`
        must be positive: the land-use one-hot columns sum to one, so without it the
        system is singular."""
        if not alpha > 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        scale = np.sqrt(np.diag(self._cov))
        scale[scale < 1e-12] = 1.0  # constant features carry no information
        cov = self._cov / np.outer(scale, scale)
        w = np.linalg.solve(cov + alpha * np.eye(len(scale)), self._cxy / scale) / scale
        self.coef, self.intercept = w, self._ymean - self._mean @ w
        resid_var = self._yvar - 2 * w @ self._cxy + w @ self._cov @ w
        self.sigma = float(np.sqrt(max(resid_var, 0.0)))
        return self

    def predict(self, sample) -> dict:
        x, valid = _features(sample)
        median = np.full(valid.shape, np.nan, dtype="float32")
        median[valid] = x @ self.coef + self.intercept
        return {"median": median[None], "sigma": self.sigma}


def select_alpha(train, validation, alphas):
    """The baseline with the alpha of lowest MAE on `validation` (ADR 0017: chosen on 2021)."""
    model = LinearBaseline().fit(train)

    def mae(alpha):
        model.solve(alpha)
        errors = [np.abs(model.predict(s)["median"] - s["target"])[s["valid"]] for s in validation]
        return np.concatenate(errors).mean()

    return model.solve(min(alphas, key=mae))
