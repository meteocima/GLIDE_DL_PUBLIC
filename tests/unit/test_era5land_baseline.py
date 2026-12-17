"""The linear baseline of ADR 0017: a global ridge regression on the emulator's inputs."""

import numpy as np
import pytest

from src.era5land.baseline import LinearBaseline, select_alpha
from src.era5land.forcing import conditioning_names
from src.era5land.statics import channel_names
from tests.unit.test_era5land_frame import stack

P = 8
COND = conditioning_names()
SW, ELEV = COND.index("swdown_+0h"), COND.index("sun_elevation_+0h")
ASPECT, WALLS = channel_names().index("wall_aspect"), channel_names().index("walls")


def reference_utci(sample):
    """UTCI rises with the sun only where the pixel is lit by buildings (an interaction a
    linear model of the raw inputs cannot express), and depends on the facing of walls
    through cos(aspect), which is linear only in the emulator's (sin, cos) encoding."""
    lit = sample["shadow"][0]
    c = sample["conditioning"]
    st = sample["static"]
    wall = st[WALLS] > 0
    facing = np.where(wall, 3.0 * np.cos(np.radians(st[ASPECT])), 0.0)
    return 20.0 + 0.01 * c[SW] * lit + 0.1 * c[ELEV] * lit + 2.0 * sample["svf"][0] + facing


def samples(n, noise, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = rng.normal(0, 1, len(COND)).astype("float32")
        c[SW], c[ELEV] = rng.uniform(0, 900), rng.uniform(0, 70)
        s = {
            "static": stack(P, P, seed=int(rng.integers(1 << 30))),
            "svf": rng.uniform(0, 1, (1, P, P)).astype("float32"),
            "shadow": rng.integers(0, 2, (6, P, P)).astype("float32"),
            "conditioning": c,
            "valid": np.ones((1, P, P), bool),
        }
        s["target"] = (reference_utci(s) + rng.normal(0, noise, (P, P)))[None].astype("float32")
        out.append(s)
    return out


def test_the_baseline_recovers_utci_that_rises_with_the_sun_only_where_it_is_lit():
    model = LinearBaseline(alpha=1e-3).fit(samples(200, 0.05, seed=0))
    test = samples(20, 0.0, seed=1)
    mae = np.mean([np.abs(model.predict(s)["median"] - s["target"]).mean() for s in test])
    assert mae < 0.1


def test_the_residual_sigma_is_the_spread_of_the_training_residuals():
    model = LinearBaseline(alpha=1e-3).fit(samples(200, 0.5, seed=0))
    assert model.sigma == pytest.approx(0.5, rel=0.05)


def test_the_regularization_is_the_one_with_the_lowest_validation_error():
    # a huge alpha shrinks every coefficient to zero and predicts the mean
    model = select_alpha(samples(100, 0.05, seed=0), samples(20, 0.05, seed=2), [1e9, 1e-3])
    assert model.alpha == 1e-3
